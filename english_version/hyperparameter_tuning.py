"""Hyperparameter tuning with nested cross-validation.

Run BEFORE the 02_Modeling.ipynb notebook, from the english_version folder:

    python hyperparameter_tuning.py
    python hyperparameter_tuning.py --quick   # test run in ~2 min

What the script does, for each model:
  1. Nested CV (outer 5 folds; inner 5 folds). In each outer fold, a GridSearchCV chooses
     the hyperparameters using only the training data, and the chosen model is tested on the
     outer fold. The outer AUC is an honest estimate of the performance of the "tuned" model.
  2. Evaluates, on the same outer folds, the model with the fixed hyperparameters from the
     notebook, to find out whether tuning is worth it.
  3. Runs a final GridSearchCV on all patients. The hyperparameters chosen there are the
     ones used by notebook 02.

Why nested? With 95 patients, the best combination in a grid has an AUC inflated by luck.
If the hyperparameters are chosen and evaluated on the same data, the result is optimistic.

Outputs (in results/hyperparameters/):
  best_hyperparameters.json          final hyperparameters for each model (read by notebook 02)
  fixed_vs_tuned_comparison.csv      outer AUC: fixed vs tuned hyperparameters
  parameters_per_fold.csv            combination chosen in each outer fold (stability)
  full_grid.csv                      inner AUC of every combination in the final search
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

# Also hide warnings in the parallel worker processes (they inherit this environment variable)
os.environ["PYTHONWARNINGS"] = "ignore"
sys.stdout.reconfigure(line_buffering=True)  # show progress immediately

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from functions import BorutaSelector, build_preprocessing, remove_correlated

warnings.filterwarnings("ignore")

import sklearn

OLD_SKLEARN = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) < (1, 8)

SEED = 42
OUTPUT_DIR = Path("results/hyperparameters")
# Cache outside synced folders (e.g. OneDrive): syncing interferes with simultaneous writes
# from the parallel processes
CACHE_DIR = Path(tempfile.gettempdir()) / "melanoma_tuning_cache"

# ---------------------------------------------------------------------------
# Models: fixed hyperparameters (the same as in notebook 02) and the search grid.
# The grids are deliberately small: with 95 patients, large grids only increase the chance
# of picking a combination that did well by chance.
# TabPFN is left out: it is pre-trained and has no hyperparameters to tune.
# XGBoost, LightGBM and CatBoost use 1 thread each: parallelism comes from GridSearchCV
# (n_jobs). If each process also opened one thread per core, there would be cores x cores
# threads, and the server refuses ("pthread_create has failed: Resource temporarily unavailable").
# ---------------------------------------------------------------------------
MODELS = {
    "Logistic": (
        LogisticRegression(max_iter=1000),
        # l1_ratio: 0 = ridge (L2), 1 = lasso (L1), 0.5 = elastic net. Requires the saga solver.
        {"C": [0.01, 0.1, 1, 10], "l1_ratio": [0, 0.5, 1], "solver": ["saga"],
         "max_iter": [5000],
         # In scikit-learn < 1.8, l1_ratio only applies with penalty="elasticnet"
         **({"penalty": ["elasticnet"]} if OLD_SKLEARN else {})},
    ),
    "RandomForest": (
        RandomForestClassifier(n_estimators=500, max_depth=3, random_state=SEED),
        {"max_depth": [2, 3, 5, None], "min_samples_leaf": [1, 5, 10],
         "max_features": ["sqrt", 0.5]},
    ),
    "ExtraTrees": (
        ExtraTreesClassifier(n_estimators=500, max_depth=3, random_state=SEED),
        {"max_depth": [2, 3, 5, None], "min_samples_leaf": [1, 5, 10],
         "max_features": ["sqrt", 0.5]},
    ),
    "GradientBoost": (
        GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05,
                                   random_state=SEED),
        {"n_estimators": [50, 100, 200], "max_depth": [1, 2, 3],
         "learning_rate": [0.01, 0.05, 0.1]},
    ),
    "AdaBoost": (
        AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                           n_estimators=100, learning_rate=0.5, random_state=SEED),
        {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0],
         "estimator__max_depth": [1, 2]},
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05,
                      subsample=0.8, random_state=SEED, n_jobs=1),
        {"n_estimators": [100, 200, 400], "max_depth": [1, 2, 3],
         "learning_rate": [0.01, 0.05, 0.1]},
    ),
    "LightGBM": (
        LGBMClassifier(n_estimators=200, num_leaves=4, learning_rate=0.05,
                       min_child_samples=10, random_state=SEED, verbose=-1, n_jobs=1),
        {"n_estimators": [100, 200, 400], "num_leaves": [2, 4, 8],
         "learning_rate": [0.01, 0.05, 0.1]},
    ),
    "SVM": (
        SVC(probability=True, random_state=SEED),
        [{"kernel": ["rbf"], "C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]},
         {"kernel": ["linear"], "C": [0.01, 0.1, 1]}],
    ),
    "KNN": (
        KNeighborsClassifier(n_neighbors=15),
        {"n_neighbors": [5, 9, 15, 21, 31], "weights": ["uniform", "distance"]},
    ),
    "NaiveBayes": (
        GaussianNB(),
        {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
    ),
}


def load_data():
    """Same preparation as sections 1 and 2 of notebook 02."""
    df = pd.read_excel("data/processed/df_no_NA_1st_line.xlsx")
    y = (df["Response_group"] == "Respondedor").astype(int)

    reveal_outcome = ["imuno_melhor_resp", "imuno_progrediu", "status", "data_fu"]
    others = ["record_id", "Response_group", "imuno_linha"]
    X = df.drop(columns=reveal_outcome + others)

    categorical_columns = ["sexo", "cor_pele", "etilismo", "tabagismo", "superf_corporal_dicot",
                           "result_braf_v2", "ecog", "m_imuno_v2", "ec_imuno_v2",
                           "v1_realizou_radio", "imuno_utilizado"]
    numeric_columns = [c for c in X.columns if c not in categorical_columns]
    X[categorical_columns] = X[categorical_columns].astype(str).replace("nan", np.nan)

    to_drop = remove_correlated(X[numeric_columns], threshold=0.8)
    X = X.drop(columns=to_drop)
    numeric_columns = [c for c in numeric_columns if c not in to_drop]
    return X, y, numeric_columns, categorical_columns


def prefixed_grid(grid):
    """Add 'model__' to the names, because the model is the 'model' step of the Pipeline."""
    if isinstance(grid, list):
        return [prefixed_grid(g) for g in grid]
    return {f"model__{k}": v for k, v in grid.items()}


def unprefixed(params):
    return {k.removeprefix("model__"): v for k, v in params.items()}


def n_combinations(grid):
    if isinstance(grid, list):
        return sum(n_combinations(g) for g in grid)
    return int(np.prod([len(v) for v in grid.values()]))


def to_json(value):
    """Convert numpy types into types that json accepts."""
    return value.item() if isinstance(value, np.generic) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true",
                        help="test run: 3 models, short Boruta, 3 folds")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="parallel processes in GridSearchCV (default: all cores)")
    args = parser.parse_args()

    X, y, numeric_columns, categorical_columns = load_data()
    print(f"Patients: {len(X)} | Variables: {X.shape[1]}")

    models = MODELS
    n_folds, boruta_iter = 5, 100
    if args.quick:
        models = {k: MODELS[k] for k in ["Logistic", "KNN", "NaiveBayes"]}
        n_folds, boruta_iter = 3, 20

    outer_cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    inner_cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED + 1)

    # The cache stores the Boruta already fitted on each training set. Since Boruta does not
    # depend on the model or the hyperparameters, it runs once per fold and is reused by all
    # combinations and all models.
    shutil.rmtree(CACHE_DIR, ignore_errors=True)

    def build_pipeline(model):
        return Pipeline([
            ("preprocessing", build_preprocessing(numeric_columns, categorical_columns)),
            ("boruta", BorutaSelector(perc=90, max_iter=boruta_iter, random_state=SEED)),
            ("model", model),
        ], memory=str(CACHE_DIR))

    output = OUTPUT_DIR / "quick_test" if args.quick else OUTPUT_DIR
    output.mkdir(parents=True, exist_ok=True)

    comparison, per_fold, grids, best = [], [], [], {}
    total_start = time.time()

    for i, (name, (model, grid)) in enumerate(models.items()):
        start = time.time()
        pipe_grid = prefixed_grid(grid)
        print(f"\n[{name}] {n_combinations(grid)} combinations")

        # The first model runs without parallelism to fill the Boruta cache fold by fold.
        # In parallel, several processes would compute the same Boruta at the same time.
        n_jobs = 1 if i == 0 else args.n_jobs

        search = GridSearchCV(build_pipeline(model), pipe_grid, scoring="roc_auc",
                              cv=inner_cv, n_jobs=n_jobs, refit=True)

        # 1 and 2. Nested CV (tuned) and the same folds with the fixed hyperparameters
        auc_tuned, auc_fixed = [], []
        for fold, (train, test) in enumerate(outer_cv.split(X, y), start=1):
            Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]

            s = clone(search).fit(Xtr, ytr)
            auc_tuned.append(roc_auc_score(yte, s.predict_proba(Xte)[:, 1]))

            fixed = build_pipeline(clone(model)).fit(Xtr, ytr)
            auc_fixed.append(roc_auc_score(yte, fixed.predict_proba(Xte)[:, 1]))

            per_fold.append({"Model": name, "fold": fold,
                             "inner_auc": round(s.best_score_, 3),
                             "outer_auc": round(auc_tuned[-1], 3),
                             "parameters": json.dumps(unprefixed(s.best_params_), default=to_json)})

        # 3. Final search on all patients -> hyperparameters to use in the notebook
        final = clone(search).fit(X, y)
        best[name] = {k: to_json(v) for k, v in unprefixed(final.best_params_).items()}

        res = pd.DataFrame(final.cv_results_)
        res = res[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        res.insert(0, "Model", name)
        res["params"] = res["params"].apply(lambda p: json.dumps(unprefixed(p), default=to_json))
        grids.append(res.sort_values("rank_test_score"))

        comparison.append({
            "Model": name,
            "AUC fixed": f"{np.mean(auc_fixed):.3f} ± {np.std(auc_fixed):.3f}",
            "AUC tuned (nested)": f"{np.mean(auc_tuned):.3f} ± {np.std(auc_tuned):.3f}",
            "Gain": round(np.mean(auc_tuned) - np.mean(auc_fixed), 3),
            "Inner AUC of final search (optimistic)": round(final.best_score_, 3),
            "Recommendation": "use tuned" if np.mean(auc_tuned) > np.mean(auc_fixed)
                              else "keep fixed",
        })
        print(f"  fixed {np.mean(auc_fixed):.3f} | tuned {np.mean(auc_tuned):.3f} | "
              f"chosen: {best[name]} | {time.time() - start:.0f}s")

    # Save
    comparison = pd.DataFrame(comparison).sort_values("Gain", ascending=False)
    comparison.to_csv(output / "fixed_vs_tuned_comparison.csv",
                      index=False, encoding="utf-8-sig")
    pd.DataFrame(per_fold).to_csv(output / "parameters_per_fold.csv",
                                  index=False, encoding="utf-8-sig")
    pd.concat(grids).to_csv(output / "full_grid.csv", index=False, encoding="utf-8-sig")
    with open(output / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)

    shutil.rmtree(CACHE_DIR, ignore_errors=True)

    print(f"\nTotal time: {(time.time() - total_start) / 60:.1f} min")
    print(comparison.to_string(index=False))
    print(f"\nFiles saved in {output}/")


if __name__ == "__main__":
    main()
