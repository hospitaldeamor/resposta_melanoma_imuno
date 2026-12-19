"""Helper functions used by the 02_Modeling.ipynb notebook.

They live here to keep the notebook short. Each function does one thing.
"""
import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# 1. Remove highly correlated variables
# ---------------------------------------------------------------------------
def remove_correlated(df_numeric, threshold=0.8):
    """Return the list of columns to drop so that no pair has |correlation| > threshold.

    For each highly correlated pair, drops the variable that is more correlated with the
    others. It does not use the outcome, so it can be done before cross-validation.
    """
    corr = df_numeric.corr(method="spearman").abs()
    corr = corr.where(~np.eye(len(corr), dtype=bool), 0)  # zero the diagonal (self-correlation)
    to_drop = []
    while True:
        c = corr.drop(index=to_drop, columns=to_drop)
        if c.values.max() <= threshold:
            return to_drop
        var1, var2 = c.stack().idxmax()          # most correlated pair
        worst = var1 if c[var1].mean() >= c[var2].mean() else var2
        to_drop.append(worst)


# ---------------------------------------------------------------------------
# 2. Boruta as a Pipeline step
# ---------------------------------------------------------------------------
class BorutaSelector(BaseEstimator, TransformerMixin):
    """Boruta feature selection that can be used inside a scikit-learn Pipeline.

    Inside the Pipeline, Boruta is fitted only on the training data of each fold,
    so the test fold never influences which variables are chosen.
    """

    def __init__(self, perc=90, max_iter=100, random_state=42):
        self.perc = perc
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        rf = RandomForestClassifier(max_depth=3, n_jobs=-1, random_state=self.random_state)
        boruta = BorutaPy(rf, n_estimators="auto", perc=self.perc,
                          max_iter=self.max_iter, random_state=self.random_state)
        boruta.fit(np.asarray(X, dtype=float), np.asarray(y))

        self.mask_ = boruta.support_                      # confirmed variables
        if self.mask_.sum() == 0:                         # none confirmed: use the tentative ones
            self.mask_ = boruta.support_ | boruta.support_weak_
        if self.mask_.sum() == 0:                         # none at all: use the best-ranked one
            self.mask_ = boruta.ranking_ == boruta.ranking_.min()
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]


# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------
def build_preprocessing(numeric_columns, categorical_columns):
    """Imputation and scaling for numeric variables; imputation and one-hot for categorical ones."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, numeric_columns),
        ("cat", categorical, categorical_columns),
    ])


# ---------------------------------------------------------------------------
# 4. Evaluate all models with cross-validation
# ---------------------------------------------------------------------------
def evaluate_models(pipelines, X, y, cv, metrics):
    """Run cross_validate on each pipeline.

    Returns:
      summary: table with the mean and standard deviation of each metric per model
      per_fold: result of each fold (useful for plots)
      fitted: the pipelines fitted in each fold (to see what Boruta selected)
    """
    rows, per_fold, fitted = [], [], {}
    for name, pipe in pipelines.items():
        print(f"Evaluating {name}...")
        res = cross_validate(pipe, X, y, cv=cv, scoring=metrics, return_estimator=True)
        fitted[name] = res["estimator"]
        row = {"Model": name}
        for m in metrics:
            values = res[f"test_{m}"]
            if m == "brier":                 # scikit-learn returns the Brier score negated
                values = -values
            row[m] = f"{values.mean():.3f} ± {values.std():.3f}"
            row[f"_{m}_mean"] = values.mean()
            per_fold.append(pd.DataFrame({"Model": name, "metric": m, "value": values}))
        rows.append(row)

    summary = (pd.DataFrame(rows)
               .sort_values("_roc_auc_mean", ascending=False)
               .reset_index(drop=True))
    return summary, pd.concat(per_fold), fitted


def selected_variables(pipe):
    """Names of the variables Boruta selected in an already fitted pipeline."""
    names = pipe.named_steps["preprocessing"].get_feature_names_out()
    return list(names[pipe.named_steps["boruta"].mask_])


def boruta_frequency(fitted_pipelines):
    """Proportion of folds in which each variable was selected by Boruta."""
    all_selected = [v for p in fitted_pipelines for v in selected_variables(p)]
    freq = pd.Series(all_selected).value_counts() / len(fitted_pipelines)
    return freq.rename("frequency")
