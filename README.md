# Predicting response to immunotherapy in melanoma from the complete blood count

Machine-learning pipeline to predict response to first-line anti-PD-1 immunotherapy in
melanoma (n = 95) from the pre-treatment complete blood count, derived inflammatory indices
(NLR, PLR, SII, ...) and clinical variables.

> **Patient data is not included in this repository.** The `data/` folder and every `.xlsx`
> file are excluded by `.gitignore`. To reproduce the analysis you need access to the original
> spreadsheets (see [Data](#data)).

## Files

| File | What it does |
|---|---|
| `data/raw/` | The two original spreadsheets (do not edit; not versioned) |
| `data/processed/` | Datasets created by notebook 01 (not versioned) |
| `01_ETL.ipynb` | Merges the spreadsheets, computes the indices (NLR, PLR, SII...) and saves the datasets in `data/processed/` |
| `01b_Exploratory_Analysis.ipynb` | Exploratory analysis of the cohort: Table 1 by group, distributions, AUC of each variable alone, extreme values, correlation and categorical variables. Saves to `results/exploratory/` |
| `hyperparameter_tuning.py` | (Optional, before notebook 02) Chooses hyperparameters by grid search with nested cross-validation and saves them in `results/hyperparameters/` |
| `02_Modeling.ipynb` | Trains and evaluates the 12 models with cross-validation, compares them with LDH alone and explains the best model with SHAP |
| `02_Modeling_TabPFN.ipynb` | Same workflow as notebook 02, with TabPFN only. Saves to `results/tabpfn/` |
| `functions.py` | Helper functions used by notebook 02 (correlation filter, Boruta, preprocessing, evaluation) |
| `results/` | Tables, figures and the final model saved by the notebooks |
| `cache/` | Temporary. Recreated on every run and can be deleted. |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name melanoma-imuno --display-name "Python (melanoma-imuno)"
```

> TabPFN is not compatible with scikit-learn 1.10, so `requirements.txt` pins an earlier version.
> On first use, TabPFN downloads its pre-trained weights.

## How to run

Run everything from this folder.

1. Put the two original spreadsheets in `data/raw/`.
2. Open the notebooks and select the **"Python (melanoma-imuno)"** kernel.
3. Run `01_ETL.ipynb` (seconds), then optionally `01b_Exploratory_Analysis.ipynb`.
4. Optionally run `python hyperparameter_tuning.py` (or `--quick` for a ~2-minute test).
5. Run `02_Modeling.ipynb`. It takes a long time, almost all of it in Boruta
   (about 30 min with 3 repeats; it is currently set to 10 repeats).

## Data

Column names in the source spreadsheets are in Portuguese and are kept as they are in the code.
The outcome column `Response_group` takes the values `Respondedor` (responder) and
`Nao respondedor` (non-responder); the first-line filter uses `imuno_linha == "Primeira"` (first).

| Column | Meaning |
|---|---|
| `record_id` | Patient identifier |
| `Response_group` | Outcome: responder / non-responder |
| `idade_dx` | Age at diagnosis |
| `sexo` | Sex |
| `cor_pele` | Skin color |
| `etilismo` | Alcohol use |
| `tabagismo` | Smoking |
| `imc` | Body mass index |
| `superf_corporal`, `superf_corporal_dicot` | Body surface area (continuous, dichotomized) |
| `ldh_diagnostico` | LDH at diagnosis |
| `result_braf_v2` | BRAF mutation status |
| `ecog` | ECOG performance status |
| `m_imuno_v2`, `ec_imuno_v2` | M stage and clinical stage at the start of immunotherapy |
| `v1_realizou_radio` | Received radiotherapy |
| `imuno_utilizado` | Immunotherapy agent used |
| `imuno_linha` | Line of immunotherapy |
| `f7v3_eritrocitos` … `f7v21_plaquetas` | Complete blood count: erythrocytes, hemoglobin, hematocrit, MCV (`vcm`), MCH (`hcm`), MCHC (`chcm`), RDW, leukocytes, neutrophils, eosinophils, basophils, lymphocytes, monocytes, platelets. The `_2` suffix marks absolute counts (/mm³); without it, percentages |
| `imuno_melhor_resp`, `imuno_progrediu`, `status`, `data_fu` | Best response, progression, vital status and follow-up date. **They reveal the outcome and are never used as predictors** |

## Maintenance

| I want to... | Where to change |
|---|---|
| Add or remove a model | `models` dictionary (notebook 02, section 3) |
| Change hyperparameters | `models` dictionary (fixed values) or the grids in `MODELS` in `hyperparameter_tuning.py`; `USE_TUNED = False` in the notebook ignores the tuning |
| Change the correlation threshold | `remove_correlated(..., threshold=0.8)` (section 2) |
| Change the number of folds or repeats | `RepeatedStratifiedKFold(n_splits=5, n_repeats=10)` (section 4) |
| Run faster for testing | `n_repeats=1` and/or `BorutaSelector(max_iter=30)` |
| Add a metric | `metrics` dictionary (section 4) |
| Include or exclude variables | the `reveal_outcome`, `others` and `categorical_columns` lists (section 1) |
| Include the LDH-only reference model | uncomment the `"Reference: LDH only"` pipeline (section 3) |

## Methods (summary for the paper)

Numeric variables with a Spearman correlation > 0.8 with another variable were removed. For
each classifier, a pipeline was built with imputation (median or mode), standardization,
one-hot encoding, feature selection by Boruta (perc = 90) and the model. Performance was
estimated by repeated stratified cross-validation (5 folds × 10 repeats), with the whole
pipeline, including Boruta, refitted on the training data of each fold. Twelve classifiers
with fixed hyperparameters were evaluated, including TabPFN v2, together with a logistic
regression using log-LDH only as a reference. The primary metric was the ROC AUC, reported as
mean ± SD across the 50 folds. The best model was refitted on the whole cohort and interpreted
with SHAP values.
