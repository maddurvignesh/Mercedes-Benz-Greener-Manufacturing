# Mercedes-Benz Greener Manufacturing

### Predicting test-bench time to cut testing duration and CO₂ — without lowering safety standards

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)]()
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.3-green.svg)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange.svg)]()
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)]()

> **Course-end Project 1 · Regression with XGBoost** — Every Mercedes-Benz is a unique configuration of options, and every configuration must prove itself on the test bench before it hits the road. This project predicts **how long a configuration will take to pass testing** from its feature permutation, so bench time can be planned, shortened, and greened.

---

## Table of contents
- [Business problem](#business-problem)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Key findings & business impact](#key-findings--business-impact)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Outputs](#outputs)
- [Limitations & future work](#limitations--future-work)
- [Tech stack](#tech-stack)

---

## Business problem

Since the 1886 Benz Patent-Motorcar, Mercedes-Benz has led premium automotive innovation — crumple zones, airbags, intelligent assistance — filing nearly 2,000 patents a year. With a huge selection of features and options, each customer effectively orders a one-of-one car.

Before delivery, each unique configuration must pass a robust safety and reliability test. Optimizing the test schedule across thousands of possible feature combinations is complex and time-consuming; cars sitting on the bench burn energy (and CO₂) without adding safety. **If bench time can be predicted from the configuration, planners can pre-book slots, parallelize long tests, and sequence short ones efficiently — faster testing, lower emissions, unchanged standards.**

**Task:** predict the testing time `y` for each car configuration in `test_df`, following the mandated pipeline below.

## Dataset

| | Train | Test |
|---|---|---|
| Rows | 4,209 | 4,209 |
| Columns | 378 (`ID`, `y`, 376 features) | 377 (`ID`, 376 features) |
| Nulls | **0** | **0** |

- **Source:** [Simplilearn-Edu/Machine-Learning--Projects](https://github.com/Simplilearn-Edu/Machine-Learning--Projects) → *Project 1 – Mercedes-Benz Greener Manufacturing* (bundled here in `data/`)
- **Features:** 8 categorical columns (`X0`–`X6`, `X8` — alphabetic option codes, 4–49 levels each) and 368 numeric columns (mostly 0/1 option flags). Feature meanings are anonymized.
- **Target `y`** (time to pass testing): mean **100.7**, median 99.2, std **12.7**, range 72.1–265.3, right-skewed (skewness 1.21) — most cars test in ~90–110 units, a few take exceptionally long.

## Methodology

The five mandated steps, executed in this exact order in the notebook:

### 1 · Null & unique-value audit (train and test)
- **Zero nulls** in both files — no imputation required anywhere.
- Categorical cardinalities compared train→test: `X0` 47→49, `X1` 27, `X2` 44→45, `X3` 7, `X4` 4, `X5` 29→32, `X6` 12, `X8` 25.
- Test contains categories absent from train in `X0`, `X2`, `X5` — handled at the encoding step rather than crashing or inventing codes.

### 2 · Zero-variance removal
Columns constant in train (variance = 0) carry no learnable signal and break scaling/PCA. **12 columns dropped:**
`X11, X93, X107, X233, X235, X268, X289, X290, X293, X297, X330, X347` → **376 → 364 features**.
(They do vary in test, but a constant train column cannot help fit `y` — documented honestly in the notebook.)

### 3 · Label encoding
Each categorical is integer-encoded with sklearn's `LabelEncoder`, **fitted on the train+test label union** (labels only, no target information → no leakage), so unseen test categories encode consistently.

### 4 · Dimensionality reduction (PCA)
Features are standardized first (PCA is scale-sensitive), then PCA keeps the smallest component set retaining **95% of train variance: 364 → 148 components**.

### 5 · XGBoost prediction
`XGBRegressor` — 800 trees, learning rate 0.05, max depth 6, subsample 0.9, colsample 0.8, seed 42 — evaluated with **5-fold cross-validation** (RMSE, MAE, R², and **RMSLE**, the original competition metric), then refit on all training data to predict the 4,209 test cars.

## Results

| Model (5-fold CV on train) | RMSE | MAE | R² | RMSLE |
|---|---|---|---|---|
| **XGBoost + PCA(95%)** — brief pipeline | 9.575 | 6.312 | 0.430 | 0.0863 |
| XGBoost on raw encoded features | 9.210 | 5.932 | 0.472 | 0.0822 |
| XGBoost raw + log-target | **9.059** | **5.795** | **0.489** | **0.0808** |

For scale: predicting the mean for every car gives RMSE ≈ 12.7 (the target std). The brief pipeline cuts that by ~25%; the best variant by ~29%, with typical absolute error under 6 time units.

## Key findings & business impact

- **The mandated sequence works end-to-end:** audit → zero-variance drop → label encoding → PCA (364→148) → XGBoost delivers RMSLE 0.086 with centred, well-behaved residuals.
- **An honest trade-off, measured not hidden:** PCA costs ~4% RMSE here. Gradient-boosted trees are scale-invariant and split on single original features, so rotating them into principal components blurs the splits trees exploit. Both prediction files are therefore shipped — the brief-compliant one and the stronger raw log-target one (§6 of the notebook shows the full comparison).
- **Actionable for the bench:** configurations resembling the model's top-importance options predictably take longer — planners can pre-book longer slots, parallelize those tests, and pull short tests forward, reducing total bench occupancy and its CO₂ footprint **without touching any safety gate**.
- **Data-quality wins worth reusing:** zero nulls, explicit handling of test-only categories, and variance screening before PCA — a reusable checklist for any anonymized permutation dataset.

## Repository structure

```
Mercedes-Benz-Greener-Manufacturing/
├── README.md
├── data/
│   ├── train.csv                          # 4,209 cars with target y
│   └── test.csv                           # 4,209 cars to predict
├── notebook/
│   └── Mercedes-Benz_Greener_Manufacturing.ipynb   # executed report (23 cells)
├── outputs/
│   ├── predictions_pca_xgboost.csv        # brief pipeline: PCA(148) → XGBoost
│   └── predictions_xgboost.csv            # best CV: raw features, log-target XGBoost
├── reports/
│   ├── Mercedes_Writeup.pdf               # writeup (also at repo root of submission)
│   ├── Mercedes_Screenshots.pdf           # audit / PCA / CV / residual figures
│   └── Mercedes_SourceCode.pdf            # full notebook code listing
├── screenshots/                           # individual PNGs used in the PDFs
├── scripts/
│   ├── build_notebook.py                  # regenerates the notebook
│   ├── build_writeup.py                   # writeup PDF + screenshots
│   └── build_pdfs.py                      # the 3 submission PDFs
└── .gitignore
```

## How to run

**Requirements:** Python 3.11+ with `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `jupyter`/`nbconvert`.

```bash
# 1. (optional) regenerate the notebook shell
python scripts/build_notebook.py

# 2. execute the analysis end-to-end (writes both prediction files to outputs/)
python -m jupyter nbconvert --to notebook --execute --inplace \
    notebook/Mercedes-Benz_Greener_Manufacturing.ipynb

# 3. (optional) rebuild the submission PDFs
python scripts/build_writeup.py
python scripts/build_pdfs.py
```

No internet or API keys are needed — data ships in `data/`.

## Outputs

| File | Contents |
|---|---|
| `outputs/predictions_pca_xgboost.csv` | `ID, y_pred` for all 4,209 test cars — exact brief sequence (zero-variance drop → LabelEncoder → PCA-95% → XGBoost) |
| `outputs/predictions_xgboost.csv` | `ID, y_pred` — recommended model (raw encoded features, log-target XGBoost, best CV) |
| `notebook/Mercedes-Benz_Greener_Manufacturing.ipynb` | Executed analysis: audit tables, PCA scree plot, CV metrics, residual diagnostics, feature importance |
| `reports/Mercedes_Writeup.pdf` | Project writeup: problem, dataset, methodology, results, discussion |
| `reports/Mercedes_Screenshots.pdf` | All result figures/tables as submission screenshots |
| `reports/Mercedes_SourceCode.pdf` | Complete notebook code listing |

## Limitations & future work

- **Label codes impose arbitrary order** — harmless for tree splits, but a distortion for PCA; one-hot/target encoding would be the natural upgrade for a linear or PCA-based model.
- **Features are anonymized**, so acting on feature importance requires mapping columns back through Mercedes-Benz's internal feature dictionary.
- **Residual spread (≈9 units) is unexplained by option codes alone** — actual test-step telemetry (per-step timings, bench idleness) is the highest-value next dataset.
- Natural next steps: hyperparameter search, monotonic/regularized variants, and blending the PCA and raw models — each is a small extension of the pipeline in `notebook/` §5–6.

## Tech stack

**Python · pandas · NumPy · scikit-learn** (LabelEncoder, StandardScaler, PCA, cross-validation) **· XGBoost · Matplotlib · Jupyter**

---

*Dataset: Simplilearn Machine-Learning Projects repository — "Project 1: Mercedes-Benz Greener Manufacturing". Predictions are estimates of testing time from anonymized configuration codes; no causal claims about individual options are made without the internal feature dictionary.*
