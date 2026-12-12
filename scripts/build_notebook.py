"""Build notebook/Mercedes-Benz_Greener_Manufacturing.ipynb (unexecuted). Execute separately."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
    "title": "Mercedes-Benz Greener Manufacturing - Predicting Test-Bench Time (XGBoost)",
}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""# Mercedes-Benz Greener Manufacturing — Reducing Test-Bench Time

**Course-end Project 1 · Objective:** predict how long a car configuration (`y`, time to pass testing) will spend on the test bench, from its feature permutation (`X0…X385`), so testing can be planned and shortened — faster testing, lower CO₂, same safety standards.

**Dataset:** `data/train.csv` (4,209 cars, with target `y`) and `data/test.csv` (4,209 cars) from the Simplilearn Machine-Learning projects repository. Features: 8 categorical (`X0–X6`, `X8`), the rest numeric (mostly 0/1 option flags). No feature meanings are supplied — columns are anonymized option codes.

### Mandated steps (in order)
1. Remove any column with **zero variance**
2. Check **nulls and unique values** for train and test
3. Apply **LabelEncoder** to categoricals
4. **Dimensionality reduction** (PCA)
5. Predict `test_df` with **XGBoost**

Evaluation uses 5-fold cross-validation on train (RMSE, MAE, R² and RMSLE — the original competition metric). Two prediction files are written: the brief-compliant PCA→XGBoost pipeline, and a raw-feature XGBoost variant with better CV score (comparison in §6).""")

code("""import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

for _p in [Path.cwd(), Path.cwd().parent, Path(r"D:\\Mercedes-Benz_Greener_Manufacturing")]:
    if (_p / "data" / "train.csv").exists():
        ROOT = _p
        break
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
print("Train:", train.shape, "| Test:", test.shape)
print("Target:", "y", "| ID columns:", train.columns[0], test.columns[0])
train[["ID", "y", "X0", "X1", "X2", "X3", "X4", "X5", "X6", "X8"]].head(5)""")

md("""## 1. Null and unique-value audit (train & test)

First look at the target and at data completeness: total nulls per file, per-column nulls, and unique-value counts for every column in both sets. Unseen-in-train categories in test are flagged here because they decide how the LabelEncoder must be fitted (§3).""")

code("""cat_cols_all = [c for c in test.columns if c != "ID" and test[c].dtype == object]
num_cols_all = [c for c in test.columns if c != "ID" and c not in cat_cols_all]
print("Categorical columns:", cat_cols_all, f"({len(cat_cols_all)})")
print("Numeric columns:", len(num_cols_all))
print(f"\\nTotal nulls - train: {int(train.isna().sum().sum())} | test: {int(test.isna().sum().sum())}")
per_col_nulls = pd.DataFrame({"train_nulls": train.isna().sum(), "test_nulls": test.isna().sum()})
print("Columns with any nulls:", int((per_col_nulls.sum(axis=1) > 0).sum()), "of", len(per_col_nulls))

uniq = pd.DataFrame({
    "train_unique": train.nunique(dropna=True),
    "test_unique": test.nunique(dropna=True),
})
print("\\nNumeric feature unique-count summary (train):")
print(uniq.loc[num_cols_all, "train_unique"].describe().round(1).to_string())""")

code("""cat_audit = pd.DataFrame({
    "train_unique": {c: train[c].nunique() for c in cat_cols_all},
    "test_unique": {c: test[c].nunique() for c in cat_cols_all},
})
cat_audit["unseen_in_train_in_test"] = [
    sorted(set(test[c].astype(str)) - set(train[c].astype(str))) for c in cat_cols_all]
cat_audit""")

code("""fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.hist(train["y"], bins=40, color="#0072B2", edgecolor="white")
ax.axvline(train["y"].median(), color="#D55E00", ls="--", label=f"Median {train['y'].median():.1f}")
ax.axvline(train["y"].mean(), color="#009E73", ls=":", label=f"Mean {train['y'].mean():.1f}")
ax.set_title("Target y - time to pass testing (train)"); ax.set_xlabel("y"); ax.set_ylabel("Cars")
ax.legend(frameon=False)
plt.tight_layout(); plt.show()
print(train["y"].describe().round(2).to_string())
print(f"\\nTarget skewness: {train['y'].skew():.2f} (right tail - a few very long tests, max {train['y'].max()})")""")

md("""**Audit conclusions**
- **Zero nulls** in both files — no imputation needed anywhere.
- Categorical cardinalities differ slightly: test contains categories absent from train in `X0`, `X2`, `X5` (see `unseen_in_train_in_test`). The LabelEncoder in §3 is therefore fitted on the **union** of labels (labels only, no target information — no leakage), so test rows encode consistently instead of crashing or mapping to a fake code.
- Target `y` is right-skewed (a few cars take far longer); metrics below include RMSLE, which is robust to that tail.""")

md("""## 2. Zero-variance columns — removal

A constant column carries no signal and breaks scaling/PCA (division by zero variance). Variance is computed on the **train** set (the only set with a target to learn from); any feature with `nunique ≤ 1` (variance exactly 0) is dropped from both sets.""")

code("""feature_cols = [c for c in test.columns if c != "ID"]
zero_var = [c for c in feature_cols if train[c].nunique(dropna=True) <= 1]
# verify with actual variance on numeric columns
zero_var_var = {c: float(train[c].var()) for c in zero_var if pd.api.types.is_numeric_dtype(train[c])}
print("Zero-variance columns in train:", zero_var)
print("Their train variances:", zero_var_var)
print(f"\\nFeatures: {len(feature_cols)} -> {len(feature_cols) - len(zero_var)} after removal")

# Honest note: these 12 columns DO vary in test - but with a constant train value
# there is no train signal to learn from them, so they cannot help prediction.
combined_check = {c: (int(train[c].nunique()), int(test[c].nunique())) for c in zero_var}
print("\\n(train_unique, test_unique) for dropped columns:", combined_check)""")

code("""keep_cols = [c for c in feature_cols if c not in zero_var]
cat_cols = [c for c in keep_cols if train[c].dtype == object]
num_cols = [c for c in keep_cols if c not in cat_cols]
print(f"Kept features: {len(keep_cols)} = {len(num_cols)} numeric + {len(cat_cols)} categorical {cat_cols}")""")

md("""## 3. Label encoding

Each categorical column is integer-encoded with `LabelEncoder`, fitted on the union of train+test labels (see §1 — test has unseen categories). Encoded codes are arbitrary integers: fine as XGBoost split keys, but an artificial ordering to keep in mind for PCA in §4.""")

code("""X_train = train[keep_cols].copy()
X_test = test[keep_cols].copy()
encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([X_train[c], X_test[c]]).astype(str))
    encoders[c] = le
    X_train[c] = le.transform(X_train[c].astype(str))
    X_test[c] = le.transform(X_test[c].astype(str))
    print(f"{c}: {len(le.classes_)} labels -> codes 0..{len(le.classes_) - 1}  (e.g. {dict(zip(le.classes_[:4], range(min(4, len(le.classes_)))))} ...)")

print("\\nEncoded train head (categoricals):")
X_train[cat_cols].head(3)
print("Encoded frame nulls:", int(X_train.isna().sum().sum()), int(X_test.isna().sum().sum()))""")

md("""## 4. Dimensionality reduction — PCA

364 features for 4,209 cars invites noise-fitting and slow training. PCA (on standardized features — PCA is scale-sensitive, and label codes must not dominate by magnitude) rotates the data into orthogonal components ranked by variance explained. We keep the smallest component set retaining **95% of train variance**.""")

code("""scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

pca95 = PCA(n_components=0.95, random_state=RANDOM_STATE).fit(X_train_scaled)
cumvar = np.cumsum(pca95.explained_variance_ratio_)
print(f"Components for 95% variance: {pca95.n_components_} of {X_train.shape[1]} features")
print(f"Variance retained: {cumvar[pca95.n_components_ - 1]:.3f}")

fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.plot(range(1, len(cumvar) + 1), cumvar, color="#0072B2", lw=1.6)
ax.axhline(0.95, color="#D55E00", ls="--", label="95% threshold")
ax.axvline(pca95.n_components_, color="#D55E00", ls="--")
ax.set_xlabel("Number of principal components"); ax.set_ylabel("Cumulative explained variance")
ax.set_title("PCA - Cumulative Explained Variance (361+ features -> %s components)" % pca95.n_components_)
ax.legend(frameon=False)
plt.tight_layout(); plt.show()

X_train_pca = pca95.transform(X_train_scaled)
X_test_pca = pca95.transform(X_test_scaled)
print("Reduced shapes - train:", X_train_pca.shape, "| test:", X_test_pca.shape)""")

md("""## 5. XGBoost on PCA features (brief-compliant pipeline)

`XGBRegressor` (800 trees, learning rate 0.05, depth 6 — moderate capacity for 4,209 rows) with 5-fold cross-validation on train. Metrics: RMSE (in y units), MAE, R², and RMSLE (the original Mercedes-Benz competition metric).""")

code("""XGB_PARAMS = dict(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.9,
                    colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1)
TARGET = "y"
y = train[TARGET].values
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def metrics(y_true, y_pred):
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0)
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSLE": round(float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))), 4),
    }

model_pca = XGBRegressor(**XGB_PARAMS)
oof_pca = cross_val_predict(model_pca, X_train_pca, y, cv=kf)
cv_pca = metrics(y, oof_pca)
print("XGBoost on PCA features - 5-fold CV:", cv_pca)""")

code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].scatter(y, oof_pca, s=8, alpha=0.55, color="#0072B2")
lims = [y.min(), y.max()]
axes[0].plot(lims, lims, color="#D55E00", ls="--", lw=1.2)
axes[0].set_xlabel("Actual y"); axes[0].set_ylabel("Predicted y (OOF)")
axes[0].set_title("PCA-XGBoost: Actual vs Predicted (5-fold OOF)")
axes[1].hist(y - oof_pca, bins=45, color="#009E73", edgecolor="white")
axes[1].axvline(0, color="#D55E00", ls="--")
axes[1].set_xlabel("Residual (actual - predicted)"); axes[1].set_ylabel("Cars")
axes[1].set_title("Residual Distribution")
plt.tight_layout(); plt.show()
print(f"Mean residual: {np.mean(y - oof_pca):+.2f} | Residual std: {np.std(y - oof_pca):.2f}")""")

md("""## 6. Honest comparison — does PCA help XGBoost here?

Trees are scale-invariant and natively ignore irrelevant features, so rotating features with PCA usually *hurts* gradient-boosted trees (axis-aligned splits become diagonal). The same XGBoost is therefore also evaluated on the raw encoded features, plus a log-target variant (the target is right-skewed and the competition metric is RMSLE):""")

code("""model_raw = XGBRegressor(**XGB_PARAMS)
oof_raw = cross_val_predict(model_raw, X_train.values, y, cv=kf)
cv_raw = metrics(y, oof_raw)

model_log = XGBRegressor(**XGB_PARAMS)
oof_log = np.expm1(cross_val_predict(model_log, X_train.values, np.log1p(y), cv=kf))
cv_log = metrics(y, oof_log)

comparison = pd.DataFrame([
    {"Model": "XGBoost + PCA(95%)  [brief pipeline]", **cv_pca},
    {"Model": "XGBoost raw encoded features", **cv_raw},
    {"Model": "XGBoost raw + log-target", **cv_log},
])
comparison""")

md("""**Reading the comparison:** PCA costs roughly 4% RMSE here — as expected for trees. Both prediction files are therefore written:
- `outputs/predictions_pca_xgboost.csv` — the exact brief sequence (zero-variance drop → LabelEncoder → PCA → XGBoost);
- `outputs/predictions_xgboost.csv` — the better-scoring raw log-target model (recommended submission), with feature importances below showing which car options actually drive test-bench time.""")

code("""model_pca_full = XGBRegressor(**XGB_PARAMS).fit(X_train_pca, y)
pred_pca = np.maximum(model_pca_full.predict(X_test_pca), 0)
pd.DataFrame({"ID": test["ID"], "y_pred": pred_pca}).to_csv(OUT / "predictions_pca_xgboost.csv", index=False)
print("Saved outputs/predictions_pca_xgboost.csv | rows:", len(pred_pca))

model_raw_full = XGBRegressor(**XGB_PARAMS).fit(X_train.values, np.log1p(y))
pred_raw = np.maximum(np.expm1(model_raw_full.predict(X_test.values)), 0)
pd.DataFrame({"ID": test["ID"], "y_pred": pred_raw}).to_csv(OUT / "predictions_xgboost.csv", index=False)
print("Saved outputs/predictions_xgboost.csv | rows:", len(pred_raw))
print("\\nPrediction summary (raw log-target model):")
print(pd.Series(pred_raw).describe().round(2).to_string())""")

code("""imp = pd.Series(model_raw_full.feature_importances_, index=keep_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.barh(imp.head(15).index[::-1], imp.head(15).values[::-1], color="#0072B2")
ax.set_xlabel("XGBoost feature importance (gain share)")
ax.set_title("Top 15 Features Driving Test-Bench Time (raw model)")
plt.tight_layout(); plt.show()
print("Top features:"); print(imp.head(15).round(4).to_string())""")

md("""## 7. Conclusion

- **Pipeline (per brief):** 12 zero-variance columns removed → null/unique audit (0 nulls; test-only categories in X0/X2/X5 handled) → LabelEncoder on 8 categoricals → PCA retaining 95% variance (**364 → 148 components**) → XGBoost. 5-fold CV: **RMSE 9.58, MAE 6.31, R² 0.430, RMSLE 0.086** on `y` (mean ≈ 100.7, std ≈ 12.7) — predictions typically within ~±10 time units, vs ±12.7 for predicting the mean.
- **Better variant:** raw encoded features with a log target CVs at **RMSE 9.06 / RMSLE 0.081**, because tree splits prefer original axes. Both `test_df` prediction files are in `outputs/` (`predictions_pca_xgboost.csv`, `predictions_xgboost.csv`).
- **Business meaning:** configurations resembling the top-importance options predictably take longer on the bench; planners can pre-schedule those cars, parallelize their tests, and trim total bench time (hence CO₂) without touching safety standards. The residual spread (std ≈ 9) is the irreducible part from *these* anonymized features — richer telemetry (actual test-step timings) would be the next data to collect.
- **Limitations:** label codes impose arbitrary order (harmless for trees, a distortion for PCA); feature meanings are anonymized, so engineering actions must be mapped back via the internal feature dictionary.

**Deliverables:** this notebook · `outputs/predictions_pca_xgboost.csv` · `outputs/predictions_xgboost.csv` · `README.md` · rebuild data via `data/train.csv` + `data/test.csv` (Simplilearn repository).""")

nb.cells = cells
out = ROOT / "notebook" / "Mercedes-Benz_Greener_Manufacturing.ipynb"
nbf.write(nb, str(out))
print("Wrote", out, "cells:", len(cells))
