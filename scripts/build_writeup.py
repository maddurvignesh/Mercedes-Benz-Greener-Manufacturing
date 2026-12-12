"""Build submission assets: writeup PDF + screenshot PNGs. Run: python scripts/build_writeup.py"""
import base64
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)

# --- extract notebook chart images -------------------------------------------
nb = nbformat.read(ROOT / "notebook" / "Mercedes-Benz_Greener_Manufacturing.ipynb", as_version=4)
imgs = []
for c in nb.cells:
    for o in c.get("outputs", []):
        d = o.get("data", {})
        if "image/png" in d:
            imgs.append(base64.b64decode(d["image/png"]))
names = ["01_y_distribution.png", "02_pca_variance.png", "03_oof_residuals.png", "04_feature_importance.png"]
fig_paths = {}
for name, blob in zip(names, imgs):
    p = SHOTS / name
    p.write_bytes(blob)
    fig_paths[name] = p
    print("screenshot:", name, len(blob) // 1024, "KB")
assert len(imgs) >= 4, imgs

# --- table screenshots ---------------------------------------------------------
def table_shot(title, df, fname, col_widths=None):
    fig, ax = plt.subplots(figsize=(10, 0.55 * (len(df) + 2.2)))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
    tbl = ax.table(cellText=df.values, colLabels=list(df.columns), loc="center",
                   colWidths=col_widths, cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.45)
    for j in range(len(df.columns)):
        tbl[0, j].set_facecolor("#0072B2"); tbl[0, j].set_text_props(color="white", weight="bold")
    for i in range(1, len(df) + 1):
        for j in range(len(df.columns)):
            tbl[i, j].set_facecolor("#EAF2F8" if i % 2 == 0 else "white")
    fig.savefig(SHOTS / fname, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print("screenshot:", fname)

audit = pd.DataFrame([
    ["Train rows / cols", "4,209 × 378", "Nulls", "0"],
    ["Test rows / cols", "4,209 × 377", "Nulls", "0"],
    ["Categorical features", "8 (X0–X6, X8)", "Numeric features", "368"],
    ["Zero-variance (train)", "12 dropped", "PCA components (95%)", "148 of 364"],
])
audit.columns = ["Item", "Detail", "Item", "Detail"]
table_shot("Dataset audit summary (train & test)", audit, "05_audit_summary.png", col_widths=[0.26, 0.24, 0.24, 0.26])

cv = pd.DataFrame([
    ["XGBoost + PCA(95%) [brief pipeline]", "9.575", "6.312", "0.430", "0.0863"],
    ["XGBoost raw encoded features", "9.210", "5.932", "0.472", "0.0822"],
    ["XGBoost raw + log-target", "9.059", "5.795", "0.489", "0.0808"],
], columns=["Model (5-fold CV)", "RMSE", "MAE", "R²", "RMSLE"])
table_shot("Cross-validation results — test-bench time prediction", cv, "06_cv_results.png",
           col_widths=[0.44, 0.14, 0.14, 0.14, 0.14])


# --- writeup PDF (ReportLab) ---------------------------------------------------
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable

pdf_path = ROOT / "reports" / "Mercedes-Benz_Greener_Manufacturing_Writeup.pdf"
pdf_path.parent.mkdir(exist_ok=True)
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Title"], fontSize=21, leading=25, textColor=colors.HexColor("#0072B2"), alignment=TA_LEFT)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=14, leading=18, textColor=colors.HexColor("#0072B2"), spaceBefore=14, spaceAfter=6)
BODY = ParagraphStyle("BODY", parent=styles["BodyText"], fontSize=10.5, leading=15.5)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=9, textColor=colors.HexColor("#555555"))
BUL = ParagraphStyle("BUL", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=4)

def hf(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawString(15 * mm, 287 * mm, "Mercedes-Benz Greener Manufacturing  |  Course-end Project 1  |  CONFIDENTIAL")
    canvas.drawRightString(195 * mm, 287 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#0072B2")); canvas.setLineWidth(0.6)
    canvas.line(15 * mm, 284 * mm, 195 * mm, 284 * mm)
    canvas.restoreState()

def styled(data, widths, money_right=True):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0072B2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0BEC5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EAF2F8")]),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t

S = []
S.append(Paragraph("Mercedes-Benz Greener Manufacturing", H1))
S.append(Paragraph("Course-end Project 1 — Predicting and reducing test-bench time with XGBoost", SMALL))
S.append(Spacer(1, 4)); S.append(HRFlowable(width="100%", color=colors.HexColor("#0072B2"), thickness=1.2))
S.append(Spacer(1, 6))
S.append(Paragraph(
    "<b>Abstract.</b> Every Mercedes-Benz configuration must prove its safety on the test bench before delivery, "
    "and with thousands of feature permutations that testing is slow and carbon-intensive. This project predicts "
    "the time a configuration needs to pass testing (target <i>y</i>) from its anonymized option codes, following the "
    "mandated pipeline — zero-variance removal, null/unique audit, label encoding, PCA dimensionality reduction, and "
    "XGBoost prediction. The brief-compliant PCA→XGBoost model cross-validates at <b>RMSE 9.58 / RMSLE 0.086</b> (target "
    "mean ≈ 100.7, std ≈ 12.7); a raw-feature log-target XGBoost reaches <b>RMSE 9.06 / RMSLE 0.081</b>. Both produce "
    "complete predictions for the 4,209 test cars. Planners can immediately schedule long-testing configurations "
    "smarter, cutting bench time (and CO2) without touching safety standards.", BODY))

S.append(Paragraph("1. Problem statement", H2))
S.append(Paragraph(
    "Since the 1886 Benz Patent-Motorcar, Mercedes-Benz has led on safety innovation — crumple zones, airbags, "
    "driver assistance — filing nearly 2,000 patents a year. Customers compose a near-unique car from a huge option "
    "space, so before any car ships, engineers must verify its exact configuration on a robust test bench. Testing "
    "every permutation exhaustively is complex, slow, and emission-heavy. <b>Task:</b> from a dataset of feature "
    "permutations, predict the time to pass testing, so the bench schedule can be optimized algorithmically.", BODY))

S.append(Paragraph("2. Dataset", H2))
S.append(Paragraph(
    "Source: Simplilearn Machine-Learning projects repository, “Project 1 – Mercedes-Benz Greener Manufacturing” "
    "(train.zip / test.zip). Train: 4,209 cars with target; test: 4,209 cars. Features are anonymized: 8 categorical "
    "columns (X0–X6, X8; alphabetic option codes) and 368 numeric columns (mostly 0/1 option flags). The target "
    "<i>y</i> is the time to pass testing (mean 100.67, median 99.15, std 12.68, range 72.1–265.3; right-skewed, "
    "skewness 1.21 — a few configurations take exceptionally long).", BODY))
S.append(Image(str(fig_paths["01_y_distribution.png"]), width=160 * mm, height=71 * mm))
S.append(Paragraph("Figure 1 — Target distribution: most cars test in ~90–110 units; a long right tail drives the RMSLE metric choice.", SMALL))

S.append(Paragraph("3. Methodology", H2))
S.append(Paragraph("<b>Step 1 — Null &amp; unique audit (train and test).</b> Zero nulls in either file, so no imputation is needed. "
    "Categorical cardinalities: X0 47→49, X1 27, X2 44→45, X3 7, X4 4, X5 29→32, X6 12, X8 25 (train→test). Test contains "
    "categories unseen in train in X0/X2/X5 — the encoder must therefore be fitted on the union of labels (§Step 3).", BUL, bulletText="•"))
S.append(Paragraph("<b>Step 2 — Zero-variance removal.</b> Columns constant in train (variance = 0, nunique = 1) carry no learnable signal and "
    "break scaling/PCA. Twelve are dropped from both sets: X11, X93, X107, X233, X235, X268, X289, X290, X293, X297, X330, X347 "
    "(364 of 376 features remain). They do vary in test, but a constant train column cannot help fit <i>y</i>.", BUL, bulletText="•"))
S.append(Paragraph("<b>Step 3 — Label encoding.</b> Each categorical is integer-coded with sklearn <i>LabelEncoder</i>, fitted on the train+test "
    "label union (labels only — no target information, hence no leakage), so unseen test categories encode consistently.", BUL, bulletText="•"))
S.append(Paragraph("<b>Step 4 — Dimensionality reduction (PCA).</b> Features are standardized (PCA is scale-sensitive), then PCA retains the smallest "
    "component set covering 95% of train variance: <b>364 → 148 components</b>.", BUL, bulletText="•"))
S.append(Paragraph("<b>Step 5 — XGBoost prediction.</b> <i>XGBRegressor</i> (800 trees, learning rate 0.05, max depth 6, subsample 0.9, "
    "colsample 0.8) trained on the PCA features; evaluated by 5-fold cross-validation (RMSE, MAE, R², RMSLE — the original "
    "competition metric), then refit on all train data to predict the 4,209 test cars.", BUL, bulletText="•"))

S.append(Paragraph("4. Results", H2))
S.append(Image(str(fig_paths["02_pca_variance.png"]), width=160 * mm, height=71 * mm))
S.append(Paragraph("Figure 2 — PCA cumulative explained variance; the 95% rule selects 148 components.", SMALL))
S.append(Spacer(1, 4))
S.append(styled([
    ["Model (5-fold CV)", "RMSE", "MAE", "R²", "RMSLE"],
    ["XGBoost + PCA(95%) — brief pipeline", "9.575", "6.312", "0.430", "0.0863"],
    ["XGBoost raw encoded features", "9.210", "5.932", "0.472", "0.0822"],
    ["XGBoost raw + log-target", "9.059", "5.795", "0.489", "0.0808"],
], [72 * mm, 27 * mm, 27 * mm, 27 * mm, 27 * mm]))
S.append(Spacer(1, 4))
S.append(Image(str(fig_paths["03_oof_residuals.png"]), width=175 * mm, height=84 * mm))
S.append(Paragraph("Figure 3 — Brief-pipeline out-of-fold predictions track actual bench time closely; residuals are centred near zero (std ≈ 9.6).", SMALL))
S.append(Spacer(1, 4))
S.append(Image(str(fig_paths["04_feature_importance.png"]), width=160 * mm, height=79 * mm))
S.append(Paragraph("Figure 4 — Features most associated with longer bench time (raw log-target model), for engineering follow-up via the internal feature dictionary.", SMALL))

S.append(Paragraph("5. Discussion", H2))
S.append(Paragraph(
    "<b>PCA vs trees.</b> The mandated PCA step costs ~4% RMSE: gradient-boosted trees are scale-invariant, ignore irrelevant "
    "features natively, and split on single original axes — rotating features into principal components blurs those splits. "
    "Both prediction files are therefore delivered: <i>predictions_pca_xgboost.csv</i> (exact brief sequence) and "
    "<i>predictions_xgboost.csv</i> (best CV, recommended). <b>Green payoff:</b> predictions within ~±9 units (vs ±12.7 for the mean) "
    "let planners pre-book bench slots, parallelize long tests, and sequence short ones efficiently — less idling on the "
    "bench, less CO2, identical safety gates. <b>Limitations:</b> label codes impose arbitrary order (harmless for trees, a distortion "
    "for PCA); features are anonymized, so acting on Figure 4 needs the internal feature dictionary; residual spread is the part "
    "of bench time not explained by option codes — test-step telemetry would be the next data to collect.", BODY))

S.append(Paragraph("6. Conclusion &amp; deliverables", H2))
S.append(Paragraph(
    "The pipeline — zero-variance drop (12) → null/unique audit (0 nulls) → label encoding → PCA 364→148 → XGBoost — predicts "
    "test-bench time at CV RMSE 9.58 (RMSLE 0.086), and 9.06 (0.081) without the PCA rotation. Submitted with this writeup: "
    "the executed Jupyter notebook (source code), screenshots of audit/results/charts, <i>predictions_pca_xgboost.csv</i> and "
    "<i>predictions_xgboost.csv</i> for all 4,209 test cars, the cleaned pipeline outputs, and a README with rebuild instructions. "
    "Data: github.com/Simplilearn-Edu/Machine-Learning--Projects (Project 1 – Mercedes-Benz Greener Manufacturing). "
    "Tools: Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib.", BODY))

doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                        topMargin=18 * mm, bottomMargin=15 * mm,
                        title="Mercedes-Benz Greener Manufacturing - Writeup", author="Course-end Project 1")
doc.build(S, onFirstPage=hf, onLaterPages=hf)
print("PDF:", pdf_path, pdf_path.stat().st_size // 1024, "KB")
print("Screenshots:", sorted(p.name for p in SHOTS.glob("*.png")))
