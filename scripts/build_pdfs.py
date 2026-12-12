"""Build 3 separate submission PDFs on D:\\ : Writeup (exists, copied), Screenshots, Source Code."""
import shutil
import textwrap
from pathlib import Path
import fitz
import nbformat
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak,
                                KeepTogether, HRFlowable, XPreformatted)

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "screenshots"
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Title"], fontSize=20, leading=24, textColor=colors.HexColor("#0072B2"), alignment=TA_LEFT)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, leading=17, textColor=colors.HexColor("#0072B2"), spaceBefore=12, spaceAfter=6)
BODY = ParagraphStyle("BODY", parent=styles["BodyText"], fontSize=10.5, leading=15.5)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=9, textColor=colors.HexColor("#555555"))
CODE = ParagraphStyle("CODE", parent=styles["Code"], fontName="Courier", fontSize=7.2, leading=9.2, leftIndent=4)

def hf(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8); canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawString(15 * mm, 287 * mm, "Mercedes-Benz Greener Manufacturing  |  Course-end Project 1")
    canvas.drawRightString(195 * mm, 287 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#0072B2")); canvas.setLineWidth(0.6)
    canvas.line(15 * mm, 284 * mm, 195 * mm, 284 * mm)
    canvas.restoreState()

# ---- 1) Screenshots PDF -------------------------------------------------------
shot_meta = [
    ("01_y_distribution.png", "Screenshot 1 — Target y distribution (train)"),
    ("02_pca_variance.png", "Screenshot 2 — PCA cumulative explained variance (95% → 148 components)"),
    ("03_oof_residuals.png", "Screenshot 3 — OOF predictions & residuals (brief PCA pipeline)"),
    ("04_feature_importance.png", "Screenshot 4 — Top-15 feature importances (raw log-target model)"),
    ("05_audit_summary.png", "Screenshot 5 — Dataset audit summary (train & test)"),
    ("06_cv_results.png", "Screenshot 6 — 5-fold CV results comparison"),
]
S = [Paragraph("Mercedes-Benz Greener Manufacturing — Screenshots", H1),
     Paragraph("Course-end Project 1 · Results figures and tables from the executed notebook "
               "(zero-variance drop → audit → LabelEncoder → PCA → XGBoost).", SMALL),
     Spacer(1, 4), HRFlowable(width="100%", color=colors.HexColor("#0072B2"), thickness=1.2)]
for fname, cap in shot_meta:
    S.append(KeepTogether([Spacer(1, 10), Paragraph(f"<b>{cap}</b>", BODY),
                           Image(str(SHOTS / fname), width=172 * mm, height=172 * mm * 0.40, kind="proportional")]))
shots_pdf = Path(r"D:\Mercedes_Screenshots.pdf")
SimpleDocTemplate(str(shots_pdf), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                  topMargin=18 * mm, bottomMargin=15 * mm,
                  title="Mercedes-Benz Greener Manufacturing - Screenshots").build(S, onFirstPage=hf, onLaterPages=hf)
print("screenshots pdf:", shots_pdf.stat().st_size // 1024, "KB")

# ---- 2) Source Code PDF --------------------------------------------------------
nb = nbformat.read(ROOT / "notebook" / "Mercedes-Benz_Greener_Manufacturing.ipynb", as_version=4)
S = [Paragraph("Mercedes-Benz Greener Manufacturing — Source Code", H1),
     Paragraph("Complete Python source from the executed notebook <i>Mercedes-Benz_Greener_Manufacturing.ipynb</i>, "
               "in execution order (13 code cells). The .ipynb file itself is in the project folder / source zip.", SMALL),
     Spacer(1, 4), HRFlowable(width="100%", color=colors.HexColor("#0072B2"), thickness=1.2)]
n = 0
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    n += 1
    lines = []
    for line in cell.source.splitlines():
        lines.extend(textwrap.wrap(line, width=112, subsequent_indent="    ") or [""])
    text = "\n".join(lines).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    S.append(Paragraph(f"Code cell {n}", H2))
    S.append(XPreformatted(text, CODE))
    S.append(Spacer(1, 4))
code_pdf = Path(r"D:\Mercedes_SourceCode.pdf")
SimpleDocTemplate(str(code_pdf), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                  topMargin=18 * mm, bottomMargin=15 * mm,
                  title="Mercedes-Benz Greener Manufacturing - Source Code").build(S, onFirstPage=hf, onLaterPages=hf)
print("source code pdf:", code_pdf.stat().st_size // 1024, "KB | code cells:", n)

# ---- 3) Writeup PDF (copy to D:\) ---------------------------------------------
writeup_src = ROOT / "reports" / "Mercedes-Benz_Greener_Manufacturing_Writeup.pdf"
writeup_dst = Path(r"D:\Mercedes_Writeup.pdf")
shutil.copy(writeup_src, writeup_dst)
print("writeup pdf:", writeup_dst.stat().st_size // 1024, "KB")

# ---- verify --------------------------------------------------------------------
for p in [writeup_dst, shots_pdf, code_pdf]:
    d = fitz.open(p)
    txt = "".join(pg.get_text() for pg in d)
    print(p.name, "| pages:", d.page_count, "| KB:", p.stat().st_size // 1024,
          "| key text check:", ("XGBoost" in txt))
