"""Render the ChangeGuard handoff Markdown as a polished PDF."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "PROJECT_HANDOFF.md"
OUTPUT = ROOT / "output" / "pdf" / "ChangeGuard_Project_Handoff.pdf"


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def clean(text: str) -> str:
    """Remove the Markdown markers that ReportLab does not render as Markdown."""
    return esc(text).replace("**", "").replace("`", "")


def footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8E1E8"))
    canvas.line(document.leftMargin, 1.35 * cm, A4[0] - document.rightMargin, 1.35 * cm)
    canvas.setFillColor(colors.HexColor("#506070"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(document.leftMargin, 0.85 * cm, "ChangeGuard - project handoff")
    canvas.drawRightString(A4[0] - document.rightMargin, 0.85 * cm, f"Page {document.page}")
    canvas.restoreState()


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, rightMargin=1.65 * cm, leftMargin=1.65 * cm,
        topMargin=1.55 * cm, bottomMargin=1.8 * cm,
        title="ChangeGuard Project Handoff",
        author="ChangeGuard project team",
    )
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("HandoffTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=23, leading=28, textColor=colors.HexColor("#12304A"), alignment=TA_CENTER, spaceAfter=8),
        "subtitle": ParagraphStyle("HandoffSubtitle", parent=base["Normal"], fontName="Helvetica", fontSize=10.5, leading=15, alignment=TA_CENTER, textColor=colors.HexColor("#506070"), spaceAfter=18),
        "h1": ParagraphStyle("HandoffH1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=colors.HexColor("#12304A"), spaceBefore=16, spaceAfter=7, keepWithNext=True),
        "h2": ParagraphStyle("HandoffH2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=colors.HexColor("#1E5A7A"), spaceBefore=12, spaceAfter=5, keepWithNext=True),
        "body": ParagraphStyle("HandoffBody", parent=base["BodyText"], fontName="Helvetica", fontSize=8.9, leading=12.5, spaceAfter=4),
        "bullet": ParagraphStyle("HandoffBullet", parent=base["BodyText"], fontName="Helvetica", fontSize=8.9, leading=12.3, leftIndent=13, firstLineIndent=-9, spaceAfter=2),
        "code": ParagraphStyle("HandoffCode", parent=base["Code"], fontName="Courier", fontSize=7.2, leading=9.2, leftIndent=9, rightIndent=6, backColor=colors.HexColor("#F1F5F8"), borderColor=colors.HexColor("#D8E1E8"), borderWidth=0.4, borderPadding=5, spaceBefore=4, spaceAfter=7),
        "note": ParagraphStyle("HandoffNote", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=9, leading=12.5, textColor=colors.HexColor("#8A3B12"), backColor=colors.HexColor("#FFF4E5"), borderColor=colors.HexColor("#F0C58D"), borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=7),
    }
    story = [
        Paragraph("ChangeGuard", styles["title"]),
        Paragraph("Complete project handoff: implemented work, evidence, limitations, and remaining phases", styles["subtitle"]),
    ]
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    in_code = False
    code_lines: list[str] = []
    table_lines: list[str] = []

    def flush_code() -> None:
        nonlocal code_lines
        if code_lines:
            story.append(Paragraph("<br/>".join(esc(line) for line in code_lines), styles["code"]))
        code_lines = []

    def flush_table() -> None:
        nonlocal table_lines
        if len(table_lines) >= 3:
            cells = [[cell.strip() for cell in row.strip().strip("|").split("|")] for row in (table_lines[:1] + table_lines[2:])]
            widths = [3.15 * cm, 1.55 * cm, 1.35 * cm, 1.05 * cm, 1.3 * cm, 1.3 * cm]
            table = Table(cells, colWidths=widths, repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12304A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D8E1E8")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7FAFC")),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.extend([Spacer(1, 4), table, Spacer(1, 6)])
        table_lines = []

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            if in_code:
                flush_code()
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(line)
            continue
        if line.startswith("|"):
            table_lines.append(line)
            continue
        flush_table()
        if not line:
            story.append(Spacer(1, 3))
        elif line.startswith("# "):
            # Main title is already rendered above.
            continue
        elif line.startswith("## "):
            story.append(Paragraph(clean(line[3:]), styles["h1"]))
        elif line.startswith("### "):
            story.append(Paragraph(clean(line[4:]), styles["h2"]))
        elif line.startswith("- "):
            story.append(Paragraph("- " + clean(line[2:]), styles["bullet"]))
        elif len(line) > 2 and line[0].isdigit() and line[1] == ".":
            story.append(Paragraph(clean(line), styles["bullet"]))
        else:
            content = clean(line)
            style = styles["note"] if content.startswith("Important:") or content.startswith("Interpretation:") else styles["body"]
            story.append(Paragraph(content, style))
    flush_code()
    flush_table()
    document.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build()
