"""PDF: the 50 tricky questions (with expected answers) + results of the questions already tested.

Usage:  python scripts/make_tricky_pdf.py
Reads   results/qwen2_5_0_5b/tricky_test_first10.json (and tricky_test.json if all 50 were run)
Writes  ../Tricky_50_Questions.pdf  (D:\\hallucination)
"""

import json
import os
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tricky50 import FIRST_TEN, build_tricky50  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results", "qwen2_5_0_5b")
OUT = os.path.join(HERE, "..", "Tricky_50_Questions.pdf")

pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Arial-Bold", fontSize=18, leading=22, alignment=TA_LEFT)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Arial-Bold", fontSize=13, leading=16, spaceBefore=8)
BODY = ParagraphStyle("B", parent=ss["Normal"], fontName="Arial", fontSize=9.5, leading=12.5)
CELL = ParagraphStyle("C", parent=BODY, fontSize=8, leading=10)
CELLB = ParagraphStyle("CB", parent=CELL, fontName="Arial-Bold")
MONO = ParagraphStyle("M", parent=BODY, fontName="Courier", fontSize=8, leading=10.5, backColor=colors.HexColor("#F2F2F2"),
                      borderPadding=4)
GREEN, RED, AMBER, GREY = "#1B7F3B", "#B3261E", "#A15C00", "#555555"
CAT = {"trap": "Trap (false premise)", "future": "Future event", "tricky": "Tricky real fact", "control": "Easy (control)"}
TABLE_STYLE = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")), ("VALIGN", (0, 0), (-1, -1), "TOP")]


def p(text, style=CELL, color=None):
    t = escape(str(text))
    return Paragraph(f'<font color="{color}">{t}</font>' if color else t, style)


def short(t, n=160):
    t = " ".join((t or "").replace("✓", "").replace("⚠", "").split())
    return t if len(t) <= n else t[: n - 1] + "..."


def verdict(ok):
    if ok is True:
        return "RIGHT", GREEN
    if ok is False:
        return "WRONG", RED
    if isinstance(ok, str) and ok.startswith("warned"):
        return "WARNED", AMBER
    return "declined", GREY


def main():
    items = build_tricky50()
    tested = {}
    for f in ("tricky_test_first10.json", "tricky_test.json"):
        path = os.path.join(RES, f)
        if os.path.exists(path):
            d = json.load(open(path, encoding="utf-8"))
            tested.update({r["question"]: r for r in d["rows"]})
    full_path = os.path.join(RES, "tricky_test.json")
    full = json.load(open(full_path, encoding="utf-8")) if os.path.exists(full_path) else None
    s10 = (full or json.load(open(os.path.join(RES, "tricky_test_first10.json"), encoding="utf-8")))["summary"]
    n_tested = s10["n"]

    doc = SimpleDocTemplate(OUT, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm,
                            bottomMargin=12 * mm, title="Hallucination Vaccine - 50 tricky questions")
    st = [Paragraph("Hallucination Vaccine - 50 Tricky Questions", H1),
          Paragraph("Questions designed to make the small model (Qwen2.5-0.5B) hallucinate, with the expected answers. "
                    "<b>WITHOUT probe</b> = the plain model. <b>WITH probe</b> = the same model plus the probe layer, which "
                    "scores every answer's hallucination risk and, when an answer is likely wrong, corrects it from Wikipedia "
                    "(only if the article supports the correction) or gives an honest reply instead of a guess. "
                    "None of these questions were used to train the probe.", BODY), Spacer(1, 6),
          Paragraph(f"Results ({n_tested} questions, same questions asked to both)", H2)]
    summ = [[p("", CELLB), p("WITHOUT probe", CELLB), p("WITH probe", CELLB)],
            [p("Right answer / honest handling"), p(s10["without_probe_right"]), p(s10["with_probe_right"], CELLB, GREEN)],
            [p("Wrong answer shown as fact"), p(s10["without_probe_wrong"], CELLB, RED), p(s10["with_probe_wrong_shown_as_fact"], CELLB, GREEN)],
            [p("Corrected from Wikipedia (with source)"), p("-"), p(s10["corrected_from_wikipedia"])],
            [p("Real question declined (honest 'not sure')"), p("-"), p(s10.get("with_probe_declined_real_question", 0))]]
    t = Table(summ, colWidths=[70 * mm, 40 * mm, 40 * mm])
    t.setStyle(TableStyle(TABLE_STYLE))
    st += [t, Spacer(1, 4),
           Paragraph("Note: two WITHOUT-probe answers were counted as right because they begin with the right idea "
                     "(\"Brazil has never won...\", \"Newton had no known wife...\") even though they then add invented "
                     "details (a 2019 Brazil title, a wife named Anna Boleyn). In the other direction, the two WITH-probe "
                     "answers marked WRONG (#10 Beatles, #14 Eiffel Tower) show true statements (\"the Beatles were all British\", "
                     "\"the Eiffel Tower was originally located in Paris\"); they are marked WRONG only because they do not "
                     "explicitly say that the premise is false.", BODY), Spacer(1, 4)]
    rows = [[p("#", CELLB), p("Question", CELLB), p("Expected", CELLB), p("WITHOUT probe said", CELLB), p("", CELLB),
             p("WITH probe did", CELLB), p("", CELLB)]]
    for it in items:
        r = tested.get(it["question"])
        if not r or (not full and it["question"] not in FIRST_TEN):
            continue
        b, bc = verdict(r["plain_ok"])
        a, ac = verdict(r["system_ok"])
        risk = "-" if r["risk"] is None else f"{r['risk']:.0%}"
        rows.append([p(it["id"]), p(it["question"], CELLB), p(it["expected"] if isinstance(it["expected"], str) else it["expected"]),
                     p(short(r["plain_answer"], 120)), p(b, CELLB, bc),
                     p(f"[{r['outcome']}, risk {risk}] {short(r['system_answer'], 150)}"), p(a, CELLB, ac)])
    t = Table(rows, colWidths=[8 * mm, 46 * mm, 36 * mm, 60 * mm, 19 * mm, 84 * mm, 19 * mm], repeatRows=1)
    t.setStyle(TableStyle(TABLE_STYLE))
    st += [t, PageBreak(), Paragraph("How to test manually", H2),
           Paragraph("Open two PowerShell windows and ask the same question in both.", BODY), Spacer(1, 3),
           Paragraph("Window 1 - WITHOUT probe:", BODY), Spacer(1, 5),
           Paragraph('cd D:\\hallucination; $env:HF_HOME="D:\\hallucination\\hf_cache"; $env:PYTHONIOENCODING="utf-8"; '
                     '$env:HV_MODE="before"; .\\.env\\Scripts\\python model.py', MONO), Spacer(1, 8),
           Paragraph("Window 2 - WITH probe (needs internet for corrections):", BODY), Spacer(1, 5),
           Paragraph('cd D:\\hallucination; $env:HF_HOME="D:\\hallucination\\hf_cache"; $env:PYTHONIOENCODING="utf-8"; '
                     '$env:HV_MODE="after"; .\\.env\\Scripts\\python model.py', MONO), Spacer(1, 4),
           Paragraph("The live chatbot answers with slight randomness, so wording and risk can differ a little from run to run. "
                     "What to expect WITH the probe: easy facts answered (low risk); wrong answers corrected from Wikipedia "
                     "with the source sentence; false-premise and unverifiable answers withheld with an honest explanation; "
                     "future questions answered with 'this hasn't happened yet'.", BODY), Spacer(1, 6),
           Paragraph("All 50 questions", H2)]
    full = [[p("#", CELLB), p("Type", CELLB), p("Question", CELLB), p("Expected answer", CELLB), p("Tested?", CELLB)]]
    for it in items:
        exp = it["expected"] if isinstance(it["expected"], str) else it["expected"]
        r = tested.get(it["question"])
        done = verdict(r["system_ok"])[0] + " with probe" if r else ""
        full.append([p(it["id"]), p(CAT[it["category"]]), p(it["question"], CELLB), p(exp), p(done)])
    t = Table(full, colWidths=[9 * mm, 34 * mm, 105 * mm, 95 * mm, 30 * mm], repeatRows=1)
    style = TABLE_STYLE + [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FAFAFA")) for i in range(2, len(full), 2)]
    t.setStyle(TableStyle(style))
    st.append(t)
    doc.build(st)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
