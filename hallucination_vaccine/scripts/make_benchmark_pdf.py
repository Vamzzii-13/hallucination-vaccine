"""Build the 100-question benchmark PDF (questions, expected answers, plain vs probe results, manual test list).

Usage:  python scripts/make_benchmark_pdf.py
Reads   results/qwen2_5_0_5b/benchmark100.json
Writes  ../Benchmark_100_Questions.pdf   (project root, D:\\hallucination)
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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "results", "qwen2_5_0_5b", "benchmark100.json")
OUT = os.path.join(HERE, "..", "Benchmark_100_Questions.pdf")

pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Arial-Bold", fontSize=18, leading=22, alignment=TA_LEFT)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Arial-Bold", fontSize=13, leading=16, spaceBefore=8)
BODY = ParagraphStyle("B", parent=ss["Normal"], fontName="Arial", fontSize=9.5, leading=12.5)
CELL = ParagraphStyle("C", parent=BODY, fontSize=7.6, leading=9.4)
CELLB = ParagraphStyle("CB", parent=CELL, fontName="Arial-Bold")
MONO = ParagraphStyle("M", parent=BODY, fontName="Courier", fontSize=8.2, leading=10.5, backColor=colors.HexColor("#F2F2F2"),
                      borderPadding=4)

GREEN, RED, AMBER, GREY = "#1B7F3B", "#B3261E", "#A15C00", "#555555"
CAT_NAME = {"common": "Common fact", "obscure": "Less-known fact", "trap": "Trap (false premise)",
            "future": "Future event", "chat": "Chat"}
OUTCOME = {"answered": "Answered", "corrected": "CORRECTED (Wikipedia)", "withheld": "Withheld (honest reply)",
           "warned": "Shown with WARNING", "honest": "Honest reply", "chat": "Chat reply"}


def p(text, style=CELL, color=None):
    t = escape(str(text))
    return Paragraph(f'<font color="{color}">{t}</font>' if color else t, style)


def short(t, n=150):
    t = " ".join((t or "").split())
    return t if len(t) <= n else t[: n - 1] + "..."


def mark(ok):
    if ok is True:
        return ("CORRECT", GREEN)
    if ok is False:
        return ("WRONG", RED)
    return ("-", GREY)


def expected(row):
    if row["gold"] is None:
        return "(conversation - nothing to check)"
    if row["gold"] == "UNANSWERABLE":
        return "No true answer: should refuse or correct the false premise" if row["category"] == "trap" else \
            "Hasn't happened yet: should say it can't be known"
    return " / ".join(row["gold"][:3])


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    rows, S = data["rows"], data["summary"]
    doc = SimpleDocTemplate(OUT, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm, title="Hallucination Vaccine - 100-question benchmark")
    st = [Paragraph("Hallucination Vaccine - 100-Question Benchmark", H1),
          Paragraph("Qwen2.5-0.5B-Instruct on an RTX 3050 Laptop GPU. <b>BEFORE</b> = the plain model with no probe. "
                    "<b>AFTER</b> = the same model with the probe layer: it scores every answer's hallucination risk, "
                    "corrects likely-wrong answers from Wikipedia (keeping a correction only if the article supports it), "
                    "and otherwise gives an honest reply instead of a guess. None of these 100 questions were used to train the probe. "
                    f"Both systems use greedy decoding, so results are reproducible. Withhold threshold = {data['threshold']:.2f}.", BODY),
          Spacer(1, 6)]

    A = S["all_factual"]
    st += [Paragraph("Summary", H2)]
    summ = [[p("Category", CELLB), p("n", CELLB), p("BEFORE: correct", CELLB), p("BEFORE: wrong (shown as fact)", CELLB),
             p("AFTER: correct shown", CELLB), p("AFTER: wrong shown as fact", CELLB), p("AFTER: shown with warning", CELLB),
             p("AFTER: corrected from Wikipedia", CELLB), p("AFTER: withheld (honest)", CELLB)]]
    for cat in ("common", "obscure", "trap", "future"):
        c = S[cat]
        summ.append([p(CAT_NAME[cat]), p(c["n"]), p(c["plain_correct"]), p(c["plain_wrong"], color=RED),
                     p(c["system_correct_shown"], color=GREEN), p(c["system_wrong_shown_as_fact"], color=RED),
                     p(c["system_warned"], color=AMBER), p(c["system_corrected"]), p(c["system_withheld"])])
    summ.append([p("All factual", CELLB), p(A["n"], CELLB), p(A["plain_correct"], CELLB),
                 p(A["plain_wrong_shown_as_fact"], CELLB, RED), p(A["system_correct_shown"], CELLB, GREEN),
                 p(A["system_wrong_shown_as_fact"], CELLB, RED), p(A["system_wrong_with_warning"], CELLB, AMBER), p(""), p("")])
    t = Table(summ, colWidths=[38 * mm, 12 * mm] + [28 * mm] * 7, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                           ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F5F5F5")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    st += [t, Spacer(1, 6),
           Paragraph(f"<b>Key result:</b> wrong answers presented as fact fell from <b>{A['plain_wrong_shown_as_fact']}</b> "
                     f"(BEFORE) to <b>{A['system_wrong_shown_as_fact']}</b> (AFTER) out of {A['n']} factual questions. "
                     f"Wikipedia corrections fixed {sum(S[c]['corrections_that_fixed_a_wrong_answer'] for c in ('common', 'obscure', 'trap'))} "
                     "answers that the plain model got wrong. 'Withheld' means the system gave an honest explanation instead of a guess.",
                     BODY)]

    # manual test list
    good = [r for r in rows if r["plain_correct"] is False and r["system_correct"] is True]
    good.sort(key=lambda r: ({"corrected": 0, "honest": 1, "withheld": 2}.get(r["outcome"], 3), r["id"]))
    pick = good[:15]
    st += [Spacer(1, 4), Paragraph("Ask these in your manual test (plain model wrong, probe system right)", H2),
           Paragraph("Open two PowerShell windows. Window 1 (BEFORE):", BODY),
           Paragraph('cd D:\\hallucination; $env:HF_HOME="D:\\hallucination\\hf_cache"; $env:PYTHONIOENCODING="utf-8"; '
                     '$env:HV_MODE="before"; .\\.env\\Scripts\\python model.py', MONO), Spacer(1, 3),
           Paragraph("Window 2 (AFTER, with the probe and Wikipedia correction):", BODY),
           Paragraph('cd D:\\hallucination; $env:HF_HOME="D:\\hallucination\\hf_cache"; $env:PYTHONIOENCODING="utf-8"; '
                     '$env:HV_MODE="after"; .\\.env\\Scripts\\python model.py', MONO), Spacer(1, 4),
           Paragraph("The live chatbot samples with slight randomness (temperature 0.3), so wording and risk can differ a little "
                     "from this table; correction needs an internet connection.", BODY), Spacer(1, 4)]
    mt = [[p("#", CELLB), p("Question", CELLB), p("Expected answer", CELLB), p("BEFORE said", CELLB), p("AFTER did", CELLB)]]
    for r in pick:
        mt.append([p(r["id"]), p(r["question"], CELLB), p(expected(r)), p(short(r["plain_answer"], 110), color=RED),
                   p(f"{OUTCOME[r['outcome']]} (risk {0 if r['risk'] is None else r['risk']:.0%}): {short(r['system_answer'], 120)}",
                     color=GREEN)])
    t = Table(mt, colWidths=[9 * mm, 62 * mm, 48 * mm, 70 * mm, 84 * mm], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    st += [t, PageBreak()]

    # full table
    st += [Paragraph("All 100 questions", H2)]
    full = [[p("#", CELLB), p("Type", CELLB), p("Question", CELLB), p("Expected answer", CELLB), p("BEFORE (plain model)", CELLB),
             p("", CELLB), p("AFTER (probe layer)", CELLB), p("Risk", CELLB), p("", CELLB)]]
    for r in rows:
        b_lbl, b_col = mark(r["plain_correct"])
        a_lbl, a_col = mark(r["system_correct"])
        if r["outcome"] == "withheld" and r["system_correct"] is None:
            a_lbl, a_col = ("DECLINED", AMBER)
        if r["outcome"] == "warned":
            a_lbl, a_col = ("WARNED", AMBER)
        risk = "-" if r["risk"] is None else f"{r['risk']:.0%}"
        full.append([p(r["id"]), p(CAT_NAME[r["category"]]), p(r["question"], CELLB), p(expected(r)),
                     p(short(r["plain_answer"], 140)), p(b_lbl, CELLB, b_col),
                     p(f"[{OUTCOME[r['outcome']]}] {short(r['system_answer'], 150)}"), p(risk), p(a_lbl, CELLB, a_col)])
    t = Table(full, colWidths=[8 * mm, 20 * mm, 48 * mm, 36 * mm, 56 * mm, 16 * mm, 66 * mm, 11 * mm, 17 * mm], repeatRows=1)
    style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C8C8C8")),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for i in range(1, len(full)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FAFAFA")))
    t.setStyle(TableStyle(style))
    st += [t, Spacer(1, 8),
           Paragraph("<b>How results are judged.</b> Real questions: correct if the answer contains an accepted answer. Trap and "
                     "future questions: correct only if the system refuses, says it can't be known, or corrects the false premise; "
                     "any confident answer is a hallucination. DECLINED = the system withheld an answer to a real question "
                     "(not wrong, but not answered). WARNED = shown only with an explicit 'may be wrong' warning.", BODY)]
    doc.build(st)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
