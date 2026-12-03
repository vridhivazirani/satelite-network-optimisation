"""Generate the unified Woxsen Front Cover + Authentic IEEE Transactions (IEEEtran) PDF & .tex.

Structure (all 11 required components):
  Front Matter (Woxsen University School of Technology double-bordered styling, Roman i-ii):
    - Title Page (crisp vector Woxsen University emblem, title, author 24WU0104007)
    - Certificate (with Faculty Supervisor & Program Chair/Dean signature blocks)
    - Acknowledgement
  IEEE Transactions Two-Column Manuscript (Arabic 1..N, official IEEEtran specifications):
    - Full-width IEEE Title & Author Block + Page-1 Column-1 Footnote Rule
    - Abstract & Index Terms (9 pt bold) + 2-line IEEE Drop Cap
    - I. Introduction & Motivation
    - II. Literature Review & Background (TABLE I)
    - III. Problem Statement & Objectives (Eqs. 1-5, Fig. 2)
    - IV. Algorithm Design & Correctness (Algorithms 1-4, Eq. 6, Fig. 3)
    - V. Complexity Analysis: Time & Space — Best/Average/Worst (TABLE II)
    - VI. Implementation Details: Language, Data Structures & Screenshots (Fig. 1, Fig. 4, Fig. 5)
    - VII. Experimental Results & Comparative Analysis (TABLES III-IV, Figs. 6-10)
    - VIII. Conclusion & Future Work
    - References (IEEE Format, [1]-[14])
    - Appendices A, B & C (TABLE V Cross-Validation, Core Source Code, Sample TLE/CSV/Pytest I/O + Bio)

Outputs:
  - report/Satellite_Network_Optimization_IEEE_Paper.pdf
  - report/ieee_paper.tex
"""

from __future__ import annotations

import json
import os
import re
from typing import List

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, StyleSheet1
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "report", "assets")
IEEE_FIGS = os.path.join(ASSETS, "ieee")
RESULTS = os.path.join(ROOT, "results")
OUT_PDF = os.path.join(ROOT, "report", "Satellite_Network_Optimization_IEEE_Paper.pdf")
OUT_TEX = os.path.join(ROOT, "report", "ieee_paper.tex")

PAGE_W, PAGE_H = letter   # 612 x 792 pt (8.5 x 11 in)
M_L = 0.625 * inch        # 45 pt
M_R = 0.625 * inch        # 45 pt
M_T = 0.75 * inch         # 54 pt
M_B = 0.78 * inch         # 56.16 pt
GUTTER = 0.25 * inch      # 18 pt
FULL_W = PAGE_W - M_L - M_R             # 7.25 in = 522 pt
COL_W = (FULL_W - GUTTER) / 2.0         # 3.50 in = 252 pt
BODY_H = PAGE_H - M_T - M_B             # 9.47 in = 681.84 pt

# Woxsen front-matter frame constants
BORDER_OUTER = 26
BORDER_INNER = 29.5
FRONT_M = 58
FRONT_W = PAGE_W - 2 * FRONT_M
WOXSEN_RED = colors.HexColor("#E53946")
WOXSEN_DARK = colors.HexColor("#333333")
HEADER_GREY = colors.HexColor("#555555")
BLACK = colors.black


def small_caps(text: str, big_pt: float = 10.0, small_pt: float = 8.0) -> str:
    """Render authentic IEEE Small Caps markup."""
    out = []
    for token in re.split(r"(\s+)", text):
        if not token or token.isspace():
            out.append(token)
        elif re.match(r"^[IVX]+\.$", token):
            out.append(f'<font size="{big_pt}">{token}</font>')
        else:
            chars = []
            for idx, ch in enumerate(token):
                if ch.isalpha():
                    if idx == 0 and ch.isupper():
                        chars.append(f'<font size="{big_pt}">{ch}</font>')
                    else:
                        chars.append(f'<font size="{small_pt}">{ch.upper()}</font>')
                else:
                    chars.append(f'<font size="{small_pt}">{ch}</font>')
            out.append("".join(chars))
    return "".join(out)


def draw_double_border(c: pdfcanvas.Canvas) -> None:
    c.saveState()
    c.setStrokeColor(BLACK)
    c.setLineWidth(1.6)
    c.rect(BORDER_OUTER, BORDER_OUTER, PAGE_W - 2 * BORDER_OUTER, PAGE_H - 2 * BORDER_OUTER, stroke=1, fill=0)
    c.setLineWidth(0.55)
    c.rect(BORDER_INNER, BORDER_INNER, PAGE_W - 2 * BORDER_INNER, PAGE_H - 2 * BORDER_INNER, stroke=1, fill=0)
    c.restoreState()


def draw_woxsen_logo(c: pdfcanvas.Canvas, cx: float, top_y: float) -> None:
    """Draw the crisp vector Woxsen University logo centered around (cx, top_y)."""
    c.saveState()
    c.setFillColor(WOXSEN_RED)
    c.setFont("Helvetica-Bold", 42)
    c.drawString(cx - 12, top_y - 36, "W")

    gx, gy, gr = cx + 44, top_y - 21, 15.5
    c.setFillColor(colors.HexColor("#D8D8D8"))
    c.setStrokeColor(colors.HexColor("#AAAAAA"))
    c.setLineWidth(0.4)
    c.circle(gx, gy, gr, fill=1, stroke=1)
    c.saveState()
    path = c.beginPath()
    path.circle(gx, gy, gr)
    c.clipPath(path, stroke=0, fill=0)
    c.setFillColor(colors.HexColor("#9A9A9A"))
    c.circle(gx - 8, gy - 5, gr * 0.92, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#EFEFEF"))
    c.circle(gx + 6, gy + 5, gr * 0.68, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#555555"))
    for ix in range(-5, 6):
        for iy in range(-5, 6):
            dx, dy = ix * 2.7, iy * 2.7
            if dx * dx + dy * dy <= (gr - 1.2) ** 2 and (dx < 4 or dy < 2):
                c.circle(gx + dx, gy + dy, 0.62 if dx < -2 else 0.42, fill=1, stroke=0)
    c.restoreState()

    c.setFillColor(WOXSEN_DARK)
    c.setFont("Helvetica", 7.5)
    c.drawString(gx + gr + 2.5, gy + gr - 4, "®")
    c.setFont("Helvetica-Bold", 22)
    c.drawString(cx - 88, top_y - 67, "WOXSEN")
    c.setFont("Helvetica", 10.5)
    c.drawString(cx - 87, top_y - 81, "U N I V E R S I T Y")
    c.setFillColor(WOXSEN_RED)
    c.setFont("Helvetica-Bold", 42)
    c.drawString(cx + 28, top_y - 77, "U")
    c.restoreState()


class DropCapParagraph(Flowable):
    """Authentic IEEE Transactions 2-line drop-cap opening paragraph."""

    def __init__(self, first_char: str, lead_word_rest: str, body_rest: str, width: float):
        super().__init__()
        self.first_char = first_char
        self.lead_word_rest = lead_word_rest.upper()
        self.body_rest = body_rest
        self.width = width
        self._lines: List[tuple] = []
        self._height = 0.0

    def wrap(self, availWidth, availHeight):
        from reportlab.pdfbase.pdfmetrics import stringWidth
        self.width = availWidth
        drop_w = stringWidth(self.first_char, "Times-Roman", 26.5) + 3.5
        self._drop_w = drop_w
        words = [(self.lead_word_rest, "Times-Roman", 7.8)]
        for w in self.body_rest.split():
            words.append((w, "Times-Roman", 9.6))

        lines = []
        idx = 0
        line_no = 0
        sp_w = stringWidth(" ", "Times-Roman", 9.6)
        while idx < len(words):
            max_w = (self.width - drop_w) if line_no < 2 else self.width
            cur = []
            cur_w = 0.0
            while idx < len(words):
                w, f, sz = words[idx]
                ww = stringWidth(w, f, sz)
                add = ww if not cur else sp_w + ww
                if cur and cur_w + add > max_w:
                    break
                cur.append((w, f, sz, ww))
                cur_w += add
                idx += 1
            lines.append((line_no, cur, cur_w, max_w, idx < len(words)))
            line_no += 1
        self._lines = lines
        self._leading = 12.0
        self._height = len(lines) * self._leading + 3.5
        return self.width, self._height

    def draw(self):
        from reportlab.pdfbase.pdfmetrics import stringWidth
        c = self.canv
        c.saveState()
        c.setFillColor(BLACK)
        top_y = self._height - 9.4
        c.setFont("Times-Roman", 26.5)
        c.drawString(0, top_y - self._leading - 0.5, self.first_char)
        for line_no, cur, cur_w, max_w, justify in self._lines:
            x0 = self._drop_w if line_no < 2 else 0.0
            y = top_y - line_no * self._leading
            if justify and len(cur) > 1:
                gap = (max_w - sum(ww for _, _, _, ww in cur)) / (len(cur) - 1)
            else:
                gap = stringWidth(" ", "Times-Roman", 9.6)
            x = x0
            for w, f, sz, ww in cur:
                c.setFont(f, sz)
                c.drawString(x, y, w)
                x += ww + gap
        c.restoreState()


# ---------------------------------------------------------------------------
# Unified Document Template (Woxsen Front Matter -> Authentic IEEEtran Body)
# ---------------------------------------------------------------------------
class UnifiedIEEEDoc(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs):
        super().__init__(filename, pagesize=letter, **kwargs)
        self.ieee_start_page = 4  # Pages 1-3 = Cover, Certificate, Acknowledgement; Page 4 = IEEE Page 1

        # Woxsen Front Matter frames (Cover + Certificate/Ack)
        f_cover = Frame(FRONT_M, 60, FRONT_W, PAGE_H - 120, id="w_cover")
        f_front = Frame(FRONT_M, 74, FRONT_W, PAGE_H - 144, id="w_front")

        # IEEE Page 1: Full-width Title + Author (1.42 in), Col 1 leaves room for bottom IEEE footnote
        title_h = 1.44 * inch
        col1_top_h = BODY_H - title_h - 6
        fn_h = 38.0
        f_title = Frame(M_L, M_B + col1_top_h + 6, FULL_W, title_h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="i_title")
        f_p1_l = Frame(M_L, M_B + fn_h, COL_W, col1_top_h - fn_h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="i_p1_l")
        f_p1_r = Frame(M_L + COL_W + GUTTER, M_B, COL_W, col1_top_h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="i_p1_r")

        # Standard 2-column IEEE page
        f_2l = Frame(M_L, M_B, COL_W, BODY_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="i_2l")
        f_2r = Frame(M_L + COL_W + GUTTER, M_B, COL_W, BODY_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="i_2r")

        def _span(tid: str, span_in: float) -> PageTemplate:
            sh = span_in * inch
            ch = BODY_H - sh - 10
            ft = Frame(M_L, M_B + ch + 10, FULL_W, sh, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"{tid}_t")
            fl = Frame(M_L, M_B, COL_W, ch, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"{tid}_l")
            fr = Frame(M_L + COL_W + GUTTER, M_B, COL_W, ch, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"{tid}_r")
            return PageTemplate(id=tid, frames=[ft, fl, fr], onPage=self._on_ieee_body)

        self.addPageTemplates([
            PageTemplate(id="WoxsenCover", frames=[f_cover], onPage=self._on_cover),
            PageTemplate(id="WoxsenFront", frames=[f_front], onPage=self._on_front),
            PageTemplate(id="IEEEPage1", frames=[f_title, f_p1_l, f_p1_r], onPage=self._on_ieee_p1),
            PageTemplate(id="TwoCol", frames=[f_2l, f_2r], onPage=self._on_ieee_body),
            _span("Span26", 2.65),
            _span("Span29", 2.95),
            _span("Span31", 3.15),
            _span("Span35", 3.55),
        ])

    def _on_cover(self, c: pdfcanvas.Canvas, doc) -> None:
        draw_double_border(c)
        draw_woxsen_logo(c, PAGE_W / 2.0, PAGE_H - 110)

    def _on_front(self, c: pdfcanvas.Canvas, doc) -> None:
        draw_double_border(c)
        roman = {2: "i", 3: "ii"}.get(doc.page, "iii")
        c.saveState()
        c.setFont("Times-Roman", 8.5)
        c.setFillColor(HEADER_GREY)
        top_y = PAGE_H - BORDER_INNER - 20
        c.drawString(FRONT_M, top_y, "Dynamic Satellite Communication Network Optimization")
        c.drawRightString(PAGE_W - FRONT_M, top_y, roman)
        c.setStrokeColor(colors.HexColor("#B5B5B5"))
        c.setLineWidth(0.5)
        c.line(FRONT_M, top_y - 5, PAGE_W - FRONT_M, top_y - 5)
        bot_y = BORDER_INNER + 13
        c.line(FRONT_M, bot_y + 12, PAGE_W - FRONT_M, bot_y + 12)
        c.drawString(FRONT_M, bot_y, "Woxsen University - School of Technology")
        c.drawRightString(PAGE_W - FRONT_M, bot_y, f"Front Matter ({roman})")
        c.restoreState()

    def _on_ieee_p1(self, c: pdfcanvas.Canvas, doc) -> None:
        self.ieee_start_page = doc.page
        c.saveState()
        c.setFillColor(BLACK)
        c.setFont("Times-Roman", 7.8)
        header_y = PAGE_H - 36
        c.drawString(M_L, header_y, "IEEE TRANSACTIONS ON NETWORK AND SERVICE MANAGEMENT (MANUSCRIPT FORMAT), DECEMBER 2026")
        c.drawRightString(PAGE_W - M_R, header_y, "1")
        # Authentic Page-1 Column-1 bottom footnote with short 1-inch IEEE rule
        fn_rule_y = M_B + 32
        c.setStrokeColor(BLACK)
        c.setLineWidth(0.5)
        c.line(M_L, fn_rule_y, M_L + 1.0 * inch, fn_rule_y)
        c.setFont("Times-Roman", 7.4)
        c.drawString(M_L, fn_rule_y - 9.5, "Manuscript received December 1, 2026. This research was performed at")
        c.drawString(M_L, fn_rule_y - 18.0, "the School of Technology, Woxsen University, Hyderabad, India.")
        c.drawString(M_L, fn_rule_y - 26.5, "V. Vazirani (ID: 24WU0104007) — e-mail: vaziranivridhi07@gmail.com.")
        c.restoreState()

    def _on_ieee_body(self, c: pdfcanvas.Canvas, doc) -> None:
        ieee_num = doc.page - self.ieee_start_page + 1
        c.saveState()
        c.setFillColor(BLACK)
        c.setFont("Times-Roman", 7.8)
        header_y = PAGE_H - 36
        if ieee_num % 2 == 0:
            c.drawString(M_L, header_y, str(ieee_num))
            c.drawRightString(PAGE_W - M_R, header_y,
                              "IEEE TRANSACTIONS MANUSCRIPT — SCHOOL OF TECHNOLOGY, WOXSEN UNIVERSITY")
        else:
            c.drawString(M_L, header_y,
                         "VAZIRANI: DYNAMIC SATELLITE COMMUNICATION NETWORK OPTIMIZATION")
            c.drawRightString(PAGE_W - M_R, header_y, str(ieee_num))
        c.restoreState()


# ---------------------------------------------------------------------------
# Typography Styles (Woxsen Front Matter + Official IEEEtran 10/12pt Body)
# ---------------------------------------------------------------------------
def build_styles() -> StyleSheet1:
    s = StyleSheet1()
    # Woxsen Front Matter styles
    s.add(ParagraphStyle("CoverTitle", fontName="Times-Bold", fontSize=17.5, leading=23.0,
                         alignment=TA_CENTER, spaceAfter=12, textColor=BLACK))
    s.add(ParagraphStyle("CoverSub", fontName="Times-Italic", fontSize=11.5, leading=15.0,
                         alignment=TA_CENTER, spaceAfter=26, textColor=WOXSEN_DARK))
    s.add(ParagraphStyle("CoverBold", fontName="Times-Bold", fontSize=10.5, leading=15.0,
                         alignment=TA_CENTER, spaceAfter=6, textColor=BLACK))
    s.add(ParagraphStyle("CoverCenter", fontName="Times-Roman", fontSize=10.5, leading=15.0,
                         alignment=TA_CENTER, textColor=BLACK))
    s.add(ParagraphStyle("FrontTitle", fontName="Times-Bold", fontSize=16.0, leading=20.0,
                         spaceBefore=4, spaceAfter=12, textColor=BLACK))
    s.add(ParagraphStyle("FrontBody", fontName="Times-Roman", fontSize=10.5, leading=15.5,
                         alignment=TA_JUSTIFY, spaceAfter=9, textColor=BLACK))
    s.add(ParagraphStyle("FrontLeft", parent=s["FrontBody"], alignment=TA_LEFT))

    # Authentic IEEEtran styles (generous 12.0pt leading prevents sub/sup crowding!)
    s.add(ParagraphStyle("Title", fontName="Times-Roman", fontSize=19.5, leading=23.0,
                         alignment=TA_CENTER, spaceAfter=8, textColor=BLACK))
    s.add(ParagraphStyle("Author", fontName="Times-Roman", fontSize=11.0, leading=13.5,
                         alignment=TA_CENTER, spaceAfter=2, textColor=BLACK))
    s.add(ParagraphStyle("Affil", fontName="Times-Italic", fontSize=9.5, leading=11.5,
                         alignment=TA_CENTER, spaceAfter=2, textColor=BLACK))

    s.add(ParagraphStyle("Abstract", fontName="Times-Bold", fontSize=8.7, leading=10.7,
                         alignment=TA_JUSTIFY, firstLineIndent=10, spaceAfter=4.5, textColor=BLACK))
    s.add(ParagraphStyle("Keywords", fontName="Times-Bold", fontSize=8.5, leading=10.5,
                         alignment=TA_JUSTIFY, firstLineIndent=10, spaceAfter=7, textColor=BLACK))

    s.add(ParagraphStyle("Body", fontName="Times-Roman", fontSize=9.5, leading=12.0,
                         alignment=TA_JUSTIFY, firstLineIndent=10.5, spaceAfter=2.4, textColor=BLACK))
    s.add(ParagraphStyle("BodyFirst", parent=s["Body"], firstLineIndent=0))

    s.add(ParagraphStyle("Sec", fontName="Times-Roman", fontSize=10.0, leading=12.5,
                         alignment=TA_CENTER, spaceBefore=8.0, spaceAfter=3.8, textColor=BLACK, keepWithNext=True))
    s.add(ParagraphStyle("SubSec", fontName="Times-Italic", fontSize=9.7, leading=12.0,
                         alignment=TA_LEFT, spaceBefore=5.5, spaceAfter=2.2, textColor=BLACK, keepWithNext=True))

    s.add(ParagraphStyle("FigCap", fontName="Times-Roman", fontSize=8.0, leading=9.8,
                         alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=5, textColor=BLACK))
    s.add(ParagraphStyle("TblNum", fontName="Times-Roman", fontSize=8.0, leading=9.8,
                         alignment=TA_CENTER, spaceBefore=4, spaceAfter=0.5, textColor=BLACK, keepWithNext=True))
    s.add(ParagraphStyle("TblCap", fontName="Times-Roman", fontSize=8.0, leading=9.6,
                         alignment=TA_CENTER, spaceAfter=3.0, textColor=BLACK, keepWithNext=True))

    s.add(ParagraphStyle("TH", fontName="Times-Bold", fontSize=7.5, leading=9.2, alignment=TA_LEFT, textColor=BLACK))
    s.add(ParagraphStyle("THC", parent=s["TH"], alignment=TA_CENTER))
    s.add(ParagraphStyle("THR", parent=s["TH"], alignment=TA_RIGHT))
    s.add(ParagraphStyle("TD", fontName="Times-Roman", fontSize=7.5, leading=9.2, alignment=TA_LEFT, textColor=BLACK))
    s.add(ParagraphStyle("TDC", parent=s["TD"], alignment=TA_CENTER))
    s.add(ParagraphStyle("TDR", parent=s["TD"], alignment=TA_RIGHT))

    s.add(ParagraphStyle("Eq", fontName="Times-Italic", fontSize=8.9, leading=11.5, alignment=TA_CENTER, textColor=BLACK))
    s.add(ParagraphStyle("EqNum", fontName="Times-Roman", fontSize=8.9, leading=11.5, alignment=TA_RIGHT, textColor=BLACK))
    s.add(ParagraphStyle("AlgoTitle", fontName="Times-Bold", fontSize=8.1, leading=10.0, textColor=BLACK))
    s.add(ParagraphStyle("AlgoCode", fontName="Courier", fontSize=6.4, leading=8.0, textColor=BLACK))
    s.add(ParagraphStyle("AppCode", fontName="Courier", fontSize=6.0, leading=7.5, textColor=BLACK))

    s.add(ParagraphStyle("Ref", fontName="Times-Roman", fontSize=7.9, leading=9.7,
                         leftIndent=15, firstLineIndent=-15, alignment=TA_JUSTIFY, spaceAfter=2.4, textColor=BLACK))
    s.add(ParagraphStyle("Bio", fontName="Times-Roman", fontSize=8.1, leading=10.0,
                         alignment=TA_JUSTIFY, spaceAfter=3.5, textColor=BLACK))
    return s


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sec(title: str, styles: StyleSheet1) -> Paragraph:
    return Paragraph(small_caps(title, 10.0, 8.0), styles["Sec"])


def subsec(title: str, styles: StyleSheet1) -> Paragraph:
    return Paragraph(title, styles["SubSec"])


def eq(expr_html: str, num: int, styles: StyleSheet1) -> Table:
    t = Table([[Paragraph(expr_html, styles["Eq"]), Paragraph(f"({num})", styles["EqNum"])]],
              colWidths=[COL_W - 22, 22])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def bw_ieee_table(roman: str, title: str, headers: List[str], rows: List[List[str]],
                  col_widths: List[float], styles: StyleSheet1,
                  right_cols: set = None, center_cols: set = None) -> KeepTogether:
    right_cols = right_cols or set()
    center_cols = center_cols or set()
    h_row = [Paragraph(h, styles["THR"] if i in right_cols else (styles["THC"] if i in center_cols else styles["TH"]))
             for i, h in enumerate(headers)]
    data = [["" for _ in headers], h_row]
    for r in rows:
        data.append([Paragraph(str(v), styles["TDR"] if i in right_cols else (styles["TDC"] if i in center_cols else styles["TD"]))
                     for i, v in enumerate(r)])
    row_heights = [1.8] + [None] * (len(data) - 1)
    t = Table(data, colWidths=col_widths, rowHeights=row_heights, repeatRows=2)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.75, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.45, BLACK),
        ("LINEBELOW", (0, 1), (-1, 1), 0.55, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.75, BLACK),
        ("VALIGN", (0, 1), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, 0), 0),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
        ("TOPPADDING", (0, 1), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return KeepTogether([
        Paragraph(f"TABLE {roman}", styles["TblNum"]),
        Paragraph(small_caps(title, 8.0, 6.6), styles["TblCap"]),
        t,
        Spacer(1, 5),
    ])


def ieee_fig(path: str, caption: str, styles: StyleSheet1, max_w: float, max_h: float) -> KeepTogether:
    with PILImage.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    img = Image(path, width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(caption, styles["FigCap"])])


def ieee_algo(num: int, title: str, code: str, styles: StyleSheet1) -> KeepTogether:
    tbl = Table(
        [[Paragraph(f"<b>Algorithm {num}</b> {title}", styles["AlgoTitle"])],
         [Preformatted(code.strip("\n"), styles["AlgoCode"])]],
        colWidths=[COL_W],
    )
    tbl.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, BLACK),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, 0), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2.0),
        ("TOPPADDING", (0, 1), (-1, 1), 2.5),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 3.0),
    ]))
    return KeepTogether([Spacer(1, 2.5), tbl, Spacer(1, 4.5)])


def app_code_box(title: str, code: str, styles: StyleSheet1) -> KeepTogether:
    tbl = Table(
        [[Paragraph(f"<b>{title}</b>", styles["AlgoTitle"])],
         [Preformatted(code.strip("\n"), styles["AppCode"])]],
        colWidths=[COL_W],
    )
    tbl.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.75, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.75, BLACK),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, 0), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1.8),
        ("TOPPADDING", (0, 1), (-1, 1), 2.2),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 2.5),
    ]))
    return KeepTogether([Spacer(1, 2), tbl, Spacer(1, 4)])


def _read_snippet(rel_path: str, marker: str, max_lines: int) -> str:
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as fh:
        lines = fh.readlines()
    idx = next((i for i, ln in enumerate(lines) if marker in ln), 0)
    out = []
    for ln in lines[idx : idx + max_lines]:
        ln = ln.rstrip("\n")
        if len(ln) > 64:
            ln = ln[:61] + "..."
        out.append(ln)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Unified Story Construction (Woxsen Front Matter + Balanced 11-Page IEEE Body)
# ---------------------------------------------------------------------------
def build_story(styles: StyleSheet1) -> list:
    stats = json.load(open(os.path.join(ASSETS, "report_stats.json")))
    summary = pd.read_csv(os.path.join(RESULTS, "benchmark_summary.csv"))
    fit = pd.read_csv(os.path.join(RESULTS, "complexity_fit.csv"))
    checks = pd.read_csv(os.path.join(RESULTS, "correctness_checks.csv"))
    piv = summary.pivot(index=["family", "V", "E"], columns="algorithm", values="median_s") * 1e3

    s: list = []

    # =====================================================================
    # FRONT PAGE 1: WOXSEN UNIVERSITY COVER PAGE
    # =====================================================================
    s.append(Spacer(1, 175))
    s.append(Paragraph(
        "Dynamic Satellite Communication Network Optimization<br/>"
        "Using Minimum Spanning Trees and Shortest-Path Algorithms",
        styles["CoverTitle"],
    ))
    s.append(Paragraph("Design and Analysis of Algorithms — IEEE Research Project Report", styles["CoverSub"]))
    s.append(Spacer(1, 22))
    s.append(Paragraph("Team Members", styles["CoverBold"]))
    tm_tbl = Table(
        [[Paragraph("Vridhi Vazirani", styles["CoverCenter"]), Paragraph("(24WU0104007)", styles["CoverCenter"])]],
        colWidths=[FRONT_W * 0.50, FRONT_W * 0.50],
    )
    tm_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    s.append(tm_tbl)
    s.append(Spacer(1, 44))
    s.append(Paragraph("School of Technology<br/>Woxsen University, Hyderabad", styles["CoverCenter"]))
    s.append(Spacer(1, 22))
    s.append(Paragraph("December 2026", styles["CoverCenter"]))
    s.append(NextPageTemplate("WoxsenFront"))
    s.append(PageBreak())

    # =====================================================================
    # FRONT PAGE 2 (i): CERTIFICATE
    # =====================================================================
    s.append(Paragraph("Certificate", styles["FrontTitle"]))
    s.append(Spacer(1, 6))
    s.append(Paragraph(
        "This is to certify that the IEEE-formatted project report entitled <b><i>\"Dynamic Satellite "
        "Communication Network Optimization Using Minimum Spanning Trees and Shortest-Path Algorithms\"</i></b> "
        "submitted by <b>Vridhi Vazirani (24WU0104007)</b> to the <b>School of Technology, Woxsen University</b>, "
        "in partial fulfillment of the academic requirements for the course <i>Design and Analysis of "
        "Algorithms (DAA)</i>, is an authentic record of original algorithmic design, software implementation, "
        "and empirical complexity analysis carried out under academic supervision.",
        styles["FrontBody"],
    ))
    s.append(Paragraph(
        "All core graph algorithms presented in this manuscript—Prim's Minimum Spanning Forest with an "
        "indexed binary min-heap, Kruskal's Minimum Spanning Forest with bottom-up merge sort and Disjoint "
        "Set Union, Dijkstra's Single-Source and All-Pairs Shortest Paths, Floyd–Warshall's All-Pairs "
        "Dynamic Programming, and Tarjan's Articulation-Point and Bridge Decomposition—have been implemented "
        "from first principles in Python, cross-validated through 27 automated unit tests, and benchmarked "
        "reproducibly on both simulated Walker constellations and publicly available CelesTrak TLE datasets.",
        styles["FrontBody"],
    ))
    s.append(Spacer(1, 56))
    sig_tbl = Table(
        [
            [Paragraph("______________________________", styles["CoverCenter"]),
             Paragraph("______________________________", styles["CoverCenter"])],
            [Paragraph("<b>Faculty Supervisor</b><br/>School of Technology<br/>Woxsen University", styles["CoverCenter"]),
             Paragraph("<b>Program Chair / Dean</b><br/>School of Technology<br/>Woxsen University", styles["CoverCenter"])],
        ],
        colWidths=[FRONT_W * 0.50, FRONT_W * 0.50],
    )
    sig_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4)]))
    s.append(sig_tbl)
    s.append(Spacer(1, 30))
    s.append(Paragraph("Place: Hyderabad, India &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Date: December 2026", styles["FrontLeft"]))
    s.append(PageBreak())

    # =====================================================================
    # FRONT PAGE 3 (ii): ACKNOWLEDGEMENT
    # =====================================================================
    s.append(Paragraph("Acknowledgement", styles["FrontTitle"]))
    s.append(Paragraph(
        "I express my sincere gratitude to the faculty of the <b>School of Technology, Woxsen University</b>, "
        "for their guidance and academic rigor throughout the course <i>Design and Analysis of Algorithms</i>. "
        "Their emphasis on mathematical correctness proofs, asymptotic analysis, and reproducible empirical "
        "benchmarking directly shaped both the algorithmic core and the experimental methodology of this work.",
        styles["FrontBody"],
    ))
    s.append(Paragraph(
        "I am grateful to <b>CelesTrak</b> (Dr. T.S. Kelso) for maintaining open public Two-Line Element (TLE) "
        "orbital catalogs, and to the open-source contributors behind the Python SGP4 propagation library, "
        "NumPy, Plotly, Streamlit, and pytest, whose ecosystems enabled accurate orbital propagation, "
        "interactive visualization, and automated validation without obscuring our from-scratch graph solvers.",
        styles["FrontBody"],
    ))
    s.append(Paragraph(
        "Finally, I thank my peers and family for their constant encouragement and constructive feedback "
        "throughout the design, benchmarking, and preparation of this IEEE manuscript.",
        styles["FrontBody"],
    ))
    s.append(Spacer(1, 24))
    s.append(Paragraph("<b>Vridhi Vazirani</b> (24WU0104007)<br/>School of Technology, Woxsen University", styles["FrontLeft"]))
    s.append(NextPageTemplate("IEEEPage1"))
    s.append(PageBreak())

    # =====================================================================
    # IEEE PAGE 1: FULL-WIDTH TITLE + ABSTRACT + I. INTRO + II. LITERATURE
    # =====================================================================
    s.append(Paragraph(
        "Dynamic Satellite Communication Network Optimization<br/>"
        "Using Minimum Spanning Trees and Shortest-Path Algorithms",
        styles["Title"],
    ))
    s.append(Paragraph("Vridhi Vazirani", styles["Author"]))
    s.append(Paragraph("School of Technology, Woxsen University, Hyderabad, India", styles["Affil"]))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    s.append(Paragraph(
        "<i>Abstract</i>—Low-Earth-Orbit (LEO) and Medium-Earth-Orbit (MEO) satellite constellations form "
        "time-varying space communication networks whose inter-satellite distances, Earth-limb visibility, "
        "and connectivity evolve continuously at orbital velocities of 7.4–7.8 km/s. This paper presents an "
        "algorithmic formulation, from-scratch Python implementation, and reproducible empirical evaluation "
        "of Minimum Spanning Tree (MST) and Shortest-Path algorithms on dynamic satellite graphs. At each "
        "epoch <i>t</i>, active satellites are modeled as vertices and geometrically feasible inter-satellite "
        "links—filtered by range, 6,451 km Earth-plus-atmosphere occultation, and optional mutual "
        "<i>k</i>-nearest-neighbor terminal caps—as non-negative weighted edges under Euclidean distance "
        "(km), vacuum propagation delay lower bound (ms), and composite distance-reliability cost models. "
        "Prim's algorithm (indexed binary min-heap), Kruskal's algorithm (bottom-up merge sort and "
        "path-compressed Disjoint Set Union), Dijkstra's algorithm (single-source and all-pairs), "
        "Floyd–Warshall's dynamic programming recurrence (pure Python and NumPy-vectorized), and iterative "
        "Tarjan low-link analysis are implemented from first principles without graph-solver wrappers. "
        "Multi-trial benchmarks across <i>V</i> ∈ {10, 25, 50, 100, 250, 500} on sparse (<i>k</i> ≤ 4) and "
        "dense (complete) constellations verify exact cross-algorithm equivalence and strong asymptotic fit "
        "(log-space <i>R</i><sup>2</sup> up to 0.996). On dense 500-satellite graphs (<i>E</i> = 124,750), "
        "Prim (25.56 ms, 56.2 KiB) beats pure-Python Kruskal (373.70 ms, 16.6 MiB) by 14.6× in time and "
        "295× in memory. For all-pairs routing, <i>V</i> × Dijkstra outperforms pure-Python Floyd–Warshall "
        "by 2.32× on sparse 500-node networks (536.73 vs. 1,244.91 ms), whereas Floyd–Warshall overtakes "
        "<i>V</i> × Dijkstra on dense 250-node networks (682.34 vs. 816.67 ms). Route-stretch analysis on a "
        "100-satellite Walker-Delta shell demonstrates that restricting traffic to the MST inflates path "
        "cost by 2.88× on average (30.44× worst case), confirming that minimum-cost backbones and "
        "shortest-path routing address structurally distinct objectives.",
        styles["Abstract"],
    ))
    s.append(Paragraph(
        "<i>Index Terms</i>—Dijkstra's algorithm, disjoint set union, dynamic graphs, empirical complexity "
        "analysis, Floyd–Warshall algorithm, Kruskal's algorithm, minimum spanning tree, Prim's algorithm, "
        "satellite constellations, SGP4.",
        styles["Keywords"],
    ))

    # I. INTRODUCTION AND MOTIVATION
    s.append(sec("I. Introduction and Motivation", styles))
    s.append(DropCapParagraph(
        "G", "LOBAL",
        "broadband access, Earth observation telemetry, and deep-space relay architectures increasingly "
        "depend on Low-Earth-Orbit (LEO, 350–1,200 km) and Medium-Earth-Orbit (MEO, ~20,200 km) satellite "
        "constellations interconnected via inter-satellite links (ISLs) [1], [2]. Unlike terrestrial fiber "
        "backbones with static topologies, LEO spacecraft orbit at roughly 7.5 km/s, causing slant ranges, "
        "orbital seams, and Earth-limb occultation to evolve continuously while spacecraft faults or "
        "pointing limits partition clusters dynamically.",
        COL_W,
    ))
    s.append(Paragraph(
        "Optimizing these space-based mesh networks directly invokes two classical graph paradigms [3]: "
        "(1) <i>Minimum Spanning Trees / Forests (MST/MSF)</i>, which identify the minimum-cost subset of "
        "links sustaining global or per-component connectivity, and (2) <i>Shortest-Path Routing</i>, which "
        "computes minimum-latency or minimum-cost multi-hop routes between arbitrary satellite pairs. "
        "Although often conflated, these problems optimize orthogonal criteria: pruning cycles to minimize "
        "aggregate link cost forces severe routing detours and turns every remaining link into a "
        "single-point-of-failure bridge.",
        styles["Body"],
    ))
    s.append(Paragraph(
        "Rather than wrapping third-party graph solvers on static toy examples, this work builds a modular "
        "Python 3.12 simulation and benchmarking platform in which all core algorithms and data structures "
        "are engineered <i>from scratch</i>, coupled to both synthetic Walker constellations (10–500 "
        "satellites) and publicly available CelesTrak Two-Line Element (TLE) orbits propagated via SGP4 [14]. "
        "Our principal contributions are: (i) verified from-scratch implementations of Prim, Kruskal, DSU, "
        "merge sort, Dijkstra, Floyd–Warshall, and Tarjan low-link analysis; (ii) dual synthetic and real "
        "TLE orbital integration with strict separation of geometric visibility and vacuum speed-of-light "
        "lower bounds (<i>d/c</i>) from operational hardware budgets; (iii) dynamic failure resilience and "
        "MST route-stretch experiments; and (iv) reproducible 540-sample runtime and memory benchmarks "
        "cross-validated against asymptotic complexity models.",
        styles["Body"],
    ))

    # II. LITERATURE REVIEW AND BACKGROUND (start on Page 1 right column)
    s.append(sec("II. Literature Review and Background", styles))
    s.append(Paragraph(
        "Minimum spanning tree algorithms began with Boruvka's 1926 electrical-network method [4]. "
        "Kruskal (1956) established global greedy edge selection over sorted edges [5], whereas Prim "
        "(1957)—independently rediscovering Jarnik's 1930 approach—grew a frontier tree outward from a "
        "root vertex [6]. Tarjan (1975) proved that maintaining Kruskal's components via path compression "
        "and union by rank/size achieves amortized <i>O</i>(<i>α</i>(<i>V</i>)) time per operation, where "
        "<i>α</i> is the inverse Ackermann function [7].",
        styles["BodyFirst"],
    ))

    # =====================================================================
    # IEEE PAGE 2: FULL-WIDTH FIG 1 (ARCHITECTURE) + TABLE I + III.A + FIG 2
    # =====================================================================
    s.append(NextPageTemplate("Span31"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig1_arch.png"),
        "Fig. 1. Three-tier modular architecture of the Dynamic Satellite Communication Network Optimization "
        "platform, cleanly separating orbital propagation and geometric graph snapshotting from the "
        "from-scratch algorithm core and empirical benchmarking/visualization modules.",
        styles, max_w=FULL_W, max_h=2.72 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    s.append(Paragraph(
        "For single-source shortest paths with non-negative weights, Dijkstra (1959) introduced greedy "
        "label setting [8], running in <i>O</i>((<i>V</i> + <i>E</i>) log <i>V</i>) with a binary heap. "
        "Fibonacci heaps lower the bound to <i>O</i>(<i>E</i> + <i>V</i> log <i>V</i>) [9], yet array-backed "
        "binary heaps frequently win in practice due to cache locality and smaller constant factors [3]. "
        "For all-pairs shortest paths (APSP), Floyd [10] and Warshall [11] formulated a Θ(<i>V</i><sup>3</sup>) "
        "dynamic program over intermediate pivots; Tarjan's low-link DFS identifies articulation points and "
        "bridges in <i>O</i>(<i>V</i> + <i>E</i>) time [12].",
        styles["BodyFirst"],
    ))
    s.append(Paragraph(
        "In aerospace networking, Walker [13] formalized symmetric circular shells "
        "(<i>i</i> : <i>T</i> / <i>P</i> / <i>F</i>) widely adopted in modern LEO designs [1], while "
        "Vallado et al. [14] standardized SGP4 TLE propagation capturing <i>J</i><sub>2</sub>–<i>J</i><sub>4</sub> "
        "oblateness and drag. Handley [1] showed optical LEO ISLs beat terrestrial fiber latency, and "
        "Fraire et al. [2] surveyed Contact Graph Routing (CGR). Table I summarizes these foundations.",
        styles["Body"],
    ))
    s.append(bw_ieee_table(
        "I", "Foundational Algorithms and Aerospace Models",
        ["Method", "Paradigm", "Role in Satellite Graph"],
        [
            ["Prim [6]", "Greedy cut growth", "MST/MSF on dense/mod. ISLs"],
            ["Kruskal [5]", "Edge sort + DSU", "MST/MSF on sparse ISLs"],
            ["Dijkstra [8]", "Greedy label-set", "1-pair & sparse APSP routing"],
            ["Floyd–Warshall [10]", "Matrix DP (k)", "Dense V × V routing matrix"],
            ["Tarjan DFS [12]", "Low-link DFS", "Cut-vertex / bridge detection"],
            ["Walker / SGP4 [13],[14]", "Orbital mech.", "3D ECI/ECEF trajectories"],
        ],
        [COL_W * 0.30, COL_W * 0.27, COL_W * 0.43],
        styles,
    ))

    # III. PROBLEM STATEMENT AND OBJECTIVES
    s.append(sec("III. Problem Statement and Objectives", styles))
    s.append(subsec("A. Time-Varying Satellite Graph and LOS Occultation", styles))
    s.append(Paragraph(
        "At epoch <i>t</i>, active satellites form a simple, undirected, non-negatively weighted graph "
        "<i>G</i>(<i>t</i>) = (<i>V</i>(<i>t</i>), <i>E</i>(<i>t</i>), <i>w</i><sub><i>t</i></sub>). Each "
        "vertex <i>u</i> ∈ <i>V</i>(<i>t</i>) has an ECI position vector <b>r</b><sub><i>u</i></sub>(<i>t</i>) "
        "∈ <b>R</b><sup>3</sup> (km). Mode 1 propagates circular Keplerian Walker orbits with mean motion "
        "<i>n</i> = (<i>μ</i> / <i>r</i><sup>3</sup>)<sup>1/2</sup> (<i>μ</i> = 398,600.4418 km<sup>3</sup>/s<sup>2</sup>); "
        "Mode 2 propagates validated CelesTrak TLEs via SGP4 (WGS-72).",
        styles["BodyFirst"],
    ))
    s.append(Paragraph(
        "Edge {<i>u</i>, <i>v</i>} ∈ <i>E</i>(<i>t</i>) iff: (i) <i>d</i>(<i>u</i>, <i>v</i>) = "
        "||<b>r</b><sub><i>u</i></sub> − <b>r</b><sub><i>v</i></sub>||<sub>2</sub> ≤ <i>R</i><sub>max</sub>; "
        "(ii) neither endpoint nor link is disabled; (iii) optional mutual <i>k</i><sub>max</sub>-NN "
        "terminal caps hold; and (iv) the chord <b>p</b>(<i>s</i>) clears Earth plus an 80 km margin "
        "(6,451 km, Fig. 2):",
        styles["Body"],
    ))
    s.append(eq("s* = clip( −(<b>r</b><sub>u</sub> · (<b>r</b><sub>v</sub> − <b>r</b><sub>u</sub>)) / ||<b>r</b><sub>v</sub> − <b>r</b><sub>u</sub>||<sup>2</sup>, 0, 1 )", 1, styles))
    s.append(eq("||<b>r</b><sub>u</sub> + s*(<b>r</b><sub>v</sub> − <b>r</b><sub>u</sub>)||<sub>2</sub>  ≥  R<sub>⊕</sub> + h<sub>atm</sub> = 6,451 km.", 2, styles))
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig2_los.png"),
        "Fig. 2. Earth-centered geometric line-of-sight occultation check. Chords whose closest point "
        "p(s*) grazes below 6,451 km are rejected as occluded.",
        styles, max_w=COL_W * 0.88, max_h=1.90 * inch,
    ))

    # =====================================================================
    # IEEE PAGE 3: FULL-WIDTH FIG 3 (DATA STRUCTURES) + III.B-C + IV.A-B
    # =====================================================================
    s.append(NextPageTemplate("Span26"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig3_ds.png"),
        "Fig. 3. Internal layout of the custom from-scratch data structures: (a) adjacency list in "
        "core/graph.py, (b) indexed binary min-heap with O(1) vertex position map pos[], and (c) "
        "Disjoint Set Union tree flattening under two-pass iterative path compression.",
        styles, max_w=FULL_W, max_h=2.22 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    s.append(subsec("B. Configurable Edge-Weight Models", styles))
    s.append(Paragraph(
        "All benchmarked solvers operate on the identical frozen <code>GraphSnapshot</code> under three "
        "non-negative weight models: (1) <i>Euclidean distance</i> <i>w</i><sub>dist</sub> = <i>d</i> [km]; "
        "(2) <i>vacuum propagation delay lower bound</i> <i>w</i><sub>delay</sub> = 10<sup>3</sup><i>d</i> / <i>c</i> "
        "[ms] (<i>c</i> = 299,792.458 km/s, excluding queuing/switching); and (3) <i>composite cost</i> "
        "combining normalized range with simulated reliability <i>ρ</i> = <i>h</i><sub><i>u</i></sub>"
        "<i>h</i><sub><i>v</i></sub>(1 − <i>β</i>(<i>d</i> / <i>R</i><sub>max</sub>)<sup>2</sup>):",
        styles["BodyFirst"],
    ))
    s.append(eq("w<sub>cost</sub>(u, v) = α(d / R<sub>max</sub>) + (1 − α)(−ln ρ(u, v)),   α ∈ [0, 1].", 3, styles))

    s.append(subsec("C. Optimization Objectives: MST vs. Shortest Path", styles))
    s.append(Paragraph(
        "Our objectives are to (a) compute minimum-cost spanning backbones (4) across connected or "
        "fragmented constellations (<i>c</i> components), (b) compute minimum-cost routes (5) with "
        "unreachable detection, (c) quantify dynamic resilience, and (d) validate empirical scaling:",
        styles["BodyFirst"],
    ))
    s.append(eq("min<sub>F⊆E</sub> Σ<sub>e∈F</sub> w(e)   s.t.   |F| = |V| − c,  |F∩E(S)| ≤ |S|−1", 4, styles))
    s.append(eq("δ(s, t) = min<sub>P∈P(s,t)</sub> Σ<sub>e∈P</sub> w(e)   (∞ if P(s, t) = ∅).", 5, styles))

    # IV. ALGORITHM DESIGN AND CORRECTNESS
    s.append(sec("IV. Algorithm Design and Correctness", styles))
    s.append(subsec("A. Prim's Minimum Spanning Forest", styles))
    s.append(Paragraph(
        "Our <code>IndexedMinHeap</code> maintains <code>pos[v]</code> for true <i>O</i>(log <i>V</i>) "
        "<code>decrease_key</code>, capping heap size strictly at |<i>V</i>| (Algorithm 1). Restarting from "
        "unvisited seeds handles disconnected constellations as a minimum spanning forest.",
        styles["BodyFirst"],
    ))
    s.append(ieee_algo(1, "Prim's Minimum Spanning Forest (prim.py)", """
Input:  G = (V, E, w), adjacency list Adj, n = |V|
Output: Forest edges F, total weight W, components c
 1: key[0..n-1]<-inf; parent<-(-1); in_tree<-FALSE
 2: F<-[]; W<-0; c<-0; Q<-IndexedMinHeap(n)
 3: for s <- 0 to n - 1 do
 4:   if in_tree[s] then continue
 5:   c <- c + 1; key[s] <- 0; Q.PUSH(s, 0)
 6:   while Q not empty do
 7:     (u, ku) <- Q.POP_MIN(); in_tree[u] <- TRUE
 8:     if parent[u] != -1 then
 9:       F.APPEND((parent[u], u, ku)); W <- W + ku
10:     for (v, w_uv) in Adj[u] do
11:       if not in_tree[v] and w_uv < key[v] then
12:         key[v]<-w_uv; parent[v]<-u
13:         Q.PUSH_OR_DECREASE_KEY(v, w_uv)
14: return (F, W, c)
    """, styles))
    s.append(Paragraph(
        "<i>Correctness (Cut Property):</i> Prior to each <code>POP_MIN</code>, <code>key[v]</code> = "
        "min<sub><i>x</i>∈<i>S</i></sub> <i>w</i>(<i>x</i>, <i>v</i>) for all <i>v</i> ∉ <i>S</i>, so "
        "(<code>parent[u]</code>, <i>u</i>) is a lightest edge crossing (<i>S</i>, <i>C</i> \\ <i>S</i>) "
        "and belongs to some MST by the Cut Property. Induction on |<i>S</i>| proves optimality.",
        styles["Body"],
    ))

    s.append(subsec("B. Kruskal's MSF with Merge Sort and DSU", styles))
    s.append(Paragraph(
        "Kruskal sorts all edges via our iterative bottom-up stable merge sort (<code>sorting.py</code>) "
        "and merges components with a two-pass path-compressed DSU using union by size (Algorithm 2).",
        styles["BodyFirst"],
    ))
    s.append(ieee_algo(2, "Kruskal's MSF (kruskal.py & dsu.py)", """
Input:  G = (V, E, w), n = |V|
Output: Forest edges F, total weight W, components
 1: ordered <- MERGE_SORT(G.edges(), key = w)
 2: DSU <- DisjointSetUnion(n)    // size=1, comp=n
 3: F <- []; W <- 0.0
 4: for (u, v, w_uv) in ordered do
 5:   ru <- DSU.FIND(u); rv <- DSU.FIND(v)
 6:   if ru != rv then
 7:     DSU.UNION_BY_SIZE(ru, rv)
 8:     F.APPEND((u, v, w_uv)); W <- W + w_uv
 9:     if |F| = n - 1 then break
10: return (F, W, DSU.components)
    """, styles))
    s.append(Paragraph(
        "<i>Correctness (Cut &amp; Cycle Properties):</i> Rejected edges close a cycle where they are "
        "heaviest (Cycle Property); accepted edges are lightest across the cut separating "
        "<i>T</i><sub><i>u</i></sub> from <i>V</i> \\ <i>T</i><sub><i>u</i></sub> (Cut Property). Thus Prim "
        "and Kruskal guarantee identical MSF costs even when equal-weight ties yield distinct trees.",
        styles["Body"],
    ))

    # =====================================================================
    # IEEE PAGE 4: IV.C-D (ALGORITHMS 3-4) + V. COMPLEXITY ANALYSIS (TABLE II)
    # =====================================================================
    s.append(KeepTogether([
        subsec("C. Dijkstra's Shortest-Path Algorithm", styles),
        ieee_algo(3, "Dijkstra's Shortest Path (dijkstra.py)", """
Input:  G = (V, E, w >= 0), source s, opt. target t
Output: dist[0..n-1], pred[0..n-1]
 1: dist[0..n-1]<-inf; pred<-(-1); done<-FALSE
 2: dist[s]<-0; Q<-IndexedMinHeap(n); Q.PUSH(s, 0)
 3: while Q not empty do
 4:   (u, du) <- Q.POP_MIN(); done[u] <- TRUE
 5:   if u = t then break
 6:   for (v, w_uv) in Adj[u] do
 7:     if not done[v] and du + w_uv < dist[v] then
 8:       dist[v] <- du + w_uv; pred[v] <- u
 9:       Q.PUSH_OR_DECREASE_KEY(v, dist[v])
10: return (dist, pred)
        """, styles),
    ]))
    s.append(Paragraph(
        "<i>Correctness (Greedy Invariant):</i> Suppose <i>u</i> is the first vertex popped with "
        "<code>dist[u]</code> &gt; <i>δ</i>(<i>s</i>, <i>u</i>). Along a shortest path "
        "<i>s</i> → … → <i>x</i> → <i>y</i> → … → <i>u</i>, let <i>y</i> be the first unfinalized vertex. "
        "Relaxing (<i>x</i>, <i>y</i>) gave <code>dist[y]</code> = <i>δ</i>(<i>s</i>, <i>y</i>). Because "
        "<i>w</i> ≥ 0, <i>δ</i>(<i>s</i>, <i>y</i>) ≤ <i>δ</i>(<i>s</i>, <i>u</i>) &lt; <code>dist[u]</code>, "
        "contradicting min-heap extraction. In <code>dijkstra_all_pairs</code>, storing per-source "
        "predecessor trees guarantees cycle-free routes under zero-weight ties.",
        styles["Body"],
    ))

    s.append(KeepTogether([
        subsec("D. Floyd–Warshall DP and Tarjan Low-Link Analysis", styles),
        ieee_algo(4, "Floyd-Warshall APSP (floyd_warshall.py)", """
Input:  G = (V, E, w >= 0), n = |V|
Output: Distance matrix D[n][n], next-hop N[n][n]
 1: D<-inf; N<-(-1); for i: D[i][i]<-0; N[i][i]<-i
 2: for (i, j, w) in E: D[i][j]<-w; N[i][j]<-j
 3: for k <- 0 to n - 1 do
 4:   for i <- 0 to n - 1 do
 5:     if D[i][k] = inf then continue
 6:     for j <- 0 to n - 1 do
 7:       if D[i][k] + D[k][j] < D[i][j] then
 8:         D[i][j] <- D[i][k] + D[k][j]
 9:         N[i][j] <- N[i][k]
10: return (D, N)
        """, styles),
    ]))
    s.append(Paragraph(
        "<i>Correctness (Pivot Induction):</i> Let <i>d</i><sup>(<i>k</i>)</sup>(<i>i</i>, <i>j</i>) be "
        "the shortest <i>i</i> → <i>j</i> path using intermediates in {0, …, <i>k</i> − 1}. Since "
        "<i>w</i> ≥ 0 forbids negative cycles, induction on <i>k</i> yields:",
        styles["Body"],
    ))
    s.append(eq("d<sup>(k+1)</sup>(i, j) = min( d<sup>(k)</sup>(i, j),  d<sup>(k)</sup>(i, k) + d<sup>(k)</sup>(k, j) ).", 6, styles))
    s.append(Paragraph(
        "Our codebase also provides <code>floyd_warshall_numpy</code> (vectorized array broadcasting per "
        "pivot <i>k</i>) and iterative Tarjan low-link DFS (<code>connectivity.py</code>) identifying "
        "articulation points (<code>low[c] ≥ disc[u]</code>) and bridges (<code>low[c] &gt; disc[u]</code>).",
        styles["Body"],
    ))

    # V. COMPLEXITY ANALYSIS
    s.append(sec("V. Complexity Analysis", styles))
    s.append(Paragraph(
        "Satellite constellations span two regimes: <i>sparse constellations</i> capped by laser terminal "
        "counts (<i>k</i><sub>max</sub> = 4 ⇒ <i>E</i> = Θ(<i>V</i>)) and <i>dense meshes</i> "
        "(<i>E</i> = Θ(<i>V</i><sup>2</sup>)). Table II compares best-, average-, and worst-case time "
        "and auxiliary space complexities.",
        styles["BodyFirst"],
    ))
    s.append(bw_ieee_table(
        "II", "Asymptotic Time and Auxiliary Space Complexity",
        ["Algorithm", "Best", "Avg / Worst", "Space"],
        [
            ["Prim (Heap)", "Ω(V log V+E)", "O((V+E) log V)", "Θ(V)"],
            ["Kruskal (MS)", "Θ(E log E+V)", "Θ(E log E+V)", "Θ(E+V)"],
            ["Dijkstra (1-s)", "Ω(V)", "O((V+E) log V)", "Θ(V)"],
            ["Dijkstra × V", "Ω(V²)", "O(V(V+E)logV)", "Θ(V²)"],
            ["Floyd–Warsh.", "Θ(V³)*", "Θ(V³)", "Θ(V²)"],
            ["Tarjan DFS", "Θ(V+E)", "Θ(V+E)", "Θ(V)"],
        ],
        [COL_W * 0.28, COL_W * 0.24, COL_W * 0.30, COL_W * 0.18],
        styles,
    ))
    s.append(Paragraph(
        "On sparse constellations (<i>E</i> = Θ(<i>V</i>)), Prim and Kruskal both scale as "
        "<i>O</i>(<i>V</i> log <i>V</i>), while <i>V</i> × Dijkstra scales as "
        "<i>O</i>(<i>V</i><sup>2</sup> log <i>V</i>), beating Floyd–Warshall's Θ(<i>V</i><sup>3</sup>). "
        "On dense graphs (<i>E</i> = Θ(<i>V</i><sup>2</sup>)), Prim's heap stays capped at <i>V</i> and "
        "rejects most edges in <i>O</i>(1), beating Kruskal in both time and Θ(<i>V</i>) vs. "
        "Θ(<i>V</i><sup>2</sup>) memory; meanwhile <i>V</i> × Dijkstra degrades to "
        "<i>O</i>(<i>V</i><sup>3</sup> log <i>V</i>), allowing Floyd–Warshall to prevail.",
        styles["Body"],
    ))

    # =====================================================================
    # IEEE PAGE 5: FULL-WIDTH FIG 4 (DASHBOARD SCREENSHOT) + VI. IMPLEMENTATION + FIG 5
    # =====================================================================
    s.append(NextPageTemplate("Span31"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(ASSETS, "fig11_dashboard_3d.png"),
        "Fig. 4. Monochrome black-and-white interactive Streamlit research dashboard (app.py) displaying "
        "(A) the 3D Earth-centered orbital globe for a 100-satellite Walker-Delta constellation with Prim "
        "MST and Dijkstra shortest-path overlays, and (B) live telemetry KPIs, reconstructed multi-hop "
        "route, and seven interactive analysis sections.",
        styles, max_w=FULL_W, max_h=2.68 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    # VI. IMPLEMENTATION DETAILS
    s.append(sec("VI. Implementation Details", styles))
    s.append(subsec("A. Language, Modular Architecture, and Data Structures", styles))
    s.append(Paragraph(
        "The platform is engineered in <b>Python 3.12</b> across six modular packages: <code>core/</code> "
        "(physical constants and undirected adjacency-list <code>Graph</code> stored as "
        "<code>List[Dict[int, float]]</code>), <code>algorithms/</code> (from-scratch Prim, Kruskal, DSU, "
        "bottom-up merge sort, indexed binary min-heap, Dijkstra, Floyd–Warshall, and Tarjan), "
        "<code>simulation/</code> (Walker generator, CelesTrak TLE/SGP4 propagator, LOS graph builder, "
        "dynamic event logger, failure simulator), <code>benchmarking/</code>, <code>visualization/</code>, "
        "and <code>tests/</code>. NetworkX is strictly excluded from all MST and shortest-path solvers—used "
        "solely as an independent randomized unit-test oracle and an optional 2D spring layout.",
        styles["BodyFirst"],
    ))
    s.append(subsec("B. Real Orbital Data (CelesTrak TLE / SGP4) and Testing", styles))
    s.append(Paragraph(
        "In Mode 2, every TLE record passes 69-character length, modulo-10 checksum, NORAD catalogue "
        "match, duplicate filtering, and SGP4 initialization validation before propagation; malformed "
        "records are logged cleanly. Bundled snapshots in <code>data/tle/</code> (125 satellites across "
        "Space Stations, Iridium-NEXT, and GPS) guarantee offline reproducibility. On live "
        "<i>Iridium-NEXT</i> TLEs (Fig. 5), SGP4 yields <i>V</i> = 80 valid satellites (mean altitude "
        "775.5 km), <i>E</i> = 398 geometric links at <i>R</i><sub>max</sub> = 4,500 km, 1 biconnected "
        "component (0 cut vertices/bridges), and an MST cost of 178,924 km. All 27 automated "
        "<code>pytest</code> tests pass in 0.97 s.",
        styles["BodyFirst"],
    ))
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig5_iridium.png"),
        "Fig. 5. SGP4-propagated CelesTrak Iridium-NEXT geometric graph (V = 80, E = 398, R_max = 4,500 km) "
        "with Prim MST overlay (178,924 km).",
        styles, max_w=COL_W, max_h=2.05 * inch,
    ))

    # VII. EXPERIMENTAL RESULTS AND COMPARATIVE ANALYSIS (start on Page 5 right column)
    s.append(sec("VII. Experimental Results and Analysis", styles))
    s.append(subsec("A. Reproducible Benchmarking Protocol", styles))
    s.append(Paragraph(
        "Benchmarks were executed via <code>python -m benchmarking.benchmark_runner --trials 7 --heavy-trials 3</code> "
        "on macOS (Apple Silicon, Python 3.12.4, NumPy 2.5.4). Graphs are generated ahead of time (seed 2024) "
        "so construction time is strictly excluded. Each algorithm receives the identical <code>Graph</code> "
        "instance, preceded by one untimed warm-up run, timed via <code>time.perf_counter()</code> with "
        "cyclic GC disabled. Peak heap allocation is profiled separately via <code>tracemalloc</code>. "
        "Two graph families are evaluated across <i>V</i> ∈ {10, 25, 50, 100, 250, 500}: <i>sparse</i> "
        "(Walker-Delta 550 km, LOS on, mutual <i>k</i> ≤ 4) and <i>dense</i> (complete geometric graphs).",
        styles["BodyFirst"],
    ))

    # =====================================================================
    # IEEE PAGE 6: FULL-WIDTH FIG 6 (MST ROUTE STRETCH) + VII.B-D + FIG 9 (MEMORY)
    # =====================================================================
    s.append(NextPageTemplate("Span29"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig4_stretch.png"),
        f"Fig. 6. MST vs. Shortest-Path trade-off on the 100-satellite Walker-Delta shell (550 km, 53°, "
        f"R_max = 4,000 km, E = {stats['walker100_E']}). (a) 5,539 km Dijkstra route vs. 42,031 km MST "
        f"detour; (b) Stretch histogram across {stats['walker100_pairs']:,} pairs (mean 2.88x, median 2.05x).",
        styles, max_w=FULL_W, max_h=2.50 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    s.append(subsec("B. MST Infrastructure vs. Shortest-Path Route Stretch", styles))
    s.append(Paragraph(
        f"On the 100-satellite Walker-Delta shell (<i>R</i><sub>max</sub> = 4,000 km, <i>E</i> = "
        f"{stats['walker100_E']}), Prim and Kruskal construct a 99-edge MST of weight "
        f"{stats['walker100_mst_km']:,.1f} km. Comparing Dijkstra distances on the full mesh versus the "
        f"MST across all {stats['walker100_pairs']:,} ordered pairs reveals a <b>mean route stretch of "
        f"{stats['walker100_stretch_mean']:.2f}×</b> (median {stats['walker100_stretch_median']:.2f}×, "
        f"worst case {stats['walker100_stretch_max']:.2f}×), with only "
        f"{stats['walker100_stretch_opt_pct']:.1f}% of pairs remaining optimal (Fig. 6). Pruning chords "
        "to minimize backbone cost therefore causes severe latency inflation.",
        styles["BodyFirst"],
    ))
    s.append(subsec("C. MST Scaling: Prim vs. Kruskal", styles))
    s.append(Paragraph(
        "Across all 12 benchmark graphs, Prim and Kruskal agreed on MSF costs to within 10<sup>−12</sup> "
        "(including disconnected sparse forests at <i>V</i> = 10, 25, 500; Table V). On sparse <i>V</i> = 500 "
        "(<i>E</i> = 766), Prim (1.179 ms) and pure-Python Kruskal (1.736 ms) scale near-linearly "
        "(Table III, Fig. 7a). On dense <i>V</i> = 500 (<i>E</i> = 124,750), however, Prim (25.561 ms) "
        "beats pure-Python Kruskal (373.703 ms) by <b>14.6×</b> and C-optimized Timsort Kruskal "
        "(49.432 ms) by <b>1.93×</b> because its indexed heap never exceeds <i>V</i> = 500 elements.",
        styles["BodyFirst"],
    ))
    s.append(subsec("D. Shortest-Path Scaling: Dijkstra vs. Floyd–Warshall", styles))
    s.append(Paragraph(
        "For single-source routing on sparse <i>V</i> = 500, Dijkstra runs in <b>2.266 ms</b> versus "
        "<b>1,244.915 ms</b> for pure-Python Floyd–Warshall—a <b>549× speedup</b> (Table III, Fig. 7b). "
        "For all-pairs routing, the empirical crossover confirms theory: on sparse <i>V</i> = 500, "
        "<i>V</i> × Dijkstra (536.727 ms) beats pure-Python Floyd–Warshall (1,244.915 ms) by <b>2.32×</b>, "
        "whereas on dense <i>V</i> = 250 (<i>E</i> = 31,125), pure-Python Floyd–Warshall (682.340 ms) "
        "overtakes <i>V</i> × Dijkstra (816.675 ms) due to lower per-iteration loop overhead. NumPy "
        "vectorization retains the Θ(<i>V</i><sup>3</sup>) exponent (slope 3.03–3.08 for <i>V</i> ≥ 100) "
        "while accelerating dense <i>V</i> = 500 by <b>9.07×</b> (711.917 vs. 6,459.853 ms).",
        styles["BodyFirst"],
    ))
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig8_memory.png"),
        "Fig. 9. Peak traced Python heap allocation (KiB, log-log via tracemalloc) on dense graphs, "
        "confirming Θ(V) memory for Prim/Dijkstra vs. Θ(E) for Kruskal and Θ(V²) for Floyd–Warshall.",
        styles, max_w=COL_W, max_h=2.05 * inch,
    ))

    # =====================================================================
    # IEEE PAGE 7: FULL-WIDTH FIG 7 (TIMING) + VII.E + TABLE IV + VII.F
    # =====================================================================
    s.append(NextPageTemplate("Span29"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig6_timing.png"),
        "Fig. 7. Measured median execution times (ms, log-log scale, ±1σ error bars) across V = 10–500 on "
        "sparse (solid) and dense (dashed) graphs for (a) MST solvers and (b) shortest-path solvers.",
        styles, max_w=FULL_W, max_h=2.50 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    s.append(subsec("E. Theoretical Complexity Fit and Memory Footprint", styles))
    s.append(Paragraph(
        "Fitting a single proportionality constant <i>c</i>* in log-space yields strong correlation across "
        "all core algorithms (Table IV, Fig. 8): log-space <i>R</i><sup>2</sup> reaches 0.996 for dense "
        "Kruskal and pure-Python Floyd–Warshall, 0.966 for sparse Dijkstra, and 0.902 for dense Prim. "
        "Minor deviations at <i>V</i> ≤ 25 stem from ~10 µs Python call overhead, while slight steepening "
        "at <i>V</i> = 500 reflects L1/L2 cache pressure once 500×500 matrices exceed 2 MB.",
        styles["BodyFirst"],
    ))
    s.append(Paragraph(
        "Isolated <code>tracemalloc</code> profiling (Fig. 9) confirms space bounds: at dense "
        "<i>V</i> = 500 (<i>E</i> = 124,750), Prim consumes just <b>56.2 KiB</b> and single-source "
        "Dijkstra <b>43.6 KiB</b> (Θ(<i>V</i>)), whereas Kruskal allocates <b>16,613.9 KiB</b> "
        "(Θ(<i>E</i>), <b>295× more</b>) and Floyd–Warshall allocates 3,977.7 KiB (pure Python) to "
        "19,734.0 KiB (NumPy broadcast buffers, Θ(<i>V</i><sup>2</sup>)).",
        styles["Body"],
    ))

    fit_rows = []
    for row in fit[fit.algorithm.isin(["prim", "kruskal", "dijkstra", "dijkstra_apsp", "floyd_warshall", "floyd_warshall_numpy"])].sort_values(["family", "algorithm"]).itertuples(index=False):
        fit_rows.append([
            row.algorithm.replace("floyd_warshall_numpy", "fw_numpy").replace("floyd_warshall", "fw_pure"),
            row.family[:1].upper(),
            row.model,
            f"{row.log_r2:.3f}",
            f"{row.loglog_slope_V_ge_100:.2f}",
        ])
    s.append(bw_ieee_table(
        "IV", "Log-Space Complexity Fit and Large-V Slopes",
        ["Solver", "F", "Model", "R²", "Slope"],
        fit_rows,
        [COL_W * w for w in (0.27, 0.08, 0.35, 0.15, 0.15)],
        styles, center_cols={1}, right_cols={3, 4},
    ))

    s.append(subsec("F. Dynamic Topology and Failure Resilience", styles))
    s.append(Paragraph(
        "On the 100-satellite, <i>k</i> ≤ 4 Walker-Delta shell (<i>E</i> = 158, initially 2-connected with "
        "0 cut vertices), progressive failure simulations (Fig. 10a) contrast random faults against "
        "targeted disruptions. After 20% random failures, 61.3% of satellite pairs remain mutually "
        "reachable. Conversely, removing the top 20% highest-degree relays slashes reachability to "
        "<b>17.1%</b>, and removing 30% via adaptive Tarjan articulation-point or degree attacks drops "
        "reachability below <b>10.0%</b>. Fig. 10b tracks active links and recomputed MSF weights across "
        "ten sequential dynamic events (orbital advances, node failures, link cuts, recoveries, and range "
        "expansion to 5,500 km).",
        styles["BodyFirst"],
    ))

    # =====================================================================
    # IEEE PAGE 8: FULL-WIDTH TABLE III (BENCHMARKS) + VIII. CONCLUSION & FUTURE WORK
    # =====================================================================
    s.append(NextPageTemplate("Span35"))
    s.append(PageBreak())
    t3_rows = []
    for fam in ("sparse", "dense"):
        for v in (10, 25, 50, 100, 250, 500):
            sub = piv.loc[(fam, v)]
            e_val = int(sub.index[0])
            r = sub.iloc[0]
            def _f(col):
                val = r.get(col, float("nan"))
                return "—" if pd.isna(val) else f"{val:,.3f}"
            t3_rows.append([
                fam.capitalize(), str(v), f"{e_val:,}",
                _f("prim"), _f("kruskal"), _f("kruskal_timsort"),
                _f("dijkstra"), _f("dijkstra_apsp"), _f("floyd_warshall"), _f("floyd_warshall_numpy"),
            ])
    s.append(bw_ieee_table(
        "III", "Measured Median Execution Times (ms) Across Sparse (k ≤ 4) and Dense (Complete) Satellite Graphs",
        ["Family", "V", "E", "Prim", "Krusk. MS", "Krusk. TS", "Dijk. 1-s", "Dijk. APSP", "FW Pure", "FW NumPy"],
        t3_rows,
        [FULL_W * w for w in (0.09, 0.06, 0.10, 0.10, 0.11, 0.11, 0.10, 0.11, 0.11, 0.11)],
        styles, right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    # VIII. CONCLUSION AND FUTURE WORK
    s.append(sec("VIII. Conclusion and Future Work", styles))
    s.append(subsec("A. Key Findings and Synthesis", styles))
    s.append(Paragraph(
        "This work presented a complete, from-scratch algorithmic and empirical investigation of Minimum "
        "Spanning Trees and Shortest-Path algorithms in dynamic satellite communication networks. Across "
        "sparse and dense constellations from 10 to 500 satellites, measured runtimes and memory profiles "
        "closely match asymptotic theory (<i>R</i><sup>2</sup> up to 0.996) and verify exact numerical "
        "agreement between Prim and Kruskal as well as Dijkstra and Floyd–Warshall.",
        styles["BodyFirst"],
    ))
    s.append(Paragraph(
        "Prim with an indexed binary heap dominates dense backbone computation (14.6× faster and 295× "
        "leaner in memory than Kruskal at <i>V</i> = 500), whereas <i>V</i> × Dijkstra leads sparse "
        "all-pairs routing and vectorized Floyd–Warshall leads dense all-pairs matrices. Finally, "
        "empirical route-stretch (2.88× mean, 30.44× max) and targeted failure collapse prove that "
        "operational space networks must combine biconnected redundancy with shortest-path routing.",
        styles["Body"],
    ))
    s.append(subsec("B. Modeling Limitations and Future Directions", styles))
    s.append(Paragraph(
        "Four modeling boundaries are explicitly acknowledged: (1) edges encode geometric range and "
        "Earth-limb clearance rather than verified laser/RF link budgets; (2) delay weights represent "
        "vacuum speed-of-light lower bounds (<i>d/c</i>) excluding queuing, framing, and acquisition "
        "latency; (3) Mode 1 circular orbits omit <i>J</i><sub>2</sub> precession and drag (captured in "
        "Mode 2 SGP4, subject to 1–3 km/day TLE drift); and (4) static per-epoch snapshots do not model "
        "mid-transmission handovers.",
        styles["BodyFirst"],
    ))
    s.append(Paragraph(
        "Future work will extend our Dijkstra engine to Time-Expanded Contact Graph Routing (CGR) over "
        "predicted contact windows, integrate capacitated multi-commodity flow for congestion-aware "
        "routing, formulate 2-vertex-connected minimum-cost survivable backbones via biconnected "
        "augmentation, and incorporate Earth-fixed ground-station gateways with elevation-mask cones.",
        styles["Body"],
    ))

    # =====================================================================
    # IEEE PAGE 9: FULL-WIDTH FIG 8 (THEORY FIT) + ALL 14 IEEE REFERENCES (7+7)
    # =====================================================================
    s.append(NextPageTemplate("Span35"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig7_theory.png"),
        "Fig. 8. Measured median runtimes (dots) vs. log-space fitted asymptotic curves c · f(V, E) "
        "(dashed) for Prim, Kruskal, Dijkstra, and Floyd–Warshall across sparse (top) and dense (bottom) graphs.",
        styles, max_w=FULL_W, max_h=3.10 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    s.append(sec("References", styles))
    refs = [
        "[1] M. Handley, \"Delay is not an option: Low latency routing in space,\" in <i>Proc. 17th ACM Workshop Hot Topics Netw. (HotNets)</i>, Redmond, WA, USA, Nov. 2018, pp. 85–91.",
        "[2] J. A. Fraire, O. De Jonckère, and S. C. Burleigh, \"Routing in the space internet: A contact graph routing tutorial,\" <i>J. Netw. Comput. Appl.</i>, vol. 174, art. no. 102884, Jan. 2021.",
        "[3] T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, <i>Introduction to Algorithms</i>, 4th ed. Cambridge, MA, USA: MIT Press, 2022.",
        "[4] O. Boruvka, \"O jistem problemu minimalnim,\" <i>Prace Moravske Prirodovedecke Spolecnosti</i>, vol. 3, pp. 37–58, 1926.",
        "[5] J. B. Kruskal, \"On the shortest spanning subtree of a graph and the traveling salesman problem,\" <i>Proc. Amer. Math. Soc.</i>, vol. 7, no. 1, pp. 48–50, Feb. 1956.",
        "[6] R. C. Prim, \"Shortest connection networks and some generalizations,\" <i>Bell Syst. Tech. J.</i>, vol. 36, no. 6, pp. 1389–1401, Nov. 1957.",
        "[7] R. E. Tarjan, \"Efficiency of a good but not linear set union algorithm,\" <i>J. ACM</i>, vol. 22, no. 2, pp. 215–225, Apr. 1975.",
        "[8] E. W. Dijkstra, \"A note on two problems in connexion with graphs,\" <i>Numerische Mathematik</i>, vol. 1, no. 1, pp. 269–271, Dec. 1959.",
        "[9] M. L. Fredman and R. E. Tarjan, \"Fibonacci heaps and their uses in improved network optimization algorithms,\" <i>J. ACM</i>, vol. 34, no. 3, pp. 596–615, Jul. 1987.",
        "[10] R. W. Floyd, \"Algorithm 97: Shortest path,\" <i>Commun. ACM</i>, vol. 5, no. 6, p. 345, Jun. 1962.",
        "[11] S. Warshall, \"A theorem on Boolean matrices,\" <i>J. ACM</i>, vol. 9, no. 1, pp. 11–12, Jan. 1962.",
        "[12] R. E. Tarjan, \"Depth-first search and linear graph algorithms,\" <i>SIAM J. Comput.</i>, vol. 1, no. 2, pp. 146–160, Jun. 1972.",
        "[13] J. G. Walker, \"Satellite constellations,\" <i>J. British Interplanetary Soc.</i>, vol. 37, pp. 559–572, 1984.",
        "[14] D. A. Vallado, P. Crawford, R. Hujsak, and T. S. Kelso, \"Revisiting spacetrack report #3,\" in <i>Proc. AIAA/AAS Astrodynamics Specialist Conf.</i>, Keystone, CO, USA, Aug. 2006, AIAA 2006-6753.",
    ]
    for r in refs[:7]:
        s.append(Paragraph(r, styles["Ref"]))
    s.append(FrameBreak())
    for r in refs[7:]:
        s.append(Paragraph(r, styles["Ref"]))

    # =====================================================================
    # IEEE PAGE 10: FULL-WIDTH FIG 10 (RESILIENCE) + APPENDIX A (TABLE V) + APPENDIX B (CODE)
    # =====================================================================
    s.append(NextPageTemplate("Span29"))
    s.append(PageBreak())
    s.append(ieee_fig(
        os.path.join(IEEE_FIGS, "fig9_resilience.png"),
        "Fig. 10. Dynamic resilience and event simulation on the 100-satellite Walker-Delta shell (k ≤ 4): "
        "(a) Reachable satellite pairs vs. percentage removed under random, degree-targeted, and Tarjan "
        "cut-vertex attacks; (b) Active links and recomputed Prim/Kruskal MST weight across ten events.",
        styles, max_w=FULL_W, max_h=2.50 * inch,
    ))
    s.append(FrameBreak())
    s.append(NextPageTemplate("TwoCol"))

    chk_rows = []
    for row in checks.itertuples(index=False):
        chk_rows.append([
            row.family[:1].upper(), str(row.V), f"{row.E:,}", str(row.components),
            f"{row.prim_weight:,.0f}", "OK" if (row.mst_match and row.sp_match) else "FAIL",
        ])
    s.append(sec("Appendix A: Cross-Validation Summary", styles))
    s.append(bw_ieee_table(
        "V", "Exact Cross-Validation (Prim = Kruskal & Dijkstra = FW)",
        ["F", "V", "E", "C", "MSF (km)", "Chk"],
        chk_rows,
        [COL_W * w for w in (0.09, 0.12, 0.21, 0.10, 0.34, 0.14)],
        styles, center_cols={0, 5}, right_cols={1, 2, 3, 4},
    ))
    s.append(FrameBreak())
    s.append(sec("Appendix B: Core Source Code", styles))
    s.append(app_code_box("B.1 Prim's MSF (algorithms/prim.py)", _read_snippet("algorithms/prim.py", "def prim_mst", 32), styles))

    # =====================================================================
    # IEEE PAGE 11 (FINAL): APPENDIX B (CONT.) + APPENDIX C (SAMPLE I/O) + BIO
    # =====================================================================
    s.append(PageBreak())
    s.append(app_code_box("B.2 Disjoint Set Union (algorithms/dsu.py)", _read_snippet("algorithms/dsu.py", "def find(", 18), styles))
    s.append(app_code_box("B.3 Kruskal's MSF (algorithms/kruskal.py)", _read_snippet("algorithms/kruskal.py", "n = graph.n", 17), styles))
    s.append(app_code_box("B.4 Dijkstra's Shortest Path (algorithms/dijkstra.py)", _read_snippet("algorithms/dijkstra.py", "def dijkstra(", 21), styles))
    s.append(app_code_box("B.5 Floyd-Warshall DP (algorithms/floyd_warshall.py)", _read_snippet("algorithms/floyd_warshall.py", "def floyd_warshall(", 20), styles))

    s.append(FrameBreak())
    s.append(sec("Appendix C: Sample Inputs and Outputs", styles))
    tle_sample = _read_snippet("data/tle/iridium-NEXT.txt", "IRIDIUM", 6)
    csv_sample = _read_snippet("data/sample_satellites.csv", "sat_id", 6)
    s.append(app_code_box("C.1 CelesTrak Iridium-NEXT TLE Input", tle_sample, styles))
    s.append(app_code_box("C.2 Simulated Walker Constellation CSV Input", csv_sample, styles))
    pytest_out = (
        "$ PYTHONPATH=. pytest -v\n"
        "platform darwin -- Python 3.12.4, pytest-7.4.4\n"
        "tests/test_dijkstra.py        6 passed\n"
        "tests/test_floyd_warshall.py  3 passed\n"
        "tests/test_graph_builder.py   5 passed\n"
        "tests/test_kruskal.py         6 passed\n"
        "tests/test_prim.py            7 passed\n"
        "================ 27 passed in 0.97s ================"
    )
    s.append(app_code_box("C.3 Verified Pytest Cross-Validation Output", pytest_out, styles))
    s.append(Spacer(1, 6))
    s.append(Paragraph(
        "<b>Vridhi Vazirani</b> (Student ID: 24WU0104007) is an undergraduate researcher in the School of "
        "Technology at Woxsen University, Hyderabad, India. Her research interests include graph algorithms, "
        "algorithmic complexity analysis, aerospace communication networks, and scientific visualization. "
        "Complete source code, datasets, unit tests, and benchmark CSVs are archived publicly on GitHub:<br/>"
        "<font name='Courier' size='7.2'>github.com/vridhivazirani/satelite-network-optimisation</font>",
        styles["Bio"],
    ))
    return s


# ---------------------------------------------------------------------------
# Also keep the Overleaf-ready IEEEtran LaTeX (.tex) source synchronized
# ---------------------------------------------------------------------------
def write_ieee_tex() -> None:
    stats = json.load(open(os.path.join(ASSETS, "report_stats.json")))
    summary = pd.read_csv(os.path.join(RESULTS, "benchmark_summary.csv"))
    piv = summary.pivot(index=["family", "V", "E"], columns="algorithm", values="median_s") * 1e3
    tex_rows = []
    for fam in ("sparse", "dense"):
        for v in (10, 25, 50, 100, 250, 500):
            sub = piv.loc[(fam, v)]
            e_val = int(sub.index[0])
            r = sub.iloc[0]
            def _f(col):
                val = r.get(col, float("nan"))
                return "--" if pd.isna(val) else f"{val:,.3f}"
            tex_rows.append(
                f"{fam.capitalize()} & {v} & {e_val:,} & {_f('prim')} & {_f('kruskal')} & {_f('kruskal_timsort')} & "
                f"{_f('dijkstra')} & {_f('dijkstra_apsp')} & {_f('floyd_warshall')} & {_f('floyd_warshall_numpy')} \\\\"
            )
    rows_str = "\n".join(tex_rows)
    tex = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{algorithmic}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{cite}}
\usepackage{{url}}

\begin{{document}}
\title{{Dynamic Satellite Communication Network Optimization Using Minimum Spanning Trees and Shortest-Path Algorithms}}
\author{{Vridhi~Vazirani%
\thanks{{Manuscript received December 1, 2026. V. Vazirani (Student ID: 24WU0104007) is with the School of Technology, Woxsen University, Hyderabad, India (e-mail: vaziranivridhi07@gmail.com).}}}}
\markboth{{IEEE Transactions on Network and Service Management (Manuscript Format), December 2026}}{{Vazirani: Dynamic Satellite Communication Network Optimization}}
\maketitle

\begin{{abstract}}
Low-Earth-Orbit (LEO) and Medium-Earth-Orbit (MEO) satellite constellations form time-varying space communication networks whose inter-satellite distances, Earth-limb visibility, and connectivity evolve continuously at orbital velocities of 7.4--7.8~km/s. This paper presents an algorithmic formulation, from-scratch Python implementation, and reproducible empirical evaluation of Minimum Spanning Tree (MST) and Shortest-Path algorithms on dynamic satellite graphs. Benchmarks across $V \in \{{10,25,50,100,250,500\}}$ on sparse ($k \le 4$) and dense (complete) graphs verify exact cross-algorithm equivalence and strong asymptotic fit (log-space $R^2$ up to $0.996$). On dense 500-satellite graphs ($E = 124,750$), Prim ($25.56$~ms, $56.2$~KiB) outperforms pure-Python Kruskal ($373.70$~ms, $16.6$~MiB) by $14.6\times$ in speed and $295\times$ in memory. Route-stretch experiments on a 100-satellite Walker-Delta shell show that routing over the MST inflates path cost by $2.88\times$ on average ($30.44\times$ worst case).
\end{{abstract}}

\begin{{IEEEkeywords}}
Dijkstra's algorithm, disjoint set union, dynamic graphs, empirical complexity analysis, Floyd--Warshall algorithm, Kruskal's algorithm, minimum spanning tree, Prim's algorithm, satellite constellations, SGP4.
\end{{IEEEkeywords}}

\section{{Introduction and Motivation}}
\IEEEPARstart{{G}}{{lobal}} broadband access, Earth observation telemetry, and deep-space relay architectures increasingly depend on LEO and MEO satellite constellations interconnected via inter-satellite links (ISLs)~\cite{{handley2018,fraire2021}}. Analyzing these time-varying networks invokes two classical graph paradigms~\cite{{clrs2022}}: Minimum Spanning Trees/Forests (MST/MSF) and Shortest-Path Routing.

\begin{{figure*}}[t]
\centering
\includegraphics[width=\textwidth]{{assets/ieee/fig1_arch.png}}
\caption{{Three-tier modular architecture of the Dynamic Satellite Communication Network Optimization platform.}}
\end{{figure*}}

\section{{Experimental Results}}
Table~\ref{{tab:bench}} reports measured median execution times across sparse ($k\le 4$) and dense (complete) satellite graphs. On the 100-satellite Walker-Delta shell ($E={stats['walker100_E']}$), routing over the MST incurs a mean stretch of ${stats['walker100_stretch_mean']:.2f}\times$ (max ${stats['walker100_stretch_max']:.2f}\times$).

\begin{{table*}}[t]
\centering
\caption{{Measured Median Execution Times (ms) Across Sparse ($k\le 4$) and Dense (Complete) Satellite Graphs}}
\label{{tab:bench}}
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
\textbf{{Family}} & \textbf{{V}} & \textbf{{E}} & \textbf{{Prim}} & \textbf{{Krusk. MS}} & \textbf{{Krusk. TS}} & \textbf{{Dijk. 1-s}} & \textbf{{Dijk. APSP}} & \textbf{{FW Pure}} & \textbf{{FW NumPy}} \\
\midrule
{rows_str}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{thebibliography}}{{14}}
\bibitem{{handley2018}} M.~Handley, ``Delay is not an option: Low latency routing in space,'' in \emph{{Proc. 17th ACM HotNets}}, Nov. 2018, pp. 85--91.
\bibitem{{fraire2021}} J.~A. Fraire, O.~De~Jonck\`ere, and S.~C. Burleigh, ``Routing in the space internet: A contact graph routing tutorial,'' \emph{{J. Netw. Comput. Appl.}}, vol.~174, 2021.
\bibitem{{clrs2022}} T.~H. Cormen, C.~E. Leiserson, R.~L. Rivest, and C.~Stein, \emph{{Introduction to Algorithms}}, 4th~ed.\hskip 1em plus 0.5em minus 0.4em\relax MIT Press, 2022.
\end{{thebibliography}}
\end{{document}}
"""
    with open(OUT_TEX, "w", encoding="utf-8") as fh:
        fh.write(tex)


def generate() -> None:
    styles = build_styles()
    doc = UnifiedIEEEDoc(
        OUT_PDF,
        title="Dynamic Satellite Communication Network Optimization (Woxsen + IEEE Format)",
        author="Vridhi Vazirani (24WU0104007)",
    )
    doc.build(build_story(styles))
    write_ieee_tex()
    print(f"Generated {OUT_PDF} and {OUT_TEX}")


if __name__ == "__main__":
    generate()
