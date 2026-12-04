"""Render docs/ieee_paper.tex to a two-column IEEE-style preview PDF.

This is a PREVIEW. The .tex file is the submission artifact; compile it with
pdflatex/Overleaf for the real thing. This renderer handles only the subset of
LaTeX the paper uses and spells math out in plain symbols, because reportlab's
built-in fonts have no math glyphs.
"""

from __future__ import annotations

import pathlib
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    KeepTogether,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEX = str(ROOT / "docs" / "ieee_paper.tex")
OUT = str(ROOT / "docs" / "reports" / "ieee-paper-preview.pdf")

# ---------------------------------------------------------------- styles
S = {}
S["title"] = ParagraphStyle("t", fontName="Times-Bold", fontSize=20, leading=23,
                            alignment=TA_CENTER, spaceAfter=10)
S["author"] = ParagraphStyle("a", fontName="Times-Roman", fontSize=10.5,
                             leading=13.5, alignment=TA_CENTER, spaceAfter=14)
S["abshead"] = ParagraphStyle("ah", fontName="Times-BoldItalic", fontSize=9,
                              leading=11)
S["abs"] = ParagraphStyle("ab", fontName="Times-Bold", fontSize=9, leading=10.8,
                          alignment=TA_JUSTIFY, spaceAfter=7)
S["h1"] = ParagraphStyle("h1", fontName="Times-Roman", fontSize=10, leading=12,
                         alignment=TA_CENTER, spaceBefore=11, spaceAfter=4)
S["h2"] = ParagraphStyle("h2", fontName="Times-Italic", fontSize=10, leading=12,
                         spaceBefore=7, spaceAfter=3)
S["body"] = ParagraphStyle("b", fontName="Times-Roman", fontSize=9.5,
                           leading=11.4, alignment=TA_JUSTIFY, firstLineIndent=11,
                           spaceAfter=0)
S["body0"] = ParagraphStyle("b0", parent=S["body"], firstLineIndent=0)
S["item"] = ParagraphStyle("it", parent=S["body"], firstLineIndent=0,
                           leftIndent=13, bulletIndent=2, spaceAfter=2.5)
S["eq"] = ParagraphStyle("eq", fontName="Times-Italic", fontSize=9.5, leading=12,
                         alignment=TA_CENTER, spaceBefore=4, spaceAfter=4)
S["cap"] = ParagraphStyle("cap", fontName="Times-Roman", fontSize=8, leading=9.6,
                          alignment=TA_JUSTIFY, spaceAfter=4)
S["cell"] = ParagraphStyle("c", fontName="Times-Roman", fontSize=7.8, leading=9.4)
S["cellb"] = ParagraphStyle("cb", parent=S["cell"], fontName="Times-Bold")
S["ref"] = ParagraphStyle("r", fontName="Times-Roman", fontSize=7.8, leading=9.3,
                          alignment=TA_JUSTIFY, leftIndent=13, firstLineIndent=-13,
                          spaceAfter=2)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII", "XIII", "XIV", "XV"]

# ---------------------------------------------------------------- inline
SYMBOLS = [
    (r"\\mathcal\{S\}", "S"), (r"\\mathcal\{L\}", "L"),
    (r"\\mathcal\{E\}", "E*"), (r"\\mathcal\{D\}_\{\\mathrm\{val\}\}", "D_val"),
    (r"\\bar\{p\}", "p-bar"), (r"\\hat\{y\}", "y-hat"),
    (r"\\mathbf\{1\}", "1"), (r"\\mathrm\{MI\}", "MI"),
    (r"\\mathrm\{BCE\}", "BCE"), (r"\\mathrm\{CP\}", "CP"),
    (r"\\mathrm\{mc\}", "mc"), (r"\\mathrm\{hi\}", "hi"),
    (r"\\mathrm\{lo\}", "lo"), (r"\\mathrm\{min\}", "min"),
    (r"\\mathrm\{val\}", "val"), (r"\\mathrm\{route\}", "route"),
    (r"\\textstyle", ""), (r"\\big[gl]?", ""), (r"\\!", ""),
    (r"\\quad", "   "), (r"\\;", " "), (r"\\,", " "),
    (r"\\rho\^\\star", "rho*"), (r"\\rho", "rho"),
    (r"\\tau", "tau"), (r"\\theta", "theta"), (r"\\sigma", "sigma"),
    (r"\\alpha", "alpha"), (r"\\delta", "delta"), (r"\\kappa", "kappa"),
    (r"\\Phi", "PHI"), (r"\\Lambda", "L"),
    (r"\\ge", ">="), (r"\\le", "<="), (r"\\neq", "!="),
    (r"\\in", " in "), (r"\\emptyset", "empty set"),
    (r"\\sum_i", "sum_i"), (r"\\sum_t", "sum_t"), (r"\\sum", "sum"),
    (r"\\max", "max"), (r"\\min", "min"), (r"\\log", "log"),
    (r"\\times", "x"), (r"\\cdot", "."), (r"\\approx", "~"),
    (r"\\H_b", "H_b"), (r"\\left", ""), (r"\\right", ""),
    (r"\\{", "{"), (r"\\}", "}"), (r"\\%", "%"), (r"\\\$", "$"),
]


def demath(s: str) -> str:
    """Turn an inline/display math body into plain readable symbols."""
    for pat, rep in SYMBOLS:
        s = re.sub(pat, rep, s)
    s = s.replace("\\frac", "")
    s = re.sub(r"\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s, count=0)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


REFS: dict[str, str] = {}


def inline(s: str, cites: dict[str, int]) -> str:
    """LaTeX inline markup -> reportlab paragraph markup."""
    s = s.replace("\n", " ")
    s = re.sub(r"\\cite\{([^}]*)\}",
               lambda m: "[" + ", ".join(
                   str(cites.get(k.strip(), "?")) for k in m.group(1).split(",")
               ) + "]", s)
    s = re.sub(r"(Section|Table)~\\ref\{([^}]*)\}",
               lambda m: f"{m.group(1)} {REFS.get(m.group(2), '?')}", s)
    s = re.sub(r"\\ref\{([^}]*)\}", lambda m: REFS.get(m.group(1), "?"), s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    # math first, before brace stripping
    s = re.sub(r"\$([^$]*)\$", lambda m: "\x01" + demath(m.group(1)) + "\x02", s)
    def tag(name, inner):
        return f"\x03{name}\x04{inner}\x03/{name}\x04"

    s = re.sub(r"\\textbf\{([^{}]*)\}", lambda m: tag("b", m.group(1)), s)
    s = re.sub(r"\\emph\{([^{}]*)\}", lambda m: tag("i", m.group(1)), s)
    s = re.sub(r"\\textsc\{([^{}]*)\}", lambda m: m.group(1).upper(), s)
    s = re.sub(
        r"\\texttt\{([^{}]*)\}",
        lambda m: '\x03font face="Courier" size="8.4"\x04'
                  + m.group(1) + "\x03/font\x04",
        s,
    )
    s = re.sub(r"\\url\{([^}]*)\}", lambda m: m.group(1), s)
    s = s.replace("\\v{c}", "c").replace("\\'{c}", "c").replace("\\`{o}", "o")
    s = s.replace("\\emph", "").replace("\\textbf", "")
    s = s.replace("---", "\x05").replace("--", "\x06")
    s = s.replace("``", '"').replace("''", '"')
    s = s.replace("\\&", "&").replace("\\%", "%").replace("\\_", "_")
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = esc(s)
    s = (s.replace("\x01", "<i>").replace("\x02", "</i>")
          .replace("\x03", "<").replace("\x04", ">")
          .replace("\x05", "&#8212;").replace("\x06", "&#8211;"))
    s = re.sub(r"[ ]{2,}", " ", s)
    return s.strip()


# ---------------------------------------------------------------- parse
def parse(path: str):
    raw = open(path, encoding="utf-8").read()
    raw = raw.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    lines = [ln for ln in raw.split("\n") if not ln.lstrip().startswith("%")]
    text = "\n".join(lines)

    cites = {}
    for i, m in enumerate(re.finditer(r"\\bibitem\{([^}]*)\}", text), start=1):
        cites[m.group(1)] = i

    blocks = []
    i = 0
    sec = 0
    sub = 0
    # title / author
    tm = re.search(r"\\title\{(.*?)\}\s*\n\s*\n", text, re.S)
    if tm:
        blocks.append(("title", tm.group(1)))
    am = re.search(r"\\author\{(.*?)\n\}", text, re.S)
    if am:
        blob = am.group(1)
        blob = re.sub(r"\\IEEEauthorblock[NA]\{", "", blob)
        blob = re.sub(r"\\textit\{([^{}]*)\}", lambda m: m.group(1), blob)
        blob = blob.replace("}", "")
        lines = [ln.strip().rstrip("\\") .strip()
                 for ln in blob.replace("\\\\", "\n").split("\n")]
        blocks.append(("author", [ln for ln in lines if ln]))

    body = text.split(r"\maketitle", 1)[1]

    # label -> number, so \ref resolves to "VII" / "I" / "(3)" and not a stub
    nsec = nsub = ntab = neq = 0
    scan = re.compile(
        r"\\(section\*?|subsection)\{[^}]*\}\s*\n\s*\\label\{([^}]*)\}"
        r"|\\label\{(tab:[^}]*)\}"
        r"|\\label\{(eq:[^}]*)\}")
    for m in scan.finditer(body):
        kind, slabel, tlabel, elabel = m.groups()
        if kind == "section":
            nsec += 1
            nsub = 0
            REFS[slabel] = ROMAN[nsec - 1]
        elif kind == "subsection":
            nsub += 1
            REFS[slabel] = f"{ROMAN[nsec - 1]}-{chr(64 + nsub)}"
        elif tlabel:
            ntab += 1
            REFS[tlabel] = ROMAN[ntab - 1]
        elif elabel:
            neq += 1
            REFS[elabel] = str(neq)

    para: list[str] = []

    def flush(first=False):
        if para:
            t = " ".join(para).strip()
            if t:
                blocks.append(("p", t))
            para.clear()

    src = body.split("\n")
    i = 0
    while i < len(src):
        ln = src[i]
        st = ln.strip()

        if st.startswith(r"\begin{abstract}"):
            flush()
            buf = []
            i += 1
            while not src[i].strip().startswith(r"\end{abstract}"):
                buf.append(src[i])
                i += 1
            blocks.append(("abstract", " ".join(buf)))
        elif st.startswith(r"\begin{IEEEkeywords}"):
            flush()
            buf = []
            i += 1
            while not src[i].strip().startswith(r"\end{IEEEkeywords}"):
                buf.append(src[i])
                i += 1
            blocks.append(("keywords", " ".join(buf)))
        elif st.startswith(r"\section*"):
            flush()
            sub = 0
            blocks.append(("h1", re.search(r"\{(.*)\}", st).group(1).upper()))
        elif st.startswith(r"\section"):
            flush()
            sec += 1
            sub = 0
            blocks.append(("h1", f"{ROMAN[sec-1]}.&nbsp; "
                                 + re.search(r"\{(.*)\}", st).group(1).upper()))
        elif st.startswith(r"\subsection"):
            flush()
            sub += 1
            blocks.append(("h2", f"{chr(64+sub)}. "
                                 + re.search(r"\{(.*)\}", st).group(1)))
        elif st.startswith(r"\begin{enumerate}") or st.startswith(r"\begin{itemize}"):
            flush()
            env = "enumerate" if "enumerate" in st else "itemize"
            items, cur = [], []
            i += 1
            while not src[i].strip().startswith(r"\end{" + env + "}"):
                s2 = src[i].strip()
                if s2.startswith(r"\item"):
                    if cur:
                        items.append(" ".join(cur))
                    cur = [s2[5:].strip()]
                elif s2:
                    cur.append(s2)
                i += 1
            if cur:
                items.append(" ".join(cur))
            blocks.append((env, items))
        elif re.match(r"\\begin\{(equation|align)\}", st):
            flush()
            env = re.match(r"\\begin\{(equation|align)\}", st).group(1)
            buf = []
            i += 1
            while not src[i].strip().startswith(r"\end{" + env + "}"):
                buf.append(src[i])
                i += 1
            blocks.append(("eq", " ".join(buf)))
        elif st.startswith(r"\begin{table}"):
            flush()
            buf = []
            i += 1
            while not src[i].strip().startswith(r"\end{table}"):
                buf.append(src[i])
                i += 1
            blocks.append(("table", "\n".join(buf)))
        elif st.startswith(r"\begin{cases}") or st.startswith(r"\begin{thebibliography}"):
            flush()
            buf = []
            i += 1
            while not src[i].strip().startswith(r"\end{thebibliography}"):
                buf.append(src[i])
                i += 1
            refs = []
            for m in re.finditer(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\Z)",
                                 "\n".join(buf), re.S):
                refs.append((cites[m.group(1)], m.group(2)))
            blocks.append(("refs", refs))
        elif not st:
            flush()
        else:
            para.append(st)
        i += 1
    flush()
    return blocks, cites


# ---------------------------------------------------------------- tables
def build_table(src: str, cites):
    capm = re.search(r"\\caption\{(.*?)\}\s*\n\s*\\label", src, re.S)
    cap = capm.group(1) if capm else ""
    lblm = re.search(r"\\label\{tab:(\w+)\}", src)
    num = {"fit": "I", "results": "II"}.get(lblm.group(1) if lblm else "", "")
    rows_src = re.search(r"\\toprule(.*?)\\bottomrule", src, re.S)
    rows, head = [], None
    for ln in rows_src.group(1).split("\\\\"):
        ln = ln.strip()
        if not ln or ln.startswith("\\midrule") and len(ln) < 12:
            continue
        ln = ln.replace("\\midrule", "").strip()
        if not ln:
            continue
        cells = [c.strip() for c in ln.split("&")]
        if head is None:
            head = cells
        else:
            rows.append(cells)
    ncol = len(head)
    data = [[Paragraph(inline(c, cites), S["cellb"]) for c in head]]
    for r in rows:
        r = (r + [""] * ncol)[:ncol]
        data.append([Paragraph(inline(c, cites), S["cell"]) for c in r])
    avail = 3.35 * inch
    w = [avail * 0.46] + [avail * 0.54 / (ncol - 1)] * (ncol - 1) if ncol > 1 else [avail]
    t = Table(data, colWidths=w, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    label = f"TABLE {num}" if num else "TABLE"
    return KeepTogether([
        Spacer(1, 5),
        Paragraph(label, ParagraphStyle("tl", parent=S["cap"], alignment=TA_CENTER,
                                        fontName="Times-Roman", spaceAfter=1)),
        Paragraph(inline(cap, cites),
                  ParagraphStyle("tc", parent=S["cap"], alignment=TA_CENTER)),
        t,
        Spacer(1, 7),
    ])


# ---------------------------------------------------------------- build
def main():
    blocks, cites = parse(TEX)
    story = []
    first_col_done = False

    for kind, payload in blocks:
        if kind == "title":
            story.append(Paragraph(inline(payload.replace("\\\\", " "), cites),
                                   S["title"]))
        elif kind == "author":
            story.append(Paragraph("<br/>".join(esc(x) for x in payload),
                                   S["author"]))
            story.append(NextPageTemplate("two"))
            story.append(FrameBreak())
        elif kind == "abstract":
            story.append(Paragraph(
                "<i><b>Abstract</b></i>&#8212;" + inline(payload, cites), S["abs"]))
        elif kind == "keywords":
            story.append(Paragraph(
                "<i><b>Index Terms</b></i>&#8212;" + inline(payload, cites),
                S["abs"]))
        elif kind == "h1":
            story.append(Paragraph(payload, S["h1"]))
        elif kind == "h2":
            story.append(Paragraph(inline(payload, cites), S["h2"]))
        elif kind == "p":
            prev = story[-1].style.name if story and hasattr(story[-1], "style") else ""
            sty = S["body0"] if prev in ("h1", "h2") else S["body"]
            story.append(Paragraph(inline(payload, cites), sty))
        elif kind in ("enumerate", "itemize"):
            for n, it in enumerate(payload, start=1):
                b = f"{n})" if kind == "enumerate" else "&#8226;"
                story.append(Paragraph(inline(it, cites), S["item"], bulletText=b))
        elif kind == "eq":
            for part in payload.split("\\\\"):
                lm_ = re.search(r"\\label\{(eq:[^}]*)\}", part)
                num = REFS.get(lm_.group(1)) if lm_ else None
                part = re.sub(r"\\label\{[^}]*\}", "", part)
                part = part.replace("&", " ")
                body = demath(part)
                if body:
                    txt = esc(body)
                    if num:
                        txt += f'<font size="8">&nbsp;&nbsp;&nbsp;({num})</font>'
                    story.append(Paragraph(txt, S["eq"]))
        elif kind == "table":
            story.append(build_table(payload, cites))
        elif kind == "refs":
            for n, body in payload:
                story.append(Paragraph(f"[{n}]&nbsp;&nbsp;" + inline(body, cites),
                                       S["ref"]))

    # page templates: full-width first page head, then two columns
    doc = BaseDocTemplate(OUT, pagesize=letter,
                          leftMargin=0.62 * inch, rightMargin=0.62 * inch,
                          topMargin=0.72 * inch, bottomMargin=0.78 * inch,
                          title="molgate IEEE manuscript (preview)",
                          author="molgate")
    W, H = letter
    lm, rm, tm, bm = 0.62 * inch, 0.62 * inch, 0.72 * inch, 0.78 * inch
    fw = W - lm - rm
    gut = 0.24 * inch
    cw = (fw - gut) / 2.0

    def furniture(canvas, d):
        canvas.saveState()
        canvas.setFont("Times-Roman", 7.6)
        canvas.setFillColor(colors.HexColor("#444444"))
        canvas.drawCentredString(W / 2, 0.45 * inch, str(d.page))
        canvas.drawCentredString(
            W / 2, 0.30 * inch,
            "PREVIEW rendered from docs/ieee_paper.tex "
            "- contains no empirical results")
        canvas.restoreState()

    colh = H - tm - bm
    headh = 2.35 * inch          # title + author block, full width
    head = Frame(lm, H - tm - headh, fw, headh, id="head",
                 leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f1 = Frame(lm, bm, cw, colh - headh, id="f1",
               leftPadding=0, rightPadding=0)
    f2 = Frame(lm + cw + gut, bm, cw, colh - headh, id="f2",
               leftPadding=0, rightPadding=0)
    c1 = Frame(lm, bm, cw, colh, id="c1", leftPadding=0, rightPadding=0)
    c2 = Frame(lm + cw + gut, bm, cw, colh, id="c2",
               leftPadding=0, rightPadding=0)
    doc.addPageTemplates([
        PageTemplate(id="first", frames=[head, f1, f2], onPage=furniture),
        PageTemplate(id="two", frames=[c1, c2], onPage=furniture),
    ])
    doc.build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
