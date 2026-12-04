"""Word version of the manuscript, generated from the compiled LaTeX sources.

Steps: (1) the LaTeX manuscript is compiled (pdflatex + bibtex) so that manuscript.aux holds the reference numbers and
the label numbers and manuscript.bbl the formatted references; (2) the sections are merged and simplified for pandoc
(citations and cross-references replaced by their numbers, equation numbers added as tags, algorithms rewritten as
numbered lines, MDPI-specific environments removed); (3) pandoc converts the text to .docx with editable equations;
(4) python-docx adds the front matter and applies the MDPI layout (Palatino Linotype 10 pt, caption styles)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import re, os, subprocess, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

TEX = _PF + "/manuscript/v2/mdpi"; OUTDIR = _PF + "/manuscript/v2/word"
os.makedirs(OUTDIR, exist_ok=True)

aux = open(f"{TEX}/main.aux").read()
cites = dict(re.findall(r"\\bibcite\{([^}]+)\}\{\{?(\d+)", aux))
labels = {k: v for k, v in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)}

def cite_repl(m):
    keys = [k.strip() for k in m.group(1).split(",")]
    nums = sorted(int(cites[k]) for k in keys if k in cites)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return "[" + ",".join(out) + "]"

def algorithm_to_text(body):
    """algorithmic environment -> numbered plain lines."""
    body = re.sub(r"\\Comment\{((?:[^{}]|\{[^{}]*\})*)\}", r" (\1)", body)
    title = re.search(r"\\caption\{(.*?)\}\\label\{(.*?)\}", body, re.S)
    lines = re.findall(r"\\(Require|State|If|ElsIf|Else|EndIf|For|EndFor|While|EndWhile|Return)\b(.*)", body)
    out = [f"\\textbf{{Algorithm {labels.get(title.group(2), '')}.}} {title.group(1)}\n"] if title else []
    n, depth = 0, 0
    for kw, rest in lines:
        rest = rest.strip()
        if kw in ("EndIf", "EndFor", "EndWhile"):
            depth -= 1; continue
        if kw in ("ElsIf", "Else"):
            depth -= 1
        n += 1
        txt = {"Require": "Input: ", "If": "if ", "ElsIf": "else if ", "Else": "else", "For": "for ", "While": "while ", "Return": "return "}.get(kw, "") + rest
        if kw in ("If", "ElsIf", "For", "While") and rest.startswith("{"):
            d = 0
            for q, ch in enumerate(rest):
                d += ch == "{"; d -= ch == "}"
                if d == 0: break
            cond, tail = rest[1:q], rest[q + 1:]
            txt = {"If": "if ", "ElsIf": "else if ", "For": "for ", "While": "while "}[kw] + cond + (" then" if kw in ("If", "ElsIf") else "") + tail
            kw_done = True
        else:
            kw_done = False
        if kw in ("If", "ElsIf") and not kw_done:
            txt += " then"
        for k0, k1 in (("\\State", ""), ("\\Return", "return"), ("\\EndIf", "end if"), ("\\EndFor", "end for"), ("\\Else", "else"), ("\\Statex", "")):
            txt = txt.replace(k0, k1)
        out.append(f"{n}: " + "\\quad " * max(depth, 0) + txt + "\n")
        if kw in ("If", "ElsIf", "Else", "For", "While"):
            depth += 1
    return "\n".join(out)

def inline_inputs(s):
    """Replace \\input{sections/...} by the file content (tables generated from the CSV sources)."""
    pat = r"\\input\{([^}]+)\}"
    while re.search(pat, s):   # nested inputs (results.tex -> results_loop.tex -> tab_*.tex)
        s = re.sub(pat, lambda m: re.sub(r"(?<!\\)%.*", "", open(os.path.normpath(f"{TEX}/{m.group(1)}") + ("" if m.group(1).endswith(".tex") else ".tex")).read()), s)
    return s

def widefig(s):
    """\\widefig{file}{caption}{label} -> figure environment (balanced braces)."""
    out, i = [], 0
    while True:
        j = s.find("\\widefig{", i)
        if j < 0:
            out.append(s[i:]); break
        out.append(s[i:j]); k = j + len("\\widefig"); args = []
        for _ in range(3):
            assert s[k] == "{"; d = 0; st = k
            while True:
                if s[k] == "{": d += 1
                elif s[k] == "}":
                    d -= 1
                    if d == 0: break
                k += 1
            args.append(s[st + 1:k]); k += 1
            while k < len(s) and s[k] in " \n" and len(args) < 3: k += 1
        out.append("\\begin{figure}[H]\\includegraphics[width=6.3in]{figures/" + args[0] + "}\\caption{" + args[1] + "}\\label{" + args[2] + "}\\end{figure}")
        i = k
    return "".join(out)

def prep(src):
    s = inline_inputs(src)
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = widefig(s)
    s = re.sub(r"\\begin\{tabularx\}\{[^}]*\}\{([^}]*)\}", lambda m: "\\begin{tabular}{" + m.group(1).replace("X", "l") + "}", s)
    s = re.sub(r"p\{[0-9.]+cm\}", "l", s)
    s = re.sub(r"\\cite\{([^}]+)\}", cite_repl, s)
    s = s.replace("~[", " [")
    s = re.sub(r"\\(?:eq)?ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), s)
    s = re.sub(r"\\textsc\{([^}]+)\}", lambda m: "\\mbox{" + m.group(1).upper() + "}", s)
    _n = iter(range(1, 10))
    s = re.sub(r"\\begin\{algorithm\}\[H\](.*?)\\end\{algorithm\}", lambda m: "\n\n\\includegraphics[width=6.3in]{word/alg/alg%d}\n\n" % next(_n), s, flags=re.S)
    # equation numbers as tags
    def eqtag(m):
        body = m.group(1); lab = re.search(r"\\label\{([^}]+)\}", body)
        body = re.sub(r"\\label\{[^}]+\}", "", body)
        tag = labels.get(lab.group(1)) if lab else None
        return "\\begin{equation}" + body + (f"\\tag{{{tag}}}" if tag else "") + "\\end{equation}"
    s = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eqtag, s, flags=re.S)
    s = re.sub(r"\\begin\{adjustwidth\}\{[^}]*\}\{[^}]*\}", "", s).replace("\\end{adjustwidth}", "")
    s = s.replace("\\begin{tabularx}{\\fulllength}", "\\begin{tabular}").replace("\\begin{tabularx}{\\textwidth}", "\\begin{tabular}")
    s = s.replace("\\end{tabularx}", "\\end{tabular}")
    s = re.sub(r"\\newcolumntype\{C\}\{[^\n]*\}", "", s)
    s = re.sub(r"\\begin\{tabular\}\{([lCcr|]+)\}", lambda m: "\\begin{tabular}{" + m.group(1).replace("C", "c") + "}", s)
    s = s.replace("\\begin{figure}[H]", "\\begin{figure}").replace("\\begin{table}[H]", "\\begin{table}")
    # figure / table captions get their numbers
    def capfig(m):
        env, body = m.group(1), m.group(2)
        lab = re.search(r"\\label\{([^}]+)\}", body); num = labels.get(lab.group(1), "") if lab else ""
        name = "Figure" if env == "figure" else "Table"
        body = re.sub(r"\\caption\{", f"\\\\caption{{\\\\textbf{{{name} {num}.}} ", body, count=1)
        return f"\\begin{{{env}}}" + body + f"\\end{{{env}}}"
    s = re.sub(r"\\begin\{(figure|table)\}(.*?)\\end\{\1\}", capfig, s, flags=re.S)
    s = s.replace("\\checkmark", "✓")
    s = s.replace("$<$", "<").replace("$\\downarrow$", "↓").replace("$\\uparrow$", "↑")
    for a, b in [("\\Bigl", "\\left"), ("\\Bigr", "\\right"), ("\\bigl", "\\left"), ("\\bigr", "\\right")]:
        s = s.replace(a, b)
    s = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}.]+)\}", lambda m: "\\includegraphics" + (m.group(1) or "") + "{" + m.group(2) + ".png}", s)
    return s

def build():
    ms = open(f"{TEX}/main.tex").read()
    body = ms[ms.index("\\begin{document}") + 16:ms.index("\\vspace{6pt}")]
    g0 = body.index("{\\let\\section"); g1 = body.index("\n}\n", g0)
    grp = inline_inputs(body[g0:g1]).replace("\\subsection", "\\subsubsection").replace("\\section", "\\subsection")
    grp = re.sub(r"\{\\let\\subsection\\subsubsection \\let\\subsubsection\\subsubsubsection", "", grp)
    grp = re.sub(r"^\{\\let[^\n]*\n", "", grp)
    body = body[:g0] + grp + body[g1 + 3:]
    parts = [prep(body)]
    ab = ms[ms.index("\\abbreviations{Abbreviations}{") + 30:ms.index("\\begin{adjustwidth}{-\\extralength}{0cm}\n\\reftitle")]
    ab = ab.strip().rstrip("}")
    abbr = "\\section*{Abbreviations}\n" + ab.replace("\\noindent", "")
    back = []
    for cmd, title in [("supplementary", "Supplementary Materials"), ("authorcontributions", "Author Contributions"), ("funding", "Funding"), ("institutionalreview", "Institutional Review Board Statement"),
                       ("informedconsent", "Informed Consent Statement"), ("dataavailability", "Data Availability Statement"),
                       ("acknowledgments", "Acknowledgments"), ("conflictsofinterest", "Conflicts of Interest")]:
        m = re.search(r"\\" + cmd + r"\{(.*?)\}\n", ms, re.S)
        if m:
            back.append(f"\\noindent\\textbf{{{title}:}} {m.group(1)}\n")
    bbl = open(f"{TEX}/main.bbl").read()
    bbl = re.sub(r"\\providecommand.*?\n", "", bbl)
    body = "\n\n".join(parts) + "\n\n" + "\n\n".join(back) + "\n\n" + abbr + "\n\n\\section*{References}\n" + \
        "" + re.sub(r"\\begin\{thebibliography\}\{\d+\}", "", bbl).replace("\\end{thebibliography}", "")
    body = re.sub(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", lambda m: f"\n\n[{cites.get(m.group(1), '')}] ", body)
    body = re.sub(r"\\bibitem\{([^}]+)\}", lambda m: f"\n\n[{cites.get(m.group(1), '')}] ", body)
    for a, b in [("\\newblock", " "), ("\\bibinfo", ""), ("\\BibitemShut{NoStop}", ""), ("\\BibitemOpen", "")]:
        body = body.replace(a, b)
    doc = "\\documentclass{article}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    open(f"{OUTDIR}/_pandoc.tex", "w").write(doc)
    r = subprocess.run(["pandoc", f"{OUTDIR}/_pandoc.tex", "-f", "latex", "-t", "docx", "-o", f"{OUTDIR}/_body.docx",
                        f"--resource-path={TEX}:{TEX}/.."], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000]); sys.exit(1)
    if r.stderr:
        print("pandoc warnings:", r.stderr[:1500])
    return ms

def style(ms):
    d = Document(f"{OUTDIR}/_body.docx")
    for st in d.styles:
        try:
            if st.type == 1:
                st.font.name = "Palatino Linotype"; st.font.size = Pt(10)
                if st.name.startswith("Heading"):
                    st.font.bold = True; st.font.color.rgb = RGBColor(0, 0, 0); st.font.size = Pt(10)
        except Exception:
            pass
    for sec in d.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.0); sec.top_margin = sec.bottom_margin = Cm(2.2)
    for p in d.paragraphs:
        if p.style.name in ("Body Text", "First Paragraph", "Normal", "Compact"):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
        if p.style.name in ("Image Caption", "Table Caption", "Caption"):
            for r in p.runs:
                r.font.size = Pt(9)
    # tables: 8 pt, wider first column, equal widths for the other columns (text width 17 cm)
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    for tb in d.tables:
        ncol = len(tb.columns); first = Cm(3.0); other = int((Cm(17.0) - first) / max(ncol - 1, 1))
        tb.autofit = False
        tblPr = tb._tbl.tblPr
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        grid = tb._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int((first if i == 0 else other) / 635)))
        for row in tb.rows:
            for i, cell in enumerate(row.cells):
                cell.width = first if i == 0 else other
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(0)
                    for r in par.runs:
                        r.font.size = Pt(8)
    # front matter
    def get(cmd):
        m = re.search(r"\\" + cmd + r"\{(.*?)\}\n", ms, re.S); return m.group(1) if m else ""
    def clean(t):
        t = re.sub(r"\$\^\{([^}]*)\}\$", r"\1", t); t = re.sub(r"\\orcid[A-Z]\{\}", "", t)
        t = t.replace("\\%", "\x00"); t = re.sub(r"(?m)%.*$", "", t); t = t.replace("\x00", "%")
        t = t.replace("---", "—").replace("--", "–").replace("~", " ").replace("\\quad", " ").replace("\\\\", "\n")
        t = re.sub(r"\\textbf\{([^}]*)\}", r"\1", t); t = re.sub(r"\\[a-zA-Z]+", "", t)
        return t.replace("{", "").replace("}", "").strip()
    first = d.paragraphs[0]
    items = [("Article", 10, False, True), (clean(get("Title")), 18, True, False), (clean(get("Author")), 10, True, False),
             (clean(get("address")), 9, False, False), (clean(get("corres")), 9, False, False),
             ("Abstract: " + clean(get("abstract")), 9, False, False), ("Keywords: " + clean(get("keyword")), 9, False, False)]
    for text, size, bold, italic in items:
        p = first.insert_paragraph_before("")
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; r.italic = italic; r.font.name = "Palatino Linotype"
        p.paragraph_format.space_after = Pt(6)
    d.save(f"{OUTDIR}/manuscript.docx")
    print("written", f"{OUTDIR}/manuscript.docx")

if __name__ == "__main__":
    style(build())
