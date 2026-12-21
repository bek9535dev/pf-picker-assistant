"""Make a 'changes highlighted' copy of the revised manuscript: every prose paragraph of the revision
that does not occur (whitespace-normalised) in the submitted version is set in blue."""
import re, sys
old, new, out = sys.argv[1:4]
norm = lambda t: re.sub(r"\s+", " ", t).strip()
O = open(old).read(); N = open(new).read()
oldparas = {norm(p) for p in re.split(r"\n\s*\n", O)}
oldtext = norm(O)
SKIP = re.compile(r"\\(section|begin\{(table|figure|algorithm|enumerate)|widefig|appendix|bibliography|end\{document|supplementary|authorcontributions|funding|institutionalreview|informedconsent|dataavailability|acknowledgments|conflictsofinterest|abbreviations|keyword|Title|Author|address|corres|documentclass|usepackage|newcommand|firstpage|makeatletter)|^%|\\end\{(table|figure|algorithm)")
head, body = N.split("\\begin{document}", 1)
# abstract: rewritten entirely
head = head.replace("\\abstract{", "\\abstract{\\color{blue}", 1)
head = head.replace("\\documentclass", "\\PassOptionsToPackage{dvipsnames}{xcolor}\n\\documentclass", 1)
paras = re.split(r"(\n\s*\n)", body); n_new = 0
for i in range(0, len(paras), 2):
    p = paras[i]; q = norm(p)
    if not q or q in oldparas or q in oldtext: continue
    if SKIP.search(p) or q.count("{") != q.count("}"): continue
    paras[i] = "{\\color{blue}" + p + "}"; n_new += 1
open(out, "w").write(head + "\\begin{document}" + "".join(paras))
print("highlighted paragraphs:", n_new)
