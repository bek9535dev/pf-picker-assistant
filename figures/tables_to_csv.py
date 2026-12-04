"""Export every LaTeX table of the manuscript (manuscript/v2/tables/*.tex and the notation/parameter tables) to CSV."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import re, glob, csv, os
OUT = _PF + "/figures_v3/data"
def clean(c):
    c = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", c)
    c = c.replace("$^{**}$", "**").replace("$^{*}$", "*").replace("\\%", "%").replace("\\_", "_").replace("~", " ")
    c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c); c = re.sub(r"\\(?:emph|textit)\{([^}]*)\}", r"\1", c)
    c = c.replace("$", "").replace("\\theta_\\ell", "theta_l").replace("\\", "")
    return c.strip()
for f in sorted(glob.glob(_PF + "/manuscript/v2/tables/*.tex")):
    s = open(f).read(); body = s[s.find("\\toprule"):s.rfind("\\bottomrule")]
    rows = []
    for line in body.split("\\\\"):
        line = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule\{[^}]*\})", "", line).strip()
        if not line: continue
        rows.append([clean(c) for c in line.split("&")])
    name = "table_" + os.path.basename(f)[:-4] + ".csv"
    with open(f"{OUT}/{name}", "w", newline="") as fh: csv.writer(fh).writerows(rows)
    print(name, len(rows), "rows")
