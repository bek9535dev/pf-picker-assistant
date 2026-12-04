"""Failure decomposition of the closed-loop episodes (results_v2/eval/*/*.json).
Every failed episode is assigned to the first violated success condition, in the order of the success definition:
picker not done -> contact -> final target is another person -> final target is nobody -> robot too far.
Output: results_v2/eval_failures.csv and manuscript/v2/tables/closed_fail.tex"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, glob, collections, os
import pandas as pd

ROOT = _PF + ""
ORDER = ["PROPOSED", "NO_SKEL", "RULE_INTENT", "NO_HOLD", "APP_REID", "APP_REID_REJ", "BOOST", "BOOST_REJ", "POS_GATE"]
NAME = {"PROPOSED": "Proposed method", "NO_SKEL": "Proposed w/o skeleton", "RULE_INTENT": "Proposed, rule intention", "NO_HOLD": "Proposed w/o hold state",
        "APP_REID": "Appearance re-id.", "APP_REID_REJ": "Appearance re-id. + rejection", "BOOST_REJ": "Online boosting + rejection", "BOOST": "Online boosting", "POS_GATE": "Position gating"}
CAT = ["success", "not_done", "contact", "final_wrong", "final_none", "too_far"]

R = collections.defaultdict(collections.Counter)
for f in glob.glob(f"{ROOT}/results_v2/eval/*/*.json"):
    d = json.load(open(f))
    m = d["method"]
    R[m]["n"] += 1
    if d["success"]:
        c = "success"
    elif not d["picker_done"]:
        c = "not_done"
    elif d["n_contact"] > 0:
        c = "contact"
    elif d["final_label"] > 0:
        c = "final_wrong"
    elif d["final_label"] != 0:
        c = "final_none"
    else:
        c = "too_far"
    R[m][c] += 1
    R[m]["ep_contact"] += int(d["n_contact"] > 0)

rows = []
for m in ORDER:
    if m in R:
        rows.append(dict(method=m, n=R[m]["n"], **{c: R[m][c] for c in CAT}, ep_contact=R[m]["ep_contact"]))
df = pd.DataFrame(rows)
df.to_csv(f"{ROOT}/results_v2/eval_failures.csv", index=False)
print(df.to_string(index=False))

L = [r"\begin{table}[H]", r"\centering",
     r"\caption{Outcome of the closed-loop episodes: success, or the first violated success condition (number of "
     r"episodes out of 45). The last column counts all episodes with a contact, also those failed for another reason.}",
     r"\label{tab:closed_fail}", r"\small", r"\begin{tabular}{lcccccc|c}", r"\toprule",
     r"Method & Success & Not done & Contact & Ends with other & Ends with none & Too far & Any contact \\", r"\midrule"]
for i, r in df.iterrows():
    if r.method == "APP_REID":
        L.append(r"\midrule")
    L.append(f"{NAME[r.method]} & {r.success} & {r.not_done} & {r.contact} & {r.final_wrong} & {r.final_none} & "
             f"{r.too_far} & {r.ep_contact} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
os.makedirs(f"{ROOT}/manuscript/v2/tables", exist_ok=True)
open(f"{ROOT}/manuscript/v2/tables/closed_fail.tex", "w").write("\n".join(L) + "\n")
