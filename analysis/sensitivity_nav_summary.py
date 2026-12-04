"""Summary of the one-at-a-time sensitivity of the navigation constants (analysis/sensitivity_nav.sh).
Each setting runs the proposed method on E1, S1-S3, seeds 202-206 (15 episodes); the reference is the same 15
episodes of the main evaluation (results_v2/eval/PROPOSED). Paired Wilcoxon signed-rank (continuous metrics) and exact
McNemar (success, contact) against the reference and, when present, against
the repeated reference run (results_v2/sens_nav/reference_rerun, analysis/sensitivity_nav_ref.sh), without multiplicity correction (descriptive analysis).
Writes results_v2/sensitivity_nav.csv."""
import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
ROOT = os.environ.get("PF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f"{ROOT}/results_v2"
SETTINGS = [("c_people", "0.09"), ("c_people", "0.15"), ("k_speed", "0.225"), ("k_speed", "0.375"), ("c_static", "0.06"),
            ("c_static", "0.10"), ("d_star", "0.975"), ("d_star", "1.625"), ("d_max", "2.25"), ("d_max", "3.75")]
PUB = {"c_people": 0.12, "k_speed": 0.3, "c_static": 0.08, "d_star": 1.3, "d_max": 3.0}
KEYS = [(s, d) for s in ("S1", "S2", "S3") for d in range(202, 207)]
CONT = ["wrong_t", "lost_t", "min_clear", "intr_t", "coworker_block_t", "lag_mean", "n_starts", "rms_jerk", "path", "t_end"]
def load(d):
    out = {}
    for s, seed in KEYS:
        f = f"{d}/E1_{s}_seed{seed}.json"
        if os.path.exists(f): out[(s, seed)] = json.load(open(f))
    return out
def row(name, val, ep, ref):
    k = [x for x in KEYS if x in ep and x in ref]
    r = {"param": name, "value": val, "n": len(k)}
    r["success_pct"] = 100 * np.mean([ep[x]["success"] for x in k])
    r["contact_pct"] = 100 * np.mean([ep[x]["n_contact"] > 0 for x in k])
    for m in CONT: r[m] = np.mean([ep[x][m] for x in k])
    if ref is not ep:
        for m in CONT:
            a = np.array([ep[x][m] for x in k]); b = np.array([ref[x][m] for x in k])
            r[f"p_{m}"] = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        for m, f in (("success", lambda e: bool(e["success"])), ("contact", lambda e: e["n_contact"] > 0)):
            b01 = sum(f(ep[x]) and not f(ref[x]) for x in k); b10 = sum(f(ref[x]) and not f(ep[x]) for x in k)
            r[f"p_{m}"] = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return r
ref = load(f"{R}/eval/PROPOSED")
rer = load(f"{R}/sens_nav/reference_rerun/PROPOSED")
rows = [row("reference", np.nan, ref, ref)]
if rer: rows.append(row("reference_rerun", np.nan, rer, ref))
for p, v in SETTINGS:
    ep = load(f"{R}/sens_nav/{p}_{v}/PROPOSED")
    if not ep: continue
    r = row(p, float(v), ep, ref)
    if len(rer) == len(KEYS):     # second comparison: against the repeated reference run (same code, same session)
        r.update({k.replace("p_", "p_rerun_", 1): x for k, x in row(p, float(v), ep, rer).items() if k.startswith("p_")})
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(f"{R}/sensitivity_nav.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(D[["param", "value", "n", "success_pct", "contact_pct", "wrong_t", "lost_t", "min_clear", "intr_t",
             "coworker_block_t", "lag_mean", "n_starts", "rms_jerk", "path", "t_end"]].round(2).to_string())
    pc = [c for c in D.columns if c.startswith("p_")]
    print(D[["param", "value"] + pc].round(3).to_string())
