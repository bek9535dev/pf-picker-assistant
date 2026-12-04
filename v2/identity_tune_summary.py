"""Summary of the commit-threshold tuning replays: per schedule, fractions of the time after the enrolment that the
method follows the picker (correct), another person (wrong), holds in ambiguity (uncertain) or has no target (lost);
wrong switches per hour; objective J = correct - W_WRONG * wrong - W_UNC * uncertain.
    python identity_tune_summary.py <tag>  -> results_v2/tune/<tag>_summary.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, os, pandas as pd, numpy as np
ROOT = _PF + ""; W_WRONG, W_UNC = 5.0, 0.3
tag = sys.argv[1]; rows = []
for f in sorted(glob.glob(f"{ROOT}/results_v2/tune/{tag}_*_E[123].csv")):
    cfg = os.path.basename(f)[len(tag) + 1:-7]
    d = pd.read_csv(f); d["cfg"] = cfg; rows.append(d)
D = pd.concat(rows)
out = []
for (cfg, m), g in D.groupby(["cfg", "method"]):
    T = g[["correct", "wrong", "uncertain", "lost"]].values.sum(); r = dict(cfg=cfg, method=m, sessions=g.session.nunique(), hours=round(T / 3600, 2))
    for k in ("correct", "wrong", "uncertain", "lost"):
        r[k] = round(g[k].sum() / T, 4)
    r["switch_per_h"] = round(g.wrong_switches.sum() / (T / 3600), 2); r["events_per_h"] = round(g.events.sum() / (T / 3600), 1)
    r["sessions_with_wrong"] = int((g.wrong > 0).sum())
    r["J"] = round(r["correct"] - W_WRONG * r["wrong"] - W_UNC * r["uncertain"], 4); out.append(r)
S = pd.DataFrame(out).sort_values("J", ascending=False); S.to_csv(f"{ROOT}/results_v2/tune/{tag}_summary.csv", index=False)
print(S.to_string(index=False))
P = []
for (cfg, sc), g in D.groupby(["cfg", "scen"]):
    T = g[["correct", "wrong", "uncertain", "lost"]].values.sum()
    P.append(dict(cfg=cfg, scen=sc, **{k: round(g[k].sum() / T, 3) for k in ("correct", "wrong", "uncertain", "lost")}))
print(pd.DataFrame(P).pivot(index="cfg", columns="scen").to_string())
