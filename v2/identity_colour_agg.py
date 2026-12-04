"""Calibration of the colour evidence of the proposed identity model on the calibration split.
Input: candidate snapshots dumped during the ambiguity events of a replay on the calibration split (PF_CAND_DUMP):
m = mean of the 1-s bin medians of the scene-classifier log-odds of a candidate, and whether it is the picker.
The scene classifier is trained per episode and is over-confident when the picker and the others wear the same work
clothes (|m| up to ~1.5 without information); a monotone (isotonic) map p(picker | m), fitted with balanced class
weights (equal priors), gives the log-likelihood ratio Lambda(m) = logit p, clipped to +-4. Session-grouped 5-fold
cross-validation checks the map (AUC, mean log-likelihood ratio of pickers and others, per scenario).
    python identity_colour_agg.py [params json] -> "colour_agg" knots in the parameter file, results_v2/calib_colour_agg{TAG}.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = _PF + ""
TAG = __import__("os").environ.get("PF_CALIB_TAG", "")   # alternative calibration runs (e.g. "_dedup"); empty = published
PF = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/v2/identity_model_calib.json"
EPS = 0.018                                                     # p in [0.018, 0.982] -> |Lambda| <= 4


def fit(m, y):
    w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(m, y, sample_weight=w)
    return iso


def llr(iso, m):
    p = np.clip(iso.predict(m), EPS, 1 - EPS)
    return np.log(p / (1 - p))


D = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{ROOT}/results_v2/calib_dump{TAG}/colour_*.jsonl"))], ignore_index=True)
D["scen"] = D.s.str.split("_").str[1]; m, y, g = D.m.values, D.pk.values, D.s.values
print(len(D), "snapshots,", D.s.nunique(), "sessions, pickers", int(y.sum()))
oof = np.zeros(len(D))
for tr, te in GroupKFold(5).split(m, y, g):
    oof[te] = llr(fit(m[tr], y[tr]), m[te])
rows = []
for name, part in [("all", D.index)] + [(s, D.index[D.scen == s]) for s in ("S1", "S2", "S3")]:
    yy = y[part]
    r = dict(subset=name, n=len(part), pickers=int(yy.sum()), auc_raw=roc_auc_score(yy, m[part]), auc_cal=roc_auc_score(yy, oof[part]),
             llr_picker_mean=float(oof[part][yy == 1].mean()), llr_other_mean=float(oof[part][yy == 0].mean()))
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
pd.DataFrame(rows).to_csv(f"{ROOT}/results_v2/calib_colour_agg{TAG}.csv", index=False)
iso = fit(m, y); xs = np.linspace(-6.5, 6.5, 53); ls = llr(iso, xs)
P = json.load(open(PF)); P["colour_agg"] = dict(x=[round(float(v), 3) for v in xs], llr=[round(float(v), 3) for v in ls], n=len(D), sessions=int(D.s.nunique()))
json.dump(P, open(PF, "w"), indent=1)
print("map", [(round(float(a), 1), round(float(b), 2)) for a, b in zip(xs[::4], ls[::4])])
