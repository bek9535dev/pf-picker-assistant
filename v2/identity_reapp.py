"""Calibration of the re-appearance cue of the proposed identity model on the calibration split.
A track born more than T_b = 3 s after an ambiguity event (so not a continuity hypothesis) may be the picker coming
back from an occlusion (kneeling at a low shelf, behind a rack) or another person. Its log-likelihood ratio picker vs.
other person is a function of the distance d between its birth position and the picker's last position, per range of
the delay delta: a monotone decreasing (isotonic) map p(picker | d), fitted with balanced classes, Lambda = logit p,
clipped to +-2 (sparse tails). Input: candidates dumped during a replay on the calibration split (PF_REAPP_DUMP).
    python identity_reapp.py [params json] -> "reapp" knots in the parameter file, results_v2/calib_reapp{TAG}.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = _PF + ""
TAG = __import__("os").environ.get("PF_CALIB_TAG", "")   # alternative calibration runs (e.g. "_dedup"); empty = published
PF = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/v2/identity_model_calib.json"
EPS = 0.12                                                      # |Lambda| <= 2 (sparse tails)
BINS = [(3.0, 10.0), (10.0, 30.0)]                             # later re-appearances carry no information


def fit(d, y):
    w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    return IsotonicRegression(increasing=False, y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(d, y, sample_weight=w)


def llr(iso, d):
    p = np.clip(iso.predict(d), EPS, 1 - EPS)
    return np.log(p / (1 - p))


D = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{ROOT}/results_v2/calib_dump{TAG}/reapp_*.jsonl"))], ignore_index=True)
D = D.drop_duplicates(["s", "ev", "id"]); D = D[D.delta > 3.0].reset_index(drop=True)
print(len(D), "born candidates,", D.s.nunique(), "sessions, pickers", int(D.pk.sum()))
rows, knots = [], []
xs = np.r_[np.linspace(0, 4, 17), np.linspace(5, 15, 3)]
for lo, hi in BINS:
    B = D[(D.delta > lo) & (D.delta <= hi)].reset_index(drop=True)
    if len(B) < 20 or B.pk.nunique() < 2:
        knots.append(dict(lo=lo, hi=hi, x=[0.0, 30.0], llr=[0.0, 0.0])); continue
    oof = np.zeros(len(B))
    for tr, te in GroupKFold(min(5, B.s.nunique())).split(B.d, B.pk, B.s):
        if B.pk.values[tr].sum() and (1 - B.pk.values[tr]).sum():
            oof[te] = llr(fit(B.d.values[tr], B.pk.values[tr]), B.d.values[te])
    iso = fit(B.d.values, B.pk.values); ls = llr(iso, xs)
    r = dict(delta_lo=lo, delta_hi=hi, n=len(B), pickers=int(B.pk.sum()), d_picker_median=float(B.d[B.pk == 1].median()),
             d_other_median=float(B.d[B.pk == 0].median()), auc_cv=float(roc_auc_score(B.pk, oof)) if B.pk.nunique() > 1 else np.nan,
             llr_picker_mean=float(oof[B.pk == 1].mean()), llr_other_mean=float(oof[B.pk == 0].mean()))
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("   map", [(round(float(a), 1), round(float(b), 2)) for a, b in zip(xs, ls)][::2])
    knots.append(dict(lo=lo, hi=hi, x=[round(float(v), 3) for v in xs], llr=[round(float(v), 3) for v in ls]))
pd.DataFrame(rows).to_csv(f"{ROOT}/results_v2/calib_reapp{TAG}.csv", index=False)
P = json.load(open(PF)); P["reapp"] = dict(bins=knots, t_b=3.0, n=len(D)); json.dump(P, open(PF, "w"), indent=1)
