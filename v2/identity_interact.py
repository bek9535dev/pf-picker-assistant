"""Calibration of the interaction cue of the proposed identity model on the calibration split.
A candidate that stands at the robot (within 1 m of its centre, slower than 0.3 m/s) after an ambiguity event is
likely the picker putting items into the basket or scanning at the display; co-workers pass by or wait for a free
aisle. Log-likelihood ratio picker vs. other person as a function of the longest such dwell d after the event: a
monotone increasing (isotonic) map p(picker | d), fitted with balanced classes on the candidates of the events
(one value per event and candidate: its dwell at the end of the event), Lambda = logit p, clipped to +-3.
Input: PF_INTER_DUMP of a replay on the calibration split.
    python identity_interact.py [params json] -> "interact" knots in the parameter file, results_v2/calib_interact{TAG}.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = _PF + ""
TAG = __import__("os").environ.get("PF_CALIB_TAG", "")   # alternative calibration runs (e.g. "_dedup"); empty = published
PF = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/v2/identity_model_calib.json"
EPS = 0.047


def fit(d, y):
    w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    return IsotonicRegression(increasing=True, y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(d, y, sample_weight=w)


def llr(iso, d):
    p = np.clip(iso.predict(d), EPS, 1 - EPS)
    return np.log(p / (1 - p))


D = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{ROOT}/results_v2/calib_dump{TAG}/inter_*.jsonl"))], ignore_index=True)
D = D.sort_values("age").groupby(["s", "ev", "id"]).last().reset_index()
D["scen"] = D.s.str.split("_").str[1]
print(len(D), "event candidates,", D.s.nunique(), "sessions, pickers", int(D.pk.sum()), "with dwell > 1 s:",
      int((D.dwell > 1).sum()), "of which pickers", int(((D.dwell > 1) & (D.pk == 1)).sum()))
oof = np.zeros(len(D))
for tr, te in GroupKFold(5).split(D.dwell, D.pk, D.s):
    oof[te] = llr(fit(D.dwell.values[tr], D.pk.values[tr]), D.dwell.values[te])
rows = []
for name, part in [("all", D.index)] + [(s, D.index[D.scen == s]) for s in ("S1", "S2", "S3")]:
    B = D.loc[part]; o = oof[part]
    r = dict(subset=name, n=len(B), pickers=int(B.pk.sum()), dwell_gt1_picker=float((B.dwell[B.pk == 1] > 1).mean()),
             dwell_gt1_other=float((B.dwell[B.pk == 0] > 1).mean()), auc_cv=float(roc_auc_score(B.pk, o)),
             llr_picker_mean=float(o[B.pk.values == 1].mean()), llr_other_mean=float(o[B.pk.values == 0].mean()))
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
pd.DataFrame(rows).to_csv(f"{ROOT}/results_v2/calib_interact{TAG}.csv", index=False)
iso = fit(D.dwell.values, D.pk.values); xs = np.r_[0.0, np.linspace(0.2, 4.0, 20), 6.0, 10.0]; ls = llr(iso, xs)
print("map", [(round(float(a), 1), round(float(b), 2)) for a, b in zip(xs, ls)])
P = json.load(open(PF)); P["interact"] = dict(x=[round(float(v), 3) for v in xs], llr=[round(float(v), 3) for v in ls], n=len(D), r_near=1.0, v_still=0.3)
json.dump(P, open(PF, "w"), indent=1)
