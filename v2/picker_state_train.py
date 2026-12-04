"""Training and evaluation of the picker-state part of the proposed model (work in place vs leaving), and comparison
with the rule-based leave intention that the robot used on line during the recording (robot behaviour HOLD -> FOLLOW).

Cross-validation
  env   leave one environment out (train on two layouts, test on the third)
  clip  leave one work-in-place motion clip out (the picker's picking motion of the test episodes is never seen)
Decision: "leaving" when P(transit) >= theta for T_c = 0.3 s (the rule needs its conditions for 0.6 s).
Event metrics
  delay        time from the onset of a transit (first step after work in place) to the decision; a transit that
               ends without a decision is a miss
  false starts decisions taken while the picker works in place (pick, micro, visit, dispatch), per hour of work
    python picker_state_train.py [env|clip]  -> results_v2/picker_state_<cv>.json, data/v2/picker_state_model.joblib
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import joblib
import picker_state as PS

ROOT = _PF + ""
T_C = 0.3


def load():
    D = pd.read_csv(f"{ROOT}/data/v2/picker_state_features.csv.gz")
    D = D[(D.t >= 30.0) & D.tag.isin(list(PS.WORK_TAGS) + ["transit"])].copy()
    D["work"] = (D.y == 0).astype(int)                 # short transits (repositioning) count as work in place
    return D.reset_index(drop=True)


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def decisions(t, s, thr, t_conf):
    """Boolean decision series: s >= thr held for t_conf seconds (s, t of one session, sorted)."""
    out = np.zeros(len(s), bool); t0 = None
    for i in range(len(s)):
        if s[i] >= thr:
            t0 = t[i] if t0 is None else t0
            out[i] = t[i] - t0 >= t_conf - 1e-6
        else:
            t0 = None
    return out


def events(df, dec):
    """Delays at transit onsets and false starts during work, for one session (df sorted by t)."""
    t = df.t.values; yy = df.y.values; delays, miss = [], 0
    for i in np.where(df.onset.values == 1)[0]:
        j = i
        while j < len(t) and yy[j] == 1:
            if dec[j]:
                delays.append(t[j] - t[i]); break
            j += 1
        else:
            miss += 1
    work = df.y.values == 0
    starts = int(np.sum(dec[1:] & ~dec[:-1] & work[1:]))
    return delays, miss, starts, float(work.sum() * 0.1)


def summarize(D, col_dec):
    dl, ms, fs, wt = [], 0, 0, 0.0
    for _, g in D.groupby("session"):
        g = g.sort_values("t"); d, m, s, w = events(g, g[col_dec].values)
        dl += d; ms += m; fs += s; wt += w
    n = len(dl) + ms
    return dict(onsets=n, detected=len(dl), miss_rate=round(ms / max(n, 1), 3), delay_median=round(float(np.median(dl)), 2) if dl else None,
                delay_p90=round(float(np.percentile(dl, 90)), 2) if dl else None, false_starts_per_h=round(fs / max(wt / 3600, 1e-9), 2),
                work_h=round(wt / 3600, 2))


SKEL_FEATURES = ["yaw_robot", "yaw_vel", "yaw_rate", "lean", "hip_rel", "wrist_up", "reach", "knee", "sk_age"]


def main(cv="env", thr=0.8, feats="all"):
    """feats: all (laser track, map and 3D skeleton) or noskel (laser track and map only; ablation)."""
    D = load(); FE = PS.FEATURES if feats == "all" else [f for f in PS.FEATURES if f not in SKEL_FEATURES]
    X = D[FE].values; y = D.y.values
    key = {"env": "env", "clip": "pick_clip"}[cv]
    D["p"] = np.nan
    for g in sorted(D[key].unique()):
        te = (D[key] == g).values
        if y[~te].min() == y[~te].max():
            continue
        m = model().fit(X[~te], y[~te]); D.loc[te, "p"] = m.predict_proba(X[te])[:, 1]
    D = D[D.p.notna()].copy()
    D["ps"] = D.p
    for s, g in D.groupby("session"):                                   # exponential smoothing of the probability (0.3 s)
        g = g.sort_values("t"); D.loc[g.index, "ps"] = pd.Series(g.p.values).ewm(alpha=0.3).mean().values
    sweep = []
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        D["dec_model"] = False
        for s, g in D.groupby("session"):
            g = g.sort_values("t"); D.loc[g.index, "dec_model"] = decisions(g.t.values, g.ps.values, th, T_C)
        sweep.append(dict(threshold=th, **summarize(D, "dec_model")))
    D["dec_model"] = False
    for s, g in D.groupby("session"):
        g = g.sort_values("t"); D.loc[g.index, "dec_model"] = decisions(g.t.values, g.ps.values, thr, T_C)
    D["dec_rule"] = D.rob_beh.isin(["FOLLOW"]).values                    # the on-line rule (recorded robot behaviour)
    # a FOLLOW that merely continues from a previous transit is not a new decision: count only HOLD -> FOLLOW switches
    res = dict(cv=cv, threshold=thr, sessions=int(D.session.nunique()), steps=int(len(D)),
               auc=round(float(roc_auc_score(D.y, D.p)), 4), model=summarize(D, "dec_model"), rule=summarize(D, "dec_rule"))
    per = {}
    for g, h in D.groupby(key):
        per[str(g)] = dict(auc=round(float(roc_auc_score(h.y, h.p)), 4) if h.y.nunique() > 1 else None, model=summarize(h, "dec_model"), rule=summarize(h, "dec_rule"))
    res["per_" + key] = per; res["sweep"] = sweep
    sfx = "" if feats == "all" else "_" + feats
    res["features"] = FE
    json.dump(res, open(f"{ROOT}/results_v2/picker_state_{cv}{sfx}.json", "w"), indent=1)
    D[["session", "t", "y", "work", "onset", "p", "ps", "dec_model", "dec_rule", "tag", "env", "pick_clip"]].to_csv(f"{ROOT}/results_v2/picker_state_{cv}{sfx}_pred.csv.gz", index=False)
    final = model().fit(X, y); final._feature_subsample_rng = None   # fitting-only state; keeps the file loadable with numpy 1.x
    joblib.dump(dict(model=final, features=FE, threshold=thr, t_conf=T_C), f"{ROOT}/data/v2/picker_state_model{sfx}.joblib")
    print(json.dumps({k: res[k] for k in ("cv", "sessions", "steps", "auc", "model", "rule")}, indent=1))
    for r in sweep:
        print("  theta %.2f  delay median %s  p90 %s  miss %.3f  false starts/h %.1f" % (r["threshold"], r["delay_median"], r["delay_p90"], r["miss_rate"], r["false_starts_per_h"]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "env", feats=sys.argv[2] if len(sys.argv) > 2 else "all")
