"""Pairwise verification of the motion-signature cues on the dataset.

Every window estimate (15 s) of a feature is compared with every non-overlapping window estimate of the same session
using the log-likelihood ratio of the proposed model (Equation (llr)): one window plays the stored model of a person,
the other the candidate. Pairs of the same person are positives, pairs of different people negatives. The result is
the ROC AUC per scenario for cruise speed, step length and their sum (pairs where both are available).

    python cue_pairs.py   ->  data/cue_pairwise.csv (all pairs), data/cue_pairwise_auc.csv
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, math, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import identity as ID

DATA = _PF + "/data"

def llr(x, n, xr, nr, p):
    s = p["s_win"] * float(np.clip(math.sqrt(p["n_ref"] / max(n, 1)), 1.0, 3.0))
    sT = p["s_win"] * float(np.clip(math.sqrt(p["n_ref"] / max(nr, 1)), 0.5, 3.0))
    return float(np.clip(ID.gauss_llr(x, xr, math.sqrt(s * s + sT * sT), p["mu_pop"], p["s_pop"]), -3.0, 3.0))

def main():
    P = json.load(open(f"{DATA}/identity_model.json")); MW = pd.read_csv(f"{DATA}/motion_windows.csv")
    rows = []
    for (sc, seed), g in MW.groupby(["scenario", "seed"]):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(len(g)):
                a, b = g.iloc[i], g.iloc[j]
                if i == j or abs(a.t_end - b.t_end) < 15.0:
                    continue
                r = dict(scenario=sc, seed=seed, person_candidate=int(a.person), person_reference=int(b.person), same=int(a.person == b.person))
                for k in ("v_cruise", "step"):
                    if a[k] == a[k] and b[k] == b[k]:
                        r[k] = llr(a[k], a[f"n_{k}"], b[k], b[f"n_{k}"], P["motion"][k])
                if len(r) > 5:
                    rows.append(r)
    D = pd.DataFrame(rows)
    D["motion"] = D[["v_cruise", "step"]].sum(axis=1, min_count=2)
    D.to_csv(f"{DATA}/cue_pairwise.csv", index=False)
    res = []
    for sc in ["S1", "S2", "S3", "all"]:
        g = D if sc == "all" else D[D.scenario == sc]
        for cue in ("v_cruise", "step", "motion"):
            gg = g.dropna(subset=[cue])
            if gg.same.nunique() == 2:
                res.append(dict(scenario=sc, cue=cue, auc=round(roc_auc_score(gg.same, gg[cue]), 4), n_pairs=len(gg), n_same=int(gg.same.sum())))
    R = pd.DataFrame(res); R.to_csv(f"{DATA}/cue_pairwise_auc.csv", index=False)
    print(R.to_string(index=False))

if __name__ == "__main__":
    main()
