"""One-at-a-time sensitivity of the leave-intention part of the proposed model (Part A4.4 of the revision), on the
cross-validated predictions by held-out environment (v2/picker_state_train.py, results_v2/picker_state_env_pred.csv.gz):
  alpha    smoothing factor of the probability (published 0.3)       x0.5, x0.75, x1.25, x1.5
  T_c      confirmation time (published 0.3 s)                        x0.5, x0.75, x1.25, x1.5
  d_leave  displacement that makes a transit a "leave" (label, 2 m)   x0.5, x0.75, x1.25, x1.5 (model retrained per value,
           same cross-validation by held-out environment)
The decision threshold kappa_l is covered by the full trade-off curve of the leave-intention figure.
    python sensitivity_leave.py -> results_v2/sensitivity_leave.csv"""
import os, sys, numpy as np, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, f"{ROOT}/v2")
import picker_state_train as T

F = (0.5, 0.75, 1.25, 1.5); THR = 0.8


def smooth(D, alpha):
    ps = np.empty(len(D))
    for _, idx in D.groupby("session").indices.items():
        ps[idx] = pd.Series(D.p.values[idx]).ewm(alpha=alpha).mean().values
    return ps


def evaluate(D, alpha=0.3, t_conf=0.3):
    D = D.sort_values(["session", "t"]).reset_index(drop=True); D["ps"] = smooth(D, alpha); D["dec"] = False
    for _, idx in D.groupby("session").indices.items():
        D.loc[idx, "dec"] = T.decisions(D.t.values[idx], D.ps.values[idx], THR, t_conf)
    return T.summarize(D, "dec")


def relabel(D, d_leave):
    """Label and onsets for another leave displacement (as picker_state.py: transit and segment displacement >= d)."""
    D = D.copy(); D["y"] = ((D.tag == "transit") & (D.seg_disp >= d_leave)).astype(int)
    D["work"] = (D.y == 0).astype(int)
    prev = D.groupby("session").y.shift(1).fillna(0).astype(int); D["onset"] = ((D.y == 1) & (prev == 0)).astype(int)
    return D


def cv_predict(D):
    FE = T.PS.FEATURES; X = D[FE].values; y = D.y.values; D = D.copy(); D["p"] = np.nan
    for g in sorted(D.env.unique()):
        te = (D.env == g).values
        D.loc[te, "p"] = T.model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return D


if __name__ == "__main__":
    # resumable: every value is written to results_v2/sens_leave/<param>_<value>.json as soon as it is done
    import json
    O = f"{ROOT}/results_v2/sens_leave"; os.makedirs(O, exist_ok=True)
    def done(name):
        return os.path.exists(f"{O}/{name}.json")
    def put(name, row):
        json.dump(row, open(f"{O}/{name}.json", "w")); print(name, row, flush=True)
    P = pd.read_csv(f"{ROOT}/results_v2/picker_state_env_pred.csv.gz")
    if not done("published"):
        put("published", dict(param="published", value=None, **evaluate(P)))
    for f in F:
        for prm, kw in (("alpha", dict(alpha=0.3 * f)), ("T_c", dict(t_conf=0.3 * f))):
            nm = f"{prm}_{0.3 * f:.3f}"
            if not done(nm):
                put(nm, dict(param=prm, value=round(0.3 * f, 3), **evaluate(P, **kw)))
    Dall = None
    for f in F:
        nm = f"d_leave_{2.0 * f:.2f}"
        if done(nm):
            continue
        if Dall is None:
            Dall = T.load()
        Dl = cv_predict(relabel(Dall, 2.0 * f)); Dl = Dl[Dl.p.notna()]
        put(nm, dict(param="d_leave", value=2.0 * f, **evaluate(Dl)))
    S = pd.DataFrame([json.load(open(f"{O}/{n}")) for n in sorted(os.listdir(O))])
    S.to_csv(f"{ROOT}/results_v2/sensitivity_leave.csv", index=False); print(S.to_string(index=False))
