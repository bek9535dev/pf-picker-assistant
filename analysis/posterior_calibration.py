"""Calibration of the posterior of the proposed identification model (Part A2 of the revision).

Input: posterior snapshots of the ambiguity events, every 1 s of event age (results_v2/replay_v3/<split>_<env>_snap.jsonl,
written by identity.py with PF_CALIB_DUMP during analysis/replay_v3.sh; method PROPOSED). For every snapshot the
posterior is recomputed from the logged log-priors and summed cue LLRs (Eq. posterior), so that alternative
combinations can be evaluated on exactly the same events:
  published   P_i ~ w_i exp(sum_k L_ik), P_0 ~ w_0
  temperature P_i ~ w_i exp(sum_k L_ik / T), T fitted by minimising the NLL of the true hypothesis on the calibration split
  bivariate   the two independent laser motion terms (cruise speed, step length) replaced by one bivariate Gaussian LLR
              with the within-person and between-person correlations measured on the calibration split
Outcomes: P_b (most probable candidate) vs. "candidate b carries the picker"; P_0 vs. "no candidate carries the picker".
Metrics: reliability diagram (10 equal-width bins with counts), ECE (bin-weighted |accuracy - confidence|), MCE (max over
bins with >= 20 snapshots), Brier score; 95% CIs from 2000 bootstrap resamplings of the sessions.
Cue correlations (calibration split): within-person correlation (window estimates minus the person's mean in the
session) and between-person correlation (person means) of cruise speed, laser step length and trunk lean.
    python posterior_calibration.py  -> results_v2/calib_posterior_{summary,reliability}.csv, results_v2/cue_correlation.csv
"""
import os, glob, json, math, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = f"{ROOT}/results_v2/replay_v3"; OUT = f"{ROOT}/results_v2"; NB = int(os.environ.get("NBOOT", 2000))
RNG = np.random.default_rng(20261130)
P = json.load(open(os.environ.get("PF_ID_PARAMS", f"{ROOT}/data/v2/identity_model.json")))


def load(split):
    rows = []
    for f in sorted(glob.glob(f"{R}/{split}_E[123]*_snap.jsonl")):
        for line in open(f):
            d = json.loads(line)
            if d.get("m", "PROPOSED") == "PROPOSED" and d["cands"]:
                rows.append(d)
    return rows


# ---------------------------------------------------------------- cue correlation and the bivariate motion LLR
def cue_correlation():
    M = pd.read_csv(f"{ROOT}/results_v2/calib_motion_windows.csv")
    M = M[(M.n_v_cruise > 0) & (M.n_step > 0)].dropna(subset=["v_cruise", "step"])
    Sk = pd.read_csv(f"{ROOT}/results_v2/calib_skeleton_windows.csv").dropna(subset=["lean"])
    key = ["session", "person"]
    W = M.copy()
    for c in ("v_cruise", "step"):
        W[c + "_d"] = W[c] - W.groupby(key)[c].transform("mean")
    # lean windows matched to the nearest motion window of the same person within 5 s
    Sk = Sk.rename(columns={"t0": "t_sk"}); Sk["t_mid"] = Sk.t_sk + 2.0
    J = pd.merge_asof(W.sort_values("t_end"), Sk[key + ["t_mid", "lean"]].sort_values("t_mid"), left_on="t_end",
                      right_on="t_mid", by=key, direction="nearest", tolerance=5.0).dropna(subset=["lean"])
    J["lean_d"] = J.lean - J.groupby(key).lean.transform("mean")
    within = J[["v_cruise_d", "step_d", "lean_d"]].corr()
    means = pd.concat([M.groupby(key)[["v_cruise", "step"]].mean(), Sk.groupby(key)[["lean"]].mean()], axis=1).dropna()
    between = means.corr()
    rows = []
    names = {"v_cruise": "cruise speed", "step": "laser step length", "lean": "trunk lean"}
    for a in names:
        for b in names:
            rows.append(dict(kind="within-person", a=names[a], b=names[b], r=within.loc[a + "_d", b + "_d"], n=len(J)))
            rows.append(dict(kind="between-person", a=names[a], b=names[b], r=between.loc[a, b], n=len(means)))
    C = pd.DataFrame(rows); C.to_csv(f"{OUT}/cue_correlation.csv", index=False)
    r_w = float(np.corrcoef(W.v_cruise_d, W.step_d)[0, 1])            # all motion windows (larger n than the matched set)
    r_b = float(M.groupby(key)[["v_cruise", "step"]].mean().corr().iloc[0, 1])
    return C, r_w, r_b


def biv_llr(mv, r_w, r_b, eps=0.05):
    """Joint robust LLR of (cruise speed, step length) with correlated within-person errors and correlated population.
    mv: {"v_cruise": [x, n, xT, nT], "step": [...]}; the per-cue standard deviations are those of the published
    independent terms (identity.evidence)."""
    pm = P["motion"]; x = []; mt = []; st = []; mp = []; sp = []
    for k in ("v_cruise", "step"):
        xx, n, xT, nT = mv[k]; p = pm[k]
        s = p["s_win"] * float(np.clip(math.sqrt(p["n_ref"] / max(n, 1)), 1.0, 3.0))
        sT = p["s_win"] * float(np.clip(math.sqrt(p["n_ref"] / max(nT, 1)), 0.5, 3.0))
        x.append(xx); mt.append(xT); st.append(math.sqrt(s * s + sT * sT)); mp.append(p["mu_pop"]); sp.append(p["s_pop"])
    x, mt, st, mp, sp = map(np.array, (x, mt, st, mp, sp))
    St = np.array([[st[0] ** 2, r_w * st[0] * st[1]], [r_w * st[0] * st[1], st[1] ** 2]])
    Sp = np.array([[sp[0] ** 2, r_b * sp[0] * sp[1]], [r_b * sp[0] * sp[1], sp[1] ** 2]]) + St
    def npdf(v, mu, S):
        d = v - mu; return math.exp(-0.5 * d @ np.linalg.solve(S, d)) / (2 * math.pi * math.sqrt(np.linalg.det(S)))
    area = (8 * sp[0]) * (8 * sp[1])
    l1 = (1 - eps) * npdf(x, mt, St) + eps / area; l0 = (1 - eps) * npdf(x, mp, Sp) + eps / area
    return float(np.clip(math.log(l1) - math.log(l0), -6.0, 6.0))


# ---------------------------------------------------------------- posterior of a snapshot under a combination rule
def posterior(d, T=1.0, biv=None):
    lw = np.array([c["lw"] for c in d["cands"]]); e = []
    for c in d["cands"]:
        ee = c["e"]
        if biv is not None and "v_cruise" in c["mot"] and "step" in c["mot"] and "v_cruise" in c["llr"] and "step" in c["llr"]:
            ee = ee - c["llr"]["v_cruise"] - c["llr"]["step"] + biv_llr(c["mot"], *biv)
        e.append(ee)
    S = np.r_[lw + np.array(e) / T, d["lw0"]]; S = S - S.max(); p = np.exp(S); p /= p.sum()
    return p[:-1], p[-1]


def table(snaps, T=1.0, biv=None):
    rows = []
    for d in snaps:
        pc, p0 = posterior(d, T, biv); lab = np.array([c["lab"] for c in d["cands"]])
        b = int(np.argmax(pc))
        rows.append(dict(s=d["s"], scen=d["s"].split("_")[1], p_b=pc[b], y_b=int(lab[b] == 0), p_0=p0, y_0=int(not (lab == 0).any()),
                         nll=-math.log(max(pc[lab == 0].sum() if (lab == 0).any() else p0, 1e-12))))
    return pd.DataFrame(rows)


def metrics(p, y, bins=10, min_n=20):
    edges = np.linspace(0, 1, bins + 1); k = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0; mce = 0.0; rel = []
    for i in range(bins):
        m = k == i; n = int(m.sum())
        if n:
            gap = abs(y[m].mean() - p[m].mean()); ece += n / len(p) * gap
            if n >= min_n:
                mce = max(mce, gap)
            rel.append(dict(bin=i, lo=edges[i], hi=edges[i + 1], n=n, conf=p[m].mean(), acc=y[m].mean()))
    return ece, mce, float(np.mean((p - y) ** 2)), rel


def boot(Tb, col_p, col_y):
    sess = Tb.s.unique(); idx = {s: np.where(Tb.s.values == s)[0] for s in sess}; p = Tb[col_p].values; y = Tb[col_y].values
    B = []
    for _ in range(NB):
        sel = RNG.choice(sess, len(sess), replace=True); ii = np.concatenate([idx[s] for s in sel])
        e, m, br, _ = metrics(p[ii], y[ii]); B.append((e, m, br))
    return np.percentile(np.array(B), [2.5, 97.5], axis=0)


if __name__ == "__main__":
    C, r_w, r_b = cue_correlation()
    print("cue correlation (calibration split)"); print(C.pivot_table(index=["kind", "a"], columns="b", values="r").round(3))
    print(f"cruise speed vs step length: within r = {r_w:.3f}, between r = {r_b:.3f}")
    cal = load("calib"); tst = load("test"); print(len(cal), "calibration and", len(tst), "test snapshots")
    Tc = None
    # temperature on the calibration split
    def nll(T):
        return table(cal, T=T).nll.mean()
    opt = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded", options=dict(xatol=1e-3))
    T_fit = float(opt.x); print("fitted temperature", round(T_fit, 3))
    variants = {"published": dict(), f"temperature T={T_fit:.2f}": dict(T=T_fit), "bivariate motion LLR": dict(biv=(r_w, r_b))}
    summ = []; rel_rows = []
    for name, kw in variants.items():
        for split, snaps in (("calib", cal), ("test", tst)):
            Tb = table(snaps, **kw)
            for sc in ["all", "S1", "S2", "S3"]:
                g = Tb if sc == "all" else Tb[Tb.scen == sc]
                if not len(g):
                    continue
                for tgt, cp, cy in (("P_b", "p_b", "y_b"), ("P_null", "p_0", "y_0")):
                    e, m, br, rel = metrics(g[cp].values, g[cy].values)
                    lo, hi = boot(g, cp, cy) if split == "test" else (np.full(3, np.nan), np.full(3, np.nan))
                    summ.append(dict(variant=name, split=split, scen=sc, target=tgt, n=len(g), n_sessions=g.s.nunique(),
                                     mean_conf=g[cp].mean(), accuracy=g[cy].mean(), ece=e, ece_lo=lo[0], ece_hi=hi[0], mce=m,
                                     mce_lo=lo[1], mce_hi=hi[1], brier=br, brier_lo=lo[2], brier_hi=hi[2], nll=g.nll.mean()))
                    for r in rel:
                        rel_rows.append(dict(variant=name, split=split, scen=sc, target=tgt, **r))
    S = pd.DataFrame(summ); S.to_csv(f"{OUT}/calib_posterior_summary.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(f"{OUT}/calib_posterior_reliability.csv", index=False)
    json.dump(dict(T_fit=T_fit, r_within=r_w, r_between=r_b), open(f"{OUT}/calib_posterior_fit.json", "w"), indent=1)
    print(S[(S.scen == "all")].round(3).to_string(index=False))
