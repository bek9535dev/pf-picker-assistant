"""Risk-coverage comparison of the identification methods in open loop (Part A1 of the revision).

Input: per-step records of analysis/replay_v3.sh (results_v2/replay_v3/<split>_<env>_steps.csv.gz), one row per 0.1 s
after the enrolment. A method with a confidence score s and a reject threshold c commits a target at a step if its
own identity state commits a target that carries a person (as in Table 6) and s >= c; otherwise it rejects (the robot
would hold).
    coverage = committed time / time after the enrolment          risk = wrong time / committed time
Score functions
  APP_REID, BOOST  p      probability of the followed track under the method's own classifier (last observation of
                          the track carried forward; 0.5 before the first observation)
                   margin p minus the best probability of another visible track (carried forward)
                   +close variants: multiplied by 1 - exp(-t/tau_c), t = time since another track came within 0.8 m
  POS_GATE         exp(-dt_loss / tau) after a re-acquisition (dt_loss = duration of the loss; 1 before any loss),
                   optionally multiplied by exp(-d^2 / (2 s^2)) (d = distance to the prediction), 1 / n_gate, or the
                   close-encounter factor
  PROPOSED         posterior: P_b while an event is open (target = most probable candidate), the posterior at the last
                   commit while TRACK; the frozen operating point (the published decision rule) is reported separately
The score function of every baseline (and its parameter) is chosen on the calibration split by the smallest AURC and
then applied unchanged to the test split. AURC = mean selective risk over the coverage range [0.05, c_max], c_max the
smallest maximum coverage of the compared methods. Risk at matched coverage: the threshold of a baseline is set so
that its coverage equals the coverage of the proposed operating point on the same sessions (per bootstrap sample).
CIs: 2000 bootstrap resamplings of the sessions.
    python risk_coverage.py   -> results_v2/risk_coverage_{select,summary,curves}.csv
"""
import os, sys, glob, json, numpy as np, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = f"{ROOT}/results_v2/replay_v3"; OUT = f"{ROOT}/results_v2"
BASE = ["APP_REID", "BOOST", "POS_GATE"]; NB = int(os.environ.get("NBOOT", 2000)); RNG = np.random.default_rng(20261130)
C_LO = 0.05


def load(split):
    fs = sorted(glob.glob(f"{R}/{split}_E[123]*_steps.csv.gz"))
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D = D[D.method.isin(BASE + ["PROPOSED"])].copy()
    D["sess"] = D.session
    return D


def prep(D):
    """Per method: committed label (picker 0 / other >0 / none -1) and the raw features of the score functions."""
    out = {}
    for m, g in D.groupby("method"):
        g = g.sort_values(["sess", "t"]).copy()
        if m == "PROPOSED":
            amb = g.state.isin(["AMBIG", "VERIFY"])
            g["label"] = np.where(amb, g.map_lab, np.where(g.tstate == "TRACK", g.lab, -2))
            g["s_post"] = np.where(amb, g.p_b, g.commit_score)
            g["frozen"] = ((g.tstate == "TRACK") & (g.lab >= 0)).astype(int)
            g["frozen_wrong"] = ((g.tstate == "TRACK") & (g.lab > 0)).astype(int)
        else:
            g["label"] = np.where(g.tstate == "TRACK", g.lab, -2)
            for c in ("p_carry", "margin"):
                g[c + "_f"] = g.groupby(["sess", "tid"])[c].ffill()
            g["p_f"] = g.p_carry_f.fillna(0.5); g["m_f"] = g.margin_f.fillna(0.0)
        out[m] = g
    return out


def scores(m, g):
    """Candidate score functions of a method: dict name -> array."""
    S = {}
    close = lambda tc: 1.0 - np.exp(-g.t_since_close.values / tc)
    if m == "PROPOSED":
        S["posterior"] = g.s_post.fillna(0.0).values
    elif m in ("APP_REID", "BOOST"):
        S["p"] = g.p_f.values; S["margin"] = g.m_f.values
        for tc in (2.0, 5.0, 10.0):
            S[f"p*close{tc:g}"] = g.p_f.values * close(tc); S[f"margin*close{tc:g}"] = (g.m_f.values + 1) / 2 * close(tc)
    else:
        dt_ = g.reacq_dt.fillna(0.0).values; d = g.reacq_d.fillna(0.0).values; n = g.reacq_n.fillna(1).clip(lower=1).values
        for tau in (0.5, 1.0, 2.0, 4.0):
            base = np.exp(-dt_ / tau); S[f"exp(-dt/{tau:g})"] = base
            for sg in (0.3, 0.6):
                S[f"exp(-dt/{tau:g})*gauss(d,{sg:g})"] = base * np.exp(-d ** 2 / (2 * sg ** 2))
            S[f"exp(-dt/{tau:g})/n"] = base / n
            for tc in (2.0, 5.0, 10.0):
                S[f"exp(-dt/{tau:g})*close{tc:g}"] = base * close(tc)
    return S


def curve(lab, s, total, grid=None):
    """Coverage and risk for thresholds at the score quantiles. lab: committed label (-2 none, -1 nobody, 0 picker, >0
    other); a step counts as committed only if lab >= 0."""
    ok = lab >= 0; s = np.where(ok, s, -np.inf); order = np.argsort(-s, kind="stable")
    so = s[order]; w = (lab[order] > 0).astype(float); c = ok[order].astype(float)
    cc = np.cumsum(c); cw = np.cumsum(w)
    # thresholds at the end of every block of equal scores
    last = np.r_[so[1:] != so[:-1], True] & np.isfinite(so)
    cov = cc[last] / total; risk = cw[last] / np.maximum(cc[last], 1)
    return cov, risk, so[last]


def aurc(cov, risk, lo, hi):
    if hi <= lo or len(cov) == 0:
        return np.nan
    x = np.linspace(lo, hi, 200); r = np.interp(x, cov, risk)
    return float(r.mean())


def risk_at(cov, risk, c):
    if len(cov) == 0 or c > cov.max() + 1e-9:
        return np.nan
    return float(np.interp(c, cov, risk))


def sess_arrays(g, s):
    """Per session index ranges for fast bootstrap."""
    lab = g.label.values.astype(int); sess = g.sess.values
    idx = {k: np.where(sess == k)[0] for k in pd.unique(sess)}
    return lab, s, idx


def evaluate(P, choice, sessions, n_boot=NB, scen=None):
    """AURC and risk at the proposed coverage for the chosen score of every method, with bootstrap CIs."""
    res = {}; prop = P["PROPOSED"]
    def stats(sel):
        out = {}
        gp = prop[prop.sess.isin(sel)]; tot = len(gp)
        c_star = gp.frozen.sum() / tot; r_star = gp.frozen_wrong.sum() / max(gp.frozen.sum(), 1)
        out["PROPOSED_op"] = (c_star, r_star)
        curves = {}
        for m, (name, _) in choice.items():
            g = P[m]; g = g[g.sess.isin(sel)]; s = scores(m, g)[name]
            curves[m] = curve(g.label.values.astype(int), s, len(g))
        hi = min(cv.max() for cv, _, _ in curves.values())
        for m, (cv, rk, th) in curves.items():
            out[m] = (aurc(cv, rk, C_LO, hi), risk_at(cv, rk, c_star), cv.max(), hi)
        return out, curves
    point, curves = stats(sessions)
    boots = []
    for b in range(n_boot):
        sel = RNG.choice(sessions, len(sessions), replace=True)
        # duplicated sessions: concatenate copies
        st, _ = stats_dup(P, choice, sel)
        boots.append(st)
    return point, boots, curves


def stats_dup(P, choice, sel):
    """Statistics on a bootstrap sample of sessions (with repetitions)."""
    cnt = pd.Series(sel).value_counts()
    out = {}; prop = P["PROPOSED"]
    w = prop.sess.map(cnt).fillna(0).values
    tot = w.sum(); c_star = (prop.frozen.values * w).sum() / tot; r_star = (prop.frozen_wrong.values * w).sum() / max((prop.frozen.values * w).sum(), 1)
    out["PROPOSED_op"] = (c_star, r_star); curves = {}
    for m, (name, _) in choice.items():
        g = P[m]; wm = g.sess.map(cnt).fillna(0).values; keep = wm > 0
        lab = np.repeat(g.label.values.astype(int)[keep], wm[keep].astype(int))
        s = np.repeat(scores(m, g)[name][keep], wm[keep].astype(int))
        curves[m] = curve(lab, s, len(lab))
    hi = min(cv.max() for cv, _, _ in curves.values())
    for m, (cv, rk, th) in curves.items():
        out[m] = (aurc(cv, rk, C_LO, hi), risk_at(cv, rk, c_star), cv.max(), hi)
    return out, curves


def select(Pc):
    """Score function of every method: smallest AURC on the calibration split (coverage range shared by all
    candidate functions of the method and the proposed curve)."""
    rows = []; choice = {}
    prop = Pc["PROPOSED"]; cvp, rkp, _ = curve(prop.label.values.astype(int), scores("PROPOSED", prop)["posterior"], len(prop))
    for m in BASE + ["PROPOSED"]:
        g = Pc[m]; S = scores(m, g); cur = {k: curve(g.label.values.astype(int), v, len(g)) for k, v in S.items()}
        hi = min([cvp.max()] + [c[0].max() for c in cur.values()])
        best = None
        for k, (cv, rk, th) in cur.items():
            a = aurc(cv, rk, C_LO, hi); rows.append(dict(method=m, score=k, aurc_calib=a, cov_max=cv.max(), range_hi=hi))
            if best is None or a < best[1]:
                best = (k, a)
        choice[m] = best
    return choice, pd.DataFrame(rows)


if __name__ == "__main__":
    Dc = load("calib"); Dt = load("test")
    Pc = prep(Dc); Pt = prep(Dt)
    choice, sel = select(Pc); sel.to_csv(f"{OUT}/risk_coverage_select.csv", index=False)
    print("selected on calibration split:", {m: c[0] for m, c in choice.items()})
    rows = []; curves_out = []
    for sc in ["all", "S1", "S2", "S3"]:
        P = {m: (g if sc == "all" else g[g.scen == sc]) for m, g in Pt.items()}
        sessions = np.array(sorted(P["PROPOSED"].sess.unique()))
        if len(sessions) == 0:
            continue
        point, boots, curves = evaluate(P, choice, sessions, n_boot=NB)
        c_star, r_star = point["PROPOSED_op"]
        bs = np.array([b["PROPOSED_op"] for b in boots])
        rows.append(dict(scen=sc, method="PROPOSED (operating point)", score="frozen decision rule", coverage=c_star, risk=r_star,
                         risk_lo=np.percentile(bs[:, 1], 2.5), risk_hi=np.percentile(bs[:, 1], 97.5), aurc=np.nan, aurc_lo=np.nan, aurc_hi=np.nan,
                         cov_max=np.nan, n_sessions=len(sessions)))
        for m in ["PROPOSED"] + BASE:
            a, r, cmax, hi = point[m]; B = np.array([b[m] for b in boots], float)
            d = B[:, 1] - np.array([b["PROPOSED_op"][1] for b in boots])     # risk difference to the proposed point
            rows.append(dict(scen=sc, method=m, score=choice[m][0], coverage=c_star, risk=r,
                             risk_lo=np.nanpercentile(B[:, 1], 2.5), risk_hi=np.nanpercentile(B[:, 1], 97.5),
                             diff_vs_op=r - r_star, diff_lo=np.nanpercentile(d, 2.5), diff_hi=np.nanpercentile(d, 97.5),
                             aurc=a, aurc_lo=np.nanpercentile(B[:, 0], 2.5), aurc_hi=np.nanpercentile(B[:, 0], 97.5), cov_max=cmax,
                             aurc_range_hi=hi, n_sessions=len(sessions)))
            cv, rk, th = curves[m]
            k = np.unique(np.linspace(0, len(cv) - 1, min(len(cv), 300)).astype(int))
            curves_out.append(pd.DataFrame(dict(scen=sc, method=m, coverage=cv[k], risk=rk[k], threshold=th[k])))
        print(sc, "done", flush=True)
    S = pd.DataFrame(rows); S.to_csv(f"{OUT}/risk_coverage_summary.csv", index=False)
    pd.concat(curves_out).to_csv(f"{OUT}/risk_coverage_curves.csv", index=False)
    print(S.round(4).to_string(index=False))
