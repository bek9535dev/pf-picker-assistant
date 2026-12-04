"""Closed-loop evaluation summary: one row per episode (results_v2/eval/<method>/<env>_<scen>_seed<seed>.json), means
with 95% bootstrap confidence intervals (resampling the seeds, i.e. whole episode sets of the same task), and paired
comparisons of every method with the proposed system on the same (environment, scenario, seed):
  continuous metrics  Wilcoxon signed-rank test, Holm correction over the methods
  binary metrics      exact McNemar test on the discordant pairs, Holm correction
    python eval_summary.py [reference method]  -> results_v2/eval_episodes.csv, eval_summary.csv, eval_paired.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest

ROOT = _PF + ""; EV = f"{ROOT}/results_v2/eval"
METRICS = dict(success="task success", contact="episode with a contact", n_contact="contacts", wrong_t="wrong-following time (s)",
               n_wrong_switch="switches to a wrong person", uncertain_t="ambiguity time (s)", lost_t="lost time (s)",
               lag_mean="following lag (m)", lag_p95="following lag p95 (m)", t_end="task time (s)", picker_wait_t="picker waiting (s)",
               coworker_block_t="co-workers blocked (s)", intr_t="intrusion time (s)", min_clear="minimum clearance (m)",
               path="path length (m)", n_starts="start-stop cycles", rms_jerk="RMS jerk (m/s^3)", in_view_frac="picker in camera view")
BINARY = {"success", "contact"}


def load():
    rows = []
    for f in sorted(glob.glob(f"{EV}/*/E*_S*_seed*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict) or "success" not in d:
            continue
        m = os.path.basename(os.path.dirname(f)); env, scen, seed = os.path.basename(f)[:-5].split("_"); seed = int(seed[4:])
        r = dict(method=m, env=env, scen=scen, seed=seed, **{k: d.get(k) for k in METRICS if k != "contact"})
        r["contact"] = int((d.get("n_contact") or 0) > 0); r["success"] = int(bool(d.get("success"))); r["reason"] = d.get("reason")
        rows.append(r)
    return pd.DataFrame(rows)


def boot_ci(D, col, n=2000, rng=np.random.default_rng(0)):
    seeds = D.seed.unique(); by = {s: D.loc[D.seed == s, col].astype(float).values for s in seeds}
    stats = []
    for _ in range(n):
        smp = rng.choice(seeds, len(seeds)); v = np.concatenate([by[s] for s in smp]); v = v[np.isfinite(v)]
        stats.append(v.mean() if len(v) else np.nan)
    return np.nanpercentile(stats, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); m = len(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); out[i] = run
    return out


def main(ref="PROPOSED"):
    D = load(); D.to_csv(f"{ROOT}/results_v2/eval_episodes.csv", index=False)
    print(len(D), "episodes;", D.groupby("method").size().to_dict())
    S = []
    for m, g in D.groupby("method"):
        r = dict(method=m, episodes=len(g))
        for c in METRICS:
            v = g[c].astype(float); lo, hi = boot_ci(g, c)
            r[c] = round(float(v.mean()), 4); r[c + "_lo"] = round(float(lo), 4); r[c + "_hi"] = round(float(hi), 4)
        S.append(r)
    S = pd.DataFrame(S); S.to_csv(f"{ROOT}/results_v2/eval_summary.csv", index=False)
    key = ["env", "scen", "seed"]; R = D[D.method == ref].set_index(key)
    P = []
    for m, g in D[D.method != ref].groupby("method"):
        G = g.set_index(key); idx = R.index.intersection(G.index)
        for c in METRICS:
            a, b = R.loc[idx, c].astype(float), G.loc[idx, c].astype(float); ok = a.notna() & b.notna(); a, b = a[ok], b[ok]
            if len(a) < 5:
                continue
            if c in BINARY:
                n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
                p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            else:
                p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
            P.append(dict(method=m, metric=c, pairs=len(a), ref_mean=round(float(a.mean()), 4), mean=round(float(b.mean()), 4),
                          diff=round(float((b - a).mean()), 4), p=p))
    P = pd.DataFrame(P)
    if len(P):
        P["p_holm"] = np.nan
        for c, g in P.groupby("metric"):
            P.loc[g.index, "p_holm"] = holm(g.p.values)
    P.to_csv(f"{ROOT}/results_v2/eval_paired.csv", index=False)
    cols = ["method", "episodes", "success", "contact", "wrong_t", "n_wrong_switch", "uncertain_t", "lost_t", "lag_mean", "t_end", "coworker_block_t", "intr_t"]
    print(S[cols].to_string(index=False))
    if len(P):
        print(P[P.metric.isin(["success", "wrong_t", "n_wrong_switch", "lag_mean", "t_end", "contact"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "PROPOSED")
