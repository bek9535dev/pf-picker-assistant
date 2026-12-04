"""Statistics of the closed-loop experiments.

Reads results/episodes.jsonl and results/trajectories/*.csv and writes
  results/summary_by_method_scenario.csv   means, standard deviations and Wilson intervals
  results/summary_by_method.csv            pooled over the three scenarios
  results/paired_tests.csv                 the proposed method against every other method (McNemar / Wilcoxon, Holm)
  results/episode_metrics.csv              all per-episode metrics including the re-positioning motion
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, glob, math, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest

ROOT = _PF + "/results"
ORDER = ["PROPOSED", "NO_MOTION", "NO_HOLD", "FIXED_CAM", "NO_SIDE", "APP_REID", "BOOST", "POS_GATE"]
WORK = ("pick", "micro", "visit")

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def repositioning(tr):
    """Robot motion while the picker works at a pick location (picking, small repositioning, putting items into the
    basket) after the robot has come to rest at that location: path length (m), rotation (rad), number of starts."""
    t = tr.t.values; x = tr.x.values; y = tr.y.values; yaw = tr.yaw.values; v = np.abs(tr.v.values); tag = tr.picker_tag.values
    work = np.isin(tag, WORK)
    path = rot = 0.0; starts = 0; i = 0; n = len(t)
    while i < n:
        if not work[i]:
            i += 1; continue
        j = i
        while j < n and work[j]:
            j += 1
        # first rest: speed below 0.03 m/s for 0.5 s
        rest = None; c = 0
        for k in range(i, j):
            c = c + 1 if v[k] < 0.03 else 0
            if c >= 5:
                rest = k; break
        if rest is not None:
            moving = False
            for k in range(rest + 1, j):
                path += math.hypot(x[k] - x[k - 1], y[k] - y[k - 1])
                rot += abs((yaw[k] - yaw[k - 1] + math.pi) % (2 * math.pi) - math.pi)
                if not moving and v[k] > 0.1:
                    moving = True; starts += 1
                elif moving and v[k] < 0.03:
                    moving = False
        i = j
    return path, rot, starts

def load():
    rows = [json.loads(l) for l in open(f"{ROOT}/episodes.jsonl")]
    E = pd.DataFrame(rows).drop_duplicates(["method", "scen", "seed"], keep="last")
    rp = []
    for _, r in E.iterrows():
        f = f"{ROOT}/trajectories/{r.method}_{r.scen}_{r.seed}.csv"
        if os.path.exists(f):
            p, q, s = repositioning(pd.read_csv(f)); rp.append((p, q, s))
        else:
            rp.append((np.nan, np.nan, np.nan))
    E["repos_path"], E["repos_rot"], E["repos_starts"] = zip(*rp)
    E["wrong_pct"] = 100 * E.wrong_frac; E["in_view_pct"] = 100 * E.in_view_frac
    # contacts while the base moved (translation or rotation) are caused by the robot; contacts with the base at rest
    # are caused by a simulated person walking into the standing robot and are reported separately
    E["n_contact_moving"] = [sum(1 for c in cs if abs(c["robot_v"]) > 0.02 or abs(c["robot_w"]) > 0.05) for cs in E.contacts]
    E["n_contact_rest"] = E.n_contact - E.n_contact_moving
    for k in ("amb_follow_t", "amb_wrong_t"):
        E[k] = E[k].fillna(0.0) if k in E else 0.0
    E["success"] = (E.picker_done & (E.final_label == 0) & (E.dist_end < 3.5) & (E.n_contact_moving == 0)).astype(int)
    E["success_strict"] = (E.success.astype(bool) & (E.n_contact == 0)).astype(int)
    return E

METRICS = ["success", "wrong_pct", "n_wrong_switch", "uncertain_t", "lost_t", "in_view_pct", "repos_path", "repos_rot", "repos_starts",
           "path", "n_starts", "rms_jerk", "min_clear", "intr_t", "n_contact", "n_contact_moving", "n_contact_rest", "success_strict",
           "amb_follow_t", "amb_wrong_t", "fd_mean", "picker_wait_t", "coworker_wait_t", "t_end"]

def summarize(E, keys):
    out = []
    for k, g in E.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        r = dict(zip(keys, k)); r["n"] = len(g)
        lo, hi = wilson(int(g.success.sum()), len(g)); r["success_rate"] = g.success.mean(); r["success_lo"] = lo; r["success_hi"] = hi
        for m in METRICS[1:]:
            r[f"{m}_mean"] = g[m].mean(); r[f"{m}_sd"] = g[m].std()
        out.append(r)
    S = pd.DataFrame(out)
    S["order"] = S.method.map({m: i for i, m in enumerate(ORDER)})
    return S.sort_values(["order"] + [k for k in keys if k != "method"]).drop(columns="order")

def paired(E):
    out = []
    P = E[E.method == "PROPOSED"].set_index(["scen", "seed"])
    for m in ORDER[1:]:
        O = E[E.method == m].set_index(["scen", "seed"])
        idx = P.index.intersection(O.index)
        if len(idx) < 3:
            continue
        a, b = P.loc[idx], O.loc[idx]
        # McNemar exact test on success
        n01 = int(((a.success == 1) & (b.success == 0)).sum()); n10 = int(((a.success == 0) & (b.success == 1)).sum())
        p_mc = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        out.append(dict(comparison=f"PROPOSED vs {m}", metric="success", n=len(idx), proposed=a.success.mean(), other=b.success.mean(),
                        stat=f"b={n01}, c={n10}", p=p_mc))
        for met in ["wrong_pct", "lost_t", "in_view_pct", "repos_path", "repos_starts", "path", "min_clear", "picker_wait_t", "coworker_wait_t"]:
            x, y = a[met].values.astype(float), b[met].values.astype(float); ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 3 or np.allclose(x[ok], y[ok]):
                p = 1.0; st = "n/a"
            else:
                w = wilcoxon(x[ok], y[ok], zero_method="zsplit"); p = float(w.pvalue); st = f"W={w.statistic:.1f}"
            out.append(dict(comparison=f"PROPOSED vs {m}", metric=met, n=int(ok.sum()), proposed=float(np.mean(x[ok])), other=float(np.mean(y[ok])), stat=st, p=p))
    T = pd.DataFrame(out)
    # Holm correction within every metric over the comparisons
    T["p_holm"] = np.nan
    for met, g in T.groupby("metric"):
        order = g.p.sort_values().index; m = len(order); prev = 0.0
        for i, ix in enumerate(order):
            val = min(1.0, max(prev, (m - i) * T.loc[ix, "p"])); T.loc[ix, "p_holm"] = val; prev = val
    return T

def decisions():
    """Identity decisions of every method (re-acquisitions, switches and resolved ambiguity events) and their correctness."""
    rows = []
    for f in glob.glob(f"{ROOT}/trajectories/events_*.csv"):
        m, sc, sd = os.path.basename(f)[7:-4].rsplit("_", 2)
        ev = pd.read_csv(f)
        if "chosen_label" not in ev:
            continue
        ev = ev[ev.chosen_label.notna()]
        for _, e in ev.iterrows():
            rows.append(dict(method=m, scen=sc, seed=int(sd), kind=e.get("kind", ""), chosen=int(e.chosen_label),
                             correct=int(e.chosen_label == 0), duration=e.get("duration", np.nan)))
    D = pd.DataFrame(rows)
    if D.empty:
        return D
    D.to_csv(f"{ROOT}/identity_decisions.csv", index=False)
    S = D.groupby(["method", "scen"]).agg(n=("correct", "size"), accuracy=("correct", "mean"), median_delay=("duration", "median")).reset_index()
    S["order"] = S.method.map({m: i for i, m in enumerate(ORDER)}); S = S.sort_values(["order", "scen"]).drop(columns="order")
    S.to_csv(f"{ROOT}/identity_decisions_summary.csv", index=False)
    return S

def main():
    E = load(); E.to_csv(f"{ROOT}/episode_metrics.csv", index=False)
    S2 = decisions()
    if len(S2):
        print(S2.round(3).to_string(index=False))
    S1 = summarize(E, ["method", "scen"]); S1.to_csv(f"{ROOT}/summary_by_method_scenario.csv", index=False)
    S0 = summarize(E, ["method"]); S0.to_csv(f"{ROOT}/summary_by_method.csv", index=False)
    T = paired(E); T.to_csv(f"{ROOT}/paired_tests.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["method", "scen", "n", "success_rate", "wrong_pct_mean", "n_wrong_switch_mean", "uncertain_t_mean", "lost_t_mean", "in_view_pct_mean",
            "repos_path_mean", "repos_starts_mean", "path_mean", "min_clear_mean", "picker_wait_t_mean", "t_end_mean"]
    print(S1[cols].round(2).to_string(index=False))
    print(S0[[c for c in cols if c != "scen"]].round(2).to_string(index=False))
    print(T.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
