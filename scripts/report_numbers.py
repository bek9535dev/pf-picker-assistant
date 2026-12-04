"""Numbers quoted in the text of the Results, Discussion, Conclusions and Abstract (written to results/report_numbers.txt).
Run after analyze.py:  python report_numbers.py"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import io, contextlib, numpy as np, pandas as pd

R = _PF + "/results"
ORDER = ["PROPOSED", "NO_MOTION", "NO_HOLD", "FIXED_CAM", "NO_SIDE", "APP_REID", "BOOST", "POS_GATE"]
BASE = ["APP_REID", "BOOST", "POS_GATE"]; ABL = ["NO_MOTION", "NO_HOLD", "FIXED_CAM", "NO_SIDE"]
E = pd.read_csv(f"{R}/episode_metrics.csv"); T = pd.read_csv(f"{R}/paired_tests.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

out = io.StringIO()
with contextlib.redirect_stdout(out):
    print("episodes", len(E), E.groupby("method").size().to_dict())
    g = E.groupby("method")
    S = pd.DataFrame({"n": g.size(), "succ_k": g.success.sum(), "succ": g.success.mean() * 100, "strict_k": g.success_strict.sum(),
                      "timeouts": g.reason.apply(lambda r: (r == "timeout").sum()), "wrong": g.wrong_pct.mean(),
                      "wrong_med": g.wrong_pct.median(), "uncert": g.uncertain_t.mean(), "lost": g.lost_t.mean(),
                      "inview": g.in_view_pct.mean(), "repos": g.repos_path.mean(), "repos_med": g.repos_path.median(),
                      "starts": g.repos_starts.mean(), "rot": g.repos_rot.mean(), "path": g.path.mean(),
                      "minclr": g.min_clear.mean(), "intr": g.intr_t.mean(), "c_mov": g.n_contact_moving.sum(),
                      "c_rest": g.n_contact_rest.sum(), "c_all": g.n_contact.sum(), "pwait": g.picker_wait_t.mean(),
                      "cwait": g.coworker_wait_t.mean(), "cwait_med": g.coworker_wait_t.median(), "t_end": g.t_end.mean(),
                      "switch": g.n_wrong_switch.mean()}).reindex(ORDER)
    print("\n== pooled per method"); print(S.round(2).to_string())
    print("\n== per scenario")
    for met in ["success", "wrong_pct", "uncertain_t", "lost_t", "in_view_pct", "repos_path", "t_end", "picker_wait_t"]:
        P = E.pivot_table(index="method", columns="scen", values=met, aggfunc="mean").reindex(ORDER)
        print(f"-- {met}"); print(P.round(2).to_string())
    P = E.pivot_table(index="method", columns="scen", values="reason", aggfunc=lambda r: (r == "timeout").sum()).reindex(ORDER)
    print("-- timeouts"); print(P.to_string())
    print("\n== baselines pooled / ablations pooled (means of per-episode values)")
    for name, grp in [("baselines", BASE), ("ablations", ABL)]:
        X = E[E.method.isin(grp)]
        print(name, "wrong", round(X.wrong_pct.mean(), 2), "lost", round(X.lost_t.mean(), 1), "inview", round(X.in_view_pct.mean(), 1))
    print("\n== relative changes of the proposed method")
    p = S.loc["PROPOSED"]
    for m in ORDER[1:]:
        o = S.loc[m]
        print(f"{m:10s} wrong {100 * (p.wrong - o.wrong) / o.wrong:+.0f}%  lost {100 * (p.lost - o.lost) / o.lost:+.0f}%  "
              f"inview {p.inview - o.inview:+.1f} pp  repos {100 * (p.repos - o.repos) / o.repos:+.0f}%  t_end {p.t_end - o.t_end:+.1f} s")
    print("\n== paired tests, p_holm < 0.05"); print(T[T.p_holm < 0.05].round(4).to_string(index=False))
    print("\n== paired tests, success"); print(T[T.metric == "success"].round(4).to_string(index=False))
    print("\n== contacts: share at rest", round(S.c_rest.sum() / max(S.c_all.sum(), 1), 3), "total", int(S.c_all.sum()),
          "moving", int(S.c_mov.sum()))
    print("\n== episodes with co-workers blocked > 60 s")
    print(E[E.coworker_wait_t > 60][["method", "scen", "seed", "reason", "wrong_pct", "coworker_wait_t", "t_end"]].to_string(index=False))
    print("\n== failures of the proposed method")
    F = E[(E.method == "PROPOSED") & (E.success == 0)]
    print(F[["scen", "seed", "reason", "picker_done", "final_label", "dist_end", "n_contact_moving", "wrong_pct", "uncertain_t", "lost_t", "t_end"]].to_string(index=False))
    try:
        D = pd.read_csv(f"{R}/identity_decisions.csv")
        D["outcome"] = np.where(D.chosen == 0, "picker", np.where(D.chosen > 0, "coworker", "none"))
        print("\n== identity decisions (resolved ambiguity 'close' and re-acquisition 'lost' events)")
        print(D[D.method.isin(["PROPOSED"] + ABL)].groupby(["method", "kind"]).outcome.value_counts(normalize=True).unstack().round(3).to_string())
        print(D[D.method.isin(["PROPOSED"] + ABL)].groupby(["method", "kind"]).agg(n=("correct", "size"), med_delay=("duration", "median")).round(2).to_string())
        print(D[D.method.isin(["PROPOSED"] + ABL)].groupby(["method", "scen"]).correct.mean().unstack().round(3).to_string())
    except FileNotFoundError:
        pass

    # causes of the unsuccessful episodes
    def cause(r):
        if r.success:
            return "success"
        c = []
        if not r.picker_done: c.append("timeout")
        if r.final_label != 0: c.append("final target not the picker")
        if r.picker_done and r.final_label == 0 and r.dist_end >= 3.5: c.append("final distance >= 3.5 m")
        if r.n_contact_moving > 0: c.append("contact while moving")
        return " + ".join(c)
    E["cause"] = E.apply(cause, axis=1)
    print("\n== outcome of every episode"); print(E.groupby("method").cause.value_counts().unstack().fillna(0).astype(int).reindex(ORDER).T.to_string())
    print("\n== time-outs with the picker followed correctly at the end")
    print(E[(E.reason == "timeout")].groupby("method").apply(lambda g: f"{int((g.final_label == 0).sum())} of {len(g)}").reindex(ORDER).to_string())
    # contacts by behaviour state
    import json, collections, glob, math
    cnt = collections.Counter(); last = {}
    for l in open(f"{R}/episodes.jsonl"):
        r = json.loads(l); last[(r["method"], r["scen"], r["seed"])] = r
    for r in last.values():
        for c in r.get("contacts", []):
            mov = abs(c["robot_v"]) > 0.02 or abs(c["robot_w"]) > 0.05
            cnt[(r["method"], "base moving" if mov else "base at rest", c["behaviour"])] += 1
    print("\n== contacts by behaviour state")
    for k, v in sorted(cnt.items()):
        print(k, v)
    # decomposition of the base motion at work by behaviour state
    WORK = ("pick", "micro", "visit")
    def decomp(tr):
        t = tr.t.values; x = tr.x.values; y = tr.y.values; v = np.abs(tr.v.values); tag = tr.picker_tag.values; beh = tr.behaviour.values
        work = np.isin(tag, WORK); acc = collections.Counter(); i = 0; n = len(t)
        while i < n:
            if not work[i]:
                i += 1; continue
            j = i
            while j < n and work[j]:
                j += 1
            rest = None; c = 0
            for k in range(i, j):
                c = c + 1 if v[k] < 0.03 else 0
                if c >= 5:
                    rest = k; break
            if rest is not None:
                for k in range(rest + 1, j):
                    acc[beh[k]] += math.hypot(x[k] - x[k - 1], y[k] - y[k - 1])
            i = j
        return acc
    print("\n== base motion at work by behaviour state (m per episode, share)")
    for m in ORDER:
        tot = collections.Counter(); fs = [f"{R}/trajectories/{m}_{r.scen}_{r.seed}.csv" for r in E[E.method == m].itertuples()]
        for f in fs:
            tot += decomp(pd.read_csv(f))
        s = sum(tot.values()) or 1
        print(m, {k: f"{v / len(fs):.2f} m ({100 * v / s:.0f}%)" for k, v in sorted(tot.items())})
    P = E[E.method == "PROPOSED"]
    print("\n== proposed: ambiguous share of the episode", round((P.uncertain_t / P.t_end).mean(), 3), "lost share", round((P.lost_t / P.t_end).mean(), 3))

open(f"{R}/report_numbers.txt", "w").write(out.getvalue()); print(out.getvalue())
