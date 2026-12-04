"""LaTeX tables of the results (manuscript/v2/tables/*.tex) from the result files of results_v2/.
    python results_tables.py [dataset|state|identity|closed]   (default: all available)"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, json, glob, numpy as np, pandas as pd
ROOT = _PF + ""; R = f"{ROOT}/results_v2"; OUT = os.environ.get("TABLE_OUT", f"{ROOT}/manuscript/v2/tables")
os.makedirs(OUT, exist_ok=True)


def write(name, lines):
    """Full-width table (MDPI: adjustwidth into the left margin; \\extralength = 0 in the plain article build)."""
    t = "\n".join(lines)
    t = t.replace("\\begin{table}[H]", "\\begin{table}[H]\n\\begin{adjustwidth}{-\\extralength}{0cm}", 1)
    t = t.replace("\\end{table}", "\\end{adjustwidth}\n\\end{table}", 1)
    open(f"{OUT}/{name}.tex", "w").write(t + "\n"); print("wrote", name)


def dataset():
    D = pd.read_csv(f"{R}/dataset_sessions.csv")
    L = [r"\begin{table}[H]", r"\caption{Recorded dataset: sessions per environment and scenario (calibration split: seeds 101--110,",
         r"test split: seeds 111--116) and mean episode duration.}\label{tab:dataset}", r"\centering\small",
         r"\begin{tabular}{llccc}", r"\toprule", r"Environment & Scenario & Calibration & Test & Duration (s) \\", r"\midrule"]
    for (e, s), g in D.groupby(["env", "scen"]):
        L.append(f"{e} & {s} & {int((g.seed <= 110).sum())} & {int((g.seed > 110).sum())} & {g.t_end.mean():.0f} \\\\")
    L += [r"\midrule", f"All & & {int((D.seed <= 110).sum())} & {int((D.seed > 110).sum())} & {D.t_end.mean():.0f} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("dataset", L)


def state():
    rows = []
    for f, name in [("picker_state_env.json", "Proposed model (held-out environment)"), ("picker_state_clip.json", "Proposed model (held-out motion clip)"),
                    ("picker_state_env_noskel.json", "Proposed model w/o skeleton features")]:
        if not os.path.exists(f"{R}/{f}"):
            continue
        d = json.load(open(f"{R}/{f}")); m = d["model"]; rows.append((name, d["auc"], d["threshold"], m))
        sw = {s["threshold"]: s for s in d.get("sweep", [])}
        if f == "picker_state_env.json":
            rule = d["rule"]
            if 0.7 in sw:
                rows.append(("Proposed model, $\\theta_\\ell = 0.7$ (rule's false-start rate)", d["auc"], 0.7, sw[0.7]))
    L = [r"\begin{table}[H]", r"\caption{Leave-intention decision on the 144 sessions (780 transit onsets, 4.9~h of work in place),",
         r"cross-validated by held-out environment or held-out motion-capture clip. Delay from the first step of a transit;",
         r"a false start is a leave decision while the picker works in place.}\label{tab:state}", r"\centering\small",
         r"\begin{tabular}{lccccc}", r"\toprule", r"Method & AUC & Miss (\%) & Delay median (s) & Delay p90 (s) & False starts/h \\", r"\midrule"]
    for name, auc, th, m in rows:
        L.append(f"{name} & {auc:.3f} & {100 * m['miss_rate']:.1f} & {m['delay_median']:.1f} & {m['delay_p90']:.1f} & {m['false_starts_per_h']:.1f} \\\\")
    L.append(f"Rule (Algorithm~1, speed and distance) & -- & {100 * rule['miss_rate']:.1f} & {rule['delay_median']:.1f} & {rule['delay_p90']:.1f} & {rule['false_starts_per_h']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("state", L)


def identity(tag="test"):
    fs = sorted(glob.glob(f"{R}/replay/{tag}_E[123].csv"))
    if not fs:
        return
    D = pd.concat([pd.read_csv(f) for f in fs]); K = ["correct", "wrong", "uncertain", "lost"]
    L = [r"\begin{table}[H]", r"\caption{Open-loop identification on the test split (same recorded sensor streams for every method):",
         r"share of the time after the enrolment (\%) with the picker followed (correct), another person followed (wrong),",
         r"ambiguity held (uncertain) and no target (lost), and switches to a wrong person per hour.}\label{tab:identity}",
         r"\centering\small", r"\begin{tabular}{llccccc}", r"\toprule", r"Scenario & Method & Correct & Wrong & Uncertain & Lost & Wrong switches/h \\", r"\midrule"]
    order = ["PROPOSED", "NO_SKEL", "NO_MOTION", "APP_REID", "BOOST", "POS_GATE"]
    for sc in ["S1", "S2", "S3", "all"]:
        G = D if sc == "all" else D[D.scen == sc]
        for m in order:
            g = G[G.method == m]
            if not len(g):
                continue
            T = g[K].values.sum(); v = {k: 100 * g[k].sum() / T for k in K}
            L.append(f"{sc if m == order[0] else ''} & {NAMES.get(m, m)} & {v['correct']:.1f} & {v['wrong']:.1f} & {v['uncertain']:.1f} & {v['lost']:.1f} & {g.wrong_switches.sum() / (T / 3600):.1f} \\\\")
        L.append(r"\midrule" if sc != "all" else r"\bottomrule")
    L += [r"\end{tabular}", r"\end{table}"]
    write("identity_" + tag, L)


def tuning():
    S = pd.read_csv(f"{R}/tune/calib_summary_final.csv").sort_values("J", ascending=False)
    L = [r"\begin{table}[H]", r"\caption{Selection of the commit schedule $(\eta_0, \eta_1, T_\eta)$ and of $\lambda_{\min}$ on the",
         r"calibration split (90 sessions, open-loop replay): shares of the time after the enrolment (\%) and",
         r"$J = f_{\mathrm{correct}} - 5 f_{\mathrm{wrong}} - 0.3 f_{\mathrm{uncertain}}$.}\label{tab:tuning}", r"\centering\small",
         r"\begin{tabular}{cccccccc}", r"\toprule", r"$\eta_0$ & $\eta_1$ & $T_\eta$ (s) & $\lambda_{\min}$ & Correct & Wrong & Uncertain & $J$ \\", r"\midrule"]
    for r in S.itertuples():
        e0, e1, T, lam = r.cfg.split("_")
        L.append(f"{e0} & {e1} & {T} & {lam} & {100 * r.correct:.1f} & {100 * r.wrong:.1f} & {100 * r.uncertain:.1f} & {r.J:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tuning", L)


NAMES = {"PROPOSED": "Proposed method", "NO_SKEL": "Proposed w/o skeleton", "RULE_INTENT": "Proposed, rule intention", "NO_HOLD": "Proposed w/o hold state", "NO_MOTION": "Proposed w/o motion cues",
         "APP_REID": "Appearance re-ID", "APP_REID_REJ": "Appearance re-ID + rejection", "BOOST": "Online boosting",
         "BOOST_REJ": "Online boosting + rejection", "POS_GATE": "Position gating"}
ORDER = ["PROPOSED", "NO_SKEL", "RULE_INTENT", "NO_HOLD", "APP_REID", "APP_REID_REJ", "BOOST", "BOOST_REJ", "POS_GATE"]


def closed():
    S = pd.read_csv(f"{R}/eval_summary.csv").set_index("method"); P = pd.read_csv(f"{R}/eval_paired.csv")
    D = pd.read_csv(f"{R}/eval_episodes.csv")
    cols = [("success", "Success (\\%)", 100, 0), ("contact", "Contact (\\%)", 100, 0), ("wrong_t", "Wrong (s)", 1, 0),
            ("n_wrong_switch", "Switches", 1, 1), ("uncertain_t", "Ambig. (s)", 1, 0), ("lost_t", "Lost (s)", 1, 0),
            ("lag_mean", "Lag (m)", 1, 2), ("t_end", "Time (s)", 1, 0)]
    def stars(m, c):
        q = P[(P.method == m) & (P.metric == c)]
        if not len(q):
            return ""
        ph = float(q.p_holm.iloc[0])
        return "$^{**}$" if ph < 0.01 else ("$^{*}$" if ph < 0.05 else "")
    L = [r"\begin{table}[H]", r"\caption{Closed loop on unseen seeds (" + (str(int(S.episodes.min())) if S.episodes.min() == S.episodes.max() else str(int(S.episodes.min())) + "--" + str(int(S.episodes.max()))) +
         r" episodes per method): means with 95\% bootstrap confidence intervals. $^{*}$/$^{**}$: different from the proposed",
         r"method with $p < 0.05$/$0.01$, Holm-corrected over the eight compared methods for each metric (exact McNemar for success and contact, Wilcoxon signed-rank otherwise).}\label{tab:closed}",
         r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", "Method & " + " & ".join(h for _, h, _, _ in cols) + r" \\", r"\midrule"]
    for m in ORDER:
        if m not in S.index:
            continue
        cells = []
        for c, _, k, nd in cols:
            v, lo, hi = S.loc[m, c] * k, S.loc[m, c + "_lo"] * k, S.loc[m, c + "_hi"] * k
            cells.append(f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]" + (stars(m, c) if m != "PROPOSED" else ""))
        L.append(NAMES[m] + " & " + " & ".join(cells) + r" \\")
        if m == "NO_HOLD":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("closed", L)
    # per scenario: success and wrong-following time
    L = [r"\begin{table}[H]", r"\caption{Closed loop per appearance scenario: success rate (\%) and wrong-following time (s).}\label{tab:closed_scen}",
         r"\centering\small", r"\begin{tabular}{lcccccc}", r"\toprule", r" & \multicolumn{3}{c}{Success (\%)} & \multicolumn{3}{c}{Wrong-following (s)} \\",
         r"Method & S1 & S2 & S3 & S1 & S2 & S3 \\", r"\midrule"]
    for m in ORDER:
        g = D[D.method == m]
        if not len(g):
            continue
        s = [100 * g[g.scen == sc].success.mean() for sc in ("S1", "S2", "S3")]; w = [g[g.scen == sc].wrong_t.mean() for sc in ("S1", "S2", "S3")]
        L.append(NAMES[m] + " & " + " & ".join(f"{x:.0f}" for x in s) + " & " + " & ".join(f"{x:.0f}" for x in w) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("closed_scen", L)
    # secondary: motion quality, attention and interaction with co-workers
    cols2 = [("path", "Path (m)", 1, 0), ("n_starts", "Starts", 1, 0), ("rms_jerk", "Jerk (m/s$^3$)", 1, 2),
             ("min_clear", "Min. clear. (m)", 1, 2), ("intr_t", "Intrusion (s)", 1, 0),
             ("coworker_block_t", "Blocking (s)", 1, 0), ("picker_wait_t", "Picker wait (s)", 1, 0),
             ("in_view_frac", "In view (\\%)", 100, 0)]
    L = [r"\begin{table}[H]", r"\caption{Closed loop, secondary metrics (means with 95\% bootstrap confidence intervals; "
         r"stars as in Table~\ref{tab:closed}).}\label{tab:closed_sec}", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{l" + "c" * len(cols2) + "}", r"\toprule", "Method & " + " & ".join(h for _, h, _, _ in cols2) + r" \\", r"\midrule"]
    for m in ORDER:
        if m not in S.index:
            continue
        cells = []
        for c, _, k, nd in cols2:
            v, lo, hi = S.loc[m, c] * k, S.loc[m, c + "_lo"] * k, S.loc[m, c + "_hi"] * k
            cells.append(f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]" + (stars(m, c) if m != "PROPOSED" else ""))
        L.append(NAMES[m] + " & " + " & ".join(cells) + r" \\")
        if m == "NO_HOLD":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("closed_sec", L)


if __name__ == "__main__":
    what = sys.argv[1:] or ["dataset", "state", "tuning", "identity"]
    for w in what:
        globals()[w]()
