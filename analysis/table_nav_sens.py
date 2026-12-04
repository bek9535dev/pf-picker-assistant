"""LaTeX table of the navigation sensitivity (results_v2/sensitivity_nav.csv) -> manuscript/v3/tables/nav_sens.tex."""
import os, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = pd.read_csv(f"{ROOT}/results_v2/sensitivity_nav.csv")
SYM = {"c_people": "$c_p$", "k_speed": "$k_v$", "c_static": "$c_s$", "d_star": "$d^\\ast$", "d_max": "$d_{\\max}$"}
UNIT = {"c_people": "m", "k_speed": "s", "c_static": "m", "d_star": "m", "d_max": "m"}
SEL = {"c_people": 0.12, "k_speed": 0.3, "c_static": 0.08, "d_star": 1.3, "d_max": 3.0}
rows = []
for _, r in D.iterrows():
    if r.param == "reference": name = "Selected constants (main evaluation)"
    elif r.param == "reference_rerun": name = "Selected constants (repeated run)"
    else:
        f = r.value / SEL[r.param]
        name = f"{SYM[r.param]} $= {r.value:g}$~{UNIT[r.param]} ($\\times{f:.2f}$)"
    rows.append(f"{name} & {r.success_pct:.0f} & {r.contact_pct:.0f} & {r.wrong_t:.0f} & {r.lost_t:.0f} & {r.min_clear:.2f} & "
                f"{r.intr_t:.0f} & {r.lag_mean:.2f} & {r.n_starts:.0f} & {r.path:.0f} \\\\" + ("\n\\midrule" if r.param == "reference_rerun" else ""))
tex = r"""\begin{table}[H]
\caption{One-at-a-time sensitivity of the navigation and behaviour constants in the closed loop (proposed method; E1,
S1--S3, seeds 202--206, 15 episodes per row). Each constant is multiplied by 0.75 and 1.25, the others keep their
selected values (Table~\ref{tab:notation}); the first two rows repeat the selected constants, in the main evaluation and in a
second run. Success and contact: share of the episodes (\%); wrong-following and lost: time per episode (s); clearance:
minimum distance to a person (m); intrusion: time inside the personal space of co-workers (s); lag: mean following
distance (m); starts: start--stop cycles per episode; path: driven distance (m).}\label{tab:navsens}
\begin{adjustwidth}{-\extralength}{0cm}
\centering\footnotesize
\begin{tabular}{lccccccccc}
\toprule
Setting & Success & Contact & Wrong & Lost & Clearance & Intrusion & Lag & Starts & Path \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustwidth}
\end{table}
"""
open(f"{ROOT}/manuscript/v3/tables/nav_sens.tex", "w").write(tex); print(tex)
