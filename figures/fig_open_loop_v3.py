"""Open-loop figure from the corrected (deduplicated) replay, results_v2/replay_v3."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""Result figures of the manuscript and the CSV files with the plotted numbers (figures_v3/data/*.csv).
Sources: results_v2/eval_summary.csv, eval_paired.csv, eval_episodes.csv, eval_failures.csv (closed loop),
results_v2/replay/test_E*.csv (open loop), results_v2/picker_state_env.json (leave intention),
data/v2/identity_model.json (calibrated cue maps), results_v2/eval/PROPOSED/E1_S3_seed203 (example episode)."""
import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

R = _PF + "/results_v2"; OUT = _PF + "/figures_v3"; DATA = f"{OUT}/data"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
ORDER = ["PROPOSED", "NO_SKEL", "RULE_INTENT", "NO_HOLD", "APP_REID", "BOOST", "POS_GATE"]
NAME = {"PROPOSED": "Proposed method", "NO_SKEL": "Proposed w/o skeleton", "RULE_INTENT": "Proposed, rule intention", "NO_HOLD": "Proposed w/o hold",
        "APP_REID": "Appearance re-ID", "BOOST": "Online boosting", "POS_GATE": "Position gating"}
# reference categorical palette (validated order); proposed = slot 1, ablations muted, baselines slots 2-4
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
COL = {"PROPOSED": BLUE, "NO_SKEL": "#8fb5e6", "RULE_INTENT": "#8fb5e6", "NO_HOLD": "#8fb5e6",
       "APP_REID": ORANGE, "BOOST": AQUA, "POS_GATE": YELLOW}
GREYTXT = "#52514e"

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=600); plt.close(fig); print("saved", name)

def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")

# ---------------------------------------------------------------- closed loop: co-primary and key metrics
# ---------------------------------------------------------------- open loop (test split)
O = pd.concat([pd.read_csv(f"{R}/replay_v3/test_E{e}.csv") for e in (1, 2, 3)])
OM = ["PROPOSED", "APP_REID", "BOOST", "POS_GATE"]; K = ["correct", "wrong", "uncertain", "lost"]
rows = []
for sc in ("S1", "S2", "S3", "all"):
    G = O if sc == "all" else O[O.scen == sc]
    for m in OM:
        g = G[G.method == m]; T = g[K].values.sum()
        rows.append(dict(scenario=sc, method=m, label=NAME[m], sessions=len(g), **{k + "_pct": 100 * g[k].sum() / T for k in K},
                         wrong_switches_per_h=g.wrong_switches.sum() / (T / 3600)))
D3 = pd.DataFrame(rows); D3.to_csv(f"{DATA}/fig_open_loop.csv", index=False)
fig, axs = plt.subplots(1, 4, figsize=(170 / 25.4, 50 / 25.4), sharey=True)
fig.subplots_adjust(left=0.13, right=0.99, top=0.86, bottom=0.27, wspace=0.1)
KC = [("correct_pct", "picker followed", BLUE), ("wrong_pct", "another person followed", ORANGE),
      ("uncertain_pct", "ambiguity held", "#b5b3ab"), ("lost_pct", "no target", "#e6e5e0")]
yy = np.arange(len(OM))[::-1]
for ax, sc in zip(axs, ("S1", "S2", "S3", "all")):
    d = D3[D3.scenario == sc].set_index("method").loc[OM]; left = np.zeros(len(OM))
    for c, lab, col in KC:
        ax.barh(yy, d[c], left=left, height=0.62, color=col, edgecolor="white", linewidth=0.6, label=lab)
        if c == "wrong_pct":
            for y0, l0, v in zip(yy, left, d[c]):
                ax.text(l0 + v + 1.0, y0, f"{v:.1f}", va="center", fontsize=5.3, color="#0b0b0b") if v < 12 else ax.text(l0 + v / 2, y0, f"{v:.1f}", ha="center", va="center", fontsize=5.3, color="white")
        left += d[c].values
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "", "50", "", ""]); ax.set_title({"S1": "S1 casual", "S2": "S2 uniform", "S3": "S3 uniform, matched", "all": "all scenarios"}[sc], fontsize=6.6, pad=3)
    ax.tick_params(axis="y", length=0); ax.set_xlabel("share of time (%)")
axs[0].set_yticks(yy); axs[0].set_yticklabels([NAME[m] for m in OM])
axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(2.2, -0.3), fontsize=6.0, handlelength=1.0)
save(fig, "fig_open_loop")
