"""Figures added in the revision (v3) and the CSV files with the plotted numbers (figures_v3/data/*.csv):
  fig_risk_coverage   risk-coverage curves of the identification methods in open loop (test split), per scenario
  fig_reliability     reliability diagrams of the posterior of the proposed model (test split)
Sources: results_v2/risk_coverage_{curves,summary}.csv (analysis/risk_coverage.py),
results_v2/calib_posterior_{reliability,summary}.csv (analysis/posterior_calibration.py)."""
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.environ.get("PF_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
R = f"{ROOT}/results_v2"; OUT = f"{ROOT}/figures_v3"; DATA = f"{OUT}/data"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
COL = {"PROPOSED": BLUE, "APP_REID": ORANGE, "BOOST": AQUA, "POS_GATE": YELLOW}
NAME = {"PROPOSED": "Proposed method (threshold on $P_b$)", "APP_REID": "Appearance re-ID + reject",
        "BOOST": "Online boosting + reject", "POS_GATE": "Position gating + reject"}
GREYTXT = "#52514e"


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=600); plt.close(fig); print("saved", name)


def risk_coverage():
    C = pd.read_csv(f"{R}/risk_coverage_curves.csv"); S = pd.read_csv(f"{R}/risk_coverage_summary.csv")
    C.to_csv(f"{DATA}/fig_risk_coverage_curves.csv", index=False); S.to_csv(f"{DATA}/fig_risk_coverage_points.csv", index=False)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, sc, lab in zip(axs, ["all", "S1", "S2", "S3"], ["All scenarios", "S1 casual clothes", "S2 uniforms", "S3 uniforms, matched"]):
        for m in ["POS_GATE", "APP_REID", "BOOST", "PROPOSED"]:
            g = C[(C.scen == sc) & (C.method == m)].sort_values("coverage")
            g = g[g.coverage >= 0.05]
            ax.plot(100 * g.coverage, 100 * g.risk, color=COL[m], lw=1.6 if m == "PROPOSED" else 1.1, zorder=3 if m == "PROPOSED" else 2)
        op = S[(S.scen == sc) & (S.method == "PROPOSED (operating point)")].iloc[0]
        ax.axvline(100 * op.coverage, color=GREYTXT, lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.plot(100 * op.coverage, 100 * op.risk, "o", ms=5, mfc=BLUE, mec="white", mew=1.0, zorder=5)
        ax.set_title(lab, fontsize=6.8, loc="left"); ax.set_xlabel("Coverage (%)")
        ax.set_xlim(0, 100); ax.grid(axis="y", color="#e5e4e0", lw=0.4)
    axs[0].set_ylabel("Risk (%)"); axs[0].set_ylim(0, 45)
    h = [Line2D([], [], color=COL[m], lw=1.4, label=NAME[m]) for m in ["PROPOSED", "APP_REID", "BOOST", "POS_GATE"]]
    h.append(Line2D([], [], marker="o", ms=5, mfc=BLUE, mec="white", lw=0, label="Proposed operating point (frozen decision rule)"))
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.155, "Coverage: share of the time after the enrolment with a committed target; risk: share of the committed time on another person.", ha="center", fontsize=5.8, color=GREYTXT)
    fig.tight_layout(rect=(0, 0.19, 1, 1)); save(fig, "fig_risk_coverage")


def reliability():
    Rl = pd.read_csv(f"{R}/calib_posterior_reliability.csv"); S = pd.read_csv(f"{R}/calib_posterior_summary.csv")
    Rl = Rl[(Rl.variant == "published") & (Rl.split == "test") & (Rl.scen == "all")]
    Rl.to_csv(f"{DATA}/fig_reliability.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.3))
    for ax, tgt, lab in zip(axs, ["P_b", "P_null"], ["(a) $P_b$: the most probable candidate is the picker", "(b) $P_\\varnothing$: no candidate is the picker"]):
        g = Rl[Rl.target == tgt]; s = S[(S.variant == "published") & (S.split == "test") & (S.scen == "all") & (S.target == tgt)].iloc[0]
        ax.plot([0, 1], [0, 1], color=GREYTXT, lw=0.6, ls=(0, (2, 2)))
        ax.plot(g.conf, g.acc, "-", color=BLUE, lw=1.0)
        big = g.n >= 20
        ax.plot(g.conf[big], g.acc[big], "o", color=BLUE, ms=3.5, mec="white", mew=0.6)
        ax.plot(g.conf[~big], g.acc[~big], "o", mfc="white", mec=BLUE, ms=3.2, mew=0.8)
        ax2 = ax.twinx(); ax2.bar((g.lo + g.hi) / 2, g.n, width=0.08, color="#c9d9f0", zorder=0)
        ax2.set_ylim(0, g.n.max() * 4); ax2.set_yticks([]); ax2.spines["right"].set_visible(False); ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
        ax.set_title(lab, fontsize=6.6, loc="left")
        ax.text(0.03, 0.93, f"ECE {s.ece:.3f} ({s.ece_lo:.3f}–{s.ece_hi:.3f})\nBrier {s.brier:.3f}\n{int(s.n)} snapshots", transform=ax.transAxes,
                va="top", fontsize=5.8, color=GREYTXT)
    fig.text(0.5, 0.005, "Test split, ambiguity-event snapshots 1 s apart; bars: snapshots per bin; open markers: bins with fewer than 20 snapshots.", ha="center", fontsize=5.8, color=GREYTXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "fig_reliability")


if __name__ == "__main__":
    risk_coverage(); reliability()
