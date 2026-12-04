"""One-at-a-time sensitivity of the leave intention (results_v2/sensitivity_leave.csv, analysis/sensitivity_leave.py).
Top row: miss rate; bottom row: false starts per hour of work in place; one column per constant. The selected
operating point is the open circle. Writes fig_leave_sensitivity.pdf (vector) and .png (600 dpi)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.4, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
INK, MUTED, LINE = "#1f2933", "#6b7785", "#2f6db5"
S = pd.read_csv(f"{ROOT}/results_v2/sensitivity_leave.csv")
pub = S[S.param == "published"].iloc[0]
PUB = {"T_c": 0.3, "alpha": 0.3, "d_leave": 2.0}          # selected (frozen) constants (behaviour.py, picker_state.py)
LAB = {"T_c": r"confirmation time $T_c$ (s)", "alpha": r"smoothing factor $\alpha$",
       "d_leave": r"leave distance $d_{\mathrm{leave}}$ (m)"}

fig, axs = plt.subplots(2, 3, figsize=(170 / 25.4, 70 / 25.4), sharey="row")
for j, p in enumerate(["T_c", "alpha", "d_leave"]):
    d = S[S.param == p].copy()
    d = pd.concat([d, pd.DataFrame([{**pub.to_dict(), "param": p, "value": PUB[p]}])]).astype({"value": float})
    d = d.sort_values("value")
    for i, (col, scale, ylab) in enumerate([("miss_rate", 100, "miss rate (%)"),
                                            ("false_starts_per_h", 1, "false starts per hour")]):
        ax = axs[i, j]
        ax.plot(d.value, d[col] * scale, color=LINE, lw=1.0, marker="o", ms=3.2, zorder=2)
        ax.plot([PUB[p]], [pub[col] * scale], "o", ms=6.5, mfc="white", mec=INK, mew=0.9, zorder=3)
        ax.grid(axis="y", color="#d9dee3", lw=0.4); ax.set_axisbelow(True)
        ax.tick_params(colors=INK, length=2.5)
        if j == 0: ax.set_ylabel(ylab, color=INK)
        if i == 1: ax.set_xlabel(LAB[p], color=INK)
        else: ax.tick_params(labelbottom=False)
    axs[0, j].set_title(f"({'abc'[j]})", loc="left", fontsize=7.2, fontweight="bold", color=INK)
axs[0, 0].set_ylim(0, 5.5); axs[1, 0].set_ylim(20, 65)
axs[0, 2].annotate("selected point", xy=(PUB["d_leave"], pub.miss_rate * 100), xytext=(2.35, 3.6),
                   fontsize=6.0, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=1.0)
out = f"{ROOT}/figures_v3/fig_leave_sensitivity"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=600)
print("wrote", out)
