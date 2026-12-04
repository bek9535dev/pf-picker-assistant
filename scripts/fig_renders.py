"""Figures 1 and 2 from the Gazebo renders (600 dpi, panel letters)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import cv2, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
F = _PF + "/figures"
def rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
def panel(ax, im, letter):
    ax.imshow(im); ax.set_axis_off(); ax.text(0.015, 0.975, f"({letter})", transform=ax.transAxes, va="top", ha="left",
        fontsize=9, fontweight="bold", color="black", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
# Figure 1: robot views, robot camera RGB and depth (S1 figure scene)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4), gridspec_kw=dict(wspace=0.03, hspace=0.04))
panel(axs[0, 0], rgb(f"{F}/render_robot/robot_left.png"), "a")
panel(axs[0, 1], rgb(f"{F}/render_robot/robot_front.png"), "b")
panel(axs[1, 0], rgb(f"{F}/render_S1/camera.png"), "c")
d = np.load(f"{F}/render_S1/camera_depth.npy"); d = np.where(np.isfinite(d), d, np.nan)
axs[1, 1].imshow(d, cmap="viridis", vmin=0.3, vmax=8.0); panel(axs[1, 1], np.zeros((1, 1, 3)), "d"); axs[1, 1].images[0].remove() if False else None
im = axs[1, 1].imshow(d, cmap="viridis", vmin=0.3, vmax=8.0)
cb = fig.colorbar(im, ax=axs[1, 1], fraction=0.035, pad=0.01); cb.set_label("Depth (m)", fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig(f"{F}/final/Figure1.png", dpi=600, bbox_inches="tight"); fig.savefig(f"{F}/final/Figure1.pdf", bbox_inches="tight")
# Figure 2: hall and robot camera images of the three scenarios
fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1.0], wspace=0.03, hspace=0.05)
panel(fig.add_subplot(gs[0, :]), rgb(f"{F}/render_S1/hall.png"), "a")
for k, (s, l) in enumerate([("S1", "b"), ("S2", "c"), ("S3", "d")]):
    ax = fig.add_subplot(gs[1, k]); panel(ax, rgb(f"{F}/render_{s}/camera.png"), l)
    ax.text(0.5, 0.03, {"S1": "S1: mixed clothing", "S2": "S2: uniform", "S3": "S3: uniform, equal height"}[s], transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
fig.savefig(f"{F}/final/Figure2.png", dpi=600, bbox_inches="tight"); fig.savefig(f"{F}/final/Figure2.pdf", bbox_inches="tight")
print("ok")
