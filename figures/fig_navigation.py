"""Algorithm 1, human-aware local navigation: (a) the computation of one control step, (b) the geometry of
one step: two-disc footprint, rollouts with safe-stop braking tails, rejected rollouts, the anisotropic personal space of
a walking co-worker and the navigation function to the goal (schematic, metres)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, Polygon
from blocks import Canvas, EDGE, FILL, INK

c = Canvas(170, 96)
# ================================================================ (a) computation of one step
c.text(3, 93.5, "(a)", size=7.5, bold=True, ha="left")
c.box("goal", 3, 76, 28, 13, "goal from proposed Algorithm 2:\nfollowing point at d*\non the path, hold spot,\npocket, make-way spot", "beh", size=5.5)
c.box("map", 3, 61, 28, 11, "static map ∪ layout\n→ distance field D(x)", "sensor", size=5.5)
c.box("ppl", 3, 44, 28, 13, "people discs: walking\n(r = 0.22 m, +latency),\nworking (r = 0.30 m),\nskeleton hips, camera", "percept", size=5.3)
c.box("pts", 3, 33, 28, 7, "unmapped LiDAR points", "sensor", size=5.5)

c.box("nf", 35, 76, 37, 13, "navigation function φ(x):\nwalking distance to the goal\n(Dijkstra on a 0.1 m grid,\ncost rising near obstacles)", "nav", size=5.5)
c.box("roll", 35, 58, 37, 14, "121 rollouts of $(v^c, \\omega^c)$:\naccelerate (≤ 0.9 m/s²) for 1.2 s,\nthen brake (≤ 1.4 m/s²) to a stop;\nhorizon 2.4 s, each ends at rest", "nav", size=5.5)
c.box("hard", 35, 31, 37, 23, "admissible only if\nC1 discs ≥ 0.08 m from map and\n     unmapped points\nC2 gap ≥ 0.12 m + 0.3 s·speed (1 s)\nC3 braking path ($t_r$ = 0.15 s) keeps\n     the gap to present positions\nC4 inside 0.12 m: gap opens\n     monotonically, ≤ 0.5 m/s", "nav", size=5.4)

c.box("cost", 76, 46, 26, 43, "cost J of each\nadmissible rollout:\n\nprogress on φ\nheading along −∇φ\npersonal space\n(1.2 m ahead of a\nwalking person)\n≥ 0.9 m to the picker\nclearance < 0.45 m\n|speed − v_ref|\nturning, reversing\ngap deficit inside c_p", "nav", size=5.4)
c.box("sel", 76, 33, 26, 9, "(v, ω) = argmin cost\n→ acceleration limits", "nav", bold=True, size=5.5)
c.box("base", 76, 19, 26, 8, "skid-steer base", "act", size=5.8)
c.box("rec", 3, 18, 69, 10, "all rollouts rejected → stop and wait;  no progress for 4 s → recovery:\nescape mode for 5 s (may back out slowly, clearance first)", "beh", size=5.4)

c.arrow(("goal", "r"), ("nf", "l"))
c.arrow(("map", "r", 0.8), ("nf", "b", 0.1))
c.arrow(("map", "r", 0.3), ("hard", "l", 0.85))
c.arrow(("ppl", "r", 0.5), ("hard", "l", 0.5))
c.arrow(("pts", "r"), ("hard", "l", 0.15))
c.arrow(("nf", "b", 0.6), ("roll", "t", 0.6))
c.arrow(("roll", "b"), ("hard", "t"))
c.arrow(("nf", "r"), ("cost", "l", 0.83))
c.arrow(("hard", "r", 0.75), ("cost", "l", 0.15))
c.arrow(("cost", "b"), ("sel", "t"))
c.arrow(("sel", "b"), ("base", "t"))
c.arrow(("hard", "b", 0.5), ("rec", "t", 0.77))

# ================================================================ (b) geometry of one step (metres)
c.text(108, 93.5, "(b)", size=7.5, bold=True, ha="left")
Y0, HH = 16.0, 80.0                                     # the figure is cropped to y = 16 ... 96 mm
ax = c.fig.add_axes([108 / 170, (17 - Y0) / HH, 60 / 170, 75 / HH])
ax.set_aspect("equal"); ax.set_xlim(-0.7, 3.0); ax.set_ylim(-1.2, 3.05); ax.axis("off")

HALF = (0.25, 0.22); DX, DR = 0.125, 0.253
shelf = (-0.7, -1.2, 3.7, 0.6)                      # x, y, w, h  (a shelving run below the robot)
goal = np.array([2.55, 0.35])
person = np.array([1.45, 1.75]); pv = np.array([0.0, -1.0])      # a co-worker crossing in front, walking down


def rollouts(v0=0.6, w0=0.0, vmax=1.3, wmax=1.6, acc=0.9, dec=1.4, alpha=3.0, H=2.4, dt=0.1, tc=1.2):
    vs = np.linspace(0.0, vmax, 8); ws = np.linspace(-wmax, wmax, 15)
    V, W = [a.ravel() for a in np.meshgrid(vs, ws, indexing="ij")]; K = len(V); T = int(round(H / dt))
    x = np.zeros(K); y = np.zeros(K); th = np.zeros(K); v = np.full(K, v0); w = np.full(K, w0); X = np.zeros((K, T + 1, 3))
    for k in range(T):
        on = (k + 1) * dt <= tc; tv = V if on else 0 * V; tw = W if on else 0 * W
        dv = tv - v; v = v + np.where(dv > 0, np.minimum(dv, acc * dt), np.maximum(dv, -dec * dt))
        w = w + np.clip(tw - w, -alpha * dt, alpha * dt); m = th + 0.5 * w * dt
        x = x + v * np.cos(m) * dt; y = y + v * np.sin(m) * dt; th = th + w * dt; X[:, k + 1] = np.c_[x, y, th]
    return V, W, X, int(round(tc / dt))


def discs(X):
    c_, s_ = np.cos(X[..., 2]), np.sin(X[..., 2])
    return np.stack([np.stack([X[..., 0] + d * c_, X[..., 1] + d * s_], -1) for d in (DX, -DX)], -2)


V, W, X, kc = rollouts()
C = discs(X)
d_shelf = (C[..., 1] - (shelf[1] + shelf[3])).min(-1) - DR                     # clearance to the shelf face
tt = np.arange(X.shape[1]) * 0.1
P = person[None] + pv[None] * tt[:, None]
gap = np.sqrt(((C - P[None, :, None, :]) ** 2).sum(-1)).min(-1) - DR - 0.22
spd = np.r_[0.6, np.abs(V)] if False else None
early = tt <= 1.0
bad = (d_shelf < 0.08).any(1) | ((gap < 0.12 + 0.30 * 0.8) & early[None]).any(1)
# cost: progress (Euclidean stand-in for phi) + personal space of the walking person
rel = X[..., :2] - P[None]; dd = np.sqrt((rel ** 2).sum(-1)); ahead = (rel @ (pv / np.linalg.norm(pv))) > 0
g = np.exp(-0.5 * (np.maximum(dd - 0.33 - 0.22, 0) / np.where(ahead, 1.2, 0.6)) ** 2)
cost = (3.0 * np.linalg.norm(X[:, -1, :2] - goal, axis=1) + 1.2 * g.mean(1) + 2.0 * np.maximum(0, 0.45 - d_shelf).mean(1)
        + 0.3 * np.abs(V - 1.0) + 0.08 * np.abs(W))
cost[bad] = np.inf; kb = int(np.argmin(cost))

# navigation function contours (schematic: walking distance to the goal, here free space)
gx, gy = np.meshgrid(np.linspace(-0.7, 3.0, 200), np.linspace(-0.6, 3.05, 200))
phi = np.hypot(gx - goal[0], gy - goal[1])
cs = ax.contour(gx, gy, phi, levels=np.arange(0.5, 4.0, 0.5), colors="#B0B0B0", linewidths=0.4, linestyles="-")
ax.clabel(cs, levels=[1.0, 2.0], fmt=lambda v: f"φ={v:.0f}", fontsize=4.6, inline_spacing=1)
# personal space of the walking co-worker (filled contours of the Gaussian cost)
px, py = np.meshgrid(np.linspace(-0.7, 3.0, 240), np.linspace(-0.6, 3.05, 240))
r2 = np.stack([px - person[0], py - person[1]], -1); d2 = np.sqrt((r2 ** 2).sum(-1)); a2 = (r2 @ pv) > 0
G = np.exp(-0.5 * (np.maximum(d2 - 0.33 - 0.22, 0) / np.where(a2, 1.2, 0.6)) ** 2)
ax.contourf(px, py, G, levels=[0.5, 0.8, 1.01], colors=["#F8E0DD", "#F0BDB7"], alpha=0.9, zorder=1)
ax.add_patch(Circle(person, 0.22, fc="#6A4C93", ec="none", zorder=6))
ax.annotate("", xy=person + 0.75 * pv, xytext=person, arrowprops=dict(arrowstyle="-|>", color="#6A4C93", lw=1.0), zorder=6)
ax.text(person[0] + 0.3, person[1] + 0.12, "walking\nco-worker", fontsize=5.4, color="#6A4C93", va="bottom")
ax.text(person[0] - 0.62, person[1] + 0.62, "personal space\n(longer ahead)", fontsize=5.0, color="#B03A2E", ha="center")
# shelving
ax.add_patch(Rectangle(shelf[:2], shelf[2], shelf[3], fc="#D9D4CC", ec="#8C8478", lw=0.6, zorder=2))
ax.text(1.15, -0.95, "shelving (static map)", fontsize=5.2, color="#5A5247", ha="center")
# rollouts: rejected, admissible, chosen (command phase solid, braking tail dotted)
for k in range(len(V)):
    if k == kb or (k % 15) % 2:
        continue
    ax.plot(X[k, :, 0], X[k, :, 1], color="#E0A39C" if bad[k] else "#9A9A9A", lw=0.35, alpha=0.9, zorder=3)
ax.plot(X[kb, :kc + 1, 0], X[kb, :kc + 1, 1], color=EDGE["nav"], lw=1.6, zorder=5)
ax.plot(X[kb, kc:, 0], X[kb, kc:, 1], color=EDGE["nav"], lw=1.6, ls=(0, (1.2, 1.0)), zorder=5)
ax.plot(*X[kb, -1, :2], marker="o", ms=2.6, color=EDGE["nav"], zorder=6)
ax.text(X[kb, kc, 0] - 0.05, X[kb, kc, 1] + 0.18, "brake to\na stop", fontsize=5.0, color=EDGE["nav"], ha="right")
# robot footprint and the two discs
th = 0.0
ax.add_patch(Rectangle((-HALF[0], -HALF[1]), 2 * HALF[0], 2 * HALF[1], fc="#ECECEC", ec="#333333", lw=0.8, zorder=7))
for d in (DX, -DX):
    ax.add_patch(Circle((d, 0.0), DR, fc="none", ec="#333333", lw=0.5, ls=(0, (2, 1.5)), zorder=7))
ax.annotate("", xy=(0.42, 0), xytext=(0.0, 0), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.8), zorder=8)
ax.text(-0.65, -0.42, "robot 0.50 × 0.44 m,\ntwo discs r = 0.25 m", fontsize=5.0, ha="left", va="center", zorder=8,
        bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
ax.plot(*goal, marker="*", ms=7, color=EDGE["beh"], zorder=6)
ax.text(goal[0], goal[1] + 0.14, "goal", fontsize=5.4, color=EDGE["beh"], ha="center")
# legend
from matplotlib.lines import Line2D
hs = [Line2D([], [], color="#9A9A9A", lw=0.8), Line2D([], [], color="#E0A39C", lw=0.8), Line2D([], [], color=EDGE["nav"], lw=1.6)]
ax.legend(hs, ["admissible rollout", "rejected rollout", "selected"], loc="upper left", fontsize=5.0, frameon=False,
          handlelength=1.6, borderaxespad=0.0, bbox_to_anchor=(0.0, 1.0))
c.ax.set_ylim(Y0, Y0 + HH); c.fig.set_size_inches(170 / 25.4, HH / 25.4)
c.save(_PF + "/figures_v3/fig_navigation")
print("chosen v=%.2f w=%.2f, rejected %d of %d" % (V[kb], W[kb], int(bad.sum()), len(V)))
