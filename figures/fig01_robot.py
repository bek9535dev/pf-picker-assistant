"""Figure 1. The picker-assistant robot (dimensions from urdf/robot.urdf): (a) side view with the sensor heights,
(b) top view with the 2D LiDAR scan and the field of view of the pan-tilt RGB-D camera."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge, Polygon, FancyArrowPatch, Arc

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.2})
INK = "#1F1F1F"; BODY = "#5C5C5C"; BASKET = "#E39A2D"; MAST = "#A8A8A8"; SENS = "#3B5B8C"; NAV = "#B03A2E"
fig = plt.figure(figsize=(170 / 25.4, 72 / 25.4))
ax1 = fig.add_axes([0.0, 0.02, 0.44, 0.93]); ax2 = fig.add_axes([0.47, 0.02, 0.53, 0.93])


def dim(ax, p, q, text, off=(0, 0), size=5.6, rot=0, ha="center", va="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>", mutation_scale=5, lw=0.5, color=INK, shrinkA=0, shrinkB=0))
    ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, fontsize=size, rotation=rot, ha=ha, va=va,
            bbox=dict(fc="white", ec="none", pad=0.2))


# ---------------------------------------------------------------------------------------- (a) side view (x forward)
a = ax1; a.set_aspect("equal"); a.axis("off"); a.set_xlim(-0.62, 0.92); a.set_ylim(-0.1, 1.38)
a.text(-0.6, 1.33, "(a)", fontsize=7.5, fontweight="bold", va="top")
a.plot([-0.6, 0.9], [0, 0], color="#8C8C8C", lw=0.8)
for x in (-0.17, 0.17):
    a.add_patch(Circle((x, 0.065), 0.065, fc="#222222", ec="none", zorder=3))
a.add_patch(Rectangle((-0.25, 0.055), 0.50, 0.15, fc=BODY, ec=INK, lw=0.5, zorder=2))
for x in (-0.225, 0.105):
    a.add_patch(Rectangle((x, 0.205), 0.02, 0.125, fc=MAST, ec="none", zorder=2))
a.add_patch(Rectangle((-0.24, 0.33), 0.36, 0.25, fc=BASKET, ec=INK, lw=0.5, zorder=2))
a.text(-0.06, 0.455, "basket\n(tote)", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=3)
a.add_patch(Rectangle((0.18, 0.205), 0.04, 0.84, fc=MAST, ec=INK, lw=0.4, zorder=2))
a.add_patch(Polygon([[0.225, 0.93], [0.247, 1.035], [0.267, 1.031], [0.245, 0.926]], fc="#2E5BCC", ec=INK, lw=0.4, zorder=3))
a.add_patch(Rectangle((0.175, 1.045), 0.05, 0.03, fc="#222222", ec="none", zorder=3))
a.add_patch(Rectangle((0.185, 1.075), 0.05, 0.05, fc="#222222", ec="none", zorder=3))
a.add_patch(Rectangle((0.205, 1.123), 0.03, 0.03, fc="#222222", ec="none", zorder=3))
a.add_patch(Rectangle((0.17, 0.205), 0.04, 0.04, fc=SENS, ec=INK, lw=0.4, zorder=4))
# sensor rays
a.plot([0.21, 0.80], [0.225, 0.225], color=SENS, lw=0.7, ls=(0, (3, 1.5)))
a.text(0.80, 0.245, "LiDAR scan plane", ha="right", va="bottom", fontsize=5.6, color=SENS)
cz = 1.138; tilt = math.radians(-10.0); vf = 2 * math.atan(math.tan(1.5184 / 2) * 0.75) / 2
for ang in (tilt - vf, tilt + vf):
    a.plot([0.235, 0.235 + 0.55 * math.cos(ang)], [cz, cz + 0.55 * math.sin(ang)], color=NAV, lw=0.6, ls=(0, (3, 1.5)))
a.add_patch(Arc((0.235, cz), 0.62, 0.62, theta1=math.degrees(tilt - vf), theta2=math.degrees(tilt + vf), color=NAV, lw=0.6))
a.text(0.58, cz - 0.02, "vertical view 71°\ntilt ±30°", fontsize=5.4, color=NAV, ha="left", va="center")
# labels
a.annotate("pan-tilt RGB-D camera", xy=(0.215, 1.14), xytext=(-0.58, 1.24), fontsize=5.8, va="center",
           arrowprops=dict(arrowstyle="-", lw=0.4, color=INK))
a.annotate("display / touch HMI", xy=(0.245, 0.98), xytext=(-0.58, 1.0), fontsize=5.8, va="center",
           arrowprops=dict(arrowstyle="-", lw=0.4, color=INK))
a.annotate("mast", xy=(0.2, 0.8), xytext=(-0.58, 0.8), fontsize=5.8, va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK))
a.annotate("2D LiDAR\n(0.225 m)", xy=(0.19, 0.225), xytext=(0.36, 0.115), fontsize=5.6, va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK))
a.annotate("four-wheel base", xy=(-0.2, 0.1), xytext=(-0.62, -0.1), fontsize=5.8, va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=INK))
# dimensions
dim(a, (-0.25, -0.05), (0.25, -0.05), "0.50 m")
dim(a, (0.84, 0.0), (0.84, cz), "1.14 m", rot=90)
dim(a, (-0.29, 0.0), (-0.29, 0.58), "0.58 m", rot=90)

# ---------------------------------------------------------------------------------------- (b) top view
b = ax2; b.set_aspect("equal"); b.axis("off"); b.set_xlim(-2.3, 3.9); b.set_ylim(-2.6, 3.05)
b.text(-2.25, 3.0, "(b)", fontsize=7.5, fontweight="bold", va="top")
b.add_patch(Circle((0.19, 0.0), 2.0, fc="#E8EEF7", ec=SENS, lw=0.5, ls=(0, (3, 1.5)), zorder=0))
b.text(-1.25, -2.15, "LiDAR 360°, 0.5°,\n0.12–8 m (2 m shown)", fontsize=5.6, color=SENS, ha="center")
pan = math.radians(25.0); hf = 1.5184 / 2
b.add_patch(Wedge((0.2, 0.0), 2.8, math.degrees(pan - hf), math.degrees(pan + hf), fc="#F9E3E1", ec=NAV, lw=0.6, alpha=0.9, zorder=1))
b.add_patch(Wedge((0.2, 0.0), 2.8, -math.degrees(hf), math.degrees(hf), fc="none", ec="#8C8C8C", lw=0.5, ls=(0, (2, 2)), zorder=1))
b.text(2.75, 2.75, "camera view, panned\n(87°, depth 0.2–8 m,\n2.8 m shown)", fontsize=5.6, color=NAV, ha="center")
b.text(2.55, -1.15, "straight ahead", fontsize=5.4, color="#6C6C6C", ha="center")
b.add_patch(Arc((0.2, 0.0), 1.4, 1.4, theta1=0, theta2=25, color=NAV, lw=0.6, zorder=4))
b.text(0.95, 0.17, "pan", fontsize=5.6, color=NAV, ha="left")
b.add_patch(Rectangle((-0.25, -0.22), 0.5, 0.44, fc=BODY, ec=INK, lw=0.5, zorder=3))
b.add_patch(Rectangle((-0.24, -0.18), 0.36, 0.36, fc=BASKET, ec=INK, lw=0.4, zorder=4))
b.add_patch(Circle((0.2, 0.0), 0.04, fc="#222222", zorder=5))
b.add_patch(Circle((0.19, 0.0), 0.035, fc=SENS, ec=INK, lw=0.3, zorder=5))
b.add_patch(FancyArrowPatch((0.25, 0.0), (0.7, 0.0), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=INK, zorder=5))
# picker in view
pp = np.array([2.2, 0.95]); b.add_patch(Circle(pp, 0.22, fc="#6A4C93", ec="white", lw=0.4, zorder=5))
b.text(pp[0] + 0.3, pp[1] - 0.05, "picker", fontsize=5.8, color="#6A4C93", va="center")
dim(b, (0.2, -0.5), (1.5, -0.5), "1.3 m", off=(0, 0))
b.text(0.85, -0.78, "following distance d*", fontsize=5.4, ha="center")
fig.savefig(_PF + "/figures_v2/fig01_robot.pdf"); fig.savefig(_PF + "/figures_v2/fig01_robot.png", dpi=600)
print("ok")
