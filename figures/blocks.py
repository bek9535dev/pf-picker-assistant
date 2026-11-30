"""Drawing helpers for the conceptual block diagrams of the v2 manuscript (matplotlib, vector output).
Every figure script builds the diagram from boxes, groups and arrows in millimetres on an A4-width canvas and saves
<name>.pdf (vector, for LaTeX) and <name>.png (600 dpi, for Word and the journal web page)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.4, "pdf.fonttype": 42, "svg.fonttype": "none"})

# palette: one light fill per module, dark outlines and text (colour-blind safe hues)
FILL = {"sensor": "#E8EEF7", "percept": "#E6F2EA", "ident": "#FCEFD9", "beh": "#EFE7F5", "nav": "#F9E3E1", "act": "#ECECEC", "plain": "#FFFFFF"}
EDGE = {"sensor": "#3B5B8C", "percept": "#2E7A4B", "ident": "#B26B00", "beh": "#6A4C93", "nav": "#B03A2E", "act": "#555555", "plain": "#333333"}
INK = "#1F1F1F"

class Canvas:
    def __init__(self, w_mm=170, h_mm=100):
        self.fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4)); self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w_mm); self.ax.set_ylim(0, h_mm); self.ax.axis("off"); self.boxes = {}

    def box(self, key, x, y, w, h, text, kind="plain", bold=False, size=None, r=1.6, lw=0.8, dashed=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=FILL[kind], ec=EDGE[kind], lw=lw,
                           ls="--" if dashed else "-", zorder=2)
        self.ax.add_patch(p)
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=size or plt.rcParams["font.size"],
                     fontweight="bold" if bold else "normal", zorder=3, linespacing=1.15)
        self.boxes[key] = (x, y, w, h)
        return key

    def group(self, x, y, w, h, title, kind):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.4", fc=FILL[kind], ec=EDGE[kind], lw=1.0, alpha=0.55, zorder=1)
        self.ax.add_patch(p)
        self.ax.text(x + 2.0, y + h - 2.2, title, ha="left", va="top", color=EDGE[kind], fontsize=7.0, fontweight="bold", zorder=3)

    def anchor(self, key, side, frac=0.5):
        x, y, w, h = self.boxes[key]
        return {"l": (x, y + h * frac), "r": (x + w, y + h * frac), "t": (x + w * frac, y + h), "b": (x + w * frac, y)}[side]

    def arrow(self, a, b, text=None, color=INK, lw=0.8, rad=0.0, style="-|>", dashed=False, tpos=0.5, tdx=0.0, tdy=1.2, size=6.5):
        pa = self.anchor(*a) if isinstance(a, tuple) and isinstance(a[0], str) else a
        pb = self.anchor(*b) if isinstance(b, tuple) and isinstance(b[0], str) else b
        ar = FancyArrowPatch(pa, pb, arrowstyle=style, mutation_scale=7, lw=lw, color=color, ls="--" if dashed else "-",
                             connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0)
        self.ax.add_patch(ar)
        if text:
            mx = pa[0] + (pb[0] - pa[0]) * tpos + tdx; my = pa[1] + (pb[1] - pa[1]) * tpos + tdy
            self.ax.text(mx, my, text, ha="center", va="bottom", fontsize=size, color=color, zorder=5,
                         bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))

    def poly(self, pts, text=None, color=INK, lw=0.8, dashed=False, tidx=0, tdy=1.0, size=6.5):
        """Orthogonal connector through the given points with an arrow head at the end."""
        xs, ys = zip(*pts)
        self.ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls="--" if dashed else "-", zorder=4, solid_capstyle="butt")
        self.arrow(pts[-2], pts[-1], color=color, lw=lw, dashed=dashed)
        if text:
            (x0, y0), (x1, y1) = pts[tidx], pts[tidx + 1]
            self.ax.text((x0 + x1) / 2, (y0 + y1) / 2 + tdy, text, ha="center", va="bottom", fontsize=size, color=color, zorder=5,
                         bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))

    def text(self, x, y, s, size=None, color=INK, ha="center", va="center", bold=False, italic=False):
        self.ax.text(x, y, s, ha=ha, va=va, fontsize=size or plt.rcParams["font.size"], color=color,
                     fontweight="bold" if bold else "normal", style="italic" if italic else "normal", zorder=5)

    def save(self, path):
        self.fig.savefig(path + ".pdf"); self.fig.savefig(path + ".png", dpi=600)
        plt.close(self.fig)
