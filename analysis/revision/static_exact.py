"""R3-7 (exact geometry): penetration of the robot footprint (0.50 x 0.44 m, true pose) into the footprints of the
static collision models of the environment (axis-aligned rectangles of the layout: racks, shelving, walls, columns,
tables, carts, pallet loads, fixtures), computed exactly by the separating-axis test (no grid). Penetration depth =
minimum overlap over the four separating axes (0 if separated).
    PF_ENV=E1 python static_exact.py -> out/static_exact_E1.csv (per episode), out/static_exact_events_E1.csv"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))), 'v2'))
from common import METHODS, BASE, OUT, rdcsv, HALF
import numpy as np, pandas as pd
import layout as L
ENV = os.environ['PF_ENV']
RECTS = [(np.array(r, float), k) for r, k in L._E.rects]
CORN = np.array([[HALF[0], HALF[1]], [HALF[0], -HALF[1]], [-HALF[0], HALF[1]], [-HALF[0], -HALF[1]]])


def penetration(X, rect):
    """X (n, 3) poses; rect (x0, x1, y0, y1). Returns penetration depth (n,) (0 if separated)."""
    x0, x1, y0, y1 = rect; c, s = np.cos(X[:, 2]), np.sin(X[:, 2])
    # robot corners in the world
    cx = X[:, 0:1] + c[:, None] * CORN[:, 0] - s[:, None] * CORN[:, 1]; cy = X[:, 1:2] + s[:, None] * CORN[:, 0] + c[:, None] * CORN[:, 1]
    pen = []
    # axes of the obstacle (world x and y)
    pen.append(np.minimum(cx.max(1), x1) - np.maximum(cx.min(1), x0)); pen.append(np.minimum(cy.max(1), y1) - np.maximum(cy.min(1), y0))
    # axes of the robot
    rx = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
    for ax in (np.stack([c, s], 1), np.stack([-s, c], 1)):
        pr = (rx[None, :, 0] - X[:, 0:1]) * ax[:, 0:1] + (rx[None, :, 1] - X[:, 1:2]) * ax[:, 1:2]
        h = HALF[0] if ax is not None and pen.__len__() == 2 else HALF[1]
        pen.append(np.minimum(pr.max(1), h) - np.maximum(pr.min(1), -h))
    P = np.stack(pen, 1)
    return np.where((P > 0).all(1), P.min(1), 0.0)


rows, ev = [], []
for m in METHODS:
    for ep in sorted(glob.glob(f'{BASE}/{m}/{ENV}_*/')):
        R = rdcsv(ep, 'robot_state.csv').drop_duplicates('t'); X = R[['x', 'y', 'yaw']].values.astype(float)
        pen = np.zeros(len(X)); kind = np.array([''] * len(X), dtype=object)
        for r, k in RECTS:
            near = (X[:, 0] > r[0] - 0.5) & (X[:, 0] < r[1] + 0.5) & (X[:, 1] > r[2] - 0.5) & (X[:, 1] < r[3] + 0.5)
            if not near.any():
                continue
            p = np.zeros(len(X)); p[near] = penetration(X[near], r)
            upd = p > pen; pen[upd] = p[upd]; kind[upd] = k
        name = os.path.basename(ep.rstrip('/'))
        rows.append(dict(method=m, ep=name, max_pen=float(pen.max()), t_pen=0.1 * float((pen > 0).sum()), t_pen2=0.1 * float((pen > 0.02).sum())))
        inc = False
        for k in range(len(X)):
            if pen[k] > 0 and not inc:
                inc = True; j = k
                while j < len(X) and pen[j] > 0:
                    j += 1
                ev.append(dict(method=m, ep=name, t=R.t.values[k], max_pen=float(pen[k:j].max()), dur=0.1 * (j - k), v=R.v.values[k], w=R.w.values[k],
                               beh=R.behaviour.values[k], kind=kind[k]))
            elif inc and pen[k] == 0:
                inc = False
pd.DataFrame(rows).to_csv(f'{OUT}/static_exact_{ENV}.csv', index=False); pd.DataFrame(ev).to_csv(f'{OUT}/static_exact_events_{ENV}.csv', index=False)
print(ENV, 'done')
