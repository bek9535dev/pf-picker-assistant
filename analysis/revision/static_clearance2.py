"""R3-7 (detail): for every closed-loop episode of one environment, footprint clearance to
  (a) the planner's static map (layout rectangles of the collision models, OR laser-built map), as in static_clearance.py;
  (b) the laser-built static map alone (surfaces seen by the 2D LiDAR at 0.225 m in the mapping run);
and, for every overlap onset with (a), the kind of the overlapped obstacle and the motion of the base.
    PF_ENV=E1 python static_clearance2.py -> out/static2_E1.csv, out/static2_events_E1.csv"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))), 'v2'))
from common import METHODS, BASE, OUT, rdcsv
import numpy as np, pandas as pd
from scipy.ndimage import distance_transform_edt
import nav as N, layout as L
ENV = os.environ['PF_ENV']
M = np.load(fos.environ.get('PF_ROOT', '.') + f'/data/v2/static_map_{ENV}.npz'); res = float(M['res']); occ = M['occ'].astype(bool)
SD = distance_transform_edt(~occ) * res - distance_transform_edt(occ) * res
x0, y0 = float(M['x0']), float(M['y0'])


def laser_dist(P):
    i = np.clip(((P[..., 0] - x0) / res).astype(int), 0, occ.shape[0] - 1); j = np.clip(((P[..., 1] - y0) / res).astype(int), 0, occ.shape[1] - 1)
    return SD[i, j] - res / 2


def perim(X):
    c, s = np.cos(X[:, 2])[:, None], np.sin(X[:, 2])[:, None]
    return np.stack([X[:, 0:1] + c * N.PERIM[:, 0] - s * N.PERIM[:, 1], X[:, 1:2] + s * N.PERIM[:, 0] + c * N.PERIM[:, 1]], -1)


def kind_at(P):
    for (a, b, c, d), k in L._E.rects:
        if ((P[:, 0] > a) & (P[:, 0] < b) & (P[:, 1] > c) & (P[:, 1] < d)).any():
            return k
    return 'laser_map'


rows, ev = [], []
for m in METHODS:
    for ep in sorted(glob.glob(f'{BASE}/{m}/{ENV}_*/')):
        R = rdcsv(ep, 'robot_state.csv').drop_duplicates('t'); X = R[['x', 'y', 'yaw']].values.astype(float)
        P = perim(X); fa = N.dist_static(P).min(-1); fb = laser_dist(P).min(-1)
        name = os.path.basename(ep.rstrip('/'))
        rows.append(dict(method=m, ep=name, min_plan=float(fa.min()), min_laser=float(fb.min()), t_plan_below0=0.1 * float((fa < 0).sum()),
                         t_plan_below2=0.1 * float((fa < -0.02).sum()), t_laser_below0=0.1 * float((fb < 0).sum())))
        inc = False
        for k in range(len(X)):
            if fa[k] < 0 and not inc:
                inc = True; ev.append(dict(method=m, ep=name, t=R.t.values[k], depth=float(fa[k]), laser=float(fb[k]), v=R.v.values[k], w=R.w.values[k],
                                            beh=R.behaviour.values[k], kind=kind_at(P[k])))
            elif inc and fa[k] > 0.01:
                inc = False
pd.DataFrame(rows).to_csv(f'{OUT}/static2_{ENV}.csv', index=False); pd.DataFrame(ev).to_csv(f'{OUT}/static2_events_{ENV}.csv', index=False)
print(ENV, 'done')
