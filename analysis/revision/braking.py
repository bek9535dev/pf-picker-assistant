"""R3-1: full stopping trajectory of the base for a person who stops, evaluated on every executed control step of the
1215 closed-loop episodes. From the logged pose and command (v, w) the base is advanced over the actuation latency and
the first control step (0.25 s, arc with w), then
  straight: as assumed by (C3)/Proposition 2: reaction time t_r with (v, 0) along the heading, then braking with a_d;
  arc:      the actual braking: reaction time t_r with (v, w), then braking with a_d while |w| decays with alpha_w.
For every person (present ground-truth position, planner disc: 0.22 m walking, 0.30 m otherwise) the minimum gap of the
two-disc footprint along each path is computed. A step is a C3-type violation if the gap falls below
min(c_p, g0) - nu (g0: gap of the standing base) and a stopping contact if it falls below 0."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

AD, ALPHA, TR, LAT, DT = 1.4, 3.0, 0.15, 0.25, 0.02
RB, DX, CP, NU = 0.253, 0.125, 0.12, 0.005


def paths(x, y, th, v, w, arc):
    """States along the stopping manoeuvre, arrays (n_steps, n_samples)."""
    X, Y, TH = [x.copy()], [y.copy()], [th.copy()]
    vv, ww = v.copy(), w.copy(); t = 0.0
    tmax = LAT + TR + np.max(np.abs(v)) / AD + 0.05
    while t < tmax:
        if t >= LAT + TR:
            vv = np.sign(vv) * np.maximum(np.abs(vv) - AD * DT, 0)
            if arc:
                ww = np.sign(ww) * np.maximum(np.abs(ww) - ALPHA * DT, 0)
        if (not arc) and t >= LAT:
            ww = np.zeros_like(ww)
        th = th + ww * DT; x = x + vv * np.cos(th) * DT; y = y + vv * np.sin(th) * DT; t += DT
        X.append(x); Y.append(y); TH.append(th)
    return np.array(X), np.array(Y), np.array(TH)


def gap(X, Y, TH, px, py, r):
    d = np.full(X.shape[1], 9.0)
    for s in (1, -1):
        cx, cy = X + s * DX * np.cos(TH), Y + s * DX * np.sin(TH)
        d = np.minimum(d, np.min(np.hypot(cx - px[None], cy - py[None]), 0))
    return d - RB - r


def episode(ep):
    R = rdcsv(ep, 'robot_state.csv').drop_duplicates('t'); G = rdcsv(ep, 'people_ground_truth.csv')
    R = R[R.v.abs() > 0.05]
    if len(R) == 0:
        return None
    if 'left_hall' in G:
        G = G[G.left_hall == 0]
    G = G[G.t.isin(R.t)]
    x, y, th, v, w = (R[c].values.astype(float) for c in ('x', 'y', 'yaw', 'v', 'w'))
    S = paths(x, y, th, v, w, False); A = paths(x, y, th, v, w, True)
    idx = pd.Series(np.arange(len(R)), index=R.t.values)
    rows = []
    for pid, g in G.groupby('person_id'):
        k = idx.reindex(g.t.values).values
        ok = ~np.isnan(k); k = k[ok].astype(int); g = g[ok]
        if len(k) == 0:
            continue
        r = np.where(g.phase.values == 'walk', 0.22, 0.30); px, py = g.x.values, g.y.values
        near = np.hypot(px - x[k], py - y[k]) < 2.5
        k, r, px, py = k[near], r[near], px[near], py[near]
        if len(k) == 0:
            continue
        g0 = np.minimum(np.hypot(x[k] + DX * np.cos(th[k]) - px, y[k] + DX * np.sin(th[k]) - py),
                        np.hypot(x[k] - DX * np.cos(th[k]) - px, y[k] - DX * np.sin(th[k]) - py)) - RB - r
        gs = gap(S[0][:, k], S[1][:, k], S[2][:, k], px, py, r); ga = gap(A[0][:, k], A[1][:, k], A[2][:, k], px, py, r)
        rows.append(pd.DataFrame(dict(t=R.t.values[k], pid=pid, v=v[k], w=w[k], g0=g0, g_straight=gs, g_arc=ga)))
    return pd.concat(rows) if rows else None


if __name__ == '__main__':
    out = []; nmov = []
    for m in METHODS:
        for ep in episodes(m):
            D = episode(ep); name = os.path.basename(ep.rstrip('/'))
            Rm = rdcsv(ep, 'robot_state.csv'); nmov.append(dict(method=m, ep=name, n_moving=int((Rm.v.abs() > 0.05).sum()), n_steps=len(Rm)))
            if D is not None:
                D['method'] = m; D['ep'] = name; out.append(D)
        print(m, flush=True)
    D = pd.concat(out)
    lim = np.minimum(CP, D.g0) - NU
    D['viol_straight'] = D.g_straight < lim; D['viol_arc'] = D.g_arc < lim
    D['contact_straight'] = D.g_straight < 0; D['contact_arc'] = D.g_arc < 0
    D.to_parquet(OUT + '/braking_pairs.parquet') if False else D.to_csv(OUT + '/braking_pairs.csv.gz', index=False)
    pd.DataFrame(nmov).to_csv(OUT + '/braking_moving_steps.csv', index=False)
