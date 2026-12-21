"""Human-aware local navigation of the robot (Algorithm 2 of the paper), v2.

Map. The distance field of the static environment is the union of the footprint rectangles of the layout and the
occupancy grid of the mapping run (data/v2/static_map_<env>.npz), which contains the parts of racks, fixtures and carts
that the rectangles do not describe. The rectangular base (0.50 x 0.40 m) is covered by two discs of radius 0.236 m
centred 0.125 m ahead of and behind the base centre, so that every footprint test (driving, turning in place) is
exact up to 3.6 cm at the sides.

Navigation function. A Dijkstra wave from the goal over the free cells (0.1 m grid; cells closer than 0.25 m to an
obstacle are blocked, a clearance cost keeps the robot near the middle of passages) gives the walking distance to the
goal from every cell. It replaces a single global path: it has no local minima, and the following distance to the
picker is measured along it (path length, not Euclidean distance).

Local planner (sampling-based model-predictive control, 10 Hz). Constant (v, w) commands of the dynamic window are
rolled out over 2 s; a rollout is rejected if within the first second a disc of the base comes closer than 3 cm to a
static obstacle or an unmapped laser point, or closer than 0.12 m to the predicted body (radius 0.22 m) of a tracked
person (constant-velocity prediction; standing people stay). The cost of the admissible rollouts weighs
  progress     navigation-function value at the end of the rollout above the goal distance d_goal
  clearance    proximity of the base to static obstacles (comfort margin 0.45 m)
  social       anisotropic personal space of every person (Gaussian, 1.2 m ahead of a walking person, 0.6 m
               otherwise), the followed person with a reduced weight, and predicted conflicts after 1 s
  smoothness   speed below the reference speed, turning rate, reversing
The best rollout gives the command; if no rollout is admissible the robot stops (blocked).

Interaction rules (on top of the planner):
  give way      in a passage narrower than 1.7 m, a person approaching head-on makes the robot pull over to the side
                with more room and wait until the person has passed
  deadlock      if neither the robot nor a person in front of it has progressed for 3 s, the robot retreats to the
                nearest free pocket off the person's way (or backs up along its own path) and waits 4 s
  hold pose     when the robot holds near the working picker inside a passage, it parks at the side opposite to the
                picker so that a corridor of at least 0.8 m stays free for co-workers (part of Algorithm 1's HOLD)
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import math, os, numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import layout as L

HALF = (0.25, 0.22)                       # base half extents including the wheels (0.50 x 0.44 m)
DISC_X = 0.125; DISC_R = 0.253            # two discs covering the base
RHO = math.hypot(*HALF)                   # circumscribed radius 0.32 m
R_P = 0.22                                # body radius of a walking person for the robot (m)
R_P_STILL = 0.30                          # a person working in place (picking, squatting, turning) occupies more
TAU_B = 0.15                              # reaction time before braking in the stop check (control period + latency), s
RES = 0.05

def _static_dist():
    occ, xs, ys = L.occupancy(RES, inflate=0.0)
    f = f"{_PF}/data/v2/static_map_{L.ENV}.npz"
    if os.path.exists(f):
        M = np.load(f); res = float(M["res"]); occm = M["occ"]
        ii = ((xs[:, None] - float(M["x0"])) / res).astype(int); jj = ((ys[None, :] - float(M["y0"])) / res).astype(int)
        ok = (ii >= 0) & (ii < occm.shape[0]) & (jj >= 0) & (jj < occm.shape[1])
        occ = occ | (ok & occm[np.clip(ii, 0, occm.shape[0] - 1), np.clip(jj, 0, occm.shape[1] - 1)])
    return distance_transform_edt(~occ) * RES, xs, ys, occ
DIST, XS, YS, OCC = _static_dist()
NX, NY = DIST.shape
# signed distance (negative inside obstacles): a footprint that is already in contact must not move deeper
SDIST = DIST - distance_transform_edt(OCC) * RES

def dist_static(P):
    """Signed distance to the static environment at points P (..., 2) (negative inside an obstacle), bilinear
    interpolation of the 0.05 m field."""
    x = (P[..., 0] - L.X0) / RES - 0.5; y = (P[..., 1] - L.Y0) / RES - 0.5
    i0 = np.clip(np.floor(x).astype(int), 0, NX - 2); j0 = np.clip(np.floor(y).astype(int), 0, NY - 2)
    fx = np.clip(x - i0, 0.0, 1.0); fy = np.clip(y - j0, 0.0, 1.0)
    D = SDIST
    return (D[i0, j0] * (1 - fx) * (1 - fy) + D[i0 + 1, j0] * fx * (1 - fy) + D[i0, j0 + 1] * (1 - fx) * fy
            + D[i0 + 1, j0 + 1] * fx * fy)

# ------------------------------------------------------------------------------------------- navigation function
GRES = 0.1
_gi = (np.arange(int(round((L.X1 - L.X0) / GRES)))[:, None] * 2 + 1)                  # 0.1 m cells -> 0.05 m indices
_gj = (np.arange(int(round((L.Y1 - L.Y0) / GRES)))[None, :] * 2 + 1)
GD = DIST[np.clip(_gi, 0, NX - 1), np.clip(_gj, 0, NY - 1)]                          # clearance of the 0.1 m cells
GFREE = GD >= HALF[1] + 0.01                                  # cells where the base fits (driving along)
GNX, GNY = GD.shape

def _build_graph(extra_block=None):
    free = GFREE.copy()
    if extra_block is not None:
        free &= ~extra_block
    idx = -np.ones(free.shape, int); cells = np.argwhere(free); idx[free] = np.arange(len(cells))
    cost = 1.0 + 3.0 * np.maximum(0.0, 0.6 - GD) + 24.0 * np.maximum(0.0, 0.5 - GD) + 10.0 * (GD < HALF[1] + 0.08)   # narrow passages and the band next to obstacles are expensive
    rows, cols, w = [], [], []
    for dx, dy, d in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
        a = cells; b = a + [dx, dy]; ok = (b[:, 0] >= 0) & (b[:, 0] < GNX) & (b[:, 1] >= 0) & (b[:, 1] < GNY)
        a, b = a[ok], b[ok]; ok = free[b[:, 0], b[:, 1]]; a, b = a[ok], b[ok]
        ww = d * GRES * 0.5 * (cost[a[:, 0], a[:, 1]] + cost[b[:, 0], b[:, 1]])
        ia, ib = idx[a[:, 0], a[:, 1]], idx[b[:, 0], b[:, 1]]
        rows += [ia, ib]; cols += [ib, ia]; w += [ww, ww]
    n = len(cells)
    G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return idx, cells, G
_IDX, _CELLS, _G = _build_graph()

def _cell(p):
    return int(np.clip((p[0] - L.X0) / GRES, 0, GNX - 1)), int(np.clip((p[1] - L.Y0) / GRES, 0, GNY - 1))

class NavFunction:
    """Walking distance to a goal (or to the nearest of several goal points) from every free 0.1 m cell."""
    def __init__(self, goal, block=None):
        idx, cells, G = (_IDX, _CELLS, _G) if block is None else _build_graph(block)
        self.goal = np.array(goal, float).reshape(-1, 2)
        src = []
        for g in self.goal:
            i, j = _cell(g)
            if idx[i, j] < 0:                                    # goal inside an inflated cell: nearest free cell
                d = np.hypot(cells[:, 0] - i, cells[:, 1] - j); k = int(np.argmin(d))
            else:
                k = idx[i, j]
            src.append(k)
        d = dijkstra(G, indices=src, min_only=True)
        self.F = np.full((GNX, GNY), np.inf); self.F[cells[:, 0], cells[:, 1]] = d
        # cells next to the free space (inflated band) get the value of the nearest free cell + the distance
        self.F_ext = self.F.copy(); bad = ~np.isfinite(self.F_ext)
        if bad.any():
            _, (ii, jj) = distance_transform_edt(bad, return_indices=True)
            self.F_ext[bad] = self.F[ii[bad], jj[bad]] + 0.6 * np.hypot(ii[bad] - np.argwhere(bad)[:, 0], jj[bad] - np.argwhere(bad)[:, 1]) * GRES
        Fg = np.where(np.isfinite(self.F_ext), self.F_ext, np.nanmax(np.where(np.isfinite(self.F_ext), self.F_ext, np.nan)) + 5.0)
        self.GX, self.GY = np.gradient(Fg, GRES)
    def descent(self, P):
        """Direction of steepest descent of the navigation function at points P (..., 2) -> angle."""
        i = np.clip(((P[..., 0] - L.X0) / GRES).astype(int), 0, GNX - 1); j = np.clip(((P[..., 1] - L.Y0) / GRES).astype(int), 0, GNY - 1)
        return np.arctan2(-self.GY[i, j], -self.GX[i, j])
    def at(self, P):
        """Bilinear interpolation of the navigation function at points P (..., 2)."""
        x = (P[..., 0] - L.X0) / GRES - 0.5; y = (P[..., 1] - L.Y0) / GRES - 0.5
        i0 = np.clip(np.floor(x).astype(int), 0, GNX - 2); j0 = np.clip(np.floor(y).astype(int), 0, GNY - 2)
        fx = np.clip(x - i0, 0, 1); fy = np.clip(y - j0, 0, 1); F = self.F_ext
        return (F[i0, j0] * (1 - fx) * (1 - fy) + F[i0 + 1, j0] * fx * (1 - fy) + F[i0, j0 + 1] * (1 - fx) * fy + F[i0 + 1, j0 + 1] * fx * fy)
    def trace(self, p, step=0.1, n_max=400):
        """Steepest-descent path from p towards the goal (vectorised over 24 directions); stops near the goal."""
        A = np.linspace(-math.pi, math.pi, 24, endpoint=False); U = step * np.c_[np.cos(A), np.sin(A)]
        P = [np.array(p, float)]; fv = float(self.at(P[0][None])[0])
        for _ in range(n_max):
            if fv < 0.15:
                break
            C = P[-1][None] + U; v = self.at(C); k = int(np.argmin(v))
            if v[k] >= fv - 1e-4:
                break
            P.append(C[k]); fv = float(v[k])
        return np.array(P)

    def follow_level(self, p, d):
        """Walking (path) length from p to the goal along the descent path, and the navigation-function value of the
        point of that path that lies d metres of walking before the goal (the following point at path distance d).
        The navigation function carries clearance costs, so its values are not lengths; the behaviour thresholds and
        the following distance use the geometric length of the path."""
        P = self.trace(p)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(0)
        tail = float(np.min(np.linalg.norm(self.goal - P[-1][None], axis=1)))
        rem = np.r_[np.cumsum(seg[::-1])[::-1], 0.0] + tail                  # remaining length from every path point
        Lg = float(rem[0])
        if Lg <= d:
            return Lg, float(self.at(np.asarray(p, float)[None])[0])
        k = int(np.argmax(rem <= d))
        if k == 0:
            return Lg, 0.0
        a = (rem[k - 1] - d) / max(rem[k - 1] - rem[k], 1e-6); q = P[k - 1] + a * (P[k] - P[k - 1])
        return Lg, float(self.at(q[None])[0])

    def path(self, p, step=0.1, n_max=600):
        """Steepest-descent path from p to the goal (list of points), used for display and the trail tests."""
        P = [np.array(p, float)]
        for _ in range(n_max):
            q = P[-1]; best, bv = None, self.at(q[None])[0]
            for a in np.linspace(-math.pi, math.pi, 24, endpoint=False):
                c = q + step * np.array([math.cos(a), math.sin(a)]); v = self.at(c[None])[0]
                if v < bv - 1e-4:
                    best, bv = c, v
            if best is None:
                break
            P.append(best)
            if bv < 0.15:
                break
        return np.array(P)

# ------------------------------------------------------------------------------------------------ local planner
class Params:
    v_max = 1.3; v_min = 0.0; acc = 0.9; dec = 1.4; w_max = 1.6; alpha = 3.0
    H = 2.4; dt = 0.1; t_cmd = 1.2                      # rollout horizon, step, duration of the command before braking
    w_prog = 3.0; w_clear = 2.0; w_soc = 1.2; w_soc_tgt = 0.3; w_speed = 0.3; w_turn = 0.08; w_rev = 1.0; w_head = 1.2
    c_static = 0.08; c_people = 0.12; k_speed = 0.30; comfort = 0.45

P_DEF = Params()

def rollouts(pose, v0, w0, prm=P_DEF):
    """Rollouts of target commands (v, w): the base accelerates towards the target with the acceleration limits, keeps
    it for t_cmd seconds and then brakes to a stop (so that every admissible rollout ends in a safe stop).
    Returns the targets V (K,), W (K,) and the states X (K, T, 3)."""
    vs = np.unique(np.r_[np.linspace(max(prm.v_min, 0.0), prm.v_max, 8), prm.v_min, 0.0, np.clip(v0, prm.v_min, prm.v_max)])
    ws = np.unique(np.r_[np.linspace(-prm.w_max, prm.w_max, 15), np.clip(w0, -prm.w_max, prm.w_max)])
    VV, WW = np.meshgrid(vs, ws, indexing="ij"); V = VV.ravel(); W = WW.ravel(); K = len(V)
    T = int(round(prm.H / prm.dt)); dt = prm.dt
    x = np.full(K, float(pose[0])); y = np.full(K, float(pose[1])); th = np.full(K, float(pose[2]))
    v = np.full(K, float(v0)); w = np.full(K, float(w0)); X = np.zeros((K, T, 3))
    for k in range(T):
        cmd = (k + 1) * dt <= prm.t_cmd
        tv = V if cmd else np.zeros(K); tw = W if cmd else np.zeros(K)
        dv = tv - v; v = v + np.where(dv > 0, np.minimum(dv, prm.acc * dt), np.maximum(dv, -prm.dec * dt))
        w = w + np.clip(tw - w, -prm.alpha * dt, prm.alpha * dt)
        thm = th + 0.5 * w * dt
        x = x + v * np.cos(thm) * dt; y = y + v * np.sin(thm) * dt; th = th + w * dt
        X[:, k, 0] = x; X[:, k, 1] = y; X[:, k, 2] = th
    return V, W, X

def _perimeter(step=0.0625):
    hx, hy = HALF; P = []
    for x in np.arange(-hx, hx + 1e-9, step):
        P += [(x, -hy), (x, hy)]
    for y in np.arange(-hy + step, hy - 1e-9, step):
        P += [(-hx, y), (hx, y)]
    return np.array(P)
PERIM = _perimeter()

def footprint_clearance(X):
    """Clearance of the exact rectangular footprint (points on its perimeter every 6 cm) for states X (..., 3)."""
    c, s = np.cos(X[..., 2])[..., None], np.sin(X[..., 2])[..., None]
    px = X[..., 0][..., None] + c * PERIM[:, 0] - s * PERIM[:, 1]; py = X[..., 1][..., None] + s * PERIM[:, 0] + c * PERIM[:, 1]
    return dist_static(np.stack([px, py], -1)).min(-1)

def discs(X):
    """Centres of the two footprint discs for states X (..., 3) -> (..., 2, 2)."""
    c, s = np.cos(X[..., 2]), np.sin(X[..., 2])
    f = np.stack([X[..., 0] + DISC_X * c, X[..., 1] + DISC_X * s], -1); b = np.stack([X[..., 0] - DISC_X * c, X[..., 1] - DISC_X * s], -1)
    return np.stack([f, b], -2)

C3_ARC = os.environ.get("PF_C3_ARC", "0") == "1"   # revision: stop check (C3) along the actual braking arc


def braking_arc(X1, v1, w1, prm=P_DEF, n=12, sub=4):
    """States (K, n, 3) along the braking manoeuvre from the states X1 (K, 3) with speeds v1 >= 0 and turn rates w1:
    (v1, w1) kept for the reaction time TAU_B, then deceleration prm.dec while |w| decreases with prm.alpha. Each
    rollout is integrated with its own step (duration / ((n - 1) sub)) and sampled at n equally spaced times."""
    K = len(X1); t_end = TAU_B + v1 / prm.dec; h = t_end / ((n - 1) * sub)
    x, y, th = X1[:, 0].copy(), X1[:, 1].copy(), X1[:, 2].copy(); v = v1.astype(float).copy(); w = w1.astype(float).copy()
    S = np.empty((K, n, 3)); S[:, 0] = X1; t = np.zeros(K)
    for j in range(1, n):
        for _ in range(sub):
            brk = t >= TAU_B
            v = np.where(brk, np.maximum(v - prm.dec * h, 0.0), v); w = np.where(brk, np.sign(w) * np.maximum(np.abs(w) - prm.alpha * h, 0.0), w)
            th = th + w * h; x = x + v * np.cos(th) * h; y = y + v * np.sin(th) * h; t = t + h
        S[:, j, 0], S[:, j, 1], S[:, j, 2] = x, y, th
    return S


def evaluate(pose, v0, w0, nf, d_goal, people, pts, target=None, v_ref=None, prm=P_DEF, avoid=None, force_escape=False):
    """Choose (v, w). people: list of dicts {p, v, walking, target}; pts: (M, 2) unmapped laser points.
    nf: NavFunction (goal), d_goal: desired navigation-function distance at the goal (following distance).
    avoid: optional (point, radius) the robot must keep out of (e.g. the walking corridor of a person).
    Returns v, w, info."""
    ds0 = float((dist_static(discs(np.asarray(pose, float))) - DISC_R).min())
    escape = ds0 < prm.c_static or force_escape                       # too close to a static obstacle, or no progress: recovery
    # closer to a person than the gap limit (the person approached the standing base): may back away slowly as well
    near_person = any(float(np.linalg.norm(discs(np.asarray(pose, float)) - q["p"][None], axis=1).min() - DISC_R - q.get("r", R_P)) < prm.c_people
                      for q in people)
    if (escape or near_person) and prm.v_min > -0.25:                 # may back away slowly
        prm = _copy_params(prm, v_min=-0.25)
    V, W, X = rollouts(pose, v0, w0, prm); K, T, _ = X.shape; dt = prm.dt
    C = discs(X)                                                     # (K, T, 2, 2)
    ds = dist_static(C).min(-1) - DISC_R                             # (K, T)
    early = np.arange(1, T + 1) * dt <= 1.0
    # a rollout is rejected if it brings the base closer than the limit; when the base is already closer (pushed by
    # a person, localisation drift), only rollouts that do not reduce the clearance further are admissible
    if escape:   # escape: the exact footprint keeps 1.5 cm and the clearance never drops more than 2 cm below the current one
        fc = footprint_clearance(X); fc0 = float(footprint_clearance(np.asarray(pose, float)[None])[0])
        # inside the margin the clearance may drop by at most 5 mm, and not at all once the footprint overlaps the map
        # by more than 2 cm (no ratchet into an obstacle through repeated small losses)
        # A rectangle touching an obstacle cannot turn away without one corner sweeping slightly towards it, so a loss of
        # 1.5 cm (more when the footprint already overlaps the map) is admissible if the rollout ends clearer than it starts.
        thr = 0.015 if fc0 >= 0.02 else (min(0.015, fc0 - 0.005) if fc0 > -0.02 else fc0)
        k_e = min(T - 1, int(round(prm.t_cmd / dt)) - 1)
        tol = min(0.08, 0.015 + 0.6 * max(0.0, -fc0))                # the deeper the overlap, the larger the corner sweep
        relax = (fc.min(1) >= min(thr, fc0) - tol) & (fc[:, k_e] >= fc0 + 0.03) & (fc[:, -1] >= fc0 + 0.05)
        bad = (fc < thr).any(1) & ~relax
    else:
        bad = (ds < prm.c_static).any(1)
    # rotation in place at the start (before the first rollout step) also sweeps the discs
    if len(pts):
        near = pts[np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1]) < prm.H * prm.v_max + 1.0]
        if len(near):
            dp = np.sqrt(((C[:, :, :, None, :] - near[None, None, None]) ** 2).sum(-1)).min(-1).min(-1) - DISC_R   # (K, T)
            dp0 = float(np.sqrt(((discs(np.asarray(pose, float))[:, None, :] - near[None]) ** 2).sum(-1)).min() - DISC_R)
            bad |= ((dp < prm.c_static) & (dp < max(0.0, dp0 - 0.03))).any(1); ds = np.minimum(ds, dp)
    cost = np.zeros(K)
    tt = np.arange(1, T + 1) * dt
    S = np.linalg.norm(np.diff(np.concatenate([np.repeat(np.asarray(pose[None, None, :2], float), K, 0), X[:, :, :2]], 1), axis=1), axis=-1) / dt   # (K, T)
    C0 = discs(np.asarray(pose, float))                               # (2, 2) discs of the base standing still
    k1 = int(early.sum()) - 1
    moving = (np.abs(V) > 0.01) | (np.abs(W) > 0.01)                  # every rollout except "brake and stand"
    # braking from the state after the first step (reaction TAU_B, deceleration dec), straight along the heading
    v1 = v0 + np.clip(V - v0, -prm.dec * dt, prm.acc * dt)
    vp = np.maximum(v1, 0.0); s_stop = vp * TAU_B + vp ** 2 / (2.0 * prm.dec)
    ssb = s_stop[:, None] * np.linspace(0.0, 1.0, 6)[None]           # (K, 6)
    th1 = X[:, 0, 2]
    Xb = np.stack([X[:, 0, 0][:, None] + ssb * np.cos(th1)[:, None], X[:, 0, 1][:, None] + ssb * np.sin(th1)[:, None],
                   np.repeat(th1[:, None], 6, 1)], -1)
    Cb = discs(Xb)                                                    # (K, 6, 2, 2)
    if C3_ARC:   # braking arc: reaction TAU_B with (v1, w1), then deceleration dec while |w| decays with alpha (12 samples)
        w1 = w0 + np.clip(W - w0, -prm.alpha * dt, prm.alpha * dt)
        Cba = discs(braking_arc(X[:, 0, :], vp, w1, prm))
    for q in people:
        qp = q["p"][None, :] + (q["v"][None, :] * tt[:, None] if q.get("walking", True) else 0.0)      # (T, 2)
        rq = q.get("r", R_P)
        d = np.sqrt(((C - qp[None, :, None, :]) ** 2).sum(-1)).min(-1) - DISC_R - rq                # (K, T) gap
        g0 = float(np.linalg.norm(C0 - q["p"][None], axis=1).min() - DISC_R - rq)
        lim = prm.c_people + prm.k_speed * S                      # the faster the base moves, the larger the gap
        hard = (d < lim) & (d < np.minimum(g0, lim) - 0.005 + (g0 >= lim) * 1.0)
        bad |= (hard & early[None, :]).any(1)
        cost += 25.0 * (hard & ~early[None, :]).sum(1) * dt
        # (i) inside the gap limit (pushed in by a person, or perception error) the base may only open the gap: no
        # sliding along or past a person at a reduced gap; braking and standing are always admissible
        if g0 < prm.c_people:
            d_st = np.broadcast_to(np.sqrt(((C0[None, :, :] - qp[:, None, :]) ** 2).sum(-1)).min(-1) - DISC_R - rq, (T,))   # base standing
            e = d[:, :k1 + 1] - d_st[None, :k1 + 1]                   # gap gained over standing still
            mono = (e[:, 0] >= -0.005) & (np.diff(e, axis=1) >= -0.004).all(1)   # the gap opens monotonically
            opens = (e[:, k1] >= 0.01) | (d[:, k1] >= prm.c_people)
            slow = ((S[:, :k1 + 1] <= 0.5) | (d[:, :k1 + 1] >= prm.c_people)).all(1)   # slowly while inside
            bad |= moving & ~(mono & opens & slow)
            cost += 20.0 * np.maximum(0.0, prm.c_people - d[:, k1])     # and regains the gap when it can
        # (ii) the person may stop at any moment: from the state after the first step the base must be able to brake
        # to a stop without coming closer than the gap limit to the person's present position
        db = np.sqrt(((Cb - q["p"][None, None, None, :]) ** 2).sum(-1)).min(-1).min(-1) - DISC_R - rq      # (K,)
        if C3_ARC:                    # revision: the actual braking path, an arc while the turn rate decays
            db = np.minimum(db, np.sqrt(((Cba - q["p"][None, None, None, :]) ** 2).sum(-1)).min(-1).min(-1) - DISC_R - rq)
        bad |= (vp > 0.05) & (db < min(prm.c_people, g0) - 0.005)
        # anisotropic personal space: longer in front of a walking person
        sp = float(np.linalg.norm(q["v"]))
        rel = X[:, :, :2] - qp[None]; dd = np.sqrt((rel ** 2).sum(-1))
        if sp > 0.3:
            e = q["v"] / sp; ahead = (rel @ e) > 0
            sig = np.where(ahead, 1.2, 0.6)
        else:
            sig = 0.6
        g = np.exp(-0.5 * (np.maximum(dd - RHO - rq, 0.0) / sig) ** 2)
        cost += (prm.w_soc_tgt if q.get("target") else prm.w_soc) * g.mean(1)
    if avoid is not None:
        ap, ar = avoid; da = np.sqrt(((X[:, :, :2] - np.asarray(ap)[None, None]) ** 2).sum(-1))
        cost += 4.0 * np.maximum(0.0, ar - da).mean(1)
    # progress along the navigation function
    f_end = nf.at(X[:, -1, :2]); f_mid = nf.at(X[:, T // 2, :2]); f0 = float(nf.at(np.array(pose[:2])[None])[0])
    cost += prm.w_prog * np.maximum(f_end - d_goal, 0.0) + 0.5 * prm.w_prog * np.maximum(f_mid - d_goal, 0.0) * 0.5
    need = f_end > d_goal + 0.2                                      # still to go: face the descent direction
    th_d = nf.descent(X[:, -1, :2]); cost += prm.w_head * need * (1.0 - np.cos(X[:, -1, 2] - th_d))
    if target is not None:                                          # do not come closer than 0.9 m to the followed person
        dtg = np.sqrt(((X[:, :, :2] - target[None, None]) ** 2).sum(-1)).min(1)
        cost += 6.0 * np.maximum(0.0, 0.9 - dtg)
    cost += prm.w_clear * np.maximum(0.0, prm.comfort - ds).mean(1)
    vr = prm.v_max if v_ref is None else v_ref
    cost += prm.w_speed * np.abs(V - vr) + prm.w_turn * np.abs(W) + prm.w_rev * np.maximum(0.0, -V)
    if escape:                                                       # regain the clearance first (backing out if needed)
        k_end = min(T - 1, int(round(prm.t_cmd / dt)) - 1)
        cost += 30.0 * np.maximum(0.0, 0.08 - fc[:, k_end]) - 0.5 * prm.w_prog * np.maximum(f_end - d_goal, 0.0)
    cost[bad] = np.inf
    if not np.isfinite(cost).any():
        return 0.0, 0.0, dict(blocked=True, f0=f0, d_static=float(ds[:, 0].min()))
    k = int(np.argmin(cost))
    return float(V[k]), float(W[k]), dict(blocked=False, f0=f0, cost=float(cost[k]), traj=X[k], d_static=float(ds[k].min()))

# ------------------------------------------------------------------------------------------- passage geometry
def passage(p, heading=None):
    """Local passage at p: width (m), axis direction (unit vector along the passage), and the free distances to the
    two sides (left, right of the axis)."""
    best = None
    for a in np.linspace(0, math.pi, 12, endpoint=False):
        n = np.array([-math.sin(a), math.cos(a)])
        dl = _ray(p, n); dr = _ray(p, -n)
        if best is None or dl + dr < best[0]:
            best = (dl + dr, np.array([math.cos(a), math.sin(a)]), dl, dr)
    w, ax, dl, dr = best
    if heading is not None and ax @ np.array([math.cos(heading), math.sin(heading)]) < 0:
        ax, dl, dr = -ax, dr, dl
    return w, ax, dl, dr

def _ray(p, d, rmax=3.0, step=0.05):
    for r in np.arange(0.0, rmax, step):
        q = p + r * d
        if dist_static(q[None])[0] < 0.03:
            return r
    return rmax

def side_pocket(p, axis, side, need=0.8, along=(0.0, 0.6, -0.6, 1.2, -1.2)):
    """A parking point near p on the given side of the passage (side=+1 left of the axis, -1 right) that leaves at
    least `need` metres free on the other side; None if the passage is too narrow."""
    n = np.array([-axis[1], axis[0]]) * side
    for s in along:
        c = p + axis * s
        dl = _ray(c, n); dr = _ray(c, -n)
        if dl + dr < RHO + 0.06 + HALF[1] + need:
            continue
        q = c + n * (dl - RHO - 0.06)                                 # the base can turn in place at the pocket
        if dist_static(q[None])[0] >= RHO + 0.05:
            return q, math.atan2(axis[1], axis[0])
    return None

def rotation_free(pose, people, pts, e, prm=P_DEF):
    """True if turning in place by angle e keeps the footprint discs clear of static obstacles, unmapped laser points
    and people."""
    for a in np.linspace(0.0, e, max(2, int(abs(e) / 0.15) + 1)):
        C = discs(np.array([pose[0], pose[1], pose[2] + a]))
        if (dist_static(C) - DISC_R).min() < prm.c_static:
            return False
        if len(pts) and (np.sqrt(((C[:, None, :] - pts[None]) ** 2).sum(-1)).min() - DISC_R) < prm.c_static:
            return False
        for q in people:
            if (np.linalg.norm(C - q["p"][None], axis=1).min() - DISC_R - q.get("r", R_P)) < prm.c_people:
                return False
    return True

# ------------------------------------------------------------------------------------------- reachability of people
from scipy.ndimage import label as _label
PFREE = GD >= 0.25                                            # 0.1 m cells where a person fits (body radius ~0.22 m)
_PLAB, _ = _label(PFREE)
_PAREA = np.bincount(_PLAB.ravel()) * GRES ** 2               # area of every connected free region (no robot)
_GXC = L.X0 + (np.arange(GNX) + 0.5) * GRES; _GYC = L.Y0 + (np.arange(GNY) + 0.5) * GRES

def person_reach(p, pose, win=4.0):
    """Free area (m^2) that a person standing at p can walk to when the robot stands at pose, and the same area
    without the robot. Only a window around the robot is relabelled (the robot cannot change connectivity elsewhere);
    the region touching the window border counts as the whole static region."""
    i, j = int((p[0] - L.X0) / GRES), int((p[1] - L.Y0) / GRES)
    if not (0 <= i < GNX and 0 <= j < GNY) or not PFREE[i, j]:
        return 0.0, 0.0
    a0 = float(_PAREA[_PLAB[i, j]])
    ci, cj = int((pose[0] - L.X0) / GRES), int((pose[1] - L.Y0) / GRES); h = int(win / GRES)
    i0, i1, j0, j1 = max(ci - h, 0), min(ci + h + 1, GNX), max(cj - h, 0), min(cj + h + 1, GNY)
    if not (i0 <= i < i1 and j0 <= j < j1):
        return a0, a0
    f = PFREE[i0:i1, j0:j1].copy()
    X = _GXC[i0:i1, None] - pose[0]; Y = _GYC[None, j0:j1] - pose[1]; c, s_ = math.cos(pose[2]), math.sin(pose[2])
    u = X * c + Y * s_; v = -X * s_ + Y * c
    f &= ~((np.abs(u) < HALF[0] + 0.24) & (np.abs(v) < HALF[1] + 0.24))
    lab, n = _label(f); k = lab[i - i0, j - j0]
    if k == 0:
        return 0.0, a0
    reg = lab == k
    border = (i0 > 0 and reg[0, :].any()) or (i1 < GNX and reg[-1, :].any()) or (j0 > 0 and reg[:, 0].any()) or (j1 < GNY and reg[:, -1].any())
    return (a0 if border else float(reg.sum()) * GRES ** 2), a0

def traps(p, pose):
    """True if the robot at pose encloses a person at p in a small pocket (less than half of the region and < 25 m^2)."""
    a, a0 = person_reach(p, pose)
    return a0 > 0 and a < 0.5 * a0 and a < 25.0

def footprint_dist(p, pose):
    """Distance from point p to the rectangular base at pose."""
    c, s_ = math.cos(pose[2]), math.sin(pose[2]); dx, dy = p[0] - pose[0], p[1] - pose[1]
    xr, yr = abs(c * dx + s_ * dy) - HALF[0], abs(-s_ * dx + c * dy) - HALF[1]
    return math.hypot(max(xr, 0.0), max(yr, 0.0)) + min(max(xr, yr), 0.0)

def _copy_params(prm, **kw):
    p = Params()
    for k in dir(prm):
        if not k.startswith("_") and not callable(getattr(prm, k)):
            setattr(p, k, getattr(prm, k))
    for k, v in kw.items():
        setattr(p, k, v)
    return p
