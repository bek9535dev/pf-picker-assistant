"""Global path search (A* on the static map) and the local planner (dynamic window with probabilistic margins).
All compared methods use the same local planner; they differ in margins, goal point and behaviour."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import heapq, numpy as np
import layout as L

RHO = 0.32          # circumscribed robot radius, m (0.50 x 0.40 m chassis)
R_P = 0.20          # person radius, m
RES = 0.1
_, XS, YS = L.occupancy(RES, inflate=0.0)
from scipy.ndimage import distance_transform_edt
_OCC0, _, _ = L.occupancy(RES, inflate=0.0)
DIST = distance_transform_edt(~_OCC0) * RES            # distance to the nearest static obstacle (layout rectangles)
# the occupancy grid of the mapping run (data/v2/static_map.npz) contains the parts of fixtures and racks that the
# layout rectangles do not describe (table frames, uprights, base plates); the planner uses the union of both
_SM = np.load(_PF + "/data/v2/static_map.npz")
_DM = distance_transform_edt(~_SM["occ"]) * float(_SM["res"])
_ii = np.clip(((XS[:, None] - float(_SM["x0"])) / float(_SM["res"])).astype(int), 0, _DM.shape[0] - 1)
_jj = np.clip(((YS[None, :] - float(_SM["y0"])) / float(_SM["res"])).astype(int), 0, _DM.shape[1] - 1)
DIST = np.minimum(DIST, np.maximum(0.0, _DM[_ii, _jj] - 0.5 * float(_SM["res"])))
OCC = DIST < RHO + 0.05
NX, NY = OCC.shape
CENTER_COST = 4.0 * np.maximum(0.0, 0.65 - DIST)       # prefer the aisle centre line

def _cell(p):
    return (int(np.clip((p[0] - L.X0) / RES, 0, NX - 1)), int(np.clip((p[1] - L.Y0) / RES, 0, NY - 1)))

def _free_near(c):
    if not OCC[c]:
        return c
    for r in range(1, 8):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                cc = (c[0] + dx, c[1] + dy)
                if 0 <= cc[0] < NX and 0 <= cc[1] < NY and not OCC[cc]:
                    return cc
    return c

def astar(a, b, blocked=None, r_block=0.55):
    """Path on the static map (list of world points). `blocked`: optional points (e.g. people standing in the way)
    that are treated as obstacles of radius r_block for this search."""
    occ = OCC
    if blocked is not None and len(blocked):
        occ = OCC.copy(); ii, jj = np.meshgrid(XS, YS, indexing="ij")
        for q in blocked:
            r = min(r_block, float(np.hypot(q[0] - a[0], q[1] - a[1])) - 0.12)   # never enclose the start point
            if r > 0.1:
                occ |= (ii - q[0]) ** 2 + (jj - q[1]) ** 2 < r ** 2
    s, g = _free_near(_cell(a)), _free_near(_cell(b))
    if s == g:
        return np.array([a, b])
    openh = [(0.0, s)]; came = {s: None}; cost = {s: 0.0}
    nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while openh:
        _, c = heapq.heappop(openh)
        if c == g:
            break
        for dx, dy, w in nb:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < NX and 0 <= n[1] < NY) or (occ[n] and n != g):
                continue
            nc = cost[c] + w * (1.0 + CENTER_COST[n])
            if nc < cost.get(n, 1e18):
                cost[n] = nc; came[n] = c
                heapq.heappush(openh, (nc + np.hypot(n[0] - g[0], n[1] - g[1]), n))
    if g not in came:
        return np.array([a, b])
    path = [g]
    while came[path[-1]] is not None:
        path.append(came[path[-1]])
    pts = np.array([(XS[i], YS[j]) for i, j in path[::-1]])
    return np.vstack([a, pts[1:-1], b]) if len(pts) > 2 else np.array([a, b])

def path_len(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0

def point_at(P, s):
    """Point at arc length s along the path."""
    acc = 0.0
    for i in range(len(P) - 1):
        seg = np.linalg.norm(P[i + 1] - P[i])
        if acc + seg >= s:
            return P[i] + (P[i + 1] - P[i]) * (s - acc) / max(seg, 1e-9)
        acc += seg
    return P[-1].copy()

# boundary points of static map rectangles (map-derived obstacles)
def _map_points(step=0.1):
    pts, kind = [], []
    for (x0, x1, y0, y1), k in L.rects_static():
        nxp = max(2, int((x1 - x0) / step) + 1); nyp = max(2, int((y1 - y0) / step) + 1)
        for x in np.linspace(x0, x1, nxp):
            pts += [(x, y0), (x, y1)]; kind += [k, k]
        for y in np.linspace(y0, y1, nyp):
            pts += [(x0, y), (x1, y)]; kind += [k, k]
    return np.array(pts), np.array(kind)
MAP_PTS, MAP_KIND = _map_points()

def plan_local(pose, v0, w0, goal, obs, people, vmax, amax, wmax=1.5, H=1.6, dt=0.2,
               people_soft=0.0, face=None, stop_at_goal=0.15):
    """Dynamic-window local planner.
    obs: (N,3) array [x, y, margin] - static obstacle points (world, estimated frame).
    people: list of (pos, vel, margin_fn(tau)) - predicted people.
    Returns (v, w, feasible)."""
    vs = np.linspace(max(-0.15, v0 - amax * 0.4), max(0.0, min(vmax, v0 + amax * 0.4)), 9)
    ws = np.linspace(max(-wmax, w0 - 2.5 * 0.4), min(wmax, w0 + 2.5 * 0.4), 15)
    VV, WW = np.meshgrid(vs, ws, indexing="ij"); VV = VV.ravel(); WW = WW.ravel()
    n = int(H / dt); K = len(VV)
    X = np.zeros((K, n + 1)); Y = np.zeros((K, n + 1)); T = np.zeros((K, n + 1))
    X[:, 0], Y[:, 0], T[:, 0] = pose
    for k in range(n):
        T[:, k + 1] = T[:, k] + WW * dt
        X[:, k + 1] = X[:, k] + VV * dt * np.cos(T[:, k]); Y[:, k + 1] = Y[:, k] + VV * dt * np.sin(T[:, k])
    feas = np.ones(K, bool); clear = np.full(K, 9.0)
    if len(obs):
        near = obs[np.hypot(obs[:, 0] - pose[0], obs[:, 1] - pose[1]) < 3.5]
        if len(near):
            D = np.hypot(X[:, 1:, None] - near[None, None, :, 0], Y[:, 1:, None] - near[None, None, :, 1]) - RHO - near[None, None, :, 2]
            dm = D.min(axis=(1, 2)); feas &= dm > 0; clear = np.minimum(clear, dm)
    psoft = np.zeros(K)
    for (pp, pv, mfn) in people:
        for k in range(1, n + 1):
            tau = k * dt
            q = pp + pv * tau
            d = np.hypot(X[:, k] - q[0], Y[:, k] - q[1]) - RHO - R_P - mfn(tau)
            feas &= d > 0; clear = np.minimum(clear, d + mfn(tau))
            if people_soft > 0:
                dd = np.hypot(X[:, k] - q[0], Y[:, k] - q[1])
                psoft += np.maximum(0, people_soft - dd) / n
    gd = np.hypot(X[:, -1] - goal[0], Y[:, -1] - goal[1])
    g1 = np.hypot(X[:, 1] - goal[0], Y[:, 1] - goal[1])
    head = np.abs(np.angle(np.exp(1j * (np.arctan2(goal[1] - Y[:, -1], goal[0] - X[:, -1]) - T[:, -1]))))
    if face is not None:   # keep facing the target
        head = np.abs(np.angle(np.exp(1j * (np.arctan2(face[1] - Y[:, -1], face[0] - X[:, -1]) - T[:, -1]))))
    d0 = np.hypot(goal[0] - pose[0], goal[1] - pose[1])
    bear0 = abs(np.angle(np.exp(1j * (np.arctan2(goal[1] - pose[1], goal[0] - pose[0]) - pose[2]))))
    if bear0 > 1.4 and d0 > 0.5:            # goal behind: prefer turning in place
        gd = gd + 2.0 * np.abs(VV)
    J = 2.0 * gd + 0.6 * g1 + 0.4 * head * (1.0 if d0 > 0.4 or face is not None else 0.2) + 0.3 * np.maximum(0, 0.5 - clear) \
        + 0.08 * np.abs(WW) + 3.0 * psoft + 0.6 * (VV < 0) * np.abs(VV)
    if d0 < stop_at_goal:
        J += 1.5 * np.abs(VV)
    if not feas.any():
        # recovery: if no trajectory is feasible, choose among slow motions (|v| <= 0.15) the one that
        # increases clearance most (turning or backing off)
        slow = np.abs(VV) <= 0.15
        if not slow.any():
            return 0.0, 0.0, False
        sc = np.where(slow, clear, -1e9) - 0.05 * gd
        i = int(np.argmax(sc))
        return float(VV[i]), float(WW[i]), False
    J[~feas] = 1e9
    J[VV < -1e-6] = 1e8                     # reversing only in recovery
    i = int(np.argmin(J))
    return float(VV[i]), float(WW[i]), True

def follow_path(pose, v0, path, people, pts, vmax, amax=0.8, dmax=1.2, dt=0.1, stop_end=True, turning=None):
    """Path tracking controller used by all methods: pure pursuit on the global path with speed limited by
    (i) stopping distance to the end of the path, (ii) predicted conflicts with tracked people (constant-velocity
    prediction over 1.5 s), (iii) laser points of unmapped obstacles in the swept corridor.
    people: list of (position, velocity); pts: (N,2) laser points (world) not belonging to people.
    Returns (v, w, blocked) where blocked=True when a person or obstacle stops the robot."""
    p = pose[:2]; th = pose[2]
    k = int(np.argmin(np.linalg.norm(path - p, axis=1))); rest = np.vstack([p, path[k + 1:]]) if k + 1 < len(path) else np.array([p, path[-1]])
    Lr = path_len(rest)
    la = max(0.45, 0.7 * abs(v0) + 0.35)
    tgt = point_at(rest, min(la, Lr))
    alpha = float(np.angle(np.exp(1j * (np.arctan2(tgt[1] - p[1], tgt[0] - p[0]) - th))))
    if Lr < 0.05:
        return max(0.0, v0 - dmax * dt), 0.0, False
    near_people = any(np.linalg.norm(q - p) < RHO + R_P + 0.08 for (q, _) in people) or \
        (len(pts) > 0 and bool((np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) < RHO + 0.12).any()))
    if abs(alpha) > 0.9 or (turning is not None and turning[0] and abs(alpha) > 0.3):   # turn in place (hysteresis)
        if turning is not None:
            turning[0] = True
        if near_people:                                      # the rotating footprint would sweep into a person
            return max(0.0, v0 - dmax * dt), 0.0, True
        return max(0.0, v0 - dmax * dt), float(np.clip(2.5 * alpha, -2.0, 2.0)), False
    if turning is not None:
        turning[0] = False
    v_des = vmax * max(0.2, np.cos(alpha)) ** 2
    if stop_end:
        v_des = min(v_des, np.sqrt(2 * 0.7 * dmax * max(Lr - 0.02, 0.0)))
    blocked = False
    u = np.array([np.cos(th), np.sin(th)])
    def arc(vv, tau):
        """Robot position after tau s at speed vv on the arc of the pure-pursuit curvature."""
        w = 2.0 * max(vv, 0.25) * np.sin(alpha) / la if vv > 0 else 0.0
        if abs(w) < 1e-3:
            return p + u * vv * tau
        r = vv / w
        return p + r * np.array([np.sin(th + w * tau) - np.sin(th), -np.cos(th + w * tau) + np.cos(th)])
    # people: largest speed among candidate fractions that keeps the predicted clearance along the arc
    for frac in (1.0, 0.7, 0.45, 0.25, 0.0):
        vv = v_des * frac; ok = True
        for (q, qv) in people:
            for tau in (0.3, 0.6, 0.9, 1.2, 1.5):
                rp = arc(vv, tau); qp = q + qv * tau; dd = np.linalg.norm(rp - qp)
                # keep 0.64 m centre distance; closer only when the gap opens, and never below 0.47 m
                if dd < RHO + R_P - 0.05 or (dd < RHO + R_P + 0.12 and dd < np.linalg.norm(p - q) + 0.02):
                    ok = False; break
            if not ok:
                break
        if ok:
            if frac < 1.0:
                blocked = frac == 0.0
            v_des = vv; break
    # unmapped laser obstacles in the corridor ahead (straight) and along the arc of the commanded curvature
    if len(pts) and v_des > 0:
        rel = pts - p; ahead = rel @ u; lat = rel @ np.array([-u[1], u[0]])
        m = (ahead > 0) & (ahead < 0.25 + v_des * 1.0 + 0.35) & (np.abs(lat) < 0.32)
        if m.any():
            free = float(ahead[m].min()) - 0.38                          # front bumper 0.25 m + 0.13 m margin
            v_lim = np.sqrt(2 * dmax * max(free, 0.0))
            if v_lim < v_des:
                v_des = v_lim; blocked = blocked or v_lim < 0.05
        for tau in (0.3, 0.6, 0.9, 1.2):
            rp = arc(v_des, tau)
            if (np.hypot(pts[:, 0] - rp[0], pts[:, 1] - rp[1]) < RHO + 0.06).any():
                v_des = min(v_des, max(0.0, (tau - 0.3) / 1.2) * v_des); blocked = blocked or v_des < 0.05
                break
    v = float(np.clip(v_des, v0 - dmax * dt, v0 + amax * dt)); v = max(v, 0.0)
    w = float(np.clip(2.0 * max(v, 0.25) * np.sin(alpha) / la, -1.5, 1.5))
    if not rotation_ok(pose, people, pts) and abs(w) > 0.3:        # do not swing the corners into a person
        w = float(np.clip(w, -0.3, 0.3))
    return v, w, blocked

def rotation_ok(pose, people, pts):
    """True if no tracked person and no unmapped laser point is within the radius swept by the base corners."""
    p = np.asarray(pose[:2])
    if any(np.linalg.norm(np.asarray(q) - p) < RHO + R_P + 0.08 for (q, _) in people):
        return False
    return not (len(pts) > 0 and bool((np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) < RHO + 0.12).any()))
