"""Perception on the robot: people detection from the 2D laser scanner (leg pairs), multi-target Kalman tracking,
gait (step length and cadence) from the oscillation of the leg separation, online motion-signature features of
every track, and body height / clothing colour from the RGB-D camera on the pan-tilt head.

All camera measurements are taken in the robot frame using the measured pan and tilt angles of the head, so they
are valid for any head orientation."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import math, numpy as np
from scipy.optimize import linear_sum_assignment
import layout as L

LIDAR_X = 0.19                       # laser scanner position on the base (m, robot frame)
STATIC_R = 0.10                      # leg candidates closer than this to the learned static map are rack uprights or fixtures
STEP_EXP = 0.4                       # step length ~ speed^0.4: estimates are normalised to 1 m/s
PAN_X, CAM_Z, CAM_OFF = 0.20, 1.135, 0.01   # pan axis x, optical centre height, optical centre offset from the pan axis
IMG_W, IMG_H, HFOV = 640, 480, 1.5184
FX = (IMG_W / 2) / math.tan(HFOV / 2); CX, CY = IMG_W / 2, IMG_H / 2
VFOV = 2 * math.atan(CY / FX)
_MAPR = [r for r, _ in L.rects_static()]
_MAPA = np.array(_MAPR)

def in_static(p, infl=0.05):
    for (x0, x1, y0, y1) in _MAPR:
        if x0 - infl <= p[0] <= x1 + infl and y0 - infl <= p[1] <= y1 + infl:
            return True
    return False

def in_static_many(P, infl=0.05):
    """Boolean mask: which of the points P (N x 2, world) lie inside an inflated static map rectangle."""
    if len(P) == 0:
        return np.zeros(0, bool)
    x, y = P[:, :1], P[:, 1:2]
    m = (x >= _MAPA[:, 0] - infl) & (x <= _MAPA[:, 1] + infl) & (y >= _MAPA[:, 2] - infl) & (y <= _MAPA[:, 3] + infl)
    return m.any(1)

# learned occupancy grid of the static environment at the scan height (build_static_map.py), dilated by STATIC_R
try:
    _SM = np.load(f"{_PF}/data/v2/static_map_{L.ENV}.npz")
    _SM_X0, _SM_Y0, _SM_RES = float(_SM["x0"]), float(_SM["y0"]), float(_SM["res"])
    _k = int(round(STATIC_R / _SM_RES)); _occ = _SM["occ"].copy(); _SM_OCC = _occ.copy()
    for dx in range(-_k, _k + 1):
        for dy in range(-_k, _k + 1):
            if dx * dx + dy * dy <= _k * _k:
                _SM_OCC |= np.roll(np.roll(_occ, dx, 0), dy, 1)
except FileNotFoundError:
    _SM_OCC = None

def in_learned_map(p):
    if _SM_OCC is None:
        return False
    i = int((p[0] - _SM_X0) / _SM_RES); j = int((p[1] - _SM_Y0) / _SM_RES)
    return 0 <= i < _SM_OCC.shape[0] and 0 <= j < _SM_OCC.shape[1] and bool(_SM_OCC[i, j])

def scan_points(ranges, amin, ainc):
    r = np.asarray(ranges, float); a = amin + ainc * np.arange(len(r))
    ok = np.isfinite(r) & (r > 0.13) & (r < 7.9)
    P = np.stack([LIDAR_X + r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1)
    return P[~((np.abs(P[:, 0]) < 0.30) & (np.abs(P[:, 1]) < 0.25))]          # self-hits on the robot body

def to_world(pts, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * pts[:, 0] - s * pts[:, 1], pose[1] + s * pts[:, 0] + c * pts[:, 1]], 1)

def to_robot(pw, pose):
    dx, dy = pw[0] - pose[0], pw[1] - pose[1]; c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy])

# ------------------------------------------------------------------ laser: legs and people
def detect_people(pts_r, pose_est, guide=None):
    """Leg segments 3-32 cm wide; legs on the static map (rectangles and the learned occupancy grid of rack uprights,
    walls and fixtures) are removed. Legs near the predicted position of a confirmed track (guide) are paired first; the remaining legs closer
    than 0.55 m form one person. Returns [(centre_world, [leg centres world])]."""
    if len(pts_r) < 2:
        return []
    ang = np.arctan2(pts_r[:, 1], pts_r[:, 0] - LIDAR_X); order = np.argsort(ang); P = pts_r[order]
    gaps = np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.08
    cuts = np.r_[0, np.nonzero(gaps)[0] + 1, len(P)]
    legs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        Cl = P[a:b]
        if len(Cl) < 2:
            continue
        ext = np.linalg.norm(Cl[0] - Cl[-1])
        if not (0.03 <= ext <= 0.32):
            continue
        m = Cl.mean(0); rng = np.linalg.norm(m - [LIDAR_X, 0])
        cw = to_world((m + (m - [LIDAR_X, 0]) / max(rng, 1e-6) * 0.045)[None], pose_est)[0]
        if in_static(cw, 0.10) or in_learned_map(cw):
            continue
        legs.append((cw, ext))
    used = [False] * len(legs); out = []
    # track-guided pairing: the two legs closest to the predicted position of a confirmed track form that person
    # (prevents pairing legs of two people who pass each other)
    if guide is not None and len(guide) and legs:
        L = np.array([l[0] for l in legs]); G = np.asarray(guide, float)
        D = np.linalg.norm(G[:, None, :] - L[None, :, :], axis=2)
        for g in np.argsort(D.min(1)):
            idx = [i for i in np.argsort(D[g]) if not used[i] and D[g, i] < 0.45][:2]
            if len(idx) == 2 and np.linalg.norm(L[idx[0]] - L[idx[1]]) < 0.75:
                i, j = idx; used[i] = used[j] = True; out.append(((L[i] + L[j]) / 2, [L[i], L[j]]))
    pairs = sorted([(np.linalg.norm(legs[i][0] - legs[j][0]), i, j) for i in range(len(legs)) for j in range(i + 1, len(legs))])
    for d, i, j in pairs:
        if d > 0.55 or used[i] or used[j]:
            continue
        used[i] = used[j] = True; out.append(((legs[i][0] + legs[j][0]) / 2, [legs[i][0], legs[j][0]]))
    for i, (c, ext) in enumerate(legs):
        if not used[i]:
            out.append((c, [c]))
    return out

class Track:
    _next = 0
    def __init__(self, z, legs, t):
        self.id = Track._next; Track._next += 1
        self.x = np.array([z[0], z[1], 0.0, 0.0]); self.P = np.diag([0.05, 0.05, 0.5, 0.5])
        self.t_seen = t; self.t0 = t; self.hits = 1
        self.gait = []            # (t, |longitudinal leg separation|, speed)
        self.hist = []            # (t, x, y, vx, vy) filtered state history
        self.h_obs = []           # body height measurements (t, h)
        self.app_obs = []         # clothing colour descriptors (t, feature vector)
        self.steps = []           # step length estimates (t, l)
        self._legs(legs, t)
    def predict(self, dt, qa=0.8):
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x; self.P = F @ self.P @ F.T + G @ G.T * qa ** 2
    def update(self, z, legs, t, r=0.06):
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + np.eye(2) * r ** 2; K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x); self.P = (np.eye(4) - K @ H) @ self.P
        self.t_seen = t; self.hits += 1; self._legs(legs, t)
    def _legs(self, legs, t):
        v = self.x[2:]; sp = float(np.linalg.norm(v)); u = v / sp if sp > 1e-3 else np.zeros(2)
        s = abs(float((legs[0] - legs[1]) @ u)) if len(legs) == 2 else 0.0
        self.gait.append((t, s, sp)); self.gait = self.gait[-80:]
    def log_state(self, t, iso=1.0):
        self.hist.append((t, *self.x, iso)); self.hist = self.hist[-400:]
    @property
    def pos(self): return self.x[:2]
    @property
    def vel(self): return self.x[2:]
    @property
    def speed(self): return float(np.linalg.norm(self.x[2:]))

def step_length(gait, t_now, win=4.0):
    """Step length from the laser: the longitudinal leg separation |s(t)| oscillates at the step frequency;
    spectral peak f (1-3.2 Hz) and mean speed v give l = v / f. None if the window is not a steady walk."""
    g = [x for x in gait if x[0] >= t_now - win]
    if len(g) < 26:
        return None
    t = np.array([x[0] for x in g]); s = np.array([x[1] for x in g]); v = np.array([x[2] for x in g])
    if v.mean() < 0.45 or (v < 0.25).mean() > 0.1 or v.std() > 0.25 * v.mean() or (s > 0.05).mean() < 0.3:
        return None
    ti = np.arange(t[0], t[-1], 0.1); si = np.interp(ti, t, s); si = si - si.mean()
    if len(si) < 28:
        return None
    nfft = 512; spec = np.abs(np.fft.rfft(si * np.hanning(len(si)), nfft)); f = np.fft.rfftfreq(nfft, 0.1)
    band = (f >= 1.0) & (f <= 3.2)
    k = int(np.argmax(np.where(band, spec, 0))); fs = f[k]
    if spec[k] < 2.0 * np.median(spec[band]):
        return None
    return float(v.mean() / fs), float(v.mean())

class Tracker:
    def __init__(self, gate=0.55):
        self.tracks = []; self.gate = gate
    def step(self, dets, t, dt):
        for tr in self.tracks:
            tr.predict(dt)
        used = set(); ta = set()
        if self.tracks and dets:
            # global nearest-neighbour association (Hungarian method); the gate widens for tracks that coast
            C = np.full((len(self.tracks), len(dets)), 1e3)
            for i, tr in enumerate(self.tracks):
                g = self.gate + 0.25 * min(1.0, max(0.0, t - tr.t_seen - dt))
                for j, d in enumerate(dets):
                    dd = float(np.linalg.norm(tr.pos - d[0]))
                    if dd < g:
                        C[i, j] = dd
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e3:
                    self.tracks[i].update(dets[j][0], dets[j][1], t); ta.add(i); used.add(j)
        conf = [self.tracks[i].pos for i in ta if self.tracks[i].hits >= 3]
        for j, d in enumerate(dets):
            if j in used:
                continue
            # a single leg-like segment never starts a new track: it is the other leg of a tracked person or a post,
            # a cart castor or a table leg (people are initialised from leg pairs)
            if len(d[1]) == 1:
                continue
            self.tracks.append(Track(d[0], d[1], t))
        self.tracks = [tr for tr in self.tracks if t - tr.t_seen < 2.0]
        for tr in self.tracks:
            iso = float(all(np.linalg.norm(o.pos - tr.pos) > 1.5 for o in self.tracks if o is not tr and o.hits >= 3))
            tr.log_state(t, iso)
            if tr.hits >= 30 and len(tr.gait) >= 30 and int(round(t * 10)) % 5 == 0:
                l = step_length(tr.gait, t)
                if l is not None:                  # step length normalised to a walking speed of 1 m/s
                    tr.steps.append((t, l[0] / max(l[1], 0.3) ** STEP_EXP)); tr.steps = tr.steps[-60:]
    def get(self, tid):
        for tr in self.tracks:
            if tr.id == tid:
                return tr
        return None

# ------------------------------------------------------------------ motion signature of a track
FEATURES = ["v_cruise", "step", "acc", "dec", "v_std"]

def motion_features(tr, t_now, win=40.0, t_from=None):
    """Motion-signature features of a track from its filtered history (last `win` s):
      v_cruise  median speed while walking steadily (speed > 0.45 m/s and |dv/dt| < 0.3 m/s^2)
      step      median laser step length during steady walking
      acc       mean acceleration while speeding up from 0.15 to 0.55 m/s (start-up events)
      dec       mean deceleration while slowing down from 0.55 to 0.15 m/s (stop events)
      v_std     standard deviation of the detrended steady walking speed
    Each entry is (value, number of supporting samples) or None."""
    t_lo = t_now - win if t_from is None else max(t_now - win, t_from)
    H = [h for h in tr.hist if h[0] >= t_lo]
    out = {k: None for k in FEATURES}
    if len(H) < 15:
        return out
    a = np.array(H); t = a[:, 0]; sp = np.hypot(a[:, 3], a[:, 4])
    dsp = np.gradient(sp, t) if len(t) > 2 and np.all(np.diff(t) > 0) else np.zeros_like(sp)
    steady = (sp > 0.45) & (np.abs(dsp) < 0.3)
    # free-walking speed: displacement over 2 s (averages out the gait oscillation of the leg-pair centre) on
    # straight (displacement / path length >= 0.95), unobstructed (no other person within 1.5 m) walking; median
    B = 2.0
    jj = np.minimum(np.searchsorted(t, t - B), len(t) - 1)
    okj = (jj < np.arange(len(t))) & (t - t[jj] > B - 0.2)
    gapc = np.r_[0, np.cumsum(np.diff(t) > 0.35)]
    okj &= gapc == gapc[jj]
    disp = np.hypot(a[:, 1] - a[jj, 1], a[:, 2] - a[jj, 2])
    cs = np.r_[0, np.cumsum(np.hypot(np.diff(a[:, 1]), np.diff(a[:, 2])))]
    straight = disp / np.maximum(cs - cs[jj], 1e-6)
    iso = a[:, 5] if a.shape[1] > 5 else np.ones(len(t))
    ciso = np.r_[0, np.cumsum(iso < 0.5)]
    free = (ciso[np.arange(len(t)) + 1] - ciso[jj]) == 0                      # isolated over the whole baseline
    vd = np.where(okj, disp / np.maximum(t - t[jj], 1e-3), np.nan)
    walk = np.isfinite(vd) & (vd > 0.35) & (straight >= 0.95) & free
    if walk.sum() >= 5:
        out["v_cruise"] = (float(np.median(vd[walk])), int(walk.sum()))
    if steady.sum() >= 10:
        idx = np.nonzero(steady)[0]
        if len(idx) >= 20:
            seg = sp[idx]; k = np.convolve(seg, np.ones(15) / 15, mode="same")
            out["v_std"] = (float(np.std((seg - k)[7:-7])) if len(seg) > 20 else float(np.std(seg - seg.mean())), int(len(idx)))
    st = [l for (ts, l) in tr.steps if ts >= t_lo]
    if len(st) >= 2:
        out["step"] = (float(np.median(st)), len(st))
    accs, decs = [], []
    # crossing events of the speed profile
    lo, hi = 0.15, 0.55
    i = 0; n = len(sp); gap = np.r_[np.diff(t) > 0.35, True]        # breaks of the history (track changes, misses)
    while i < n - 1:
        if gap[i]:
            i += 1; continue
        if sp[i] < lo <= sp[i + 1]:                                    # start-up: find the crossing of hi
            j = i + 1
            while j < n and lo <= sp[j] < hi and not gap[j - 1]:
                j += 1
            if j < n and sp[j] >= hi and not gap[j - 1] and t[j] - t[i] > 0.15:
                accs.append((hi - lo) / (t[j] - t[i])); i = j; continue
        if sp[i] > hi >= sp[i + 1]:                                    # stop: find the crossing of lo
            j = i + 1
            while j < n and lo < sp[j] <= hi and not gap[j - 1]:
                j += 1
            if j < n and sp[j] <= lo and not gap[j - 1] and t[j] - t[i] > 0.15:
                decs.append((hi - lo) / (t[j] - t[i])); i = j; continue
        i += 1
    if accs:
        out["acc"] = (float(np.median(accs)), len(accs))
    if decs:
        out["dec"] = (float(np.median(decs)), len(decs))
    return out

# ------------------------------------------------------------------ camera on the pan-tilt head
def cam_center_robot(pan):
    return np.array([PAN_X + CAM_OFF * math.cos(pan), CAM_OFF * math.sin(pan), CAM_Z])

def project(pw, z, pose, pan, tilt):
    """World point (pw xy, height z) -> (u, v, depth along the optical axis) or None if outside the image."""
    pr = to_robot(pw, pose); c = cam_center_robot(pan)
    d = np.array([pr[0] - c[0], pr[1] - c[1], z - c[2]])
    cp, sp_ = math.cos(pan), math.sin(pan)
    xp, yp = cp * d[0] + sp_ * d[1], -sp_ * d[0] + cp * d[1]          # into the pan frame
    ct, st = math.cos(tilt), math.sin(tilt)
    xc, zc = ct * xp - st * d[2], st * xp + ct * d[2]                 # into the camera frame (tilt about y)
    if xc < 0.2:
        return None
    u = CX - FX * yp / xc; v = CY - FX * zc / xc
    if not (0 <= u < IMG_W and 0 <= v < IMG_H):
        return None
    return float(u), float(v), float(xc)

def in_view(pw, pose, pan, tilt, z=1.0, margin=20):
    pr = project(pw, z, pose, pan, tilt)
    return pr is not None and margin <= pr[0] < IMG_W - margin

def backproject(depth, rgb, pose, pan, tilt, step=3):
    """Depth image -> coloured 3D points in the world frame (x, y, z, r, g, b) and their pixel rows."""
    D = depth[::step, ::step]; C = rgb[::step, ::step]
    vv, uu = np.mgrid[0:IMG_H:step, 0:IMG_W:step]
    ok = np.isfinite(D) & (D > 0.25) & (D < 7.5)
    Z = D[ok]; u = uu[ok]; v = vv[ok]; col = C[ok]
    xc = Z; yc = -(u - CX) * Z / FX; zc = -(v - CY) * Z / FX
    ct, st = math.cos(tilt), math.sin(tilt)
    xp = ct * xc + st * zc; zp = -st * xc + ct * zc
    cp, sp_ = math.cos(pan), math.sin(pan)
    c = cam_center_robot(pan)
    xr = c[0] + cp * xp - sp_ * yc; yr = c[1] + sp_ * xp + cp * yc; zr = c[2] + zp
    keep = ~((np.abs(xr) < 0.32) & (np.abs(yr) < 0.26))                 # the robot's own body
    xr, yr, zr, col, v = xr[keep], yr[keep], zr[keep], col[keep], v[keep]
    cw, sw = math.cos(pose[2]), math.sin(pose[2])
    xw = pose[0] + cw * xr - sw * yr; yw = pose[1] + sw * xr + cw * yr
    return np.c_[xw, yw, zr], col, v

def body_measure(P, col, vrow, center, radius=0.26):
    """Points of one person: inside a vertical cylinder around the laser track, not part of the static map.
    Returns (height or None, clothing descriptor or None, number of points)."""
    d = np.hypot(P[:, 0] - center[0], P[:, 1] - center[1])
    m = (d < radius) & (P[:, 2] > 0.05) & (P[:, 2] < 2.3)
    if m.sum() < 40:
        return None, None, int(m.sum())
    Q = P[m]; Cc = col[m]; vr = vrow[m]
    Q_static = in_static_many(Q[:, :2], 0.03)
    Q, Cc, vr = Q[~Q_static], Cc[~Q_static], vr[~Q_static]
    if len(Q) < 40:
        return None, None, len(Q)
    top = float(np.percentile(Q[:, 2], 99))
    head_cut = (vr <= 4).mean() > 0.01 or vr.min() <= 3                # head touches the upper image border
    h = None
    if not head_cut and (Q[:, 2] > top - 0.25).sum() >= 6 and 1.35 <= top + 0.01 <= 2.10:
        h = top + 0.01
    href = h if h is not None else 1.75
    torso = (Q[:, 2] > 0.55 * href) & (Q[:, 2] < 0.78 * href)
    legs = (Q[:, 2] > 0.12 * href) & (Q[:, 2] < 0.45 * href)
    app = None
    if torso.sum() >= 15 and legs.sum() >= 15:
        app = np.r_[_hsv_hist(Cc[torso]), _hsv_hist(Cc[legs]), Cc[torso].mean(0) / 255.0, Cc[legs].mean(0) / 255.0]
    return h, app, len(Q)

def _hsv_hist(px):
    px = px.astype(float) / 255.0
    mx, mn = px.max(1), px.min(1); v = mx; s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]; dd = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, (g - b) / dd % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) / 6.0
    hh = np.histogram(h, 6, (0, 1), weights=s)[0]; hh = hh / max(hh.sum(), 1e-6)
    return np.r_[hh, np.histogram(s, 3, (0, 1))[0] / len(px), np.histogram(v, 3, (0, 1))[0] / len(px)]

def gaze_angles(pw, pose, z_aim=1.0):
    """Pan and tilt that point the optical axis at the world point (pw, z_aim)."""
    pr = to_robot(pw, pose); dx, dy = pr[0] - PAN_X, pr[1]
    pan = math.atan2(dy, dx); r = max(math.hypot(dx, dy) - CAM_OFF, 0.2)
    tilt = -math.atan2(z_aim - CAM_Z, r)                               # positive tilt looks down
    return pan, float(np.clip(tilt, -0.5236, 0.5236))
