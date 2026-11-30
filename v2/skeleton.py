"""Camera body model of every tracked person: YOLO11-pose keypoints of the RGB image, lifted to 3D with the registered
depth image and transformed into the world frame with the robot pose and the pan-tilt angles, associated with the
laser tracks; and the skeleton gait features computed from the 3D keypoint sequences.

Skeleton gait features (window of steady walking, keypoints in the world frame, walking direction from the track):
  cadence     steps per minute, dominant frequency of the fore-aft ankle separation (0.6-1.3 Hz stride frequency)
  arm_swing   fore-aft amplitude of the wrists relative to the pelvis, normalised by the body height
  bob         vertical amplitude of the shoulder centre, normalised by the body height
  sway        lateral amplitude of the pelvis relative to the smoothed path, normalised by the body height
  lean        forward inclination of the trunk (pelvis -> shoulder centre), degrees
"""
import math, numpy as np
from scipy.optimize import linear_sum_assignment
import perception as PC

SK_FEATURES = ["cadence", "step_len", "arm_swing", "bob", "sway", "lean", "height", "shoulder_w", "leg_len"]

def pixel_to_world(u, v, z, pose, pan, tilt):
    """Inverse of perception.project: pixel (u, v) with depth z along the optical axis -> world (x, y, height)."""
    xc = z; yp = (PC.CX - u) * xc / PC.FX; zc = (PC.CY - v) * xc / PC.FX
    ct, st = math.cos(tilt), math.sin(tilt)
    xp = ct * xc + st * zc; dz = -st * xc + ct * zc
    cp, sp = math.cos(pan), math.sin(pan)
    dx = cp * xp - sp * yp; dy = sp * xp + cp * yp
    c = PC.cam_center_robot(pan); pr = np.array([c[0] + dx, c[1] + dy])
    cy, sy = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + cy * pr[0] - sy * pr[1], pose[1] + sy * pr[0] + cy * pr[1], c[2] + dz])

def lift_world(kp, depth, pose, pan, tilt, min_conf=0.5, win=2, tol=0.45):
    """17 x 3 world keypoints (NaN where invisible or without valid depth).
    Depth of a keypoint: median of the depth window values that lie within `tol` of the body depth (median depth of
    the torso keypoints). Keypoints on the silhouette border (wrists, ankles, head) otherwise take the depth of the
    background or of a shelf behind the person, which produces outliers of several metres in the world frame."""
    h, w = depth.shape; P = np.full((17, 3), np.nan); win_d = [None] * 17
    for j, (u, v, c) in enumerate(kp):
        if c < min_conf:
            continue
        ui, vi = int(round(u)), int(round(v))
        if not (win <= ui < w - win and win <= vi < h - win):
            continue
        d = depth[vi - win:vi + win + 1, ui - win:ui + win + 1].ravel(); d = d[np.isfinite(d) & (d > 0.2) & (d < 9)]
        if len(d) >= 3:
            win_d[j] = d
    torso = [float(np.median(win_d[j])) for j in (5, 6, 11, 12) if win_d[j] is not None]
    allm = [float(np.median(d)) for d in win_d if d is not None]
    if not allm:
        return P
    ref = float(np.median(torso)) if torso else float(np.median(allm))
    for j, (u, v, c) in enumerate(kp):
        d = win_d[j]
        if d is None:
            continue
        d = d[np.abs(d - ref) < tol]
        if len(d) < 3:
            continue
        P[j] = pixel_to_world(u, v, float(np.median(d)), pose, pan, tilt)
    return P

def body_ground(P):
    """Ground position of a lifted skeleton: pelvis (hips), else shoulders, else ankles."""
    for idx in ((11, 12), (5, 6), (15, 16)):
        q = P[list(idx), :2]; q = q[np.isfinite(q).all(1)]
        if len(q):
            return q.mean(0)
    return None

def associate(dets, depth, pose, pan, tilt, tracks, gate=0.6, unmatched=None):
    """Match pose detections with laser tracks by the ground position. Returns [(track, P_world, det)]; the lifted
    skeletons of detections without a track are appended to `unmatched` as (P_world, ground position)."""
    S = []
    for d in dets:
        P = lift_world(d["kp"], depth, pose, pan, tilt); g = body_ground(P)
        if g is not None:
            S.append((d, P, g))
    T = [tr for tr in tracks if tr.hits >= 3]
    if not S:
        return []
    if not T:
        if unmatched is not None:
            unmatched.extend((P, g) for (_, P, g) in S)
        return []
    C = np.array([[np.linalg.norm(g - tr.pos) for tr in T] for (_, _, g) in S])
    r, c = linear_sum_assignment(C)
    out = [(T[j], S[i][1], S[i][0]) for i, j in zip(r, c) if C[i, j] < gate]
    if unmatched is not None:
        used = {i for i, j in zip(r, c) if C[i, j] < gate}
        unmatched.extend((S[i][1], S[i][2]) for i in range(len(S)) if i not in used)
    return out

def body_disc(P, margin=0.10):
    """Disc (centre, radius) covering the floor projection of the torso and leg keypoints of a lifted skeleton."""
    q = P[[5, 6, 11, 12, 13, 14, 15, 16], :2]; q = q[np.isfinite(q).all(1)]
    if len(q) < 2:
        return None
    c = 0.5 * (q.min(0) + q.max(0)); r = float(np.linalg.norm(q - c, axis=1).max()) + margin
    return c, r

SEGMENTS = [(5, 7), (6, 8), (7, 9), (8, 10), (11, 13), (12, 14), (13, 15), (14, 16), (5, 6), (11, 12), (5, 11), (6, 12)]

def clean_sequence(P, tol=0.3):
    """Limb-length consistency: a keypoint whose segment to its parent deviates more than `tol` (relative) from the
    median length of that segment over the window is removed (depth errors at the silhouette border, swapped
    left/right keypoints). P: (n, 17, 3) world keypoints; returns a cleaned copy."""
    P = P.copy()
    for a, b in SEGMENTS:
        d = np.linalg.norm(P[:, a] - P[:, b], axis=1); ok = np.isfinite(d)
        if ok.sum() < 5:
            continue
        m = np.median(d[ok]); bad = ok & (np.abs(d - m) > tol * m)
        P[bad, b] = np.nan                                            # distal joint of the inconsistent segment
    return P

def hampel(x, k=3.0):
    """Replace outliers (beyond median +- k * 1.4826 MAD) by NaN."""
    x = np.asarray(x, float).copy(); ok = np.isfinite(x)
    if ok.sum() < 5:
        return x
    med = np.median(x[ok]); mad = 1.4826 * np.median(np.abs(x[ok] - med)) + 1e-6
    x[ok & (np.abs(x - med) > k * mad)] = np.nan
    return x

def _periodogram(t, x, freqs):
    ok = np.isfinite(x)
    if ok.sum() < 8:
        return None
    tt, xx = t[ok], x[ok] - np.mean(x[ok])
    p = np.array([abs(np.sum(xx * np.exp(-2j * np.pi * f * tt))) ** 2 for f in freqs])
    return p / (p.sum() + 1e-12)

def features(seq, min_n=12, min_span=3.0):
    """Skeleton gait signature of one walking window (seq: list of (t, P_world 17x3, track velocity 2)).
      cadence      steps/min: stride frequency from the combined spectra of the fore-aft and vertical ankle
                   separation and the lateral pelvis sway, and the step frequency of the vertical shoulder bob
      step_len     step length / body height (track speed / step frequency)
      arm_swing    fore-aft wrist amplitude relative to the pelvis / body height
      bob          vertical amplitude of the shoulder centre / body height
      sway         lateral amplitude of the pelvis around the smoothed path / body height
      lean         forward trunk inclination (deg)
      height       body height (m, head to ankles + 0.08 m)
      shoulder_w   shoulder width / body height
      leg_len      hip-ankle length / body height"""
    if len(seq) < min_n or seq[-1][0] - seq[0][0] < min_span:
        return None
    t = np.array([q[0] for q in seq]); P = clean_sequence(np.array([q[1] for q in seq])); V = np.array([q[2] for q in seq])
    v = V.mean(0); sp = float(np.linalg.norm(v))
    if sp < 0.5 or np.mean(np.linalg.norm(V, axis=1)) < 0.5:
        return None
    e = v / sp; n = np.array([-e[1], e[0]])
    pel = np.nanmean(P[:, [11, 12], :], axis=1); sh = np.nanmean(P[:, [5, 6], :], axis=1)
    head = hampel(np.nanmax(P[:, [0, 1, 2, 3, 4], 2], axis=1)) if np.isfinite(P[:, :5, 2]).any() else np.full(len(t), np.nan)
    foot = np.nanmin(P[:, [15, 16], 2], axis=1)
    hgt = float(np.nanmedian(head - np.where(np.isfinite(foot), foot, 0.0)) + 0.08) if np.isfinite(head).sum() > 3 else np.nan
    if not np.isfinite(hgt) or not 1.3 < hgt < 2.2:
        hgt = np.nan
    H = hgt if np.isfinite(hgt) else 1.7
    out = {}
    fr = np.linspace(0.6, 1.3, 71)                                   # stride frequency range (Hz)
    sig_stride = [hampel((P[:, 15, :2] - P[:, 16, :2]) @ e), hampel(P[:, 15, 2] - P[:, 16, 2]), hampel(pel[:, :2] @ n)]
    spec = [_periodogram(t, x, fr) for x in sig_stride]
    bob = hampel(sh[:, 2]); sb = _periodogram(t, bob, 2 * fr)
    S = [p for p in spec if p is not None] + ([sb] if sb is not None else [])
    if S:
        f = float(fr[int(np.argmax(np.sum(S, axis=0)))]); out["cadence"] = 120.0 * f
        out["step_len"] = sp / (2.0 * f) / H
    ws = []
    for j in (9, 10):
        a = hampel((P[:, j, :2] - pel[:, :2]) @ e); a = a[np.isfinite(a)]
        if len(a) >= min_n // 2:
            ws.append(np.percentile(a, 90) - np.percentile(a, 10))
    if ws:
        out["arm_swing"] = float(np.mean(ws) / H)
    ok = np.isfinite(bob)
    if ok.sum() >= min_n:
        zz = bob[ok] - np.polyval(np.polyfit(t[ok], bob[ok], 1), t[ok]); out["bob"] = float(2.0 * np.std(zz) / H)
    lat = hampel(pel[:, :2] @ n); ok = np.isfinite(lat)
    if ok.sum() >= min_n:
        ll = lat[ok] - np.polyval(np.polyfit(t[ok], lat[ok], 1), t[ok]); out["sway"] = float(2.0 * np.std(ll) / H)
    tr = sh - pel; okt = np.isfinite(tr).all(1)
    if okt.sum() >= min_n:
        out["lean"] = float(np.degrees(np.arctan2(np.median(tr[okt, :2] @ e), np.median(tr[okt, 2]))))
    if np.isfinite(hgt):
        out["height"] = hgt
        sw = np.linalg.norm(P[:, 5] - P[:, 6], axis=1); sw = sw[np.isfinite(sw)]
        if len(sw) >= min_n // 2:
            out["shoulder_w"] = float(np.median(sw) / H)
        lg = np.concatenate([np.linalg.norm(P[:, 11] - P[:, 15], axis=1), np.linalg.norm(P[:, 12] - P[:, 16], axis=1)]); lg = lg[np.isfinite(lg)]
        if len(lg) >= min_n // 2:
            out["leg_len"] = float(np.median(lg) / H)
    return out or None
