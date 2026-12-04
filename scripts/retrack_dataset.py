"""Recompute the laser tracks and step-length estimates of every dataset session from the recorded raw scans with the
current perception (perception.py): leg detection, track-guided leg pairing and global nearest-neighbour tracking.
The identity of every track is labelled with the nearest person of the ground truth within 0.6 m (as online).

    python retrack_dataset.py            # overwrites laser_tracks.csv and step_estimates.csv of every session
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import glob, math, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
import perception as PC

SESS = _PF + "/dataset/sessions"
DT = 0.1

def retrack(sdir):
    Z = np.load(f"{sdir}/laser_scans.npz"); ts = Z["t"]; R = Z["ranges"].astype(float)
    amin, ainc = float(Z["angle_min"]), float(Z["angle_increment"])
    RS = pd.read_csv(f"{sdir}/robot_state.csv"); RS["t"] = RS.t.round(2); RS = RS.drop_duplicates("t").set_index("t")
    GT = pd.read_csv(f"{sdir}/people_ground_truth.csv")
    gt_by_t = {round(t, 2): g for t, g in GT.groupby("t")}
    PC.Track._next = 0; tracker = PC.Tracker(); rows, steps = [], []
    for k, t in enumerate(ts):
        t = round(float(t), 2)
        if t not in RS.index:
            continue
        r = RS.loc[t]; pose_est = np.array([r.x_est, r.y_est, r.yaw_est]); pose_true = np.array([r.x, r.y, r.yaw])
        pts = PC.scan_points(R[k], amin, ainc)
        guide = [tr.pos + tr.vel * DT for tr in tracker.tracks if tr.hits >= 3 and t - tr.t_seen < 0.5]
        tracker.step(PC.detect_people(pts, pose_est, guide), t, DT)
        g = gt_by_t.get(t)
        dth = pose_true[2] - pose_est[2]; c, s = math.cos(dth), math.sin(dth)
        for tr in tracker.tracks:
            lab = -1
            if g is not None:
                rel = tr.pos - pose_est[:2]; pt = pose_true[:2] + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
                d = np.where(g.left_hall.values == 1, 99.0, np.hypot(g.x.values - pt[0], g.y.values - pt[1]))
                i = int(np.argmin(d)); lab = int(g.person_id.values[i]) if d[i] < 0.6 else -1
            rows.append([t, tr.id, lab, *np.round(tr.x, 4), round(tr.gait[-1][1], 4), tr.hits])
            if tr.steps and abs(tr.steps[-1][0] - t) < 1e-6:
                steps.append([t, tr.id, lab, round(tr.steps[-1][1], 4)])
    pd.DataFrame(rows, columns=["t", "track_id", "label", "x", "y", "vx", "vy", "leg_separation", "hits"]).to_csv(f"{sdir}/laser_tracks.csv", index=False)
    pd.DataFrame(steps, columns=["t", "track_id", "label", "step_length"]).to_csv(f"{sdir}/step_estimates.csv", index=False)
    T = pd.DataFrame(rows, columns=["t", "id", "label", "x", "y", "vx", "vy", "s", "hits"]); T = T[T.hits >= 3]
    return os.path.basename(sdir), len(T), round(float((T.label == -1).mean()), 3), T.id.nunique(), len(steps)

if __name__ == "__main__":
    dirs = sorted(glob.glob(f"{SESS}/S*_seed*")) if len(sys.argv) < 2 else sys.argv[1:]
    with Pool(2) as p:
        for r in p.imap_unordered(retrack, dirs):
            print(*r, flush=True)
