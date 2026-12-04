"""Picker state from the robot's own sensors: working in place (picking, repositioning along the face, visiting the
robot basket) or leaving for another stop (transit). Part of the proposed model; used by the hold-follow behaviour.

Data: recorded sessions (dataset_v2/sessions/<env>_<scen>_seed<seed>/). For every 0.1 s step the features are computed
from the laser track of the picker and from its latest 3D skeleton, exactly as they are available on line (past data
only); the label comes from the ground-truth work tag of the people model (never used as a feature).

Features
  laser  speed, mean speed (0.5 s), acceleration, displacement over 1 s and 2 s, radial velocity away from the robot,
         distance to the robot, longitudinal leg separation (mean and spread over 1 s: stepping), time since the picker
         became still
  camera body yaw relative to the direction to the robot and to the walking direction, body yaw rate (turning in
         place), trunk lean, hip height relative to the standing hip height, wrist height above the shoulders, wrist
         reach in front of the trunk, knee flexion; age of the skeleton (missing -> NaN, handled by the classifier)
  map    distance to the nearest pick face (picking happens in front of a face)
Labels   1 = transit (leaving for the next stop or the dispatch), 0 = work in place (pick, micro, visit, enrolment
         standing, dispatch standing). Onsets: first step of a transit segment that follows work in place.
    python picker_state.py features [sessions dir]   -> data/v2/picker_state_features.csv.gz
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, glob, json, math
import numpy as np, pandas as pd

ROOT = _PF + ""
KP = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
WORK_TAGS = {"pick", "micro", "visit", "enrol", "dispatch"}
LEAVE_D = 2.0              # a transit shorter than this is repositioning inside the hold region (label 0)
FEATURES = ["sp", "sp05", "acc", "disp1", "disp2", "radial", "d_robot", "leg_mean", "leg_std", "t_still",
            "yaw_robot", "yaw_vel", "yaw_rate", "lean", "hip_rel", "wrist_up", "reach", "knee", "sk_age", "d_face"]


def _faces(env):
    os.environ["PF_ENV"] = env
    sys.path.insert(0, f"{ROOT}/v2")
    import importlib, layout
    importlib.reload(layout)
    return [(np.array(f["a"]), np.array(f["b"])) for f in layout.FACES]


def _seg_dist(p, a, b):
    ab = b - a; t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def skeleton_features(P, sp_dir, to_robot, hip_ref):
    """P: (17, 3) world keypoints (NaN where missing)."""
    out = {}
    ls, rs, lh, rh = P[5], P[6], P[11], P[12]
    if np.isfinite(ls).all() and np.isfinite(rs).all():
        s = rs[:2] - ls[:2]; yaw = math.atan2(s[0], -s[1])            # body facing = normal of the left->right shoulder line
        out["yaw"] = yaw
        out["yaw_robot"] = abs(_wrap(yaw - to_robot))
        out["yaw_vel"] = abs(_wrap(yaw - sp_dir)) if sp_dir is not None else np.nan
        sh = 0.5 * (ls + rs)
        if np.isfinite(lh).all() and np.isfinite(rh).all():
            hp = 0.5 * (lh + rh); tr = sh - hp
            out["lean"] = math.degrees(math.atan2(np.hypot(tr[0], tr[1]), tr[2]))
            out["hip_z"] = hp[2]
            if hip_ref:
                out["hip_rel"] = hp[2] / hip_ref
            wr = [P[i] for i in (9, 10) if np.isfinite(P[i]).all()]
            if wr:
                out["wrist_up"] = max(w[2] for w in wr) - sh[2]
                f = np.array([math.cos(yaw), math.sin(yaw)])
                out["reach"] = max(float((w[:2] - hp[:2]) @ f) for w in wr)
        kn = []
        for h, k, a in ((11, 13, 15), (12, 14, 16)):
            if np.isfinite(P[[h, k, a]]).all():
                u, v = P[h] - P[k], P[a] - P[k]
                kn.append(math.degrees(math.acos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))
        if kn:
            out["knee"] = 180.0 - min(kn)                               # flexion (0 = straight)
    return out


class Extractor:
    """Incremental features of one person (the picker), identical on line (runner) and off line (recorded sessions)."""
    def __init__(self, faces):
        self.faces = faces; self.hist = []; self.yaw_hist = []; self.still_since = None; self.hip_ref = None

    def reset(self):
        self.hist = []; self.yaw_hist = []; self.still_since = None

    def update(self, t, p, v, leg_sep, robot_xy, skel=None):
        """p, v: track position and velocity; leg_sep: longitudinal leg separation; robot_xy: estimated robot position;
        skel: (t_skeleton, P (17, 3) world) of the latest skeleton of this person or None."""
        p = np.asarray(p, float); v = np.asarray(v, float); sp = float(np.hypot(*v))
        self.hist.append((t, p, sp, float(leg_sep))); self.hist = [h for h in self.hist if t - h[0] <= 2.05]
        def at(dt):
            c = [h for h in self.hist if t - h[0] >= dt - 0.051]
            return c[-1] if c else None
        h1, h2, h05 = at(1.0), at(2.0), at(0.5)
        to_r = p - np.asarray(robot_xy, float); dist = float(np.linalg.norm(to_r))
        radial = float(v @ (to_r / max(dist, 1e-3)))
        if sp < 0.2:
            self.still_since = t if self.still_since is None else self.still_since
        else:
            self.still_since = None
        recent = [h for h in self.hist if t - h[0] <= 1.0]
        f = dict(sp=sp, sp05=float(np.mean([h[2] for h in self.hist if t - h[0] <= 0.5])), acc=(sp - h05[2]) / 0.5 if h05 else np.nan,
                 disp1=float(np.linalg.norm(p - h1[1])) if h1 else np.nan, disp2=float(np.linalg.norm(p - h2[1])) if h2 else np.nan,
                 radial=radial, d_robot=dist, leg_mean=float(np.mean([h[3] for h in recent])), leg_std=float(np.std([h[3] for h in recent])),
                 t_still=(t - self.still_since) if self.still_since is not None else 0.0,
                 d_face=min(_seg_dist(p, a, c) for a, c in self.faces) if self.faces else np.nan)
        sf = {}
        if skel is not None and t - skel[0] <= 0.4:
            sf = skeleton_features(skel[1], math.atan2(v[1], v[0]) if sp > 0.3 else None, math.atan2(-to_r[1], -to_r[0]), self.hip_ref)
            if "hip_z" in sf and sp > 0.6:                                    # standing hip height learned while walking
                self.hip_ref = sf["hip_z"] if self.hip_ref is None else 0.98 * self.hip_ref + 0.02 * sf["hip_z"]
            f["sk_age"] = t - skel[0]
            if "yaw" in sf and (not self.yaw_hist or self.yaw_hist[-1][0] < skel[0]):
                self.yaw_hist.append((skel[0], sf["yaw"]))
        else:
            f["sk_age"] = np.nan
        self.yaw_hist = [y for y in self.yaw_hist if t - y[0] <= 1.0]
        yh = self.yaw_hist
        f["yaw_rate"] = abs(_wrap(yh[-1][1] - yh[0][1])) / max(yh[-1][0] - yh[0][0], 0.3) if len(yh) >= 2 else np.nan
        for kk in ("yaw_robot", "yaw_vel", "lean", "hip_rel", "wrist_up", "reach", "knee"):
            f[kk] = sf.get(kk, np.nan)
        return f


class Online:
    """On-line picker state: P(leaving) of the followed person from the trained classifier, smoothed (0.3 s)."""
    def __init__(self, faces, path=f"{ROOT}/data/v2/picker_state_model.joblib"):
        import joblib
        M = joblib.load(path); self.clf, self.cols = M["model"], M["features"]; self.threshold, self.t_conf = M["threshold"], M["t_conf"]
        self.X = Extractor(faces); self.p = None; self.track = None

    def update(self, t, track_id, p, v, leg_sep, robot_xy, skel=None):
        if track_id != self.track:                                         # another person (identity switch): restart
            self.X.reset(); self.p = None; self.track = track_id
        f = self.X.update(t, p, v, leg_sep, robot_xy, skel)
        q = float(self.clf.predict_proba(np.array([[f[c] for c in self.cols]], float))[0, 1])
        self.p = q if self.p is None else 0.7 * self.p + 0.3 * q
        return self.p


def session_features(d):
    spec = json.load(open(f"{d}/episode.json"))["spec"] if os.path.exists(f"{d}/episode.json") else {}
    env = os.path.basename(d).split("_")[0]
    faces = _faces(env)
    lt = pd.read_csv(f"{d}/laser_tracks.csv"); rs = pd.read_csv(f"{d}/robot_state.csv").drop_duplicates("t")
    gt = pd.read_csv(f"{d}/people_ground_truth.csv"); gt = gt[gt.person_id == 0].drop_duplicates("t").set_index("t")
    sk = pd.read_csv(f"{d}/skeletons.csv"); sk = sk[sk.label == 0]
    P_all = sk[[f"{k}_{a}" for k in KP for a in ("x", "y", "z")]].values.reshape(-1, 17, 3); t_sk = sk.t.values
    pk = lt[lt.label == 0].sort_values(["t", "hits"]).drop_duplicates("t", keep="last")    # picker's track (ground-truth association)
    pk = pk.set_index("t"); rob = rs.set_index("t")
    E = Extractor(faces); rows = []
    for t in pk.index.values:
        r = pk.loc[t]
        if t not in rob.index or t not in gt.index:
            continue
        b = rob.loc[t]; g = gt.loc[t]
        k = np.searchsorted(t_sk, t, side="right") - 1
        f = E.update(float(t), (r.x, r.y), (r.vx, r.vy), r.leg_separation, (b.x_est, b.y_est), (t_sk[k], P_all[k]) if k >= 0 else None)
        tag = str(g.tag)
        f.update(t=float(t), tag=tag, phase=str(g.phase), y=int(tag == "transit"), work=int(tag in WORK_TAGS),
                 rob_beh=str(b.behaviour), session=os.path.basename(d), env=env)
        rows.append(f)
    df = pd.DataFrame(rows)
    if len(df):
        # a transit is a "leave" only if it takes the picker at least LEAVE_D away (a step to a neighbouring stop inside the
        # hold region is repositioning, which the robot should not follow); displacement from the ground-truth path
        seg = (df.tag != df.tag.shift(1)).cumsum(); gxy = gt[["x", "y"]]
        disp = {}
        for sid, g in df.groupby(seg):
            if g.tag.iloc[0] == "transit":
                a, b = gxy.loc[g.t.iloc[0]].values, gxy.loc[g.t.iloc[-1]].values
                disp[sid] = float(np.hypot(*(b - a)))
        df["seg_disp"] = seg.map(disp).fillna(0.0).values
        df["y"] = ((df.tag == "transit") & (df.seg_disp >= LEAVE_D)).astype(int)
        prev = df.tag.shift(1).fillna("")
        df["onset"] = ((df.y == 1) & prev.isin(list(WORK_TAGS))).astype(int)
        # the picker's work-in-place clip and walking subject (for leave-clip-out / leave-subject-out evaluation)
        pp = spec.get("people", [{}])[0] if spec else {}
        df["pick_clip"] = pp.get("pick_clip", ""); df["subject"] = pp.get("subject", "")
        df["scen"] = os.path.basename(d).split("_")[1]
    return df


if __name__ == "__main__":
    if sys.argv[1] == "features":
        sd = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/dataset_v2/sessions"
        dirs = sorted(d for d in glob.glob(f"{sd}/*") if os.path.exists(f"{d}/result.json") and os.path.getsize(f"{d}/result.json") > 10)
        cache = f"{ROOT}/data/v2/ps_feat"; os.makedirs(cache, exist_ok=True)      # per-session cache (incremental)
        parts = []
        for d in dirs:
            c = f"{cache}/{os.path.basename(d)}.csv.gz"
            if not os.path.exists(c) or os.path.getmtime(c) < os.path.getmtime(f"{d}/result.json"):
                session_features(d).to_csv(c, index=False)
            parts.append(pd.read_csv(c))
        D = pd.concat(parts, ignore_index=True)
        out = f"{ROOT}/data/v2/picker_state_features.csv.gz"; D.to_csv(out, index=False)
        print(len(dirs), "sessions", len(D), "steps", "transit share", round(D.y.mean(), 3), "onsets", int(D.onset.sum()))
