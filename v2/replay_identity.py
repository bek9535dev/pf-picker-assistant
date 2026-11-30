"""Open-loop identity benchmark: every identification method is run on the same recorded sensor streams of the dataset
sessions (laser tracks, camera body measurements, 3D skeletons, step estimates, robot pose), so that all methods see
exactly the same observations. The recording robot followed the true picker (ground-truth identity), so identity errors
of a method do not change what is observed; closed-loop effects are measured separately in Gazebo.

Metrics after the enrolment (t > 30 s), a partition of the episode time (picker_tracked: time the picker has a laser track):
  correct    the method's target track is the picker's track (identity state TRACK)
  wrong      the target track is another person (wrong-following time, the critical error)
  uncertain  identity AMBIG (the robot holds and looks at the candidates)
  lost       no target although the picker is tracked
  wrong_switches   number of transitions into a wrong target
    PF_ENV=E1 python replay_identity.py <methods,...> [sessions dir] -> results_v2/replay_identity_E1.csv
"""
import sys, os, glob, json, math, types
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/pf_sensors/v2")

ROOT = "/home/claude/pf_sensors"
KP = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
METHODS = {"PROPOSED": ("fusion", True, True), "NO_SKEL": ("fusion", True, False), "NO_MOTION": ("fusion", False, True),
           "APP_REID": ("appearance", False, False), "BOOST": ("boost", False, False), "POS_GATE": ("position", False, False)}


class Track:
    def __init__(self, tid, t):
        self.id = tid; self.x = np.zeros(4); self.hits = 0; self.t_seen = t; self.t0 = t
        self.hist = []; self.gait = []; self.steps = []; self.h_obs = []; self.app_obs = []; self.sk_obs = []
    @property
    def pos(self): return self.x[:2]
    @property
    def vel(self): return self.x[2:]


class Tracker:
    def __init__(self):
        self.tracks = []; self._all = {}
    def get(self, tid):
        for tr in self.tracks:
            if tr.id == tid:
                return tr
        return None


def replay(d, method):
    import identity as ID
    kind, mot, skel = METHODS[method]
    lt = pd.read_csv(f"{d}/laser_tracks.csv"); rs = pd.read_csv(f"{d}/robot_state.csv").drop_duplicates("t").set_index("t")
    cm = pd.read_csv(f"{d}/camera_measurements.csv"); sk = pd.read_csv(f"{d}/skeletons.csv")
    st = pd.read_csv(f"{d}/step_estimates.csv") if os.path.exists(f"{d}/step_estimates.csv") else pd.DataFrame(columns=["t", "track_id", "step_length"])
    col = [c for c in cm.columns if c.startswith("colour_")]
    by_t = {t: g for t, g in lt.groupby("t")}
    # camera observations as arrays grouped by time (track id, height, colour descriptor / skeleton, velocity)
    cm_t = {}
    for tid, tt, h, a in zip(cm.track_id.values.astype(int), cm.t.values, cm.height.values.astype(float), cm[col].values.astype(float)):
        cm_t.setdefault(tt, []).append((tid, h, a))
    sk_t = {}
    SKP = sk[[f"{k}_{a}" for k in KP for a in ("x", "y", "z")]].values.astype(float).reshape(-1, 17, 3); SKV = sk[["vx", "vy"]].values.astype(float)
    for i, (tid, tt) in enumerate(zip(sk.track_id.values.astype(int), sk.t.values)):
        sk_t.setdefault(tt, []).append((tid, SKP[i], SKV[i]))
    st_t = {t: g for t, g in st.groupby("t")}
    times = sorted(by_t); cam_times = sorted(set(cm_t) | set(sk_t)); ci = 0
    T = Tracker(); M = ID.make(kind, mot, skel)
    out = dict(correct=0.0, wrong=0.0, uncertain=0.0, lost=0.0, picker_tracked=0.0, wrong_switches=0, events=0)
    prev_wrong = False
    for t in times:
        rows = by_t[t]; live = []
        for r in rows.itertuples():
            tr = T._all.get(r.track_id)
            if tr is None:
                tr = T._all[r.track_id] = Track(r.track_id, getattr(r, "t_born", t))
            tr.x = np.array([r.x, r.y, r.vx, r.vy]); tr.hits = int(r.hits); tr.t_seen = getattr(r, "t_seen", t); tr.label = int(r.label)
            tr.hist.append((t, r.x, r.y, r.vx, r.vy, getattr(r, "isolated", 1))); tr.hist = tr.hist[-400:]
            tr.gait.append((t, r.leg_separation, getattr(r, "speed", math.hypot(r.vx, r.vy)))); tr.gait = tr.gait[-80:]
            live.append(tr)
        T.tracks = live
        if t in st_t:
            for r in st_t[t].itertuples():
                tr = T._all.get(r.track_id)
                if tr is not None:
                    tr.steps.append((t, r.step_length)); tr.steps = tr.steps[-60:]
        while ci < len(cam_times) and cam_times[ci] <= t + 1e-9:                # camera observations up to t
            tc = cam_times[ci]; ci += 1
            if tc in cm_t:
                for tid, h, a in cm_t[tc]:
                    tr = T._all.get(tid)
                    if tr is None:
                        continue
                    if np.isfinite(h):
                        tr.h_obs.append((tc, float(h))); tr.h_obs = tr.h_obs[-200:]
                    if np.isfinite(a).all():
                        tr.app_obs.append((tc, a)); tr.app_obs = tr.app_obs[-200:]
            if tc in sk_t:
                for tid, P, v in sk_t[tc]:
                    tr = T._all.get(tid)
                    if tr is None:
                        continue
                    tr.sk_obs.append((tc, P, v)); tr.sk_obs = tr.sk_obs[-400:]
        if t not in rs.index:
            continue
        b = rs.loc[t]; pose = np.array([b.x_est, b.y_est, b.yaw_est])
        lab = {tr.id: tr.label for tr in live}
        def labeler(p):
            if not live:
                return -2
            tr = min(live, key=lambda q: float(np.linalg.norm(q.pos - np.asarray(p))))
            return tr.label if np.linalg.norm(tr.pos - np.asarray(p)) < 0.3 else -1
        M.update(T, t, pose, labeler, None)
        if t <= 30.0:
            continue
        pk_tracked = any(tr.label == 0 and t - tr.t_seen < 0.3 for tr in live)
        tgt, state = M.target(T)
        if pk_tracked:
            out["picker_tracked"] += 0.1
        if state == "TRACK" and tgt is not None and lab.get(tgt.id, -1) >= 0:
            # as in the closed-loop metrics: wrong = the target track carries another person (a track that carries
            # nobody, e.g. coasting after an occlusion, counts as lost)
            wrong = lab.get(tgt.id, -1) != 0
            out["wrong" if wrong else "correct"] += 0.1
            if wrong and not prev_wrong:
                out["wrong_switches"] += 1
            prev_wrong = wrong
        else:
            prev_wrong = False
            if state == "AMBIG":
                out["uncertain"] += 0.1
            else:
                out["lost"] += 0.1                                          # no target, or a target carrying nobody
    out["events"] = int(getattr(M, "n_events", 0))
    if ID.TRACE:
        ev = list(getattr(M, "events", []))
        if getattr(M, "ev", None) is not None and "t_resolved" not in M.ev:
            ev.append(dict(M.ev, resolved=0))
        out["_events"] = ev
    return out


if __name__ == "__main__":
    # PF_ENV selects the environment (layout is imported once per process); sessions of other environments are skipped
    methods = sys.argv[1].split(","); env = os.environ.get("PF_ENV", "E1")
    sd = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/dataset_v2/sessions"
    dirs = sorted(d for d in glob.glob(f"{sd}/{env}_*") if os.path.exists(f"{d}/result.json") and os.path.getsize(f"{d}/result.json") > 10)
    res = []
    for d in dirs:
        name = os.path.basename(d); scen = name.split("_")[1]
        for m in methods:
            import identity as ID; ID.DUMP_TAG = name
            r = replay(d, m); r.update(session=name, env=env, scen=scen, method=m)
            evs = r.pop("_events", None)
            if evs is not None:
                with open(os.environ.get("PF_TRACE_OUT", f"{ROOT}/results_v2/id_trace_{env}.jsonl"), "a") as fh:
                    for e in evs:
                        fh.write(json.dumps(dict(e, session=name, method=m)) + "\n")
            res.append(r)
            print(name, m, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k not in ("session", "env", "scen", "method")}, flush=True)
    pd.DataFrame(res).to_csv(os.environ.get("PF_REPLAY_OUT", f"{ROOT}/results_v2/replay_identity_{env}.csv"), index=False)
