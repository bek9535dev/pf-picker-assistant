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
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, glob, json, math, types
import numpy as np, pandas as pd
sys.path.insert(0, _PF + "/v2")

ROOT = _PF + ""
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


STEP_COLS = ["t", "state", "tstate", "tid", "lab", "t_since_close", "commit_score", "p_b", "map_lab", "p_cur", "p_carry", "margin",
             "reacq_dt", "reacq_d", "reacq_n", "t_since_reacq"]


def _scores_baseline(M, T, t, pose):
    """Scores of all visible tracks under a baseline's own model (read-only; same functions as in its update)."""
    sc = {}
    if isinstance(M, __import__("identity").AppearanceReID):
        for o in T.tracks:
            if o.hits >= 3:
                v = M.score(o, t)
                if v is not None:
                    sc[o.id] = v
    elif isinstance(M, __import__("identity").Boosting) and M.clf is not None:
        for o in T.tracks:
            if o.hits >= 3:
                f = M.feat(o, t, pose)
                if f is not None:
                    sc[o.id] = float(M.clf.predict_proba(f[None])[0, 1])
    return sc


def step_row(M, T, t, live, lab, sv, method):
    """One row per 0.1 s after the enrolment: target, identity state and the confidence features of the method
    (risk-coverage analysis). Committed = identity state TRACK with a target track that carries a person."""
    tgt, state = M.target(T)
    tid = tgt.id if tgt is not None else None
    row = dict(t=round(t, 1), state=M.state, tstate=state, tid=-1 if tid is None else int(tid),
               lab=int(lab.get(tid, -2)) if tid is not None else -2)
    if tid is not None and tid != sv["prev_tid"]:
        sv["p_last"] = None
    # time since another track came within 0.8 m of the target (close encounter)
    if tgt is not None and any(o.id != tid and o.hits >= 3 and np.linalg.norm(o.pos - tgt.pos) < 0.8 for o in T.tracks):
        sv["t_close"] = t
    row["t_since_close"] = round(min(t - sv["t_close"], 999.0), 1)
    kind = type(M).__name__
    if kind == "Fusion":
        if state == "TRACK" and sv["prev_state"] != "TRACK" and M.state == "TRACK":
            sv["commit_score"] = float(M.confidence) if sv["prev_state"] in ("AMBIG", "LOST", "VERIFY") else 1.0
        row["commit_score"] = sv["commit_score"]
        row["p_b"] = float(M.confidence) if M.state in ("AMBIG", "VERIFY", "LOST") else float("nan")
        mid = getattr(M, "map_id", None)
        row["map_lab"] = int(lab.get(mid, -2)) if (mid is not None and M.state in ("AMBIG", "VERIFY", "LOST")) else -2
    else:
        sc = _scores_baseline(M, T, t, sv["pose"])
        if tid is not None and tid in sc:
            sv["p_last"] = sc[tid]
        others = [v for k, v in sc.items() if k != tid]
        row["p_cur"] = float("nan") if tid is None or tid not in sc else sc[tid]
        row["p_carry"] = float("nan") if sv["p_last"] is None else sv["p_last"]
        row["margin"] = (row["p_cur"] - max(others)) if (others and tid in sc) else (row["p_cur"] if tid in sc else float("nan"))
        if kind == "PositionGate":
            # re-acquisition after a loss: duration of the loss, distance to the prediction, tracks inside the gate
            if sv["pre_state"] == "LOST" or (sv["pre_tlost"] is not None and M.t_lost is None and tid != sv["prev_tid"]):
                if tid is not None and tid != sv["prev_tid"] and sv["pre_last_pos"] is not None:
                    dt = t - (sv["pre_tlost"] if sv["pre_tlost"] is not None else t)
                    pred = sv["pre_last_pos"] + sv["pre_last_vel"] * min(dt, 1.0); g = min(0.6 + 0.6 * dt, 3.0)
                    sv.update(reacq_t=t, reacq_dt=dt, reacq_d=float(np.linalg.norm(tgt.pos - pred)),
                              reacq_n=sum(1 for o in T.tracks if o.hits >= 3 and np.linalg.norm(o.pos - pred) < g))
            row["reacq_dt"] = sv["reacq_dt"]; row["reacq_d"] = sv["reacq_d"]; row["reacq_n"] = sv["reacq_n"]
            row["t_since_reacq"] = round(min(t - sv["reacq_t"], 999.0), 1) if sv["reacq_t"] is not None else 999.0
    sv["prev_tid"] = tid; sv["prev_state"] = state
    return row


def replay(d, method):
    import identity as ID
    kind, mot, skel = METHODS[method]
    lt = pd.read_csv(f"{d}/laser_tracks.csv")
    if os.environ.get("PF_DEDUP", "1") == "1":
        # the recorder wrote several laser scans with the same time stamp (about 10% of the rows); the replay steps at
        # 10 Hz, so only the last row of a track per time stamp is used (otherwise the track appears several times in
        # the track list and in the candidate list of an ambiguity event, unlike in the live tracker)
        lt = lt.drop_duplicates(["t", "track_id"], keep="last")
    rs = pd.read_csv(f"{d}/robot_state.csv").drop_duplicates("t").set_index("t")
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
    STEP = os.environ.get("PF_STEP_OUT"); steps = [] if STEP else None
    sv = dict(prev_tid=None, prev_state=None, commit_score=1.0, t_lost0=None, last_pos=None, last_vel=None,
              reacq_t=None, reacq_dt=0.0, reacq_d=0.0, reacq_n=0, t_close=-1e9, p_last=None)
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
        if STEP:
            sv["pose"] = pose
            sv["pre_last_pos"] = None if M.last_pos is None else M.last_pos.copy(); sv["pre_last_vel"] = M.last_vel.copy()
            sv["pre_state"] = M.state; sv["pre_tlost"] = M.t_lost
        M.update(T, t, pose, labeler, None)
        if STEP and t > 30.0:
            steps.append(step_row(M, T, t, live, lab, sv, method))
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
    if STEP:
        out["_steps"] = steps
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
            import identity as ID; ID.DUMP_TAG = name; ID.CALIB_METHOD = m
            r = replay(d, m); r.update(session=name, env=env, scen=scen, method=m)
            evs = r.pop("_events", None)
            stp = r.pop("_steps", None)
            if stp:
                sd_ = pd.DataFrame(stp).reindex(columns=STEP_COLS); sd_.insert(0, "method", m); sd_.insert(0, "scen", scen); sd_.insert(0, "session", name)
                fn = os.environ["PF_STEP_OUT"]; sd_.to_csv(fn, mode="a", header=not os.path.exists(fn), index=False, compression="gzip" if fn.endswith(".gz") else None)
            if evs is not None:
                with open(os.environ.get("PF_TRACE_OUT", f"{ROOT}/results_v2/id_trace_{env}.jsonl"), "a") as fh:
                    for e in evs:
                        fh.write(json.dumps(dict(e, session=name, method=m)) + "\n")
            res.append(r)
            print(name, m, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k not in ("session", "env", "scen", "method")}, flush=True)
    pd.DataFrame(res).to_csv(os.environ.get("PF_REPLAY_OUT", f"{ROOT}/results_v2/replay_identity_{env}.csv"), index=False)
