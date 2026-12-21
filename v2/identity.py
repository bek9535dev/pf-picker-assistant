"""Target identification: the proposed multi-cue model with explicit ambiguity handling, its ablation without the
motion signature, and the three baseline identification schemes.

Proposed model (per candidate track i after an ambiguity event at time t_e):
    P_i = w_i exp(sum_k LLR_k(x_ik)) / (w_0 + sum_m w_m exp(sum_k LLR_k(x_mk)))
w_i      prior mass from the calibrated swap probability p_sw of the laser tracker: 1 - p_sw for the track that carried
         the picker (or a track re-detected where the picker was predicted), p_sw shared by the other involved tracks
         and by the null hypothesis w_0 "the picker is none of the candidates". Candidates are only the tracks that came
         close to the picker during the event and the tracks born after it within reach.
LLR_k    robust log-likelihood ratio "picker vs. population" of cue k measured on the track after t_e:
         motion signature (cruise speed, laser step length, start-up acceleration, stopping deceleration, speed
         fluctuation), body height, clothing colour.
The identity is committed only when the posterior of the best candidate exceeds a threshold that relaxes slowly with
time and the candidate is spatially separated from the others; until then the robot holds and observes."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, math, os, types, numpy as np
import perception as PC, layout as L, skeleton as SK

DATA = _PF + "/data/v2"
_BLOCK = [r for r, k in L.rects_static() if k in ("shelf", "wall", "pallet_load", "pallet_stack", "column", "fixture")]   # view blockers
DEFAULT = {
    "motion": {"v_cruise": dict(mu_pop=1.05, s_pop=0.17, s_win=0.05, n_ref=100),
               "step": dict(mu_pop=0.66, s_pop=0.065, s_win=0.04, n_ref=6),
               "acc": dict(mu_pop=0.8, s_pop=0.25, s_win=0.2, n_ref=2),
               "dec": dict(mu_pop=1.1, s_pop=0.29, s_win=0.25, n_ref=2),
               "v_std": dict(mu_pop=0.06, s_pop=0.03, s_win=0.02, n_ref=100)},
    "app": dict(w0=3.0, w1=-12.0),
    "height": dict(s_meas=0.03, mu_pop=1.75, s_pop=0.09),
    "prior": dict(sep_far=3.0, sep_near=0.8, sep_thr=0.5),
    "use_motion": ["v_cruise", "step", "acc", "dec", "v_std"],
    # skeleton gait signature from the depth camera (YOLO11-pose keypoints lifted to 3D); s_w: within-person standard
    # deviation of a window estimate, mu_pop / s_pop: population mean and standard deviation (calibrated on the dataset)
    "skel": {"cadence": dict(s_w=4.0, mu_pop=108.0, s_pop=9.0), "step_len": dict(s_w=0.025, mu_pop=0.40, s_pop=0.05),
             "arm_swing": dict(s_w=0.04, mu_pop=0.20, s_pop=0.07), "bob": dict(s_w=0.006, mu_pop=0.025, s_pop=0.010),
             "sway": dict(s_w=0.008, mu_pop=0.030, s_pop=0.012), "lean": dict(s_w=3.0, mu_pop=5.0, s_pop=4.0)},
    "use_skel": ["cadence", "step_len", "arm_swing", "bob", "sway", "lean"],
}
def _merge(base, over):
    """Calibrated parameters override the defaults key by key (a calibration file may cover only some cues)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out
_PFILE = os.environ.get("PF_ID_PARAMS", f"{DATA}/identity_model.json")       # calibrated parameters (override for tests)
PARAMS = _merge(DEFAULT, json.load(open(_PFILE))) if os.path.exists(_PFILE) else DEFAULT
ENROL_END = 30.0
# one-at-a-time sensitivity analysis (analysis/sensitivity_identity.py): PF_SENS = JSON of overrides; empty by default
_SENS = json.loads(os.environ.get("PF_SENS", "{}") or "{}")
CLIP = float(_SENS.get("clip_scale", 1.0)); EPS = float(_SENS.get("eps", 0.05)); LOSS_T = float(_SENS.get("loss_t", 0.4))
R_SLOPE = float(_SENS.get("r_slope", 1.5)); GATE = float(_SENS.get("gate_scale", 1.0)); SEP = float(_SENS.get("sep", 0.9))
R_INV = float(_SENS.get("r_inv", 0.8))          # a track closer than this to the picker during an event is involved (as in the swap calibration)
Q_NULL = 0.25        # share of the swap mass given to "the picker is none of the candidates" (picker observed)
Q_NULL_MISSED = 0.5  # the same after the picker was not observed during the event
CALIB_DUMP = os.environ.get("PF_CALIB_DUMP"); CALIB_METHOD = ""   # posterior snapshots of ambiguity events every 1 s (calibration analysis only)
DUMP = os.environ.get("PF_CAND_DUMP"); DUMP_TAG = ""; REAPP_DUMP = os.environ.get("PF_REAPP_DUMP"); INTER_DUMP = os.environ.get("PF_INTER_DUMP")   # candidate colour statistics during events (calibration)
INTERACT = os.environ.get("PF_INTERACT", "0") == "1"   # standing at the robot after the event (calibrated AUC 0.53: not used)
REAPP = os.environ.get("PF_REAPP", "1") == "1"     # re-appearance place cue of tracks born late after the event
VERIFY = os.environ.get("PF_VERIFY", "1") == "1"
# acting threshold of a continuity hypothesis: following the most probable continuation of the picker's track is
# reversible, committing the identity (ending the event, adapting the template) is not; the robot keeps following the
# continuation while P >= ETA_ACT and the event stays open until the commit rule holds
ETA_ACT = float(os.environ.get("PF_ETA_ACT", 0.5))   # act on the identified candidate before it is separated
T_BORN = float(_SENS.get("t_born", 3.0))         # a track born later than this after the event is not a continuity hypothesis
LAMBDA_MIN = float(os.environ.get("PF_LAMBDA_MIN", 0.0))   # minimum cue evidence of a non-continuity candidate
ABL = os.environ.get("PF_ABL", "")   # revision ablations: uniform_prior | no_null (fixed threshold: PF_ETA=e,e,T)
RECAL = tuple(float(x) for x in os.environ.get("PF_RECAL", "1,1,0").split(","))   # posterior recalibration (T, a, beta), revision
BOOST_GAIT = os.environ.get("PF_BOOST_GAIT", "0") == "1"   # online boosting with the gait features of the platform
ETA0, ETA1, T_ETA = 0.95, 0.6, 25.0   # commit threshold: from 0.95 at the start of an event to 0.6 after 25 s
if "commit" in PARAMS:                # commit-threshold schedule selected on the calibration split
    ETA0, ETA1, T_ETA = PARAMS["commit"]["eta0"], PARAMS["commit"]["eta1"], PARAMS["commit"]["t_eta"]
    if "lambda_min" in PARAMS["commit"] and "PF_LAMBDA_MIN" not in os.environ:
        LAMBDA_MIN = float(PARAMS["commit"]["lambda_min"])
if os.environ.get("PF_ETA"):          # threshold schedule override (calibration of the commit threshold)
    ETA0, ETA1, T_ETA = [float(x) for x in os.environ["PF_ETA"].split(",")]
TRACE = bool(os.environ.get("PF_ID_TRACE"))   # record the posterior trajectory of every ambiguity event
SCENE = os.environ.get("PF_SCENE", "1") == "1"  # scene-adaptive appearance likelihood (0: population template model)
SCENE_C = float(os.environ.get("PF_SCENE_C", "1.0"))   # inverse L2 regularisation of the scene classifier

def los(a, b):
    n = int(np.linalg.norm(np.asarray(b) - np.asarray(a)) / 0.1) + 2
    for t in np.linspace(0, 1, n)[1:-1]:
        p = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t
        for (x0, x1, y0, y1) in _BLOCK:
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                return False
    return True

def gauss_llr(x, mu_t, s_t, mu_pop, s_pop, eps=None, span=None):
    """Robust log-likelihood ratio of a scalar cue: picker N(mu_t, s_t^2) vs. population N(mu_pop, s_pop^2 + s_t^2),
    both mixed with a uniform outlier component (weight eps) over the cue range."""
    span = span or 8 * s_pop; eps = EPS if eps is None else eps
    s0 = math.sqrt(s_pop ** 2 + s_t ** 2)
    n1 = math.exp(-0.5 * ((x - mu_t) / s_t) ** 2) / (s_t * 2.5066); n0 = math.exp(-0.5 * ((x - mu_pop) / s0) ** 2) / (s0 * 2.5066)
    return math.log((1 - eps) * n1 + eps / span) - math.log((1 - eps) * n0 + eps / span)

class TargetModel:
    """Cues of the picker accumulated while the identity is certain and the picker is isolated."""
    def __init__(self):
        self.hist = []; self.steps = []; self.app = []; self.h = []
        self.t_last_obs = -1.0; self._cache = None; self._t_cache = -9.0
    def add_skeleton(self, tr, t, isolated):
        """Skeleton gait windows (4 s) of the isolated picker, every 2 s."""
        if not isolated or t - getattr(self, "t_sk", -9.0) < 2.0:
            return
        seq = [q for q in getattr(tr, "sk_obs", []) if q[0] >= t - 4.0]
        f = SK.features(seq) if len(seq) >= 12 else None
        if f:
            self.sk = (getattr(self, "sk", []) + [f])[-60:]; self.t_sk = t
    def sk_signature(self):
        S = getattr(self, "sk", [])
        if not S:
            return None
        return {c: float(np.median([f[c] for f in S if c in f])) for c in SK.SK_FEATURES if any(c in f for f in S)}
    def add(self, tr, t, isolated):
        self.add_skeleton(tr, t, isolated)
        if isolated:
            self.hist.append((t, *tr.x, 1.0)); self.hist = self.hist[-3000:]
            for (ts, l) in tr.steps:
                if ts > (self.steps[-1][0] if self.steps else -1):
                    self.steps.append((ts, l))
        for (ta, a) in tr.app_obs:
            if ta > self.t_last_obs and isolated:
                self.app.append(a)
        for (th, h) in tr.h_obs:
            if th > self.t_last_obs and isolated:
                self.h.append(h)
        self.app = self.app[-150:]; self.h = self.h[-150:]
        self.t_last_obs = t
    def motion(self, t):
        if t - self._t_cache > 1.0:
            self._cache = PC.motion_features(types.SimpleNamespace(hist=self.hist, steps=self.steps), t, win=1e9); self._t_cache = t
        return self._cache
    def app_mean(self):
        return np.mean(self.app, 0) if len(self.app) >= 3 else None
    def height(self):
        return float(np.median(self.h)) if len(self.h) >= 3 else None

_BG = None
def _background(n=400):
    """Background bank of clothing descriptors of other people (calibration split only), a random subset."""
    global _BG
    if _BG is None:
        f = f"{DATA}/app_background.npy"
        B = np.load(f) if os.path.exists(f) else np.zeros((0, 30))
        _BG = B[np.random.default_rng(1).choice(len(B), min(n, len(B)), replace=False)] if len(B) else B
    return _BG

class SceneAppearance:
    """Scene-adaptive appearance likelihood: an online logistic classifier of the clothing-colour descriptor, picker
    (observations while the identity is certain and the picker is isolated) vs. the other people: those of the scene
    (tracks that are certainly not the picker, farther than 0.8 m from it) and a background bank of people of the
    calibration split (universal background model). Trained with balanced class weights, its log-odds estimates the
    log-likelihood ratio picker vs. population, so the cue weights itself by what distinguishes the picker from the
    people present (identical work clothes -> weak cue; distinct clothes -> strong cue)."""
    def __init__(self):
        self.clf = None; self.neg = []; self.t_train = -9.0
    def add_negatives(self, tracker, exclude, near, t):
        """Observations (last step) of the tracks not in `exclude` and farther than 0.8 m from every point in `near`."""
        for o in tracker.tracks:
            if o.id in exclude or o.hits < 3 or any(np.linalg.norm(o.pos - q) < 0.8 for q in near):
                continue
            self.neg += [a for (ta, a) in o.app_obs if ta > t - 0.1 - 1e-6]
        self.neg = self.neg[-400:]
    def train(self, TM, t):
        B = _background()
        if len(TM.app) >= 5 and len(self.neg) + len(B) >= 5:
            from sklearn.linear_model import LogisticRegression
            P = list(TM.app[-150:]); N = list(self.neg) + list(B)
            X = np.array(P + N); y = np.r_[np.ones(len(P)), np.zeros(len(N))]
            sw = np.r_[np.full(len(P), 0.5 / len(P)), np.full(len(self.neg), 0.5 * 2.0 / (2.0 * len(self.neg) + len(B))),
                       np.full(len(B), 0.5 / (2.0 * len(self.neg) + len(B)))] * len(X)   # scene negatives weigh twice the bank
            self.clf = LogisticRegression(C=SCENE_C, max_iter=500).fit(X, y, sample_weight=sw)
        self.t_train = t
    def stats(self, TA):
        """Per-observation log-odds of a candidate grouped in 1-s bins (observations within a bin share the view):
        mean of the bin medians and number of bins."""
        T = np.array([ta for ta, _ in TA]); p = np.clip(self.clf.predict_proba(np.array([a for _, a in TA]))[:, 1], 1e-3, 1 - 1e-3)
        lo = np.log(p / (1 - p)); b = np.floor(T).astype(int)
        m = [float(np.median(lo[b == k])) for k in np.unique(b)]
        return float(np.mean(m)), len(m)
    def llr(self, TA):
        """Colour log-likelihood ratio of a candidate: the bin statistic m mapped by a monotone (isotonic) calibration
        fitted on the calibration split with balanced classes (picker vs. other candidates), so that
        Lambda = logit p(picker | m) is the log-likelihood ratio; stored as knots. Without calibration: m."""
        m, n = self.stats(TA); c = PARAMS.get("colour_agg")
        v = float(np.interp(m, c["x"], c["llr"])) if c else m
        return float(np.clip(v, -4.0 * CLIP, 4.0 * CLIP))

def sk_windows(seq, wlen=4.0, step=2.0):
    """Skeleton gait signature of a candidate from its walking windows (4 s, every 2 s, at least 12 skeletons with
    the track faster than 0.5 m/s), as for the picker's template: median of the window features, number of windows."""
    if not seq:
        return None, 0
    t = np.array([q[0] for q in seq]); W = []; t0 = t[0]
    while t0 + 3.0 <= t[-1] + 1e-9:
        sub = [q for q in seq if t0 <= q[0] < t0 + wlen and np.linalg.norm(q[2]) > 0.5]
        f = SK.features(sub) if len(sub) >= 12 else None
        if f:
            W.append(f)
        t0 += step
    if not W:
        return None, 0
    return {k: float(np.median([w[k] for w in W if k in w])) for k in set().union(*W)}, len(W)

def _dwell_update(tracker, t, pose, r_near=1.0, v_still=0.3):
    """Interaction with the robot: intervals during which a track stands (speed < v_still) within r_near of the robot
    centre, e.g. a picker putting items into the basket or scanning at the display; stored per track as [t0, t1]."""
    for tr in tracker.tracks:
        near = tr.hits >= 3 and t - tr.t_seen < 0.3 and float(np.linalg.norm(tr.pos - np.asarray(pose[:2]))) < r_near and float(np.linalg.norm(tr.vel)) < v_still
        iv = tr.__dict__.setdefault("_dwell", [])
        if near:
            if iv and t - iv[-1][1] < 0.35:
                iv[-1][1] = t
            else:
                iv.append([t, t])
            del iv[:-20]

def dwell_since(tr, t_from):
    """Longest interaction interval of a track after t_from (s)."""
    return max([b - max(a, t_from) for a, b in getattr(tr, "_dwell", []) if b >= t_from] or [0.0])

def _born(tr):
    """Birth position of a track, cached at the first query (the state history of a track is a sliding window)."""
    if getattr(tr, "_p0", None) is None:
        tr._p0 = np.array(tr.hist[0][1:3], float)
    return tr._p0

def evidence(tr, t_from, t, TM, use_motion, P=PARAMS, use_skel=False, scene=None, p_ev=None):
    """Sum of the cue log-likelihood ratios of a track after t_from, and the individual terms."""
    llr = {}
    ia = P.get("interact")
    if ia and INTERACT:                                                 # interaction with the robot after t_from
        llr["interact"] = float(np.interp(dwell_since(tr, t_from), ia["x"], ia["llr"]))
    ra = P.get("reapp")
    if ra and p_ev is not None and tr.t0 > t_from + ra["t_b"] and tr.hist:   # re-appearance place of a late-born track
        dl = tr.t0 - t_from; d = float(np.linalg.norm(_born(tr) - p_ev))
        for b in ra["bins"]:
            if b["lo"] < dl <= b["hi"]:
                llr["reappear"] = float(np.clip(np.interp(d, b["x"], b["llr"]), -2.0 * CLIP, 2.0 * CLIP))
    if use_skel:
        sig = TM.sk_signature(); seq = [q for q in getattr(tr, "sk_obs", []) if q[0] >= t_from]
        ck = getattr(tr, "_skw", None)                                  # recomputed at most once per second
        if ck is not None and ck[0] == t_from and t - ck[1] < 1.0:
            f, n_w = ck[2]
        else:
            f, n_w = sk_windows(seq) if sig and len(seq) >= 12 else (None, 0)
            tr._skw = (t_from, t, (f, n_w))
        if f:
            for k in P.get("use_skel", []):
                if k in f and k in sig and k in P.get("skel", {}):
                    p = P["skel"][k]; s_t = p["s_w"] * math.sqrt(1.0 + 1.0 / n_w)
                    llr["sk_" + k] = float(np.clip(gauss_llr(f[k], sig[k], s_t, p["mu_pop"], p["s_pop"]), -2.5 * CLIP, 2.5 * CLIP))
    if use_motion:
        f = PC.motion_features(tr, t, win=60.0, t_from=t_from); fT = TM.motion(t)
        for k in P["use_motion"]:
            if f.get(k) and fT.get(k):
                p = P["motion"][k]; (x, n), (xT, nT) = f[k], fT[k]
                s = p["s_win"] * float(np.clip(math.sqrt(p["n_ref"] / max(n, 1)), 1.0, 3.0))
                sT = p["s_win"] * float(np.clip(math.sqrt(p["n_ref"] / max(nT, 1)), 0.5, 3.0))
                llr[k] = float(np.clip(gauss_llr(x, xT, math.sqrt(s * s + sT * sT), p["mu_pop"], p["s_pop"]), -3.0 * CLIP, 3.0 * CLIP))
    am = TM.app_mean()
    TA = [(ta, a) for (ta, a) in tr.app_obs if ta >= t_from]; A = [a for _, a in TA]
    if scene is not None and scene.clf is not None and len(A) >= 2:
        llr["colour"] = scene.llr(TA)
    elif am is not None and len(A) >= 2:
        d = float(np.median([np.linalg.norm(a - am) for a in A]))
        llr["colour"] = float(np.clip(P["app"]["w0"] + P["app"]["w1"] * d, -4.0 * CLIP, 4.0 * CLIP))
    hT = TM.height()
    H = [h for (th, h) in tr.h_obs if th >= t_from]
    if hT is not None and len(H) >= 2 and P.get("use_height", True):
        p = P["height"]; s = p["s_meas"] / math.sqrt(min(len(H), 10)) * 2.0
        llr["height"] = float(np.clip(gauss_llr(float(np.median(H)), hT, max(s, 0.012), p["mu_pop"], p["s_pop"]), -3.0 * CLIP, 3.0 * CLIP))
    return float(sum(llr.values())), llr

class Base:
    def __init__(self, use_motion=False):
        self.tid = None; self.state = "ENROL"; self.confidence = 0.0; self.last_pos = None; self.last_vel = np.zeros(2)
        self.n_events = 0; self.events = []; self.TM = TargetModel(); self.use_motion = use_motion; self.t_lost = None
    def enrol(self, tracker, t, pose_est):
        """Enrolment protocol: the person standing 1.4 m in front of the robot is followed by track continuity
        while standing, turning, walking away and coming back (re-acquired in front of the robot if the track ends)."""
        cur = tracker.get(self.tid) if self.tid is not None else None
        if cur is not None and t - cur.t_seen < 0.4:
            self.TM.add(cur, t, self.isolated(cur, tracker)); self.last_pos = cur.pos.copy(); self.last_vel = cur.vel.copy()
            self.state = "ENROL"; return
        p0 = pose_est[:2] + 1.4 * np.array([math.cos(pose_est[2]), math.sin(pose_est[2])])
        c = [tr for tr in tracker.tracks if np.linalg.norm(tr.pos - p0) < 0.9 and tr.hits >= 2]
        if c:
            tr = min(c, key=lambda q: np.linalg.norm(q.pos - p0))
            if self.tid != tr.id:
                self.tid = tr.id
            self.TM.add(tr, t, True); self.last_pos = tr.pos.copy(); self.last_vel = tr.vel.copy()
        self.state = "ENROL"
    def target(self, tracker):
        tr = tracker.get(self.tid) if self.tid is not None else None
        if self.state in ("TRACK", "ENROL", "VERIFY") and tr is not None:
            return tr, "TRACK"
        return (tr if self.state == "AMBIG" else None), ("AMBIG" if self.state == "AMBIG" else "LOST")
    def isolated(self, tr, tracker, r=1.5):
        return all(np.linalg.norm(o.pos - tr.pos) > r for o in tracker.tracks if o.id != tr.id and o.hits >= 3)
    def keep(self, tr, tracker, t):
        self.TM.add(tr, t, self.isolated(tr, tracker)); self.last_pos = tr.pos.copy(); self.last_vel = tr.vel.copy(); self.t_lost = None
    def gaze_point(self, tracker, t):
        tr = tracker.get(self.tid) if self.tid is not None else None
        if tr is not None and self.state in ("TRACK", "ENROL", "VERIFY"):
            return tr.pos + 0.3 * tr.vel
        return None
    def anchor(self, tracker, t, pose_est, labeler=None):
        """Re-anchoring by the basket scan (human-robot interface, the same for every method): when the picker scans
        an item at the robot display, the person standing at the display (the track nearest to the robot centre,
        within 1.2 m, observed in the last 0.3 s) is the picker. Returns the anchored track id or None."""
        c = [tr for tr in tracker.tracks if tr.hits >= 3 and t - tr.t_seen <= 0.3 and np.linalg.norm(tr.pos - np.asarray(pose_est[:2])) < 1.2
             and np.linalg.norm(tr.vel) < 0.3]                       # the person scanning stands at the display
        if not c:
            return None
        tr = min(c, key=lambda q: np.linalg.norm(q.pos - np.asarray(pose_est[:2])))
        if getattr(self, "ev", None) is not None and self.state in ("AMBIG", "LOST", "VERIFY") and TRACE:
            self.ev.update(t_resolved=round(t, 2), resolved=1, by="scan", chosen_label=labeler(tr.pos) if labeler else None)
            self.events.append(self.ev); self.ev = None
        self.tid = tr.id; self.state = "TRACK"; self.t_lost = None; self.confidence = 1.0
        self.last_pos = tr.pos.copy(); self.last_vel = tr.vel.copy(); self.n_anchor = getattr(self, "n_anchor", 0) + 1
        self.TM.add(tr, t, self.isolated(tr, tracker))
        return tr.id

class Fusion(Base):
    """The proposed identification model (use_motion=True) and its ablation without motion cues (use_motion=False)."""
    def update(self, tracker, t, pose_est, labeler, R):
        if INTERACT:
            _dwell_update(tracker, t, pose_est)
        if t < ENROL_END:
            self.enrol(tracker, t, pose_est); return
        if self.state == "ENROL":
            self.state = "TRACK"
        if self.state == "TRACK":
            tr = tracker.get(self.tid)
            if tr is None or t - tr.t_seen > LOSS_T:
                self._start(tracker, t, "lost", labeler)
            else:
                close = [o for o in tracker.tracks if o.id != tr.id and o.hits >= 3 and np.linalg.norm(o.pos - tr.pos) < 0.8]
                if close:
                    self._start(tracker, t, "close", labeler)
                else:
                    self.keep(tr, tracker, t); self.confidence = 1.0
                    if SCENE:
                        sc = self.__dict__.setdefault("scene", SceneAppearance()); sc.add_negatives(tracker, {self.tid}, [tr.pos], t)
                        if t - sc.t_train > 2.0:
                            sc.train(self.TM, t)
        if self.state in ("AMBIG", "LOST", "VERIFY"):
            self._resolve(tracker, t, labeler)

    def _start(self, tracker, t, kind, labeler):
        if TRACE and getattr(self, "ev", None) is not None and "t_resolved" not in self.ev:
            self.events.append(dict(self.ev, resolved=0))            # the previous event was never resolved
        self.state = "AMBIG"; self.t_ev = t; self.p_ev = self.last_pos.copy(); self.orig = self.tid; self.kind = kind
        self.v_ev = self.last_vel.copy()
        # was the picker isolated when the event started (no other person within 1.5 m)?
        self.iso_ev = all(np.linalg.norm(o.pos - self.p_ev) > 1.5 for o in tracker.tracks if o.id != self.tid and o.hits >= 3)
        tr = tracker.get(self.tid); self.missed = kind == "lost"; self.min_sep = 9.0
        # tracks involved in the event: only a track that came close to the picker can have taken over its identity;
        # every other track keeps its own identity by continuity of the laser tracker
        self.involved = {o.id for o in tracker.tracks if o.id != self.tid and o.hits >= 3 and np.linalg.norm(o.pos - self.p_ev) < R_INV}
        self.n_events += 1
        self.ev = dict(t_event=round(t, 2), kind=kind, orig_label=labeler(tr.pos) if tr is not None else -2)

    def _resolve(self, tracker, t, labeler):
        P = PARAMS["prior"]; age = t - self.t_ev
        R = min(0.8 + R_SLOPE * age, 8.0) if self.state in ("AMBIG", "VERIFY") else 30.0
        o = tracker.get(self.orig)
        o_vis = o is not None and t - o.t_seen <= 0.3
        ref = o.pos if o_vis else self.p_ev
        for c in tracker.tracks:
            if c.id != self.orig and c.hits >= 3 and np.linalg.norm(c.pos - ref) < R_INV:
                self.involved.add(c.id)
        # candidates: the original track, the involved tracks and the tracks born after the event within reach
        # once the picker is lost (no candidate for 4 s), every visible track is a candidate again, because the
        # followed track may have carried a co-worker before the event
        cands = [c for c in tracker.tracks if c.hits >= 3 and (c.id == self.orig or c.id in self.involved or
                 (c.t0 >= self.t_ev - 0.5 and np.linalg.norm(c.pos - self.p_ev) < R) or self.state == "LOST")]
        self.n_cands = len(cands)
        if SCENE:
            sc = self.__dict__.setdefault("scene", SceneAppearance())
            sc.add_negatives(tracker, {c.id for c in cands} | {self.orig}, [c.pos for c in cands] + [self.p_ev], t)
            if sc.clf is None or self.t_ev > sc.t_train + 2.0 and sc.t_train < self.t_ev:
                sc.train(self.TM, t)
        if o is not None:
            if not o_vis:
                self.missed = True
            for c in cands:
                if c.id != o.id:
                    self.min_sep = min(self.min_sep, float(np.linalg.norm(c.pos - o.pos)))
        else:
            self.missed = True
        if not cands:
            self.confidence = 0.0
            if age > 4.0:
                self.state = "LOST"
            return
        # prior masses from the calibrated swap probability of the laser tracker: the track that carried the picker
        # keeps it with probability 1 - p_sw; the complementary mass is shared by the alternatives and by the null
        # hypothesis "the picker is none of the candidates" (larger when the picker was not observed)
        cont = []   # continuity hypotheses: the original track, or a track born where the picker was predicted to be
        for c in cands:
            ok = c.id == self.orig
            # re-detection where the picker was predicted: born at most T_BORN s after the event, inside a gate that grows
            # with the walking range of 2 s (beyond that, a new track is an alternative like any other)
            if not ok and self.t_ev - 0.5 <= c.t0 <= self.t_ev + T_BORN and c.hist:
                dtb = max(0.0, c.t0 - self.t_ev); pred = self.p_ev + self.v_ev * min(dtb, 2.0)
                ok = bool(np.linalg.norm(_born(c) - pred) < GATE * (0.7 + 0.7 * min(dtb, 2.0)))
            cont.append(ok)
        has_orig = any(c.id == self.orig for c in cands)
        if has_orig:
            if self.missed and o_vis and self.min_sep >= R_INV and len(cands) == 1 and "p_swap_lost" in P:
                p_sw = P["p_swap_lost"]           # occlusion without anybody near: the tracker kept the identity
            else:
                p_sw = P["p_swap_near"] if (self.missed or self.min_sep < P["sep_thr"]) else P["p_swap_far"]
        else:   # re-detection after an occlusion: as reliable as the encounter that preceded it
            p_sw = P["p_swap_far"] if self.iso_ev else P["p_swap_near"]
        n_c = sum(cont); n_alt = len(cands) - n_c
        if n_c == 0:
            p_sw = 1.0
        qn = P.get("q_null")                     # calibrated: picker none of the n candidates (n = 1, 2, 3, >= 4)
        q_null = qn[min(len(cands), len(qn)) - 1] if qn else (Q_NULL_MISSED if self.missed else Q_NULL)
        w_null = p_sw * q_null if n_alt else p_sw
        w = [(1.0 - p_sw) / n_c if k else p_sw * (1.0 - q_null) / n_alt for k in cont]
        if ABL == "uniform_prior":       # ablation: no measured switch priors (all candidates equally likely, calibrated null kept)
            w_null = q_null; w = [(1.0 - q_null) / len(cands)] * len(cands)
        elif ABL == "no_null":           # ablation: no null hypothesis (its mass redistributed to the candidates)
            sw = sum(w); w = [x / sw for x in w]; w_null = 1e-12
        S, parts = [], []
        for c, wc in zip(cands, w):
            e, llr = evidence(c, self.t_ev, t, self.TM, self.use_motion, use_skel=getattr(self, "use_skel", False), scene=getattr(self, "scene", None),
                              p_ev=self.p_ev if REAPP else None)
            S.append(RECAL[1] * math.log(wc) + e / RECAL[0]); parts.append(llr)
        if os.environ.get("PF_ID_DEBUG") and int(t * 10) % 20 == 0:
            sc_ = getattr(self, "scene", None)
            print(f"DBG t={t:.1f} age={age:.1f} p_sw={p_sw:.3f} w0={w_null:.3f} missed={self.missed} min_sep={self.min_sep:.2f} scene={None if sc_ is None else (sc_.clf is not None, len(sc_.neg), len(self.TM.app))}", flush=True)
            for c, wc, sc_, pa in zip(cands, w, S, parts):
                print(f"   cand {c.id} lab {labeler(c.pos)} w={wc:.3f} S={sc_:.2f} n_app={len([1 for (ta, a) in c.app_obs if ta >= self.t_ev])} seen={t - c.t_seen:.1f} {dict((k, round(v, 2)) for k, v in pa.items())}", flush=True)
        if DUMP and getattr(self, "scene", None) is not None and self.scene.clf is not None and int(round(age * 10)) % 10 == 5:
            with open(DUMP, "a") as fh:
                for c in cands:
                    TA = [(ta, a) for (ta, a) in c.app_obs if ta >= self.t_ev]; lab = labeler(c.pos)
                    if len(TA) >= 2 and lab >= 0:
                        mm, nn = self.scene.stats(TA)
                        fh.write(json.dumps(dict(s=DUMP_TAG, ev=self.n_events, age=round(age, 1), pk=int(lab == 0), m=round(mm, 3), n=nn, n_obs=len(TA))) + "\n")
        if INTER_DUMP and int(round(age * 10)) % 10 == 5:
            with open(INTER_DUMP, "a") as fh:
                for c in cands:
                    lab = labeler(c.pos)
                    if lab >= 0:
                        fh.write(json.dumps(dict(s=DUMP_TAG, ev=self.n_events, id=int(c.id), pk=int(lab == 0), age=round(age, 1),
                                                 dwell=round(dwell_since(c, self.t_ev), 2))) + "\n")
        if REAPP_DUMP and int(round(age * 10)) % 10 == 5:
            with open(REAPP_DUMP, "a") as fh:
                for c in cands:
                    lab = labeler(c.pos)
                    if c.id != self.orig and c.t0 >= self.t_ev and c.hist and lab >= 0:
                        fh.write(json.dumps(dict(s=DUMP_TAG, ev=self.n_events, id=int(c.id), pk=int(lab == 0), kind=self.kind,
                                                 delta=round(c.t0 - self.t_ev, 2), d=round(float(np.linalg.norm(_born(c) - self.p_ev)), 3),
                                                 iso=int(self.iso_ev))) + "\n")
        # posterior over "candidate i is the picker" and the null hypothesis
        S = np.array(S); s0 = RECAL[1] * math.log(w_null) + RECAL[2]; m = max(S.max(), s0)
        Pp = np.exp(S - m) / (np.exp(S - m).sum() + math.exp(s0 - m))
        b = int(np.argmax(Pp)); best = cands[b]; self.confidence = float(Pp[b]); self.map_id = best.id
        if CALIB_DUMP and age >= 1.0 and abs(age - round(age)) < 0.05:
            _snap = dict(s=DUMP_TAG, m=CALIB_METHOD, ev=self.n_events, age=round(age, 1), kind=self.kind, state=self.state, lw0=math.log(w_null), cands=[])
            fT = self.TM.motion(t) if self.use_motion else {}
            for c, wc, e_, pa, sc_ in zip(cands, w, [S[i] - math.log(w[i]) for i in range(len(cands))], parts, S):
                f_ = PC.motion_features(c, t, win=60.0, t_from=self.t_ev) if self.use_motion else {}
                mot = {k: [float(f_[k][0]), float(f_[k][1]), float(fT[k][0]), float(fT[k][1])] for k in ("v_cruise", "step") if f_.get(k) and fT.get(k)}
                _snap["cands"].append(dict(lab=int(labeler(c.pos)), lw=math.log(wc), e=float(e_), cont=int(cont[cands.index(c)]),
                                           llr={k: round(v, 4) for k, v in pa.items()}, mot=mot))
            with open(CALIB_DUMP, "a") as fh:
                fh.write(json.dumps(_snap) + "\n")
        thr = ETA0 - (ETA0 - ETA1) * min(1.0, age / T_ETA); ok_abs = True
        separated = all(np.linalg.norm(best.pos - c.pos) > SEP for c in cands if c is not best)
        self.gaze_cands = [c.id for c in sorted(cands, key=lambda c: -S[cands.index(c)])[:2]]
        if TRACE:
            self.ev.setdefault("traj", []).append((round(age, 2), round(float(Pp[b]), 4), int(labeler(best.pos)), int(separated), len(cands)))
        seen = t - best.t_seen <= 0.3                                   # commit only to a track that is being observed
        # open-set verification: a candidate without track continuity must also be supported by its own cues
        # (likelihood ratio picker vs. population above 1), the prior alone never identifies a person
        ok_abs = bool(cont[b]) or sum(parts[b].values()) > LAMBDA_MIN
        if Pp[b] >= thr and separated and ok_abs and seen and age >= 0.5:
            self.ev.update(t_resolved=round(t, 2), duration=round(age, 2), n_candidates=len(cands), posterior=round(float(Pp[b]), 3),
                           chosen_label=labeler(best.pos), min_sep=round(self.min_sep, 3), orig_kept=int(best.id == self.orig),
                           missed=int(self.missed), **{f"llr_{k}": round(v, 3) for k, v in parts[b].items()})
            self.events.append(self.ev)
            self.tid = best.id; self.state = "TRACK"; self.keep(best, tracker, t)
        elif Pp[b] >= (min(thr, ETA_ACT) if cont[b] else thr) and ok_abs and seen and age >= 0.5 and VERIFY:
            # identified but not yet separated from the others (e.g. two people working side by side): the robot acts on
            # the most probable candidate while the event stays open; the identity is committed once the candidate is
            # separated, and the robot falls back to holding if the posterior drops below the threshold
            if self.state != "VERIFY" or self.tid != best.id:
                self.n_verify = getattr(self, "n_verify", 0) + 1
            self.tid = best.id; self.state = "VERIFY"; self.last_pos = best.pos.copy(); self.last_vel = best.vel.copy()
        elif self.state == "VERIFY":
            cur = tracker.get(self.tid)
            if cur is not None and t - cur.t_seen <= 0.4 and cur.id == best.id and Pp[b] >= (min(thr, ETA_ACT) if cont[b] else thr) - 0.1:
                self.last_pos = cur.pos.copy(); self.last_vel = cur.vel.copy()
            else:
                self.state = "AMBIG"

    def gaze_point(self, tracker, t):
        p = super().gaze_point(tracker, t)
        if p is not None:
            return p
        if self.state == "AMBIG" and getattr(self, "gaze_cands", None):
            ids = self.gaze_cands; tr = tracker.get(ids[int(t / 1.2) % len(ids)])
            if tr is not None:
                return tr.pos
            return self.p_ev
        return None

class AppearanceReID(Base):
    """Continual appearance re-identification: an online logistic classifier on the clothing-colour descriptor plus a
    body-height likelihood; positives from the followed track, negatives from all other observed tracks."""
    def __init__(self):
        super().__init__(); self.clf = None; self.t_train = -9.0; self.neg = []
    def score(self, tr, t):
        A = [a for (ta, a) in tr.app_obs if ta >= t - 0.6]
        if not A:
            return None
        if self.clf is None:
            am = self.TM.app_mean()
            if am is None:
                return None
            s = PARAMS["app"]["w0"] + PARAMS["app"]["w1"] * float(np.linalg.norm(A[-1] - am))
        else:
            p = float(self.clf.predict_proba(np.array(A[-1])[None])[0, 1]); p = min(max(p, 1e-3), 1 - 1e-3); s = math.log(p / (1 - p))
        H = [h for (th, h) in tr.h_obs if th >= t - 0.6]; hT = self.TM.height()
        if H and hT is not None:
            pp = PARAMS["height"]; s += float(np.clip(gauss_llr(H[-1], hT, pp["s_meas"] * 1.5, pp["mu_pop"], pp["s_pop"]), -3, 3))
        return 1 / (1 + math.exp(-s))
    def train(self, tracker, t):
        for tr in tracker.tracks:
            if tr.id != self.tid:
                self.neg += [a for (ta, a) in tr.app_obs if ta >= t - 2.0]
        self.neg = self.neg[-400:]
        if len(self.TM.app) >= 5 and len(self.neg) >= 5:
            from sklearn.linear_model import LogisticRegression
            X = np.array(list(self.TM.app[-150:]) + self.neg); y = np.r_[np.ones(len(self.TM.app[-150:])), np.zeros(len(self.neg))]
            self.clf = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced").fit(X, y)
        self.t_train = t
    def update(self, tracker, t, pose_est, labeler, R):
        if t < ENROL_END:
            self.enrol(tracker, t, pose_est); return
        if t - self.t_train > 2.0:
            self.train(tracker, t)
        tr = tracker.get(self.tid) if self.tid is not None else None
        sc = {o.id: self.score(o, t) for o in tracker.tracks if o.hits >= 3}
        if tr is not None and t - tr.t_seen < 0.4:
            s_cur = sc.get(tr.id)
            better = [(s, o) for o in tracker.tracks if (s := sc.get(o.id)) is not None and o.id != tr.id]
            if s_cur is not None and s_cur < 0.35 and better and max(better, key=lambda x: x[0])[0] > 0.65:
                prev = tr.id; tr = max(better, key=lambda x: x[0])[1]; self.tid = tr.id; self.n_events += 1
                self.events.append(dict(t_event=round(t, 2), kind="reid_switch", chosen_label=labeler(tr.pos)))
            self.state = "TRACK"; self.confidence = 1.0 if s_cur is None else s_cur
            self.TM.add(tr, t, (s_cur is None or s_cur > 0.5) and self.isolated(tr, tracker)); self.last_pos = tr.pos.copy(); self.last_vel = tr.vel.copy()
            return
        # the followed track is lost: re-identify among the observed tracks, else continue with the nearest track
        if self.t_lost is None:
            self.t_lost = t; self.n_events += 1
        vis = [(s, o) for o in tracker.tracks if (s := sc.get(o.id)) is not None]
        if vis and max(vis, key=lambda x: x[0])[0] >= 0.6:
            o = max(vis, key=lambda x: x[0])[1]
        else:
            pred = self.last_pos + self.last_vel * min(t - self.t_lost, 1.0)
            near = [o for o in tracker.tracks if o.hits >= 3 and np.linalg.norm(o.pos - pred) < 1.0]
            o = min(near, key=lambda q: np.linalg.norm(q.pos - pred)) if near else None
        if o is not None:
            self.tid = o.id; self.state = "TRACK"; self.t_lost = None
            self.events.append(dict(t_event=round(t, 2), kind="reacquire", chosen_label=labeler(o.pos)))
        else:
            self.state = "LOST"; self.confidence = 0.0

class Boosting(Base):
    """Online boosting of the appearance of the target (as in Koide and Miura 2016): decision stumps over the
    clothing-colour descriptor and the body height, retrained every 2 s on a sliding sample buffer (positives from the
    followed track, negatives from the other tracks); the followed track is kept by the laser tracker and replaced
    by the best-scoring track when it is lost or clearly outscored."""
    def __init__(self):
        super().__init__(); self.clf = None; self.t_train = -9.0; self.X = []; self.y = []
    def feat(self, tr, t, pose_est):
        A = [a for (ta, a) in tr.app_obs if ta >= t - 0.6]
        if not A:
            return None
        H = [h for (th, h) in tr.h_obs if th >= t - 1.0]
        f = np.r_[A[-1], H[-1] if H else 0.0, float(bool(H))]
        if BOOST_GAIT:                   # gait: laser cruise speed and step length (last 20 s), cached per track and second
            c = getattr(tr, "_gait_c", None)
            if c is None or t - c[0] >= 1.0:
                mf = PC.motion_features(tr, t, win=20.0); g = []
                for k in ("v_cruise", "step"):
                    g += [mf[k][0], 1.0] if mf.get(k) else [0.0, 0.0]
                c = tr._gait_c = (t, np.array(g))
            f = np.r_[f, c[1]]
        return f
    def update(self, tracker, t, pose_est, labeler, R):
        if t < ENROL_END:
            self.enrol(tracker, t, pose_est)
            tr = tracker.get(self.tid) if self.tid is not None else None
            if tr is not None:
                f = self.feat(tr, t, pose_est)
                if f is not None:
                    self.X.append(f); self.y.append(1)
            return
        F = {o.id: self.feat(o, t, pose_est) for o in tracker.tracks if o.hits >= 3}
        if t - self.t_train > 2.0 and sum(self.y) >= 5 and len(self.y) - sum(self.y) >= 5:
            from sklearn.ensemble import AdaBoostClassifier
            self.clf = AdaBoostClassifier(n_estimators=40).fit(np.array(self.X[-600:]), np.array(self.y[-600:])); self.t_train = t
        sc = {}
        if self.clf is not None:
            for i, f in F.items():
                if f is not None:
                    sc[i] = float(self.clf.predict_proba(f[None])[0, 1])
        else:                                                        # before training: distance to the enrolment template
            am = self.TM.app_mean()
            for i, f in F.items():
                if f is not None and am is not None:
                    s = PARAMS["app"]["w0"] + PARAMS["app"]["w1"] * float(np.linalg.norm(f[:30] - am)); sc[i] = 1 / (1 + math.exp(-s))
        tr = tracker.get(self.tid) if self.tid is not None else None
        cur_ok = tr is not None and t - tr.t_seen < 0.4
        if sc:
            bi = max(sc, key=sc.get)
            s_cur = sc.get(self.tid, None)
            if (not cur_ok and sc[bi] > 0.5) or (cur_ok and s_cur is not None and bi != self.tid and sc[bi] > 0.5 and sc[bi] > s_cur + 0.2):
                self.tid = bi; tr = tracker.get(bi); cur_ok = True; self.n_events += 1
                self.events.append(dict(t_event=round(t, 2), kind="boost_switch", chosen_label=labeler(tr.pos)))
        if not cur_ok:
            if self.t_lost is None:
                self.t_lost = t
            pred = self.last_pos + self.last_vel * min(t - self.t_lost, 1.0)
            near = [o for o in tracker.tracks if o.hits >= 3 and np.linalg.norm(o.pos - pred) < 1.0]
            if near:
                tr = min(near, key=lambda q: np.linalg.norm(q.pos - pred)); self.tid = tr.id; cur_ok = True
        if cur_ok:
            self.state = "TRACK"; self.confidence = sc.get(self.tid, 1.0); self.last_pos = tr.pos.copy(); self.last_vel = tr.vel.copy(); self.t_lost = None
            for i, f in F.items():                                      # online training samples
                if f is not None:
                    self.X.append(f); self.y.append(int(i == self.tid))
            self.X = self.X[-600:]; self.y = self.y[-600:]
            self.TM.add(tr, t, self.isolated(tr, tracker))
        else:
            self.state = "LOST"; self.confidence = 0.0

class PositionGate(Base):
    """Identity from laser-track continuity only; a lost track is replaced by the nearest track inside a growing gate."""
    def update(self, tracker, t, pose_est, labeler, R):
        if t < ENROL_END:
            self.enrol(tracker, t, pose_est); return
        tr = tracker.get(self.tid) if self.tid is not None else None
        if tr is not None and t - tr.t_seen < 0.4:
            self.state = "TRACK"; self.keep(tr, tracker, t); self.confidence = 1.0; return
        if self.t_lost is None:
            self.t_lost = t; self.n_events += 1
        dt = t - self.t_lost; pred = self.last_pos + self.last_vel * min(dt, 1.0)
        near = [o for o in tracker.tracks if o.hits >= 3 and np.linalg.norm(o.pos - pred) < min(0.6 + 0.6 * dt, 3.0)]
        if near:
            o = min(near, key=lambda q: np.linalg.norm(q.pos - pred)); self.tid = o.id; self.state = "TRACK"; self.t_lost = None
            self.events.append(dict(t_event=round(t, 2), kind="reacquire", chosen_label=labeler(o.pos)))
        else:
            self.state = "LOST"; self.confidence = 0.0

class Oracle(Base):
    """Ground-truth identity (data collection only)."""
    def update(self, tracker, t, pose_est, labeler, R):
        c = [tr for tr in tracker.tracks if tr.hits >= 3 and labeler(tr.pos) == 0]
        if c:
            tr = min(c, key=lambda q: abs(q.t_seen - t)); self.tid = tr.id; self.state = "TRACK"; self.keep(tr, tracker, t); self.confidence = 1.0
        else:
            self.state = "LOST"; self.confidence = 0.0

def make(kind, use_motion, use_skel=False):
    m = {"fusion": lambda: Fusion(use_motion), "appearance": AppearanceReID, "boost": Boosting,
         "position": PositionGate, "oracle": Oracle}[kind]()
    m.use_skel = use_skel
    return m
