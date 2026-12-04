"""One experiment episode: Gazebo warehouse with animated workers + the picker-assistant robot (ROS 2 node).

Usage:  run_gz.sh <world> runner.py --method PROPOSED --scen S3 --seed 1 [--record DIR] [--frames DIR]

Methods
  PROPOSED   multi-cue identification (motion signature + clothing colour + body height) with explicit ambiguity
             handling, hold-follow behaviour (Algorithm 1) and active pan-tilt gaze with search (Algorithm 2)
  NO_SKEL    ablation: as PROPOSED, identification without the skeleton gait signature of the depth camera
  NO_MOTION  ablation: as PROPOSED, identification without the motion-signature cues
  NO_HOLD    ablation: as PROPOSED, but the base keeps a constant following distance (no hold state)
  NO_SIDE    ablation: as PROPOSED, but without the passability-aware hold pose of the local navigation algorithm
  FIXED_CAM  ablation: as PROPOSED, but the camera is fixed forward and the base turns to keep the picker in view
  APP_REID   baseline: continual appearance re-identification (online classifier on clothing colour and height),
             constant-distance following, fixed camera
  BOOST      baseline: online boosting over colour, height, bearing and position features, constant-distance
             following, fixed camera
  POS_GATE   baseline: position-gated laser tracking (identity from track continuity only), constant-distance
             following, fixed camera
  ORACLE     data collection: ground-truth identity, hold-follow behaviour, active gaze (used for the dataset)
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse, json, math, os, time, types, numpy as np, rclpy, cv2
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Pose, Vector3, Vector3Stamped
from std_msgs.msg import String
from gazebo_msgs.srv import SpawnEntity
import sys
sys.path.insert(0, _PF + "/v2")
import sim_utils as U, perception as PC, scenario as S, layout as L, people as P, identity as ID
import nav as NV, behaviour as BHV
import pose as POSE, skeleton as SK
V_GRAPH = L.build_graph()[0]
T_ENROL = S.T_ENROL     # duration of the enrolment protocol (the base stands, the camera observes the picker)

ap = argparse.ArgumentParser()
ap.add_argument("--pose_every", type=int, default=1); ap.add_argument("--method", default="PROPOSED"); ap.add_argument("--scen", default="S1"); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=_PF + "/results_v2"); ap.add_argument("--record", default=""); ap.add_argument("--no_images", action="store_true")
ap.add_argument("--frames", default=""); ap.add_argument("--tmax", type=float, default=480.0)
ap.add_argument("--gt_people", action="store_true", help="diagnostic: behaviour and planner use the true people (perfect perception)")
ap.add_argument("--no_unmapped", action="store_true", help="diagnostic: the planner ignores laser points that are not on the static map")
A = ap.parse_args()
DT = 0.1
CFG = {
    "PROPOSED":  dict(ident="fusion", motion=True, skel=True, hold=True, active_cam=True, side=True, intent="model", verify_follow=True),
    "RULE_INTENT": dict(ident="fusion", motion=True, skel=True, hold=True, active_cam=True, side=True, intent="rule", verify_follow=True),
    # without the 3D skeleton of the depth camera: no skeleton identity cue, picker-state model on laser and map
    # features only, people working in place represented by the laser legs only
    "NO_SKEL":   dict(ident="fusion", motion=True, skel=False, hold=True, active_cam=True, side=True, intent="model",
                      ps_model=_PF + "/data/v2/picker_state_model_noskel.joblib", body_skel=False, verify_follow=True),
    "NO_MOTION": dict(ident="fusion", motion=False, hold=True, active_cam=True, side=True),
    "NO_HOLD":   dict(ident="fusion", motion=True, hold=False, active_cam=True, side=False, verify_follow=True),
    "NO_SIDE":   dict(ident="fusion", motion=True, hold=True, active_cam=True, side=False),
    "FIXED_CAM": dict(ident="fusion", motion=True, hold=True, active_cam=False, side=True),
    "APP_REID":  dict(ident="appearance", motion=False, hold=False, active_cam=False, side=False),
    "BOOST":     dict(ident="boost", motion=False, hold=False, active_cam=False, side=False),
    "POS_GATE":  dict(ident="position", motion=False, hold=False, active_cam=False, side=False),
    # revision: appearance-based baselines with a reject option (v2/reject.py); while rejecting, the robot holds
    "APP_REID_REJ": dict(ident="appearance", motion=False, hold=False, active_cam=False, side=False, reject=True),
    "BOOST_REJ": dict(ident="boost", motion=False, hold=False, active_cam=False, side=False, reject=True),
    "ORACLE":    dict(ident="oracle", motion=True, hold=True, active_cam=True, side=True),
}[A.method]
LAT = 0.25              # sensing latency of moving people (laser and camera), compensated by prediction, s
LAT_CTRL = 0.15         # latency between the pose measurement and the execution of the command, s
D_STAR = 1.3            # following distance (path length to the picker), m
# one-at-a-time sensitivity of the navigation and the behaviour (analysis/sensitivity_nav.sh): PF_NAV = JSON overrides
_NAVS = json.loads(os.environ.get("PF_NAV", "{}") or "{}")
for _k in ("c_static", "c_people", "k_speed"):
    if _k in _NAVS:
        setattr(NV.P_DEF, _k, float(_NAVS[_k]))
for _k, _a in (("d_star", "D_STAR"), ("hold_r", "HOLD_R"), ("d_out", "D_OUT"), ("d_max", "D_MAX")):
    if _k in _NAVS:
        setattr(BHV, _a, float(_NAVS[_k]))
if "d_star" in _NAVS:
    D_STAR = float(_NAVS["d_star"])
FIXED_TILT = 0.15       # tilt of the fixed forward camera of the baselines (slightly down), rad
LOC_SIG = (0.03, 0.010) # localisation error (position m, heading rad), Ornstein-Uhlenbeck with 2 s correlation

def foot_dist(pose, c, r=0.20):
    """Clearance between the robot footprint (0.50 x 0.44 m including the wheels) and a person disc of radius r."""
    dx, dy = c[0] - pose[0], c[1] - pose[1]
    xr = math.cos(pose[2]) * dx + math.sin(pose[2]) * dy; yr = -math.sin(pose[2]) * dx + math.cos(pose[2]) * dy
    ex = max(abs(xr) - 0.25, 0.0); ey = max(abs(yr) - 0.22, 0.0)
    return math.hypot(ex, ey) - r if (ex > 0 or ey > 0) else -r

class Runner(Node):
    def __init__(self):
        super().__init__("runner", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.scan = self.rgb = self.depth = self.odom = None; self.pt_buf = []; self.odom_buf = []
        self.create_subscription(LaserScan, "/scan", lambda m: setattr(self, "scan", m), qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/image_raw", lambda m: setattr(self, "rgb", m), qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", lambda m: setattr(self, "depth", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self._odom, 10)
        self.create_subscription(Vector3Stamped, "/pan_tilt/state", self._pt, 50)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pt_pub = self.create_publisher(Vector3, "/pan_tilt/cmd", 10)
        self.ui_pub = self.create_publisher(String, "/robot/display", 10)
        self.spawn_cli = self.create_client(SpawnEntity, "/spawn_entity")
        self.rng = np.random.default_rng(10_000 + A.seed * 7 + S.SCEN_ID[A.scen])
        self.sc = S.make(A.seed, A.scen)
        self.W = [P.Worker(p, np.random.default_rng(100 * A.seed + i)) for i, p in enumerate(self.sc["people"])]
        self.apub = [self.create_publisher(Pose, f"/people/person_{i}/cmd", 10) for i in range(len(self.W))]
        self.tracker = PC.Tracker()
        self.pose_det = POSE.PoseDetector(); self.n_cam = 0; self.cam_people = []
        self.ident = ID.make(CFG["ident"], CFG["motion"], CFG.get("skel", False))
        self.rej = None
        if CFG.get("reject"):
            import reject as RJ
            self.rej = RJ.Gate(self.ident, A.method); _own = self.ident.target
            self.ident.target = lambda tracker, _own=_own: self.rej.gate(_own(tracker))
        self.BH = BHV.Behaviour(hold=CFG["hold"], give_way=CFG.get("give_way", True), deadlock=CFG.get("deadlock", True), park=CFG["side"],
                                intent=CFG.get("intent", "rule"))
        self.PSO = None
        if CFG.get("intent") == "model":                                 # picker-state part of the proposed model
            import picker_state as PSM
            faces = [(np.array(f["a"]), np.array(f["b"])) for f in L.FACES]
            self.PSO = PSM.Online(faces, CFG["ps_model"]) if CFG.get("ps_model") else PSM.Online(faces); self.BH.p_thr = self.PSO.threshold
        self.e = np.zeros(3); self.t0 = None; self.t = 0.0; self.k = 0; self.v = 0.0; self.w = 0.0
        self.beh = "HOLD"; self.anchor = None; self.cond_t = 0.0; self.blocked_t = 0.0; self.path = None; self.side_goal = None; self.side_t0 = 0.0
        self.turning = [False]; self.trail = []; self.trail_id = None; self.t_path = -1e9; self.path_tgt = None
        self.pan_cmd = 0.0; self.tilt_cmd = FIXED_TILT; self.search_t0 = None; self.search_goal = None
        self.last_rgb_stamp = None; self.pt_now = (0.0, 0.0)
        self.M = dict(wrong_t=0.0, uncertain_t=0.0, lost_t=0.0, n_wrong_switch=0, in_view=0, n_steps=0, path=0.0, rot=0.0,
                      work_path=0.0, work_rot=0.0, visit_path=0.0, n_starts=0, min_clear=9.0, intr_t=0.0, contact_t=0.0,
                      n_contact=0, fd_transit=[], jerk=[], n_id_events=0, t_first_follow=None, cw_wait_t=0.0)
        self.prev_label = 0; self.moving = False; self.prev_v = 0.0; self.prev_a = 0.0; self.in_contact = set(); self.step_ms = []
        self.log = []; self.rec = None; self.contacts = []
        if A.record:
            self.rec = dict(tracks=[], cam=[], steps=[], gt=[], robot=[], scans_t=[], scans=[], n_img=0)
            os.makedirs(f"{A.record}/images", exist_ok=True)

    # ---------------------------------------------------------------- ROS callbacks and helpers
    def _odom(self, m):
        self.odom = m; o = m.pose.pose
        self.odom_buf.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, o.position.x, o.position.y, U.yaw_of(o.orientation)))
        self.odom_buf = self.odom_buf[-60:]
    def _pt(self, m):
        self.pt_buf.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.vector.x, m.vector.y)); self.pt_buf = self.pt_buf[-100:]
        self.pt_now = (m.vector.x, m.vector.y)
    def _at(self, buf, ts):
        if not buf:
            return None
        i = int(np.argmin([abs(b[0] - ts) for b in buf])); return buf[i]
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def setup(self):
        self.spawn_cli.wait_for_service(60)
        urdf = open(U.ROBOT_URDF).read()
        if os.environ.get("PF_VIDEO"):                                 # demonstration video: chase camera on the robot
            import video_rec; urdf = video_rec.add_chase(urdf)
        ok = U.spawn(self, self.spawn_cli, "robot", urdf, *L.ROBOT0)
        t_end = time.time() + 40
        while (self.odom is None or self.scan is None or self.rgb is None or self.depth is None or not self.pt_buf) and time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.1)
        return ok

    def pose_true(self):
        o = self.odom.pose.pose; return np.array([o.position.x, o.position.y, U.yaw_of(o.orientation)])

    def loc_step(self):
        a = DT / 2.0
        self.e[:2] = self.e[:2] * (1 - a) + LOC_SIG[0] * math.sqrt(2 * a) * self.rng.normal(size=2)
        self.e[2] = self.e[2] * (1 - a) + LOC_SIG[1] * math.sqrt(2 * a) * self.rng.normal()

    def tilt_of_base(self):
        o = self.odom.pose.pose; q = o.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y)); pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        return round(roll, 4), round(pitch, 4), round(o.position.z, 4)

    def label_of(self, p_est, pose_est, pose_true, gate=0.6):
        """Ground-truth identity of an estimated position: index of the nearest worker (0 = picker) or -1. The laser
        sees a walking person with the latency of the simulation pipeline (people model -> actor -> sensor, 0.2-0.3 s):
        the estimate is compared with the worker positions of the last 0.5 s."""
        rel = p_est - pose_est[:2]; dth = pose_true[2] - pose_est[2]; c, s = math.cos(dth), math.sin(dth)
        pt = pose_true[:2] + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        H = getattr(self, "gt_hist", None)
        if H:
            P = np.array([h[1] for h in H])                                 # (n, workers, 2)
            d = np.min(np.linalg.norm(P - pt[None, None, :], axis=2), axis=0)
            d = [d[i] if not w.away else 99 for i, w in enumerate(self.W)]
        else:
            d = [np.linalg.norm(pt - w.pos) if not w.away else 99 for w in self.W]
        i = int(np.argmin(d)); return i if d[i] < gate else -1

    # ---------------------------------------------------------------- workers
    def step_people(self, pose_true):
        dt_p = float(np.clip(self.t - getattr(self, "t_people", self.t - DT), 0.02, 0.5)); self.t_people = self.t
        if not hasattr(self, "gt_hist"):
            self.gt_hist = []
        self.gt_hist.append((self.t, [np.asarray(w.pos, float).copy() for w in self.W])); self.gt_hist = [h for h in self.gt_hist if self.t - h[0] <= 0.5]
        for i, w in enumerate(self.W):
            w.step(self.t, dt_p, pose_true.copy(), [(o.p.copy(), o.vel.copy()) for j, o in enumerate(self.W) if j != i and not o.away])
            m = Pose(); m.position.x = float(w.pos[0]); m.position.y = float(w.pos[1]); m.position.z = float(w.mode)
            m.orientation.z = math.sin(w.th / 2); m.orientation.w = math.cos(w.th / 2)
            m.orientation.x = float(w.spec["sr_b"] if w.walk_mode == 4 else w.spec["sr_a"])   # animation seconds per metre
            self.apub[i].publish(m)

    # ---------------------------------------------------------------- perception
    def perceive(self, pose_est, pose_true):
        s = self.scan
        pts = PC.scan_points(s.ranges, s.angle_min, s.angle_increment)
        # the scan is transformed with the odometry pose at its own time stamp (the base may turn quickly)
        od = self._at(self.odom_buf, s.header.stamp.sec + s.header.stamp.nanosec * 1e-9)
        pose_scan = np.array(od[1:]) + self.e if od else pose_est
        guide = [tr.pos + tr.vel * DT for tr in self.tracker.tracks if tr.hits >= 3 and self.t - tr.t_seen < 0.5]
        dets = PC.detect_people(pts, pose_scan, guide)
        self.tracker.step(dets, self.t, DT)
        self.scan_w = PC.to_world(pts, pose_scan) if len(pts) else np.zeros((0, 2))
        # camera: new frame -> body height and clothing colour of every track inside the field of view
        if self.rgb is not None and self.depth is not None:
            st = self.rgb.header.stamp.sec + self.rgb.header.stamp.nanosec * 1e-9
            if st != self.last_rgb_stamp:
                self.last_rgb_stamp = st
                pt = self._at(self.pt_buf, st); od = self._at(self.odom_buf, st)
                pan, tilt = (pt[1], pt[2]) if pt else self.pt_now
                pose_img = np.array(od[1:]) + self.e if od else pose_est
                rgb, dep = U.img_rgb(self.rgb), U.img_depth(self.depth)
                Pw, col, vrow = PC.backproject(dep, rgb, pose_img, pan, tilt)
                self.cam_pose = (pose_img, pan, tilt)
                for tr in self.tracker.tracks:
                    if tr.hits < 3 or np.linalg.norm(tr.pos - pose_img[:2]) > 6.5 or not PC.in_view(tr.pos, pose_img, pan, tilt, 1.0, 5):
                        continue
                    h, app, n = PC.body_measure(Pw, col, vrow, tr.pos)
                    if h is not None:
                        tr.h_obs.append((self.t, h)); tr.h_obs = tr.h_obs[-200:]
                    if app is not None:
                        tr.app_obs.append((self.t, app)); tr.app_obs = tr.app_obs[-200:]
                    if self.rec is not None and (h is not None or app is not None):
                        lab = self.label_of(tr.pos, pose_est, pose_true)
                        self.rec["cam"].append([round(self.t, 2), tr.id, lab, h if h is not None else np.nan, n] +
                                               (list(np.round(app, 4)) if app is not None else [np.nan] * 30))
                # YOLO11-pose on every camera frame received (about 5 Hz under load, so that the step frequency of the
                # shoulder bob, up to 2.2 Hz, stays below the Nyquist frequency): 3D skeletons associated with the laser tracks
                self.n_cam += 1
                if self.n_cam % A.pose_every == 0:
                    um = []
                    for tr, Pw3, dd in SK.associate(self.pose_det(rgb), dep, pose_img, pan, tilt, self.tracker.tracks, unmatched=um):
                        if not hasattr(tr, "sk_obs"):
                            tr.sk_obs = []
                        tr.sk_obs.append((self.t, Pw3, tr.vel.copy())); tr.sk_obs = tr.sk_obs[-400:]
                        if self.rec is not None:
                            lab = self.label_of(tr.pos, pose_est, pose_true)
                            self.rec.setdefault("skel", []).append([round(self.t, 2), tr.id, lab, round(dd["score"], 3), round(float(tr.vel[0]), 3),
                                round(float(tr.vel[1]), 3)] + list(np.round(Pw3.ravel(), 4)) + list(np.round(dd["kp"].ravel(), 2)))
                    # people the depth camera sees but the laser does not track (e.g. kneeling at a low shelf: at the
                    # scan height only the shins at the rack face are visible): kept 1 s as obstacles of the planner
                    if CFG.get("body_skel", True):
                        for Pw3, g in um:
                            bd = SK.body_disc(Pw3)
                            if bd is not None and np.linalg.norm(g - pose_img[:2]) < 6.0:
                                self.cam_people.append((self.t, bd[0], bd[1]))
                        self.cam_people = [c for c in self.cam_people if self.t - c[0] <= 1.0]
                if self.rec is not None and self.k % 10 == 0 and not A.no_images:
                    n = self.rec["n_img"]; self.rec["n_img"] += 1
                    cv2.imwrite(f"{A.record}/images/rgb_{n:04d}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    dm = np.nan_to_num(dep, nan=0.0, posinf=0.0); cv2.imwrite(f"{A.record}/images/depth_{n:04d}.png", cv2.resize((np.clip(dm, 0, 65) * 1000).astype(np.uint16), (dm.shape[1] // 2, dm.shape[0] // 2), interpolation=cv2.INTER_NEAREST))   # depth in mm, half resolution
                    self.rec["robot_img"] = self.rec.get("robot_img", []) + [[n, round(self.t, 2), *np.round(pose_img, 3), round(pan, 4), round(tilt, 4)]]
                if A.frames and self.k % 10 == 0:
                    os.makedirs(A.frames, exist_ok=True)
                    cv2.imwrite(f"{A.frames}/robot_camera_{self.k:05d}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # ---------------------------------------------------------------- behaviour (Algorithm 1) and motion control
    def free_scan(self, pose_est):
        """Laser points that are neither on the static map nor on a tracked person (unmapped obstacles, e.g. a moved
        cart): hard obstacles of the local planner."""
        if A.no_unmapped:
            return np.zeros((0, 2))
        sw = self.scan_w
        if not len(sw):
            return sw
        sw = sw[np.hypot(sw[:, 0] - pose_est[0], sw[:, 1] - pose_est[1]) < 3.5]
        sw = sw[~PC.in_static_many(sw, 0.08)]
        for tr in self.tracker.tracks:
            # only a track that is being observed explains the points around it: a coasting track (person not seen,
            # position extrapolated) must not hide the legs of a person that the detector misses (e.g. squatting)
            if len(sw) and self.t - tr.t_seen < 0.3:
                sw = sw[np.hypot(sw[:, 0] - tr.pos[0], sw[:, 1] - tr.pos[1]) > 0.35]
        return sw

    def track_heading(self, tr):
        """Body orientation from the latest skeleton of the track (normal of the shoulder line), if seen within 2 s."""
        for (ts, P, _) in reversed(getattr(tr, "sk_obs", [])[-5:]):
            if self.t - ts > 2.0:
                break
            d = P[5, :2] - P[6, :2]                                   # right -> left shoulder
            if np.all(np.isfinite(d)) and np.linalg.norm(d) > 0.15:
                return math.atan2(-d[0], d[1])                         # facing = shoulder line rotated by -90 deg
        return None

    def gt_people(self, pose_est):
        pt = self.pose_true(); dth = pose_est[2] - pt[2]; c, s_ = math.cos(dth), math.sin(dth); R = np.array([[c, -s_], [s_, c]])
        return [dict(p=pose_est[:2] + R @ (np.asarray(w.pos) - pt[:2]), v=R @ np.asarray(w.vel, float), walking=w.walking, target=(i == 0),
                     id=1000 + i, heading=w.th + dth) for i, w in enumerate(self.W) if not w.away]

    def people_list(self, tgt_id=None):
        if A.gt_people:
            return self.gt_people(self.pose_est_now)
        out = []
        for tr in self.tracker.tracks:
            if tr.hits < 3:
                continue
            if self.t - tr.t_seen >= 0.5:
                # a track the laser no longer observes, but the depth camera does (skeleton associated within 1 s):
                # standing disc at the body seen by the camera (e.g. a person bent over a low shelf)
                sko = getattr(tr, "sk_obs", [])
                if CFG.get("body_skel", True) and sko and self.t - sko[-1][0] <= 1.0:
                    bd = SK.body_disc(sko[-1][1])
                    if bd is not None:
                        out.append(dict(p=np.asarray(bd[0], float), v=np.zeros(2), walking=False, target=(tr.id == tgt_id), id=tr.id,
                                        heading=None, r=max(float(bd[1]), NV.R_P_STILL), cam_only=True))
                continue
            sp = float(np.linalg.norm(tr.vel)); p_now = tr.pos + LAT * tr.vel
            # a person working in place (picking, squatting, turning): the leg pair moves around the body, so the
            # position is the median of the last 1.5 s and the body occupies a larger disc
            H = np.array([h[:3] for h in tr.hist if h[0] >= self.t - 2.0])
            Hm = H[H[:, 0] >= self.t - 1.5, 1:3] if len(H) else H
            med = np.median(Hm, axis=0) if len(Hm) >= 5 else tr.pos.copy()
            # walking is confirmed by the displacement over 2 s (the instantaneous leg-pair velocity of a person
            # working in place often exceeds 0.3 m/s); an unconfirmed fast track keeps both hypotheses in one disc
            confirmed = sp > 0.3 and len(H) >= 15 and H[-1, 0] - H[0, 0] > 1.8 and float(np.linalg.norm(tr.pos - H[0, 1:3])) > 0.8
            if confirmed:
                p, rad, walking = p_now, NV.R_P, True
            elif sp > 0.3:
                gap = float(np.linalg.norm(p_now - med)); p = 0.5 * (p_now + med); rad = NV.R_P_STILL + 0.5 * gap; walking = True
            else:
                p, rad, walking = med, NV.R_P_STILL, False
            if not confirmed and CFG.get("body_skel", True):
                # posture of a person working in place from the depth camera: the hips of the 3D skeleton (squatting,
                # kneeling, bending), which the laser at shin height does not see; the posture is kept while the person
                # stays in place, so hips seen in the last 3 s count (near the base the camera no longer sees them)
                hips = [0.5 * (P[11, :2] + P[12, :2]) for (ts, P, _) in getattr(tr, "sk_obs", [])[-30:] if self.t - ts <= 3.0]
                hips = [h for h in hips if np.all(np.isfinite(h))]
                if len(hips) >= 2:
                    hp = np.median(np.array(hips), axis=0); dh = float(np.linalg.norm(hp - p))
                    if 0.05 < dh < 0.8 and dh + NV.R_P_STILL > rad:
                        R = 0.5 * (dh + rad + NV.R_P_STILL); p = p + (hp - p) / dh * (R - rad); rad = R
            out.append(dict(p=p, v=tr.vel.copy() if walking else np.zeros(2), walking=walking, target=(tr.id == tgt_id), id=tr.id,
                            heading=self.track_heading(tr), r=rad))
        # people seen only by the depth camera (no observed laser track within 0.6 m): standing discs, latest detection
        # of each cluster of 0.5 m
        fresh = [tr.pos for tr in self.tracker.tracks if tr.hits >= 3 and self.t - tr.t_seen < 0.5]
        kept = []
        for (tc, c, r) in sorted(getattr(self, "cam_people", []), key=lambda e: -e[0]):
            if self.t - tc > 1.0 or any(np.linalg.norm(c - f) < 0.6 for f in fresh) or any(np.linalg.norm(c - k[0]) < 0.5 for k in kept):
                continue
            kept.append((c, r))
            out.append(dict(p=np.asarray(c, float), v=np.zeros(2), walking=False, target=False, id=-1000 - len(kept), heading=None,
                            r=max(float(r), NV.R_P_STILL), cam_only=True))
        return out

    def drive_path(self, pose_est, goal, vmax=1.2, **kw):
        """Local navigation (Algorithm 2) to a goal point (search, recovery)."""
        if getattr(self, "_nf_goal", None) is None or np.linalg.norm(self._nf_goal - goal) > 0.25 or self.t - self._nf_t > 2.0:
            self._nf = NV.NavFunction(goal); self._nf_goal = np.array(goal, float); self._nf_t = self.t
        v, w, info = NV.evaluate(pose_est, self.v, self.w, self._nf, 0.0, self.people_list(), self.free_scan(pose_est), v_ref=vmax)
        return v, w

    def control(self, pose_est):
        """Algorithm 1 (hold-follow behaviour) on top of Algorithm 2 (local navigation). Returns (v, w)."""
        if self.t < T_ENROL:                                           # enrolment: the base stands, the camera watches
            self.beh = "HOLD"; self.BH.state = "HOLD"; self.BH.anchor = None
            return 0.0, 0.0
        tgt_tr, conf_state = self.ident.target(self.tracker)
        if A.gt_people:
            g = self.gt_target(pose_est); tgt_tr, conf_state = (types.SimpleNamespace(pos=g.pos, vel=g.vel, id=1000), "TRACK") if g is not None else (None, "LOST")
        if A.method == "ORACLE" and (tgt_tr is None or conf_state != "TRACK"):
            g = self.gt_target(pose_est)                               # data collection: ground-truth picker
            if g is not None:
                tgt_tr, conf_state = g, "TRACK"
        if tgt_tr is None or conf_state != "TRACK":
            v, w = self.search(pose_est, conf_state); self.BH.state = "SEARCH"
            return v, w
        self.search_t0 = None; self.search_goal = None
        ppl = self.people_list(tgt_tr.id)
        if not any(q["target"] for q in ppl):
            ppl.append(dict(p=tgt_tr.pos.copy(), v=tgt_tr.vel.copy(), walking=True, target=True, id=tgt_tr.id))
        # the picker confirms the items at the robot display during a visit: the robot does not reposition meanwhile
        tgt = dict(p=tgt_tr.pos + LAT * tgt_tr.vel, v=tgt_tr.vel.copy(), hmi=self.W[0].tag == "visit")
        if self.PSO is not None and hasattr(tgt_tr, "gait"):
            sko = getattr(tgt_tr, "sk_obs", None); sk = (sko[-1][0], sko[-1][1]) if sko else None
            tgt["p_leave"] = self.PSO.update(self.t, tgt_tr.id, tgt_tr.pos, tgt_tr.vel, tgt_tr.gait[-1][1] if tgt_tr.gait else 0.0, pose_est[:2], sk)
        # the command acts about 0.15 s after the pose was measured (odometry, processing): plan from the predicted pose
        th = pose_est[2] + 0.5 * self.w * LAT_CTRL
        pose_plan = np.array([pose_est[0] + self.v * LAT_CTRL * math.cos(th), pose_est[1] + self.v * LAT_CTRL * math.sin(th), pose_est[2] + self.w * LAT_CTRL])
        v, w, st = self.BH.step(self.t, pose_plan, self.v, self.w, tgt, ppl, self.free_scan(pose_est))
        self.beh = st
        if not CFG["active_cam"] and st == "HOLD" and abs(v) < 1e-3:   # fixed camera: the base turns to keep the picker in view
            bear = U.wrap(math.atan2(tgt_tr.pos[1] - pose_est[1], tgt_tr.pos[0] - pose_est[0]) - pose_est[2])
            if abs(bear) > 0.35 and NV.rotation_free(pose_est, ppl, self.free_scan(pose_est), float(np.clip(bear, -0.3, 0.3))):
                return 0.0, float(np.clip(1.5 * bear, -1.2, 1.2))
        if self.M["t_first_follow"] is None and st == "FOLLOW":
            self.M["t_first_follow"] = self.t
        return v, w

    def gt_target(self, pose_est):
        """Data collection only: the picker's true position and velocity in the estimated robot frame, used when the
        laser tracker has no track of the picker (occlusion), so that the recorded sessions follow the picker."""
        wk = self.W[0]
        if wk.away:
            return None
        pt = self.pose_true(); dth = pose_est[2] - pt[2]; c, s = math.cos(dth), math.sin(dth)
        R = np.array([[c, -s], [s, c]])
        return types.SimpleNamespace(pos=pose_est[:2] + R @ (np.asarray(wk.pos) - pt[:2]), vel=R @ np.asarray(wk.vel, float), id=-99)

    def scan_event(self, pose_est, pose_true):
        """Human-robot interface: during a visit the picker scans the item at the robot display (once per visit, after
        standing 1 s within 1 m of the robot); the identity is re-anchored to the person at the display. The scan is
        an event of the interface; the robot does not know who scanned. Same for every method (CFG scan)."""
        if not CFG.get("scan", True) or self.t < T_ENROL:
            return
        wk = self.W[0]; near = wk.tag == "visit" and float(np.linalg.norm(np.asarray(wk.pos) - pose_true[:2])) < 1.0
        k = len(wk.tasks)                                             # identifies the current visit task
        if not near:
            self._scan_t = None; return
        if getattr(self, "_scan_t", None) is None:
            self._scan_t = self.t
        if self.t - self._scan_t >= 1.0 and getattr(self, "_scan_done", None) != k:
            self._scan_done = k
            tid = self.ident.anchor(self.tracker, self.t, pose_est, (lambda p: self.label_of(p, pose_est, pose_true)))
            self.M["scans"] = self.M.get("scans", 0) + 1
            if tid is not None:
                self.M["scan_anchors"] = self.M.get("scan_anchors", 0) + 1
                if self.label_of(self.tracker.get(tid).pos, pose_est, pose_true) != 0:
                    self.M["scan_wrong"] = self.M.get("scan_wrong", 0) + 1

    def can_rotate(self, pose_est):
        return NV.rotation_free(pose_est, self.people_list(), self.free_scan(pose_est), 0.6)

    def search(self, pose_est, state):
        """Robot behaviour while the identity is uncertain or the picker is lost (Algorithm 2, base part).
        AMBIG with visible candidates: hold position while the camera observes the candidates.
        LOST (or AMBIG without candidates): visit the aisle-graph nodes closest to the predicted picker position
        (last position + last velocity x 1.5 s), nearest first; at every node hold for 1.5 s while the camera sweeps
        (active camera) or the base turns (fixed camera)."""
        self.anchor = None; self.cond_t = 0.0
        if state == "AMBIG" and getattr(self.ident, "n_cands", 1) > 0:
            self.search_t0 = None
            # follow-to-verify: if the most probable candidate is farther than 2.5 m (the candidates walk away, e.g. the
            # picker leaves among co-workers), the robot approaches it to 2 m at reduced speed without committing the
            # identity, so that the candidates stay in the field of view of the laser and the camera; otherwise it holds
            c = self.tracker.get(getattr(self.ident, "map_id", None)) if CFG.get("verify_follow") else None
            if c is not None and self.t - c.t_seen < 0.3 and getattr(self.ident, "confidence", 0.0) >= 0.4:
                d = float(np.linalg.norm(c.pos - pose_est[:2]))
                if d > 2.5:
                    self.beh = "VERIFY"; self.M["verify_follow_t"] = self.M.get("verify_follow_t", 0.0) + DT
                    g = c.pos - 2.0 * (c.pos - pose_est[:2]) / d
                    if not L.free_point(g, 0.3):
                        g = c.pos.copy()
                    return self.drive_path(pose_est, g, vmax=0.8)
            # coasting: the picker's own track ended while the picker was walking (occlusion at a rack end): the robot
            # continues towards the predicted picker position for up to 6 s instead of waiting where it lost the picker
            I = self.ident
            if CFG.get("verify_follow") and getattr(I, "kind", None) == "lost" and self.t - I.t_ev < 6.0 and float(np.linalg.norm(I.v_ev)) > 0.4:
                pred = I.p_ev + I.v_ev * min(self.t - I.t_ev + 1.0, 3.0)
                d = float(np.linalg.norm(pred - pose_est[:2]))
                if d > 1.5 and L.free_point(pred, 0.3):
                    self.beh = "VERIFY"; self.M["verify_follow_t"] = self.M.get("verify_follow_t", 0.0) + DT
                    return self.drive_path(pose_est, pred, vmax=0.9)
            self.beh = "HOLD"
            return 0.0, 0.0
        self.beh = "SEARCH"
        last = self.ident.last_pos
        if self.search_t0 is None:
            self.search_t0 = self.t; self.search_nodes = []; self.node_t = None; self.search_visited = 0
            if last is not None:
                pred = last + self.ident.last_vel * 1.5
                if not L.free_point(pred, 0.3):
                    pred = last
                order = np.argsort(np.linalg.norm(V_GRAPH - pred, axis=1))
                self.search_nodes = [pred] + [V_GRAPH[i] for i in order[:5] if np.linalg.norm(V_GRAPH[i] - pred) < 7.0]
        if not self.search_nodes:                                    # widen the search: remaining aisle-graph nodes
            ref = last if last is not None else pose_est[:2]
            self.search_visited = getattr(self, "search_visited", 0) + 1
            order = np.argsort(np.linalg.norm(V_GRAPH - ref, axis=1))
            k0 = 6 * self.search_visited
            self.search_nodes = [V_GRAPH[i] for i in order[k0 % len(order):k0 % len(order) + 6]]
        if not self.search_nodes:
            return (0.0, 0.0) if CFG["active_cam"] or not self.can_rotate(pose_est) else (0.0, 1.0)
        g = np.asarray(self.search_nodes[0], float); self.search_goal = g
        if np.linalg.norm(g - pose_est[:2]) < 0.6:
            if self.node_t is None:
                self.node_t = self.t
            if self.t - self.node_t > (2.5 if CFG["active_cam"] else 5.0):
                self.search_nodes.pop(0); self.node_t = None
            return (0.0, 0.0) if CFG["active_cam"] or not self.can_rotate(pose_est) else (0.0, 1.3)
        return self.drive_path(pose_est, g, vmax=1.2)

    # ---------------------------------------------------------------- gaze control (Algorithm 2)
    def gaze(self, pose_est):
        """Algorithm 2: the camera points at the picker (predicted 0.3 s ahead); during ambiguity it alternates
        between the two best candidates; when the picker is lost it looks at the predicted position while the base
        drives there and sweeps through 360 deg after arrival."""
        if not CFG["active_cam"]:
            self.pan_cmd, self.tilt_cmd = 0.0, FIXED_TILT
        else:
            aim = self.ident.gaze_point(self.tracker, self.t)
            if A.method == "ORACLE" and aim is None:
                g = self.gt_target(pose_est); aim = None if g is None else g.pos + 0.3 * g.vel
            if A.method == "ORACLE" and A.record and self.t > T_ENROL:
                aim = self.survey_aim(aim)
            if aim is not None:
                self.pan_cmd, self.tilt_cmd = PC.gaze_angles(aim, pose_est, 1.0)
            else:                                                        # search: continuous 360 deg sweep
                self.pan_cmd = U.wrap(self.pt_now[0] + 0.25); self.tilt_cmd = 0.10
        v = Vector3(); v.x = float(self.pan_cmd); v.y = float(self.tilt_cmd); self.pt_pub.publish(v)

    def survey_aim(self, aim):
        """Data collection only: while the picker stands (picking), the camera observes walking co-workers for up to
        5 s each, so that the dataset contains camera observations of all people and not only of the picker."""
        t = self.t; pk = self.tracker.get(self.ident.tid) if self.ident.tid is not None else None
        pk_still = pk is not None and np.linalg.norm(pk.vel) < 0.25
        sv = getattr(self, "survey", None)
        if sv is not None:
            tr = self.tracker.get(sv[0])
            if tr is None or t - sv[1] > 5.0 or np.linalg.norm(tr.vel) < 0.3 or not pk_still or t - tr.t_seen > 0.4:
                self.survey = None; self.survey_next = t + 3.0
            else:
                return tr.pos + 0.3 * tr.vel
        if pk_still and t >= getattr(self, "survey_next", 0.0):
            pose = self.cam_pose[0] if getattr(self, "cam_pose", None) is not None else None
            if pose is None:
                return aim
            seen = getattr(self, "survey_count", {})
            C = [tr for tr in self.tracker.tracks if tr.hits >= 5 and tr.id != self.ident.tid and np.linalg.norm(tr.vel) > 0.5
                 and 1.2 < np.linalg.norm(tr.pos - pose[:2]) < 6.0 and t - tr.t_seen < 0.3]
            if C:
                tr = min(C, key=lambda o: (seen.get(o.id, 0), np.linalg.norm(o.pos - pose[:2])))
                seen[tr.id] = seen.get(tr.id, 0) + 1; self.survey_count = seen; self.survey = (tr.id, t)
                return tr.pos + 0.3 * tr.vel
        return aim

    # ---------------------------------------------------------------- metrics and logging
    def metrics(self, pose_true, pose_est, v, w):
        M = self.M; M["n_steps"] += 1
        pk = self.W[0]
        if self.log:
            dp = float(np.linalg.norm(pose_true[:2] - np.array(self.log[-1][1:3]))); dr = abs(U.wrap(pose_true[2] - self.log[-1][3]))
            M["path"] += dp; M["rot"] += dr
            if pk.tag in ("pick", "micro"):
                M["work_path"] += dp; M["work_rot"] += dr
            if pk.tag == "visit":
                M["visit_path"] += dp
        sp = abs(v)
        if not self.moving and sp > 0.1:
            self.moving = True; M["n_starts"] += 1
        elif self.moving and sp < 0.03:
            self.moving = False
        a = (v - self.prev_v) / DT; M["jerk"].append((a - self.prev_a) / DT); self.prev_v, self.prev_a = v, a
        for i, wk in enumerate(self.W):
            if wk.away:
                continue
            if i > 0 and wk.phase == "wait" and np.linalg.norm(wk.pos - pose_true[:2]) < 2.0:
                M["cw_wait_t"] += DT                          # co-worker stopped (blocked) next to the robot
            c = foot_dist(pose_true, wk.pos, 0.15)           # leg-level body extent at the height of the base
            M["min_clear"] = min(M["min_clear"], c)
            if c < 0.25:                                   # intrusion: closer than 0.25 m to the body (0.4 m to a 0.2 m disc)
                M["intr_t"] += DT
            if c < 0.0:
                M["contact_t"] += DT
                if i not in self.in_contact:
                    M["n_contact"] += 1; self.in_contact.add(i)
                    self.contacts.append(dict(t=round(self.t, 1), person=i, robot_v=round(v, 2), robot_w=round(w, 2), behaviour=self.beh,
                                              person_v=round(wk.v, 2), person_phase=wk.phase, person_tag=wk.tag,
                                              rx=round(float(pose_true[0]), 2), ry=round(float(pose_true[1]), 2), px=round(float(wk.pos[0]), 2), py=round(float(wk.pos[1]), 2)))
            elif i in self.in_contact and c > 0.1:
                self.in_contact.discard(i)
        tgt_tr, st = self.ident.target(self.tracker)
        label = self.label_of(tgt_tr.pos, pose_est, pose_true) if tgt_tr is not None else -2
        if self.t > T_ENROL and not pk.done:
            if st == "TRACK" and label >= 1:
                M["wrong_t"] += DT
                if self.prev_label < 1:
                    M["n_wrong_switch"] += 1
            if st != "TRACK" or label == -2:
                M["uncertain_t" if st == "AMBIG" else "lost_t"] += DT
            # is the picker inside the camera image?
            pan, tilt = self.pt_now
            if np.linalg.norm(pk.pos - pose_true[:2]) < 7.0 and PC.in_view(pk.pos, pose_true, pan, tilt, 1.0, 0) and ID.los(pose_true[:2], pk.pos):
                M["in_view"] += 1
            if pk.tag == "transit" and st == "TRACK":
                M["fd_transit"].append(float(np.linalg.norm(pk.pos - pose_true[:2])))
            if self.BH.state == "FOLLOW" and getattr(self.BH, "Lp", None) is not None:
                M.setdefault("lag", []).append(float(self.BH.Lp))
        self.prev_label = label if st == "TRACK" else self.prev_label
        dpk = float(np.linalg.norm(pk.pos - pose_true[:2]))
        self.log.append((round(self.t, 2), *np.round(pose_true, 3), *np.round(pose_est, 3), round(v, 3), round(w, 3),
                         round(self.pt_now[0], 3), round(self.pt_now[1], 3), self.beh, st, tgt_tr.id if tgt_tr is not None else -1,
                         label, round(float(pk.pos[0]), 3), round(float(pk.pos[1]), 3), pk.tag, round(dpk, 3),
                         round(self.ident.confidence, 3), *self.tilt_of_base()))
        if self.rec is not None:
            for tr in self.tracker.tracks:
                lab = self.label_of(tr.pos, pose_est, pose_true)
                g = tr.gait[-1]
                iso = tr.hist[-1][5] if tr.hist and len(tr.hist[-1]) > 5 else 1.0
                self.rec["tracks"].append([round(self.t, 2), tr.id, lab, *np.round(tr.x, 4), round(g[1], 4), tr.hits, round(tr.t_seen, 2),
                                           round(g[2], 4), int(iso), round(tr.t0, 2)])
                if tr.steps and abs(tr.steps[-1][0] - self.t) < 1e-6:
                    self.rec["steps"].append([round(self.t, 2), tr.id, lab, round(tr.steps[-1][1], 4)])
            for i, wk in enumerate(self.W):
                self.rec["gt"].append([round(self.t, 2), i, wk.spec["role"], round(float(wk.pos[0]), 4), round(float(wk.pos[1]), 4),
                                       round(wk.th, 4), round(wk.v, 4), wk.phase, wk.tag, int(wk.away)])
            s = self.scan; self.rec["scans_t"].append(round(self.t, 2)); self.rec["scans"].append(np.asarray(s.ranges, np.float32))

    # ---------------------------------------------------------------- main step
    def step(self):
        pose_true = self.pose_true(); self.loc_step(); pose_est = pose_true + self.e
        self.step_people(pose_true)
        self.perceive(pose_est, pose_true)
        gt = [(i, wk.pos.copy()) for i, wk in enumerate(self.W) if not wk.away]
        self.ident.update(self.tracker, self.t, pose_est, (lambda p: self.label_of(p, pose_est, pose_true)), self)
        if self.rej is not None:
            self.rej.update(self.tracker, self.t, pose_est)
        self.scan_event(pose_est, pose_true)
        self.pose_est_now = pose_est
        v, w = self.control(pose_est)
        if self.t < T_ENROL:
            v, w = 0.0, 0.0                                           # enrolment: the base stands, the camera observes the picker
        # acceleration limits of the base (the planner's rollouts use the same limits; the planar drive of the
        # simulator applies the commanded twist directly)
        prm = NV.P_DEF
        v = float(np.clip(v, self.v - prm.dec * DT, self.v + prm.acc * DT)); w = float(np.clip(w, self.w - prm.alpha * DT, self.w + prm.alpha * DT))
        self.v, self.w = v, w
        tw = Twist(); tw.linear.x = float(v); tw.angular.z = float(w); self.cmd_pub.publish(tw)
        self.gaze(pose_est)
        self.ui_pub.publish(String(data=f"{self.beh}|{self.ident.state}|{self.ident.confidence:.2f}"))
        self.metrics(pose_true, pose_est, v, w)
        if os.environ.get("PF_DEBUG") and self.k % 5 == 0:
            tr, st = self.ident.target(self.tracker); pk = self.W[0]
            near = sorted([(round(float(np.linalg.norm(q.pos - pk.pos)), 2), q.id, q.hits, round(self.t - q.t_seen, 1)) for q in self.tracker.tracks])[:3]
            print(f"{self.t:6.1f} rob {np.round(pose_true, 2)} pk {np.round(pk.pos, 2)} {pk.tag:8s} st {st:6s} beh {self.beh:7s} v {v:.2f} w {w:.2f} "
                  f"last {None if self.ident.last_pos is None else np.round(self.ident.last_pos, 2)} goal {None if self.search_goal is None else np.round(self.search_goal, 2)} near {near}", flush=True)

    def finish(self, reason):
        pk = self.W[0]; pose_true = self.pose_true(); pose_est = pose_true + self.e
        tgt_tr, st = self.ident.target(self.tracker)
        final_label = self.label_of(tgt_tr.pos, pose_est, pose_true) if tgt_tr is not None else -2
        dist_end = float(np.linalg.norm(pk.pos - pose_true[:2]))
        M = self.M; n = max(M["n_steps"], 1); T_act = max(self.t - T_ENROL, 1e-6)
        jerk = np.array(M["jerk"][5:]) if len(M["jerk"]) > 5 else np.zeros(1)
        fd = np.array(M["fd_transit"]) if M["fd_transit"] else np.array([np.nan])
        res = dict(method=A.method, scen=A.scen, seed=A.seed, reason=reason, t_end=round(self.t, 1), picker_done=bool(pk.done or pk.tag == "dispatch"),
                   final_label=final_label, dist_end=round(dist_end, 2), n_contact=M["n_contact"], contact_t=round(M["contact_t"], 1),
                   wrong_t=round(M["wrong_t"], 1), wrong_frac=round(M["wrong_t"] / T_act, 4), n_wrong_switch=M["n_wrong_switch"],
                   uncertain_t=round(M["uncertain_t"], 1), lost_t=round(M["lost_t"], 1), in_view_frac=round(M["in_view"] * DT / T_act, 4),
                   path=round(M["path"], 2), rot=round(M["rot"], 2), work_path=round(M["work_path"], 2), work_rot=round(M["work_rot"], 2),
                   visit_path=round(M["visit_path"], 2), n_starts=M["n_starts"], rms_jerk=round(float(np.sqrt(np.mean(jerk ** 2))), 2),
                   min_clear=round(M["min_clear"], 3), intr_t=round(M["intr_t"], 1), fd_mean=round(float(np.nanmean(fd)), 2),
                   fd_p95=round(float(np.nanpercentile(fd, 95)) if np.isfinite(fd).any() else float("nan"), 2),
                   n_id_events=self.ident.n_events, picker_wait_t=round(pk.wait_robot_t, 1), coworker_wait_t=round(M["cw_wait_t"], 1))
        lag = np.array(M.get("lag") or [np.nan])
        res.update(env=L.ENV, picker_block_t=round(getattr(pk, "robot_block_t", 0.0), 1),
                   coworker_block_t=round(sum(getattr(wk, "robot_block_t", 0.0) for wk in self.W[1:]), 1),
                   lag_mean=round(float(np.nanmean(lag)), 2), lag_p95=round(float(np.nanpercentile(lag, 95)) if np.isfinite(lag).any() else float("nan"), 2),
                   beh_events={k: sum(1 for e in self.BH.events if e[1] == k) for k in ("follow", "hold", "yield", "deadlock", "make_way", "recover")},
                   t_first_follow=self.M["t_first_follow"])
        res.update(handover_wait=getattr(pk, "handover_wait", None), handover_ok=getattr(pk, "handover_ok", None),
                   scans=self.M.get("scans", 0), scan_anchors=self.M.get("scan_anchors", 0), scan_wrong=self.M.get("scan_wrong", 0),
                   verify_follow_t=round(self.M.get("verify_follow_t", 0.0), 1))
        res["contacts"] = self.contacts
        res["success"] = bool(res["picker_done"] and final_label == 0 and dist_end < 3.5 and M["n_contact"] == 0)
        res["step_ms"] = round(float(np.mean(self.step_ms)), 1) if self.step_ms else None
        res["step_ms_p95"] = round(float(np.percentile(self.step_ms, 95)), 1) if self.step_ms else None
        res["steps_done"] = len(self.step_ms); res["steps_expected"] = int(self.t / DT)
        os.makedirs(f"{A.out}/trajectories", exist_ok=True)
        if not A.record:
            with open(f"{A.out}/episodes.jsonl", "a") as fh:
                fh.write(json.dumps(res) + "\n")
        import pandas as pd
        cols = ["t", "x", "y", "yaw", "x_est", "y_est", "yaw_est", "v", "w", "pan", "tilt", "behaviour", "identity_state",
                "target_track", "target_label", "picker_x", "picker_y", "picker_tag", "picker_distance", "confidence", "base_roll", "base_pitch", "base_z"]
        pd.DataFrame(self.log, columns=cols).to_csv(f"{A.out}/trajectories/{A.method}_{L.ENV}_{A.scen}_{A.seed}.csv", index=False)
        if self.ident.events:
            pd.DataFrame(self.ident.events).to_csv(f"{A.out}/trajectories/events_{A.method}_{L.ENV}_{A.scen}_{A.seed}.csv", index=False)
        if self.rec is not None:
            R = self.rec; d = A.record
            pd.DataFrame(R["tracks"], columns=["t", "track_id", "label", "x", "y", "vx", "vy", "leg_separation", "hits", "t_seen", "speed", "isolated", "t_born"]).to_csv(f"{d}/laser_tracks.csv", index=False)
            pd.DataFrame(R["steps"], columns=["t", "track_id", "label", "step_length"]).to_csv(f"{d}/step_estimates.csv", index=False)
            pd.DataFrame(R["cam"], columns=["t", "track_id", "label", "height", "n_points"] + [f"colour_{i:02d}" for i in range(30)]).to_csv(f"{d}/camera_measurements.csv", index=False)
            kpn = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
            pd.DataFrame(R.get("skel", []), columns=["t", "track_id", "label", "score", "vx", "vy"] + [f"{k}_{a}" for k in kpn for a in ("x", "y", "z")]
                         + [f"{k}_{a}" for k in kpn for a in ("u", "v", "c")]).to_csv(f"{d}/skeletons.csv", index=False)
            pd.DataFrame(R["gt"], columns=["t", "person_id", "role", "x", "y", "heading", "speed", "phase", "tag", "left_hall"]).to_csv(f"{d}/people_ground_truth.csv", index=False)
            pd.DataFrame(self.log, columns=cols).to_csv(f"{d}/robot_state.csv", index=False)
            pd.DataFrame(R.get("robot_img", []), columns=["image", "t", "x_est", "y_est", "yaw_est", "pan", "tilt"]).to_csv(f"{d}/images/index.csv", index=False)
            s = self.scan
            np.savez_compressed(f"{d}/laser_scans.npz", t=np.array(R["scans_t"]), ranges=np.array(R["scans"], np.float16),
                                angle_min=s.angle_min, angle_increment=s.angle_increment)
            spec = dict(seed=A.seed, scenario=A.scen, environment=L.ENV,
                        people=[{k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in p.items() if k != "tasks"} | {"tasks": [list(t) for t in p["tasks"]]} for p in self.sc["people"]])
            json.dump(dict(spec=spec, metrics=res), open(f"{d}/episode.json", "w"), indent=1, default=float)
        print(json.dumps(res), flush=True)

def main():
    rclpy.init(); n = Runner()
    if not n.setup():
        print("SPAWN FAILED"); return
    w0 = time.time()
    VR = None
    if os.environ.get("PF_VIDEO"):
        import video_rec; VR = video_rec.Recorder(n, os.environ["PF_VIDEO"])
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.005)
        now = n.now()
        if n.t0 is None:
            n.t0 = now
        n.t = now - n.t0
        if n.t < n.k * DT:
            continue
        # one control step per DT of simulation time; if the computation fell behind, the missed steps are skipped (not
        # executed in a burst at the same simulation time); the people model advances by the elapsed time
        n.k = int(n.t / DT) + 1
        t_w = time.time(); n.step(); n.step_ms.append(1000.0 * (time.time() - t_w))
        if VR is not None:
            VR.frame(n)
        pk = n.W[0]
        if pk.done and pk.tag == "done":
            n.finish("done"); break
        if n.t > A.tmax:
            n.finish("timeout"); break
        if time.time() - w0 > 3.5 * A.tmax + 120:
            n.finish("walltime"); break
    if VR is not None:
        VR.close()
    n.cmd_pub.publish(Twist()); rclpy.shutdown()

if __name__ == "__main__":
    main()
