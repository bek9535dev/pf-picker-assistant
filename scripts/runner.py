"""One experiment episode: Gazebo warehouse with animated workers + the picker-assistant robot (ROS 2 node).

Usage:  run_gz.sh <world> runner.py --method PROPOSED --scen S3 --seed 1 [--record DIR] [--frames DIR]

Methods
  PROPOSED   multi-cue identification (motion signature + clothing colour + body height) with explicit ambiguity
             handling, hold-follow behaviour (Algorithm 1) and active pan-tilt gaze with search (Algorithm 2)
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
import argparse, json, math, os, time, numpy as np, rclpy, cv2
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Pose, Vector3, Vector3Stamped
from std_msgs.msg import String
from gazebo_msgs.srv import SpawnEntity
import sim_utils as U, perception as PC, planner as PL, scenario as S, layout as L, people as P, identity as ID

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="PROPOSED"); ap.add_argument("--scen", default="S1"); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=_PF + "/results"); ap.add_argument("--record", default="")
ap.add_argument("--frames", default=""); ap.add_argument("--tmax", type=float, default=300.0)
A = ap.parse_args()
DT = 0.1
CFG = {
    "PROPOSED":  dict(ident="fusion", motion=True, hold=True, active_cam=True, side=True),
    "NO_MOTION": dict(ident="fusion", motion=False, hold=True, active_cam=True, side=True),
    "NO_HOLD":   dict(ident="fusion", motion=True, hold=False, active_cam=True, side=False),
    "NO_SIDE":   dict(ident="fusion", motion=True, hold=True, active_cam=True, side=False),
    "FIXED_CAM": dict(ident="fusion", motion=True, hold=True, active_cam=False, side=True),
    "APP_REID":  dict(ident="appearance", motion=False, hold=False, active_cam=False, side=False),
    "BOOST":     dict(ident="boost", motion=False, hold=False, active_cam=False, side=False),
    "POS_GATE":  dict(ident="position", motion=False, hold=False, active_cam=False, side=False),
    "ORACLE":    dict(ident="oracle", motion=True, hold=True, active_cam=True, side=True),
}[A.method]
D_STAR = 1.3            # following distance (path length to the picker), m
HOLD_R = 1.2            # hold radius around the anchor (picker position when the robot stopped), m
D_OUT = 2.0             # distance above which a picker displaced beyond the hold radius is followed, m
D_MAX = 3.2             # distance that always triggers following, m
T_CONFIRM = 0.8         # persistence of the follow condition, s
FIXED_TILT = 0.15       # tilt of the fixed forward camera of the baselines (slightly down), rad
LOC_SIG = (0.03, 0.010) # localisation error (position m, heading rad), Ornstein-Uhlenbeck with 2 s correlation

def foot_dist(pose, c, r=0.20):
    """Clearance between the robot footprint (0.50 x 0.40 m) and a person disc of radius r."""
    dx, dy = c[0] - pose[0], c[1] - pose[1]
    xr = math.cos(pose[2]) * dx + math.sin(pose[2]) * dy; yr = -math.sin(pose[2]) * dx + math.cos(pose[2]) * dy
    ex = max(abs(xr) - 0.25, 0.0); ey = max(abs(yr) - 0.20, 0.0)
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
        self.ident = ID.make(CFG["ident"], CFG["motion"])
        self.e = np.zeros(3); self.t0 = None; self.t = 0.0; self.k = 0; self.v = 0.0; self.w = 0.0
        self.beh = "HOLD"; self.anchor = None; self.cond_t = 0.0; self.blocked_t = 0.0; self.path = None; self.side_goal = None; self.side_t0 = 0.0
        self.turning = [False]; self.trail = []; self.trail_id = None; self.t_path = -1e9; self.path_tgt = None
        self.pan_cmd = 0.0; self.tilt_cmd = FIXED_TILT; self.search_t0 = None; self.search_goal = None
        self.last_rgb_stamp = None; self.pt_now = (0.0, 0.0)
        self.M = dict(wrong_t=0.0, uncertain_t=0.0, lost_t=0.0, n_wrong_switch=0, in_view=0, n_steps=0, path=0.0, rot=0.0,
                      work_path=0.0, work_rot=0.0, visit_path=0.0, n_starts=0, min_clear=9.0, intr_t=0.0, contact_t=0.0,
                      n_contact=0, fd_transit=[], jerk=[], n_id_events=0, t_first_follow=None, cw_wait_t=0.0)
        self.prev_label = 0; self.moving = False; self.prev_v = 0.0; self.prev_a = 0.0; self.in_contact = set()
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
        ok = U.spawn(self, self.spawn_cli, "robot", open(U.ROBOT_URDF).read(), *S.ROBOT0)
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

    def label_of(self, p_est, pose_est, pose_true, gate=0.6):
        """Ground-truth identity of an estimated position: index of the nearest worker (0 = picker) or -1."""
        rel = p_est - pose_est[:2]; dth = pose_true[2] - pose_est[2]; c, s = math.cos(dth), math.sin(dth)
        pt = pose_true[:2] + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        d = [np.linalg.norm(pt - w.pos) if not w.away else 99 for w in self.W]
        i = int(np.argmin(d)); return i if d[i] < gate else -1

    # ---------------------------------------------------------------- workers
    def step_people(self, pose_true):
        rob = pose_true[:2]
        for i, w in enumerate(self.W):
            w.step(self.t, DT, pose_true.copy(), [rob] + [o.pos for j, o in enumerate(self.W) if j != i and not o.away])
            m = Pose(); m.position.x = float(w.pos[0]); m.position.y = float(w.pos[1]); m.position.z = 0.0 if w.walking else 1.0
            m.orientation.z = math.sin(w.th / 2); m.orientation.w = math.cos(w.th / 2)
            m.orientation.x = float(S.stride_ratio(S.step_at(w.spec, w.v)))     # speed-dependent step length
            self.apub[i].publish(m)

    # ---------------------------------------------------------------- perception
    def perceive(self, pose_est, pose_true):
        s = self.scan
        pts = PC.scan_points(s.ranges, s.angle_min, s.angle_increment)
        guide = [tr.pos + tr.vel * DT for tr in self.tracker.tracks if tr.hits >= 3 and self.t - tr.t_seen < 0.5]
        dets = PC.detect_people(pts, pose_est, guide)
        self.tracker.step(dets, self.t, DT)
        self.scan_w = PC.to_world(pts, pose_est) if len(pts) else np.zeros((0, 2))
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
                if self.rec is not None and self.k % 10 == 0:
                    n = self.rec["n_img"]; self.rec["n_img"] += 1
                    cv2.imwrite(f"{A.record}/images/rgb_{n:04d}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    dm = np.nan_to_num(dep, nan=0.0, posinf=0.0); cv2.imwrite(f"{A.record}/images/depth_{n:04d}.png", (np.clip(dm, 0, 65) * 1000).astype(np.uint16))
                    self.rec["robot_img"] = self.rec.get("robot_img", []) + [[n, round(self.t, 2), *np.round(pose_img, 3), round(pan, 4), round(tilt, 4)]]
                if A.frames and self.k % 10 == 0:
                    os.makedirs(A.frames, exist_ok=True)
                    cv2.imwrite(f"{A.frames}/robot_camera_{self.k:05d}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # ---------------------------------------------------------------- behaviour (Algorithm 1) and motion control
    def static_obs(self, pose_est):
        near = np.hypot(PL.MAP_PTS[:, 0] - pose_est[0], PL.MAP_PTS[:, 1] - pose_est[1]) < 3.5
        mp = PL.MAP_PTS[near]; sw = self.scan_w
        if len(sw):
            sw = sw[np.hypot(sw[:, 0] - pose_est[0], sw[:, 1] - pose_est[1]) < 3.5]
            # laser points that belong to tracked people are handled as moving obstacles
            for tr in self.tracker.tracks:
                if len(sw):
                    sw = sw[np.hypot(sw[:, 0] - tr.pos[0], sw[:, 1] - tr.pos[1]) > 0.35]
        parts = [np.c_[mp, np.full(len(mp), 0.06)]]
        if len(sw):
            parts.append(np.c_[sw, np.full(len(sw), 0.05)])
        return np.vstack(parts)

    def free_scan(self, pose_est):
        """Laser points that are not on the static map (unmapped obstacles and people's legs): used by the path
        tracker as a last-resort safety layer in the swept corridor of the base."""
        sw = self.scan_w
        if not len(sw):
            return sw
        sw = sw[np.hypot(sw[:, 0] - pose_est[0], sw[:, 1] - pose_est[1]) < 3.0]
        return sw[~PC.in_static_many(sw, 0.08)]

    def drive_path(self, pose_est, goal, vmax=1.5, exclude=None, path=None):
        """Track a path to `goal` (the given path, e.g. the picker's footprint trail, or the global A* path); if people
        block the way for more than 1.5 s, re-plan around them."""
        if path is None:
            path, Lp = self.path_to(pose_est, goal)
        # every tracked person (the picker included) is a moving obstacle
        ppl = [(tr.pos.copy(), tr.vel.copy()) for tr in self.tracker.tracks]
        v, w, blocked = PL.follow_path(pose_est, self.v, path, ppl, self.free_scan(pose_est), vmax, turning=self.turning)
        self.blocked_t = self.blocked_t + DT if blocked else 0.0
        if self.blocked_t > 1.5:
            blk = [q for (q, _) in ppl if np.linalg.norm(q - pose_est[:2]) < 2.0]
            P2 = PL.astar(pose_est[:2], goal, blocked=blk, r_block=0.62)
            if len(P2) > 2 and PL.path_len(P2) < 3.0 * max(PL.path_len(path), 1.0) + 6.0:
                self.path = P2; self.t_path = self.t + 3.0; self.path_tgt = goal.copy()
            self.blocked_t = 0.0
        return v, w

    def update_trail(self, tr, pose_est):
        """Footprint trail of the picker (points 0.15 m apart), reset when the followed track changes."""
        if self.trail_id != tr.id:
            self.trail = [pose_est[:2].copy()]; self.trail_id = tr.id
        if np.linalg.norm(tr.pos - self.trail[-1]) > 0.15:
            self.trail.append(tr.pos.copy())
        self.trail = self.trail[-400:]

    def trail_path(self, pose_est):
        if len(self.trail) < 3:
            return None
        T = np.array(self.trail); k = int(np.argmin(np.linalg.norm(T - pose_est[:2], axis=1)))
        if np.linalg.norm(T[k] - pose_est[:2]) > 0.6 or not ID.los(pose_est[:2], T[min(k + 1, len(T) - 1)]):
            return None
        P = np.vstack([pose_est[:2], T[k + 1:]]) if k + 1 < len(T) else None
        return P if P is not None and len(P) >= 2 else None

    def path_to(self, pose_est, tgt):
        if self.path is None or self.t - self.t_path > 1.0 or np.linalg.norm(self.path_tgt - tgt) > 0.4:
            self.path = PL.astar(pose_est[:2], tgt); self.t_path = self.t; self.path_tgt = tgt.copy()
        k = int(np.argmin(np.linalg.norm(self.path - pose_est[:2], axis=1)))
        return self.path[k:], PL.path_len(self.path[k:])

    def control(self, pose_est):
        """Returns (v, w) and the behaviour state."""
        tgt_tr, conf_state = self.ident.target(self.tracker)
        fixed = not CFG["active_cam"]
        if tgt_tr is None or conf_state != "TRACK":
            return self.search(pose_est, conf_state)
        self.search_t0 = None; self.search_goal = None
        if self.beh == "SEARCH":
            self.beh = "FOLLOW"; self.cond_t = 0.0
        tp = tgt_tr.pos.copy(); tv = tgt_tr.vel.copy()
        self.update_trail(tgt_tr, pose_est)
        path, Lp = self.path_to(pose_est, tp)
        d = float(np.linalg.norm(tp - pose_est[:2]))
        bear = U.wrap(math.atan2(tp[1] - pose_est[1], tp[0] - pose_est[0]) - pose_est[2])
        if CFG["hold"]:
            if self.beh == "HOLD":
                if self.anchor is None:
                    self.anchor = tp.copy()
                disp = float(np.linalg.norm(tp - self.anchor))
                radial = float((tp - pose_est[:2]) @ tv) / max(d, 1e-3)          # speed of moving away
                cond = (disp > HOLD_R and Lp > D_OUT) or Lp > D_MAX or (disp > 0.6 and radial > 0.4 and Lp > D_STAR + 0.4)
                self.cond_t = self.cond_t + DT if cond else 0.0
                if self.cond_t >= T_CONFIRM or Lp > D_MAX + 0.8:
                    self.beh = "FOLLOW"; self.cond_t = 0.0
            elif self.beh == "FOLLOW":
                slow = float(np.linalg.norm(tv)) < 0.2
                self.cond_t = self.cond_t + DT if (slow and Lp < D_STAR + 0.35) or Lp < D_STAR else 0.0
                if self.cond_t >= 0.6:
                    self.beh = "HOLD"; self.anchor = tp.copy(); self.cond_t = 0.0
                    self.side_goal = self.hold_pose(pose_est, tp) if CFG["side"] else None
        else:
            self.beh = "FOLLOW" if Lp > D_STAR + 0.15 else ("FOLLOW" if self.beh == "FOLLOW" and Lp > D_STAR else "HOLD")
        if self.beh == "FOLLOW":
            if self.M["t_first_follow"] is None:
                self.M["t_first_follow"] = self.t
            # path: the picker's own footprint trail (collision-free by construction) when it is continuous and starts
            # near the robot, otherwise the global A* path; goal: the point that lies D_STAR before the picker
            tr_path = self.trail_path(pose_est)
            if tr_path is not None:
                path, Lp = tr_path, PL.path_len(tr_path)
            goal = PL.point_at(path, max(0.0, Lp - D_STAR)) if Lp > D_STAR else pose_est[:2].copy()
            if Lp <= D_STAR:
                return self.drive_path(pose_est, goal, exclude=tgt_tr.id, path=np.array([pose_est[:2], goal]))
            k = int(np.argmin(np.linalg.norm(path - goal, axis=1)))
            sub = np.vstack([path[:k + 1], goal]) if k + 1 < len(path) else path
            return self.drive_path(pose_est, goal, exclude=tgt_tr.id, path=sub)
        # HOLD: the base stands still (after an optional side step that keeps the aisle passable); with a fixed
        # camera the base turns in place to keep the picker in view
        if self.beh == "HOLD" and getattr(self, "side_goal", None) is not None:
            if self.t - self.side_t0 > 10.0:
                self.side_goal = None
            elif not self.side_reached:
                if np.linalg.norm(self.side_goal - pose_est[:2]) < 0.10:
                    self.side_reached = True
                else:
                    return self.drive_path(pose_est, self.side_goal, vmax=0.4, exclude=tgt_tr.id)
            if self.side_goal is not None:                             # align the base with the aisle
                e = U.wrap(self.side_yaw - pose_est[2])
                if abs(e) > 0.12:
                    return 0.0, float(np.clip(2.0 * e, -1.2, 1.2)) if self.can_rotate(pose_est) else 0.0
                self.side_goal = None
        if fixed and abs(bear) > 0.35:
            return 0.0, float(np.clip(1.5 * bear, -1.2, 1.2)) if self.can_rotate(pose_est) else 0.0
        if CFG["side"] and not fixed and self.beh == "HOLD" and self.in_narrow_aisle(pose_est[:2]):
            ax = 0.0 if abs(U.wrap(pose_est[2])) < math.pi / 2 else math.pi   # keep the base aligned with the aisle
            e = U.wrap(ax - pose_est[2])
            if abs(e) > 0.15 and self.can_rotate(pose_est):
                return 0.0, float(np.clip(2.0 * e, -1.2, 1.2))
        return 0.0, 0.0

    def can_rotate(self, pose_est):
        ppl = [(tr.pos.copy(), tr.vel.copy()) for tr in self.tracker.tracks]
        return PL.rotation_ok(pose_est, ppl, self.free_scan(pose_est))

    def in_narrow_aisle(self, p):
        xa, xb = L.RACK_CX[0] - L.RACK_L / 2, L.RACK_CX[-1] + L.RACK_L / 2
        return xa < p[0] < xb and any(abs(p[1] - y) < 0.66 for y in L.AISLE_Y[1:5])

    def hold_pose(self, pose_est, tp):
        """Passability-aware hold position (part of the local navigation algorithm). Inside a narrow aisle between two
        shelving rows the robot shifts towards the shelf face on the side opposite to the picker, leaving a free
        corridor of at least 0.75 m for co-workers, while it keeps the line of sight to the picker. Returns the
        hold point or None (wide cross-aisles, or the shift is not needed / not free)."""
        p = pose_est[:2]
        xa, xb = L.RACK_CX[0] - L.RACK_L / 2, L.RACK_CX[-1] + L.RACK_L / 2
        if not (xa + 0.3 < p[0] < xb - 0.3):
            return None
        faces = sorted([y + s * L.RACK_D / 2 for y in L.ROW_Y for s in (-1, 1)])
        lo = max([f for f in faces if f < p[1]], default=None); hi = min([f for f in faces if f > p[1]], default=None)
        if lo is None or hi is None or hi - lo > 1.6:                   # outer aisles next to the walls are wide
            return None
        yc = 0.5 * (lo + hi)
        side = -1.0 if tp[1] > yc + 0.05 else (1.0 if tp[1] < yc - 0.05 else (-1.0 if p[1] <= yc else 1.0))
        y_t = lo + 0.33 if side < 0 else hi - 0.33
        dirx = 1.0 if tp[0] >= p[0] else -1.0                            # shift diagonally (no side-stepping base)
        g = np.array([p[0] + dirx * 0.45, y_t])
        if abs(y_t - p[1]) < 0.12 or np.linalg.norm(g - tp) < 0.85 or not ID.los(g, tp):
            return None
        self.side_t0 = self.t; self.side_reached = False; self.side_yaw = 0.0 if dirx > 0 else math.pi
        return g

    def search(self, pose_est, state):
        """Robot behaviour while the identity is uncertain or the picker is lost (Algorithm 2, base part).
        AMBIG with visible candidates: hold position while the camera observes the candidates.
        LOST (or AMBIG without candidates): visit the aisle-graph nodes closest to the predicted picker position
        (last position + last velocity x 1.5 s), nearest first; at every node hold for 1.5 s while the camera sweeps
        (active camera) or the base turns (fixed camera)."""
        self.anchor = None; self.cond_t = 0.0
        if state == "AMBIG" and getattr(self.ident, "n_cands", 1) > 0:
            self.beh = "HOLD"; self.search_t0 = None
            return 0.0, 0.0
        self.beh = "SEARCH"
        last = self.ident.last_pos
        if self.search_t0 is None:
            self.search_t0 = self.t; self.search_nodes = []; self.node_t = None; self.search_visited = 0
            if last is not None:
                pred = last + self.ident.last_vel * 1.5
                if not L.free_point(pred, 0.3):
                    pred = last
                order = np.argsort(np.linalg.norm(S.V - pred, axis=1))
                self.search_nodes = [pred] + [S.V[i] for i in order[:5] if np.linalg.norm(S.V[i] - pred) < 7.0]
        if not self.search_nodes:                                    # widen the search: remaining aisle-graph nodes
            ref = last if last is not None else pose_est[:2]
            self.search_visited = getattr(self, "search_visited", 0) + 1
            order = np.argsort(np.linalg.norm(S.V - ref, axis=1))
            k0 = 6 * self.search_visited
            self.search_nodes = [S.V[i] for i in order[k0 % len(order):k0 % len(order) + 6]]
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
            if aim is not None:
                self.pan_cmd, self.tilt_cmd = PC.gaze_angles(aim, pose_est, 1.0)
            else:                                                        # search: continuous 360 deg sweep
                self.pan_cmd = U.wrap(self.pt_now[0] + 0.25); self.tilt_cmd = 0.10
        v = Vector3(); v.x = float(self.pan_cmd); v.y = float(self.tilt_cmd); self.pt_pub.publish(v)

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
        if self.t > 5.5 and not pk.done:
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
        self.prev_label = label if st == "TRACK" else self.prev_label
        dpk = float(np.linalg.norm(pk.pos - pose_true[:2]))
        self.log.append((round(self.t, 2), *np.round(pose_true, 3), *np.round(pose_est, 3), round(v, 3), round(w, 3),
                         round(self.pt_now[0], 3), round(self.pt_now[1], 3), self.beh, st, tgt_tr.id if tgt_tr is not None else -1,
                         label, round(float(pk.pos[0]), 3), round(float(pk.pos[1]), 3), pk.tag, round(dpk, 3),
                         round(self.ident.confidence, 3)))
        if self.rec is not None:
            for tr in self.tracker.tracks:
                lab = self.label_of(tr.pos, pose_est, pose_true)
                g = tr.gait[-1]
                self.rec["tracks"].append([round(self.t, 2), tr.id, lab, *np.round(tr.x, 4), round(g[1], 4), tr.hits])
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
        v, w = self.control(pose_est)
        if self.t < 5.5:
            v, w = 0.0, 0.0                                           # enrolment: the picker stands in front of the robot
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
        M = self.M; n = max(M["n_steps"], 1); T_act = max(self.t - 5.5, 1e-6)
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
                   n_id_events=self.ident.n_events, payload=self.sc["payload"], picker_wait_t=round(pk.wait_robot_t, 1), coworker_wait_t=round(M["cw_wait_t"], 1))
        res["contacts"] = self.contacts
        res["success"] = bool(res["picker_done"] and final_label == 0 and dist_end < 3.5 and M["n_contact"] == 0)
        os.makedirs(f"{A.out}/trajectories", exist_ok=True)
        if not A.record:
            with open(f"{A.out}/episodes.jsonl", "a") as fh:
                fh.write(json.dumps(res) + "\n")
        import pandas as pd
        cols = ["t", "x", "y", "yaw", "x_est", "y_est", "yaw_est", "v", "w", "pan", "tilt", "behaviour", "identity_state",
                "target_track", "target_label", "picker_x", "picker_y", "picker_tag", "picker_distance", "confidence"]
        pd.DataFrame(self.log, columns=cols).to_csv(f"{A.out}/trajectories/{A.method}_{A.scen}_{A.seed}.csv", index=False)
        if self.ident.events:
            pd.DataFrame(self.ident.events).to_csv(f"{A.out}/trajectories/events_{A.method}_{A.scen}_{A.seed}.csv", index=False)
        if self.rec is not None:
            R = self.rec; d = A.record
            pd.DataFrame(R["tracks"], columns=["t", "track_id", "label", "x", "y", "vx", "vy", "leg_separation", "hits"]).to_csv(f"{d}/laser_tracks.csv", index=False)
            pd.DataFrame(R["steps"], columns=["t", "track_id", "label", "step_length"]).to_csv(f"{d}/step_estimates.csv", index=False)
            pd.DataFrame(R["cam"], columns=["t", "track_id", "label", "height", "n_points"] + [f"colour_{i:02d}" for i in range(30)]).to_csv(f"{d}/camera_measurements.csv", index=False)
            pd.DataFrame(R["gt"], columns=["t", "person_id", "role", "x", "y", "heading", "speed", "phase", "tag", "left_hall"]).to_csv(f"{d}/people_ground_truth.csv", index=False)
            pd.DataFrame(self.log, columns=cols).to_csv(f"{d}/robot_state.csv", index=False)
            pd.DataFrame(R.get("robot_img", []), columns=["image", "t", "x_est", "y_est", "yaw_est", "pan", "tilt"]).to_csv(f"{d}/images/index.csv", index=False)
            s = self.scan
            np.savez_compressed(f"{d}/laser_scans.npz", t=np.array(R["scans_t"]), ranges=np.array(R["scans"], np.float16),
                                angle_min=s.angle_min, angle_increment=s.angle_increment)
            spec = dict(seed=A.seed, scenario=A.scen, payload_kg=self.sc["payload"],
                        people=[{k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in p.items() if k != "tasks"} | {"tasks": [list(t) for t in p["tasks"]]} for p in self.sc["people"]])
            json.dump(dict(spec=spec, metrics=res), open(f"{d}/episode.json", "w"), indent=1, default=float)
        print(json.dumps(res), flush=True)

def main():
    rclpy.init(); n = Runner()
    if not n.setup():
        print("SPAWN FAILED"); return
    w0 = time.time()
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.005)
        now = n.now()
        if n.t0 is None:
            n.t0 = now
        n.t = now - n.t0
        if n.t < n.k * DT:
            continue
        n.k += 1
        n.step()
        pk = n.W[0]
        if pk.done and pk.tag == "done":
            n.finish("done"); break
        if n.t > A.tmax:
            n.finish("timeout"); break
        if time.time() - w0 > 3.5 * A.tmax + 120:
            n.finish("walltime"); break
    n.cmd_pub.publish(Twist()); rclpy.shutdown()

if __name__ == "__main__":
    main()
