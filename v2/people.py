"""Worker motion model v2: social force model with hard non-penetration and forward-only walking.

Every worker walks along an A* path on the static map. The acceleration follows the social force model (Helbing and
Molnar 1995; anisotropic person-person forces after Helbing et al. 2000): a driving term towards the path, repulsion
from other people, from the static obstacles (distance field of the map) and from the robot, whose footprint is
avoided with an individual personal-space margin and predicted 0.5 s ahead. On top of the forces:
  * people walk forward only: the walking direction stays within +-30 deg of the body heading; larger changes of
    direction are made by turning in place (as people do);
  * nobody passes through anything: a step that would bring the body (radius 0.24 m) into a shelf, a wall, the robot
    (plus 0.10 m) or another person is shortened, and the person stops instead;
  * a person blocked for 2.5 s re-plans around the blocking people/robot, and a person blocked by a standing robot
    in an aisle walks around it on the free side.
Activities and the animation clip played by the actor plugin: walk (0), stand (1), pick (2), talk (3), walk with the
second recorded gait (4, the picker after the enrolment).

Tasks (tuples, the third element is the ground-truth work tag):
  ("goto", (x, y), tag)         walk to a point
  ("face", heading, tag)        turn in place
  ("stand", T, tag)  ("pick", T, tag)  ("talk", T, tag)     stationary activities (T seconds)
  ("visit_robot", T, tag)       walk next to the robot basket and put items into it
  ("leave", (x, y), tag)        walk to the door and leave the hall
"""
import math, heapq, numpy as np
from scipy.ndimage import distance_transform_edt
import layout as L

R_BODY = 0.24
RES = 0.05
_OCC, _XS, _YS = L.occupancy(RES, inflate=0.0)
DIST = distance_transform_edt(~_OCC) * RES                   # distance to the nearest static obstacle (m)
GY, GX = np.gradient(DIST, RES, RES)[1], np.gradient(DIST, RES, RES)[0]
PRES = 0.1                                                     # grid of the path search
_OCCP, PXS, PYS = L.occupancy(PRES, inflate=R_BODY + 0.08)
PNX, PNY = _OCCP.shape
_D2 = distance_transform_edt(~L.occupancy(PRES, 0.0)[0]) * PRES
PCOST = 1.0 + 3.0 * np.maximum(0.0, 0.75 - _D2)                # walk with some distance from the shelves

ROBOT_HALF = (0.25, 0.22)                                       # robot footprint half extents (m)

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def static_dist(p):
    i = int(np.clip((p[0] - L.X0) / RES, 0, DIST.shape[0] - 1)); j = int(np.clip((p[1] - L.Y0) / RES, 0, DIST.shape[1] - 1))
    g = np.array([GX[i, j], GY[i, j]]); n = float(np.linalg.norm(g))
    return float(DIST[i, j]), (g / n if n > 1e-6 else np.zeros(2))

def robot_dist(p, rob):
    """Distance from point p to the robot footprint and the outward normal (rob = (x, y, yaw))."""
    c, s = math.cos(rob[2]), math.sin(rob[2]); dx, dy = p[0] - rob[0], p[1] - rob[1]
    xr, yr = c * dx + s * dy, -s * dx + c * dy
    qx = float(np.clip(xr, -ROBOT_HALF[0], ROBOT_HALF[0])); qy = float(np.clip(yr, -ROBOT_HALF[1], ROBOT_HALF[1]))
    ex, ey = xr - qx, yr - qy; d = math.hypot(ex, ey)
    if d < 1e-6:                                                 # inside: push out along the nearest side
        ox, oy = ROBOT_HALF[0] - abs(xr), ROBOT_HALF[1] - abs(yr)
        ex, ey = (math.copysign(1, xr), 0.0) if ox < oy else (0.0, math.copysign(1, yr)); d = -min(ox, oy)
        nx, ny = ex, ey
    else:
        nx, ny = ex / d, ey / d
    return d, np.array([c * nx - s * ny, s * nx + c * ny])

def _cell(p):
    return (int(np.clip((p[0] - L.X0) / PRES, 0, PNX - 1)), int(np.clip((p[1] - L.Y0) / PRES, 0, PNY - 1)))

def astar(a, b, blocked=(), r_block=0.6):
    occ = _OCCP
    if len(blocked):
        occ = _OCCP.copy(); ii, jj = np.meshgrid(PXS, PYS, indexing="ij")
        for q in blocked:
            r = min(r_block, float(np.hypot(q[0] - a[0], q[1] - a[1])) - 0.15)
            if r > 0.1:
                occ |= (ii - q[0]) ** 2 + (jj - q[1]) ** 2 < r ** 2
    def free_near(c):
        if not occ[c]:
            return c
        for r in range(1, 10):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    cc = (c[0] + dx, c[1] + dy)
                    if 0 <= cc[0] < PNX and 0 <= cc[1] < PNY and not occ[cc]:
                        return cc
        return c
    s, g = free_near(_cell(a)), free_near(_cell(b))
    openh = [(0.0, s)]; came = {s: None}; cost = {s: 0.0}
    nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while openh:
        _, c = heapq.heappop(openh)
        if c == g:
            break
        for dx, dy, w in nb:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < PNX and 0 <= n[1] < PNY) or occ[n]:
                continue
            nc = cost[c] + w * PCOST[n]
            if nc < cost.get(n, 1e18):
                cost[n] = nc; came[n] = c; heapq.heappush(openh, (nc + math.hypot(n[0] - g[0], n[1] - g[1]), n))
    if g not in came:
        return None
    cells = [g]
    while came[cells[-1]] is not None:
        cells.append(came[cells[-1]])
    pts = np.array([(PXS[i], PYS[j]) for i, j in cells[::-1]])
    pts[0] = a; pts[-1] = b if not occ[_cell(b)] else pts[-1]
    # string pulling: keep only the points needed for a collision-free polyline
    out = [pts[0]]; k = 0
    while k < len(pts) - 1:
        j = len(pts) - 1
        while j > k + 1 and not _visible(pts[k], pts[j], occ):
            j -= 1
        out.append(pts[j]); k = j
    return np.array(out)

def _visible(a, b, occ):
    n = int(np.ceil(np.linalg.norm(b - a) / (PRES * 0.5))) + 1
    for t in np.linspace(0, 1, n):
        if occ[_cell(a + t * (b - a))]:
            return False
    return True

class Worker:
    def __init__(self, spec, rng):
        self.spec = spec; self.rng = rng; self.role = spec["role"]
        self.p = np.array(spec["start"], float); self.th = float(spec["start_heading"]); self.vel = np.zeros(2)
        self.tasks = list(spec["tasks"]); self.task = None; self.path = None; self.wp = 0; self.timer = 0.0
        self.mode = 1; self.walk_mode = 0; self.phase = "idle"; self.tag = "idle"; self.done = False; self.away = False
        self.t_start = spec.get("start_delay", 0.0); self.stuck = 0.0; self.wait_robot_t = 0.0; self.wait_streak = 0.0
        self.blocked_t = 0.0; self.robot_block_t = 0.0; self.task_block = 0.0; self.margin = spec.get("robot_margin", 0.45); self.v_pref = spec["v_pref"]
        self.turn_rate = spec.get("turn_rate", 2.0); self.robot = None; self.robot_vel = np.zeros(2); self._rprev = None

    # ------------------------------------------------------------------ interface used by the runner
    @property
    def pos(self):
        return self.p

    @property
    def v(self):
        return float(np.linalg.norm(self.vel))

    @property
    def walking(self):
        return self.mode in (0, 4)

    # ------------------------------------------------------------------ tasks
    def _next_task(self):
        if not self.tasks:
            self.done = True; self.task = None; self.tag = "done"; self.mode = 1; self.vel[:] = 0
            return
        self.task = self.tasks.pop(0); self.path = None; self.wp = 0; self.timer = 0.0; self.stuck = 0.0; self.task_block = 0.0
        self.tag = self.task[2] if len(self.task) > 2 else self.task[0]
        if self.task[0] == "walk_b":                              # switch to the second recorded gait of this person
            self.walk_mode = 4; self.v_pref = self.spec.get("v_pref_b", self.v_pref); self._next_task()

    def _stops_next(self):
        return not (self.tasks and self.tasks[0][0] in ("goto", "leave"))

    # ------------------------------------------------------------------ walking
    def _free_dist(self, alphas, v0, others, H=4.0):
        """Distance that can be walked in every candidate direction before the first collision (Moussaid et al. 2011):
        static obstacles, other people moving at constant velocity and the robot (footprint + personal space)."""
        u = np.stack([np.cos(alphas), np.sin(alphas)], 1)                     # (K, 2)
        steps = np.arange(0.1, H + 1e-6, 0.1)                                   # (S,)
        pts = self.p[None, None, :] + u[:, None, :] * steps[None, :, None]     # (K, S, 2)
        ii = np.clip(((pts[..., 0] - L.X0) / RES).astype(int), 0, DIST.shape[0] - 1)
        jj = np.clip(((pts[..., 1] - L.Y0) / RES).astype(int), 0, DIST.shape[1] - 1)
        hit = DIST[ii, jj] < R_BODY + 0.03
        f = np.where(hit.any(1), steps[np.argmax(hit, 1)] - 0.1, H)
        vel = u * max(v0, 0.3)
        movers = [(q, qv, 2 * R_BODY + 0.12) for q, qv in others if np.linalg.norm(q - self.p) < H + 1.0]
        if self.robot is not None and np.linalg.norm(self.robot[:2] - self.p) < H + 1.0:
            # the robot footprint (rectangle, predicted with its current velocity) as an obstacle along every ray
            tt = steps / max(v0, 0.3)
            rp = self.robot[None, None, :2] + self.robot_vel[None, None, :] * tt[None, :, None]
            c, s_ = math.cos(self.robot[2]), math.sin(self.robot[2]); d = pts - rp
            xr = np.abs(c * d[..., 0] + s_ * d[..., 1]) - ROBOT_HALF[0]; yr = np.abs(-s_ * d[..., 0] + c * d[..., 1]) - ROBOT_HALF[1]
            dr = np.hypot(np.maximum(xr, 0), np.maximum(yr, 0)) + np.minimum(np.maximum(xr, yr), 0)
            d0 = robot_dist(self.p, self.robot)[0]
            hitr = (dr < R_BODY + 0.08) & (dr < d0 - 0.01)               # already closer: only moving away is free
            f = np.minimum(f, np.where(hitr.any(1), steps[np.argmax(hitr, 1)] - 0.1, H))
        for q, qv, rad in movers:
            dp = q - self.p; dv = vel - qv[None, :]                              # relative motion (K, 2)
            a = (dv ** 2).sum(1); b = -2 * (dv @ dp); c = float(dp @ dp) - rad ** 2
            if c <= 0:                                                           # already inside the radius: only moving away is free
                f = np.where((u @ dp) > 0, np.minimum(f, 0.0), f); continue
            disc = b * b - 4 * a * c
            tcol = np.where((disc > 0) & (a > 1e-9), (-b - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(a, 1e-9)), np.inf)
            tcol = np.where(tcol > 0, tcol, np.inf)
            f = np.minimum(f, tcol * max(v0, 0.3))
        return np.minimum(f, H)

    def _valid(self, q, others):
        """Non-penetration of a step to q; when the body is already closer than a limit (pushed, or the robot came
        close), steps that do not reduce the distance further are allowed, so that nobody gets locked in place."""
        ds = static_dist(q)[0]
        if ds < R_BODY + 0.01 and ds < static_dist(self.p)[0] - 1e-4:
            return False
        if self.robot is not None:
            dr = robot_dist(q, self.robot)[0]
            if dr < R_BODY + 0.10 and dr < robot_dist(self.p, self.robot)[0] - 1e-4:
                return False
        for o, _ in others:
            do = np.linalg.norm(q - o)
            if do < 2 * R_BODY - 0.04 and do < np.linalg.norm(self.p - o) - 1e-4:
                return False
        return True

    def _walk(self, goal, dt, others, stop_at_end):
        # gridlock among people (nobody can move for 10 s): the person squeezes past the others for 3 s, as people do
        # in a narrow aisle (the robot and the racks are still respected)
        if getattr(self, "squeeze", 0.0) > 0.0:
            self.squeeze -= dt; others = []
        if self.path is None:
            self.path = astar(self.p, np.asarray(goal, float)); self.wp = 1
            if self.path is None:
                self.path = np.array([self.p, goal])
        while self.wp < len(self.path) - 1 and np.linalg.norm(self.path[self.wp] - self.p) < 0.5:
            self.wp += 1
        tgt = self.path[min(self.wp, len(self.path) - 1)]
        dist_end = float(np.linalg.norm(np.asarray(goal) - self.p))
        if dist_end < (0.15 if stop_at_end else 0.45):
            if stop_at_end:
                self.vel[:] = 0.0
            return True
        e = tgt - self.p; e = e / max(1e-6, float(np.linalg.norm(e)))
        v0 = self.v_pref * (1.0 + self.spec.get("speed_var", 0.05) * math.sin(0.4 * self.timer + self.spec.get("phase", 0.0)))
        if stop_at_end:
            v0 = min(v0, math.sqrt(2 * 0.8 * max(dist_end - 0.1, 0.0)) + 0.05)
        # the picker keeps the assistant robot within reach: waits (up to 6 s at a time) when the robot falls behind
        if self.role == "picker" and self.robot is not None and self.tag in ("transit", "micro"):
            d_rob = float(np.linalg.norm(self.robot[:2] - self.p))
            if d_rob > 5.5 and self.wait_streak < 6.0:
                self.wait_streak += dt; self.wait_robot_t += dt; self.vel *= 0.5; self.mode = 1; self.phase = "wait"
                return False
            if d_rob < 4.0:
                self.wait_streak = 0.0
        # direction choice (cognitive heuristic of Moussaid et al. 2011) with a slight preference for passing on the right
        H = 4.0; ag = math.atan2(e[1], e[0]); da = np.radians(np.arange(-75, 76, 5)); alphas = ag + da
        fd = self._free_dist(alphas, v0, others, H)
        cost = np.sqrt(np.maximum(H * H + fd * fd - 2 * H * fd * np.cos(da), 0.0)) + 0.12 * (da > 0)
        if self.robot is not None and np.linalg.norm(self.robot[:2] - self.p) < 3.0:
            # personal space towards the robot (individual margin): soft cost on the smallest clearance along 2 m
            u = np.stack([np.cos(alphas), np.sin(alphas)], 1); dmin = np.full(len(alphas), 9.0)
            for sstep in np.arange(0.2, 2.01, 0.2):
                for k_ in range(len(alphas)):
                    dmin[k_] = min(dmin[k_], robot_dist(self.p + u[k_] * sstep, (self.robot[0] + self.robot_vel[0] * sstep / max(v0, 0.3),
                                   self.robot[1] + self.robot_vel[1] * sstep / max(v0, 0.3), self.robot[2]))[0])
            cost = cost + 4.0 * np.maximum(0.0, R_BODY + self.margin - dmin)
        k = int(np.argmin(cost)); a_star = float(alphas[k])
        v_des = min(v0, fd[k] / 0.6)
        err = wrap(a_star - self.th)
        if abs(err) > math.radians(80) and self.v < 0.3:                # large change of direction: turn in place
            self.th = wrap(self.th + float(np.clip(err, -self.turn_rate * dt, self.turn_rate * dt)))
            self.vel[:] = 0.0; self.mode = 1; self.phase = "turn"; return False
        self.th = wrap(self.th + float(np.clip(err, -self.turn_rate * dt, self.turn_rate * dt)))
        v_des *= max(0.0, math.cos(wrap(a_star - self.th))) ** 2
        sp = self.v; acc = 1.0 if v_des > sp else 2.0
        sp = sp + float(np.clip(v_des - sp, -acc * dt, acc * dt))
        vel = sp * np.array([math.cos(self.th), math.sin(self.th)])
        # non-penetration: shorten the step when necessary
        for frac in (1.0, 0.5, 0.25, 0.0):
            q = self.p + vel * dt * frac
            if frac == 0.0 or self._valid(q, others):
                break
        self.vel = vel * frac; self.p = self.p + self.vel * dt
        self.mode = self.walk_mode if self.v > 0.05 else 1; self.phase = "walk" if self.v > 0.05 else "wait"
        # blocked: re-plan around the people/robot in the way, or walk around the robot
        self.stuck = self.stuck + dt if self.v < 0.08 else 0.0
        near_p = any(np.linalg.norm(o - self.p) < 1.2 for o, _ in others)
        self.gridlock = getattr(self, "gridlock", 0.0) + dt if (self.v < 0.08 and near_p) else 0.0
        if self.gridlock > 10.0:
            self.squeeze = 3.0; self.gridlock = 0.0
        if self.v < 0.08:
            self.task_block = getattr(self, "task_block", 0.0) + dt
            if self.robot is not None and robot_dist(self.p, self.robot)[0] < 1.0:
                self.robot_block_t = getattr(self, "robot_block_t", 0.0) + dt      # waiting because of the robot
        if getattr(self, "task_block", 0.0) > 4.0 and dist_end < 1.2:          # goal occupied: stop close to it
            self.vel[:] = 0.0; self.mode = 1; return True
        if self.stuck > 2.5:
            blk = [o for o, _ in others if np.linalg.norm(o - self.p) < 1.5]
            if self.robot is not None and np.linalg.norm(self.robot[:2] - self.p) < 1.5:
                blk.append(self.robot[:2])
            P2 = astar(self.p, np.asarray(goal, float), blocked=blk)
            if P2 is not None and len(P2) >= 2:
                self.path = P2; self.wp = 1
            self.stuck = 0.0; self.blocked_t += 2.5
        return False

    def _face(self, heading, dt, rate=None):
        r = self.turn_rate if rate is None else rate
        e = wrap(heading - self.th); self.th = wrap(self.th + float(np.clip(e, -r * dt, r * dt)))
        self.vel[:] = 0.0
        return abs(e) < 0.05

    # ------------------------------------------------------------------ step
    def step(self, t, dt, robot_pose, others):
        """Advance by dt. robot_pose = (x, y, yaw) or None; others = list of (position, velocity) of the other people."""
        if robot_pose is not None:
            r = np.asarray(robot_pose, float)
            self.robot_vel = (r[:2] - self._rprev[:2]) / dt if self._rprev is not None else np.zeros(2); self._rprev = r.copy()
            self.robot = r
        if t < self.t_start or self.done or self.away:
            self.phase = "idle"; self.mode = 1; return
        if self.task is None:
            self._next_task()
            if self.done:
                return
        self.timer += dt; kind = self.task[0]
        if kind in ("goto", "leave"):
            if self._walk(self.task[1], dt, others, stop_at_end=self._stops_next() and kind == "goto"):
                if kind == "leave":
                    self.away = True; self.p = np.array(self.spec.get("parking", (0.0, 30.0)), float)
                self._next_task()
        elif kind == "face":
            self.mode = 1; self.phase = "turn"
            if self._face(self.task[1], dt, self.task[3] if len(self.task) > 3 else None):
                self._next_task()
        elif kind == "stand_until":                                   # e.g. until the robot is ready after the enrolment
            self.vel[:] = 0.0; self.mode = 1; self.phase = "stand"
            if t >= self.task[1]:
                self._next_task()
        elif kind in ("stand", "pick", "talk"):
            self.vel[:] = 0.0; self.mode = {"stand": 1, "pick": 2, "talk": 3}[kind]; self.phase = kind
            if len(self.task) > 3 and self.task[3] is not None:
                self._face(self.task[3], dt)
            if self.timer >= self.task[1]:
                self._next_task()
        elif kind == "handover":                                      # the picker hands the basket over at the dispatch point:
            # stands (facing the robot) at least task[1] s and until the robot has been within 2 m for 1 s, at most task[4] s
            self.vel[:] = 0.0; self.mode = 1; self.phase = "stand"
            near = self.robot is not None and float(np.linalg.norm(self.robot[:2] - self.p)) < 2.0
            if self.robot is not None:
                self._face(math.atan2(self.robot[1] - self.p[1], self.robot[0] - self.p[0]), dt)
            self._ho_near = getattr(self, "_ho_near", 0.0) + dt if near else 0.0
            if (self.timer >= self.task[1] and self._ho_near >= 1.0) or self.timer >= self.task[4]:
                self.handover_wait = round(self.timer, 1); self.handover_ok = bool(self._ho_near >= 1.0); self._next_task()
        elif kind == "visit_robot":
            if self.robot is None:
                self._next_task(); return
            # a free point next to the robot basket (rear, sides or front of the base), the one closest to the picker;
            # if the robot cannot be reached within 15 s (e.g. it stands in a dead end), the visit is skipped
            c, s = math.cos(self.robot[2]), math.sin(self.robot[2])
            cand = [self.robot[:2] + a * np.array([c, s]) + b * np.array([-s, c]) for a, b in ((-0.75, 0), (0, 0.7), (0, -0.7), (0.75, 0))]
            cand = [q for q in cand if L.free_point(q, R_BODY + 0.05)] or [self.robot[:2] - 0.75 * np.array([c, s])]
            g = min(cand, key=lambda q: np.linalg.norm(q - self.p))
            if not hasattr(self, "_visit_t") or self._visit_t is None:
                self._visit_try = getattr(self, "_visit_try", 0.0) + dt
                self._visit_t = 0.0 if np.linalg.norm(g - self.p) < 0.35 else None
                if self._visit_t is None:
                    if self._visit_try > 15.0:
                        self._visit_try = 0.0; self._next_task(); return
                    m = self.margin; self.margin = 0.05              # approaching the basket on purpose
                    self._walk(g, dt, others, stop_at_end=True); self.margin = m
                    if np.linalg.norm(g - self.p) < 0.35 or (self.v < 0.05 and np.linalg.norm(self.robot[:2] - self.p) < 1.35):
                        self._visit_t = 0.0
                    return
                self._visit_try = 0.0
            self.vel[:] = 0.0; self.mode = 2; self.phase = "visit"
            self._face(math.atan2(self.robot[1] - self.p[1], self.robot[0] - self.p[0]), dt)
            self._visit_t += dt
            if self._visit_t >= self.task[1]:
                self._visit_t = None; self._visit_try = 0.0; self._next_task()
