"""Worker motion model.

Every worker is a unicycle that always walks forward along its heading: direction changes are made by turning
(in place when the heading error is large, otherwise while walking), never by side-stepping or walking backwards.
Each worker has an individual motion signature: preferred walking speed, acceleration and deceleration,
maximum turning rate, slow speed fluctuation and step length (set in the animation through the stride ratio).

A worker executes a task list:
  ("goto", (x, y))            walk to a point along a collision-free path
  ("face", angle)             turn in place to a heading
  ("stand", seconds)          stand still (picking from a shelf, waiting)
  ("visit_robot", seconds)    walk to the robot basket, stand, and continue (used by the picker)
Other people and the robot are handled by slowing down, stopping and, if the way stays blocked, by walking
around them through a lateral detour point.
"""
import math, numpy as np
import layout as L, planner as PL

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

class Worker:
    def __init__(self, spec, rng):
        self.spec = spec; self.rng = rng
        self.p = np.array(spec["start"], float); self.th = float(spec["start_heading"]); self.v = 0.0
        self.tasks = list(spec["tasks"]); self.task = None; self.path = None; self.timer = 0.0
        self.ou = 0.0; self.walking = False; self.done = False; self.wait_t = 0.0; self.detour = None
        self.phase = "idle"                       # idle | walk | turn | stand | wait  (logged as ground truth)
        self.t_start = spec.get("start_delay", 0.0)
        self.visit_return = None; self.away = False; self.visit_stall = 0.0
        self.tag = "idle"                         # ground-truth work tag of the current task (picker routine)
        self._robot = None; self.wait_robot_t = 0.0; self.wait_streak = 0.0

    @property
    def pos(self):
        return self.p

    def _next_task(self):
        if not self.tasks:
            self.done = True; self.task = None; self.tag = "done"
            if self.spec.get("role") == "coworker":                # co-worker leaves the hall through the back door
                self.away = True; self.p = np.array(self.spec.get("parking", (0.0, 25.0)), float); self.v = 0.0
            return
        self.task = self.tasks.pop(0); self.path = None; self.timer = 0.0
        self.tag = self.task[2] if len(self.task) > 2 else self.task[0]
        if self.task[0] == "goto" and not L.free_point(self.task[1], 0.22):   # goals must be reachable
            c = PL._free_near(PL._cell(self.task[1])); self.task = ("goto", (float(PL.XS[c[0]]), float(PL.YS[c[1]])))

    def _stops_next(self):
        """Decelerate to standstill only if the next task is not another walk (natural walking through waypoints)."""
        return not (self.tasks and self.tasks[0][0] == "goto")

    def _blocked(self, others):
        """Nearest other agent inside the walking cone: (distance, agent position) or (inf, None)."""
        best = (math.inf, None)
        for q in others:
            d = q - self.p; r = float(np.linalg.norm(d))
            if r < 1e-3 or r > 2.0:
                continue
            if abs(wrap(math.atan2(d[1], d[0]) - self.th)) < math.radians(40) and r < best[0]:
                best = (r, q)
        return best

    def _walk_to(self, goal, dt, others, stop_at_end=True):
        """One control step towards goal along a planned path. Returns True when the goal is reached.
        Steering: the heading is chosen among small deviations from the path direction so that the walker keeps
        clear of other agents and of the static map (walking forward and turning, never side-stepping)."""
        sp = self.spec
        if self.path is None or np.linalg.norm(self.path[-1] - goal) > 0.3:
            self.path = PL.astar(self.p, np.asarray(goal, float)) if np.linalg.norm(self.p - goal) > 0.5 else np.array([self.p, goal])
        k = int(np.argmin(np.linalg.norm(self.path - self.p, axis=1)))
        tgt = PL.point_at(self.path[k:], 0.7)
        dist_end = float(np.linalg.norm(goal - self.p))
        occupied = any(np.linalg.norm(q - goal) < 0.5 for q in others)   # somebody (or the robot) stands on the goal
        if dist_end < (0.12 if stop_at_end else 0.35) or (occupied and dist_end < 0.95):
            if stop_at_end:
                self.v = 0.0
            return True
        th_path = math.atan2(tgt[1] - self.p[1], tgt[0] - self.p[0])
        # slow fluctuation of the preferred speed (Ornstein-Uhlenbeck)
        self.ou += -self.ou * dt / 3.0 + sp["speed_noise"] * math.sqrt(2 * dt / 3.0) * self.rng.normal()
        v_des = sp["v_pref"] * (1.0 + self.ou)
        near = [q for q in others if np.linalg.norm(q - self.p) < 2.5]
        rob = None if self._robot is None else self._robot[:2]
        ryaw = 0.0 if self._robot is None or len(self._robot) < 3 else float(self._robot[2])
        near_p = [q for q in near if rob is None or np.linalg.norm(q - rob) > 0.05]     # people only
        cur = min([float(np.linalg.norm(q - self.p)) for q in near_p], default=9.0)
        lim = min(0.42, 0.9 * cur)                                  # when already close, only moves that open the gap
        d_rob = float(np.linalg.norm(rob - self.p)) if rob is not None else 9.0
        # clearance to the robot body (0.50 x 0.40 m rectangle): a person keeps 0.25 m (body radius + 5 cm) from it;
        # when already closer, only moves that do not reduce the clearance are allowed
        rvel = getattr(self, "_robot_vel", np.zeros(2))
        def rclear(q, tau=0.0):
            dx, dy = q[0] - rob[0] - rvel[0] * tau, q[1] - rob[1] - rvel[1] * tau; c, s = math.cos(ryaw), math.sin(ryaw)
            xr, yr = abs(c * dx + s * dy) - 0.25, abs(-s * dx + c * dy) - 0.20
            return math.hypot(max(xr, 0.0), max(yr, 0.0)) if (xr > 0 or yr > 0) else -min(-xr, -yr)
        lim_r = min(0.25, 0.9 * rclear(self.p)) if rob is not None else 0.0
        # the picker keeps the assistant robot within reach: slows down and waits when it falls behind
        if sp.get("role") == "picker" and rob is not None and d_rob > 4.0:
            v_des *= max(0.0, (6.5 - d_rob) / 2.5)
            if v_des < 0.1:
                self.wait_robot_t += dt; self.wait_streak += dt
            if self.wait_streak > 8.0 and self.task is not None and self.task[0] == "goto":
                # the robot does not come: the picker walks back to it and then continues the routine
                self.tasks.insert(0, self.task); self.task = ("visit_robot", 1.0, "return"); self.tag = "return"
                self.path = None; self.wait_streak = 0.0; self.visit_return = None
                return False
        else:
            self.wait_streak = 0.0
        best, best_c = None, 1e9
        for d, vs in [(d, vs) for vs in (0.6, 0.3) for d in (0.0, -0.2, 0.2, -0.4, 0.4, -0.6, 0.6, -0.85, 0.85, -1.1, 1.1)]:
            h = th_path + d; u = np.array([math.cos(h), math.sin(h)]); ok = True; amin = 9.0
            for tau in (0.35, 0.7, 1.1):
                q = self.p + u * max(self.v, vs) * tau
                if not L.free_point(q, 0.16):
                    ok = False; break
                for o in near_p:
                    amin = min(amin, float(np.linalg.norm(q - o)))
                if rob is not None and rclear(q, tau) < lim_r:              # the robot moves as well
                    ok = False; break
            if not ok or amin < lim:
                continue
            c = abs(d) + 1.5 * max(0.0, 1.0 - amin) + (0.05 if d > 0 else 0.0) + (0.3 if vs < 0.5 else 0.0)  # pass on the right
            if c < best_c:
                best, best_c, best_v = d, c, vs
        if best is None:                                           # no free heading: stop and wait facing the path
            v_des = 0.0; h_des = th_path; self.wait_t += dt
            if self.wait_t > 4.0:                                  # blocked for long: take another route around the blockage
                blk = [q for q in near if np.linalg.norm(q - self.p) < 1.6]
                P2 = PL.astar(self.p, np.asarray(goal, float), blocked=blk)
                if len(P2) > 2:
                    self.path = P2
                self.wait_t = 0.0
        else:
            h_des = th_path + best; self.wait_t = 0.0
            r, _ = self._blocked(near)
            if r < 1.4:
                v_des *= max(0.35, (r - 0.5) / 0.9)
            v_des = min(v_des, best_v if best_v < 0.5 else v_des)
        e = wrap(h_des - self.th)
        if abs(e) > 1.1 and self.v < 0.25:                         # turn in place first
            self.th = wrap(self.th + float(np.clip(e, -sp["turn_rate"] * dt, sp["turn_rate"] * dt)))
            self.v = max(0.0, self.v - sp["dec"] * dt); self.phase = "turn"
            self._advance(dt); return False
        self.th = wrap(self.th + float(np.clip(2.5 * e, -sp["turn_rate"], sp["turn_rate"])) * dt)
        v_des *= max(0.25, math.cos(e)) ** 2
        if stop_at_end:
            v_des = min(v_des, math.sqrt(2 * sp["dec"] * max(dist_end - 0.05, 0.0)))
        a = sp["acc"] if v_des > self.v else sp["dec"]
        self.v += float(np.clip(v_des - self.v, -a * dt, a * dt))
        self.phase = "walk" if self.v > 0.05 else "wait"
        self._advance(dt)
        return False

    def _advance(self, dt):
        self.p = self.p + self.v * dt * np.array([math.cos(self.th), math.sin(self.th)])
        self.walking = self.v > 0.05

    def step(self, t, dt, robot_xy, others):
        """Advance by dt. `others` are positions of the robot and the other people (for yielding)."""
        self.walking = False; self._robot = None if robot_xy is None else np.asarray(robot_xy, float)
        if self._robot is not None:                                   # robot velocity from successive poses
            prev = getattr(self, "_robot_prev", None)
            self._robot_vel = (self._robot[:2] - prev[:2]) / dt if prev is not None else np.zeros(2)
            self._robot_prev = self._robot.copy()
        if t < self.t_start or self.done:
            self.phase = "idle"; return
        if self.task is None:
            self._next_task()
            if self.done:
                return
        kind = self.task[0]
        if kind == "goto":
            if self._walk_to(np.asarray(self.task[1], float), dt, others, stop_at_end=self._stops_next()):
                self._next_task()
        elif kind == "face":
            e = wrap(self.task[1] - self.th); sp = self.spec
            self.th = wrap(self.th + float(np.clip(e, -sp["turn_rate"] * dt, sp["turn_rate"] * dt)))
            self.v = 0.0; self.phase = "turn"
            if abs(e) < 0.05:
                self._next_task()
        elif kind == "stand":
            self.v = 0.0; self.timer += dt; self.phase = "stand"
            if self.timer >= self.task[1]:
                self._next_task()
        elif kind == "visit_robot":
            # walk to a point 0.75 m in front of the robot basket, stand, then continue with the next task
            if self.visit_return is None:
                self.visit_return = 0.0
            if self.visit_return == 0.0:
                g = np.asarray(robot_xy, float)[:2]
                if np.linalg.norm(g - self.p) <= 0.95:
                    self.v = 0.0; self.visit_return = 1e-6
                else:
                    others_wo_robot = [q for q in others if np.linalg.norm(q - g) > 0.05]
                    rob, self._robot = self._robot, None                  # approaching the basket on purpose
                    self._walk_to(g, dt, others_wo_robot, stop_at_end=False)
                    self._robot = rob
                    # within reach of the basket, or cannot get closer (blocked) for 3 s while near the robot
                    self.visit_stall = self.visit_stall + dt if (self.v < 0.05 and np.linalg.norm(g - self.p) < 1.6) else 0.0
                    if np.linalg.norm(g - self.p) <= 0.95 or self.visit_stall > 3.0:
                        self.v = 0.0; self.visit_return = 1e-6; self.visit_stall = 0.0
            else:
                self.v = 0.0; self.phase = "stand"; self.visit_return += dt
                if self.visit_return >= self.task[1]:
                    self.visit_return = None; self._next_task()
