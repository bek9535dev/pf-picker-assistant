"""Hold-follow behaviour of the robot (Algorithm 1 of the paper), v2, on top of the local navigation (nav.py).

States
  HOLD     the picker works near the robot: the base stands still (or parks at the side of a narrow passage so
           that co-workers can pass) and only the pan-tilt camera follows the picker ("neck" behaviour). Turning,
           fidgeting, small repositioning along the shelf and visits to the basket do not move the base.
  FOLLOW   the picker walks away: the robot follows at the path distance d* = 1.3 m (measured along the walking
           distance of the navigation function, not as a straight line), with a reference speed that closes the
           distance error and matches the picker's speed.
  YIELD    a co-worker approaches head-on in a passage narrower than 1.7 m: the robot pulls over to the side with
           more room and waits until the co-worker has passed (max 8 s).
  RETREAT  deadlock (robot and a co-worker in front of it both blocked for 3 s): the robot backs into the nearest
           pocket off the co-worker's way and waits until the way is clear (max 8 s).
  SEARCH   identity uncertain or picker lost (handled by the runner's search; this module only reports it).

Leave intention (HOLD -> FOLLOW), all conditions confirmed for 0.6 s:
  (a) the picker is displaced more than R_hold = 1.0 m from the anchor (position when the robot stopped) and the
      path distance exceeds d_out = 2.2 m; or
  (b) the picker walks away: speed above 0.5 m/s, velocity component away from the robot above 0.35 m/s, predicted
      position in 1 s beyond the hold radius, and path distance above d* + 0.4 m; or
  (c) the path distance exceeds d_max = 3.0 m (always follow).
Stop (FOLLOW -> HOLD): the picker is slow (below 0.2 m/s) and the path distance is below d* + 0.4 m for 0.6 s, or
the robot has reached d* while the picker stands."""
import math, numpy as np
import nav as N
import layout as L

D_STAR, D_MIN, HOLD_R, D_OUT, D_MAX, T_CONF = 1.3, 0.9, 1.0, 2.2, 3.0, 0.6

class Behaviour:
    def __init__(self, prm=N.P_DEF, hold=True, give_way=True, deadlock=True, park=True, intent="rule", p_thr=0.8, t_conf_model=0.3):
        self.state = "HOLD"; self.anchor = None; self.cond_t = 0.0; self.nf = None; self.nf_goal = None; self.nf_t = -9.0
        self.prm = prm; self.hold = hold; self.give_way = give_way; self.deadlock = deadlock; self.park = park
        self.pocket = None; self.parked = False; self.yield_t0 = None; self.yield_who = None; self.block_t = 0.0
        self.retreat_t0 = None; self.events = []; self.last_info = {}
        self.intent = intent; self.p_thr = p_thr; self.t_conf_model = t_conf_model   # leave intention: rule or picker-state model

    def _nf_to(self, t, goal, force=False):
        if force or self.nf is None or np.linalg.norm(goal - self.nf_goal) > 0.25 or t - self.nf_t > 1.0:
            self.nf = N.NavFunction(goal); self.nf_goal = np.array(goal, float); self.nf_t = t
        return self.nf

    def _drive(self, pose, v, w, nf, d_goal, people, pts, target=None, v_ref=None):
        rec = getattr(self, "recover_until", -1.0) > getattr(self, "t_now", 0.0)
        vc, wc, info = N.evaluate(pose, v, w, nf, d_goal, people, pts, target=target, v_ref=v_ref, prm=self.prm, force_escape=rec)
        self.last_info = info
        return vc, wc, info

    def step(self, t, pose, v, w, tgt, people, pts):
        """tgt: dict(p, v) of the followed picker (or None); people: list of dict(p, v, walking, target, id) of all
        tracked people including the picker; pts: unmapped laser points. Returns (v, w, state)."""
        if tgt is None:
            self.state = "SEARCH"; return 0.0, 0.0, self.state
        tp = np.asarray(tgt["p"], float); tv = np.asarray(tgt["v"], float); sp = float(np.linalg.norm(tv))
        nf = self._nf_to(t, tp)
        # walking length to the picker along the descent path, and the navigation-function level of the following point
        Lp, self.f_star = nf.follow_level(np.asarray(pose[:2], float), D_STAR); self.Lp = Lp
        d_eu = float(np.linalg.norm(tp - pose[:2]))
        others = [q for q in people if not q.get("target")]
        # ------------------------------------------------------------ interaction rules (yield / retreat)
        if self.state == "YIELD":
            out = self._yield(t, pose, v, w, people, pts, others)
            if out is not None:
                return out
        if self.state == "RETREAT":
            out = self._retreat(t, pose, v, w, people, pts, others)
            if out is not None:
                return out
        # give way to co-workers coming head-on in passages narrower than 1.7 m
        if self.give_way and self.state in ("FOLLOW", "HOLD") and self._head_on(pose, others):
            self.state = "YIELD"; self.yield_t0 = t; self.events.append((t, "yield")); self.pocket = None
            out = self._yield(t, pose, v, w, people, pts, others)
            if out is not None:
                return out
        # ------------------------------------------------------------ make way while holding
        self._track_history(t, people)
        # never enclose a person: if a person near the robot can no longer reach the rest of the hall because of the
        # base (a dead end, a corner between loads), move to the nearest spot that leaves everybody an exit
        if self.give_way and self.state == "HOLD" and (self.pocket is None or self.parked) and t - getattr(self, "_trap_t", -9.0) > 1.0:
            self._trap_t = t
            near = [q for q in people if float(N.footprint_dist(q["p"], pose)) < 2.5]
            if any(N.traps(q["p"], pose) for q in near):
                pk = self._free_spot(pose, tp, near)
                if pk is not None:
                    self.pocket = pk; self.parked = False; self.events.append((t, "unblock"))
        if self.give_way and self.state == "HOLD" and (self.pocket is None or self.parked) and not tgt.get("hmi"):
            q = self._blocked_person(t, pose, people)
            if q is not None:
                pk = self._make_way_spot(pose, tp, q)
                if pk is not None:
                    self.pocket = pk; self.parked = False; self.events.append((t, "make_way"))
        # ------------------------------------------------------------ hold-follow
        if not self.hold:
            self.state = "FOLLOW" if Lp > D_STAR + 0.15 else ("FOLLOW" if self.state == "FOLLOW" and Lp > D_STAR else "HOLD")
        elif self.state in ("HOLD", "SEARCH"):
            if self.state == "SEARCH" or self.anchor is None:
                self.anchor = tp.copy(); self.state = "HOLD"
            disp = float(np.linalg.norm(tp - self.anchor)); radial = float((tp - pose[:2]) @ tv) / max(d_eu, 1e-3)
            pred = float(np.linalg.norm(tp + tv * 1.0 - self.anchor))
            if self.intent == "model" and tgt.get("p_leave") is not None:
                # picker-state model: P(leaving) of the followed person; the walking-distance limit stays as a safeguard
                cond = tgt["p_leave"] >= self.p_thr or Lp > D_MAX; t_need = self.t_conf_model
            else:
                cond = (disp > HOLD_R and Lp > D_OUT) or Lp > D_MAX or (sp > 0.5 and radial > 0.35 and pred > HOLD_R and Lp > D_STAR + 0.4)
                t_need = T_CONF
            self.cond_t = self.cond_t + 0.1 if cond else 0.0
            if self.cond_t >= t_need - 1e-6 or Lp > D_MAX + 0.8:
                self.state = "FOLLOW"; self.cond_t = 0.0; self.pocket = None; self.parked = False; self.events.append((t, "follow"))
        elif self.state == "FOLLOW":
            stop = (sp < 0.2 and Lp < D_STAR + 0.4) or (Lp < D_STAR and sp < 0.4)
            self.cond_t = self.cond_t + 0.1 if stop else 0.0
            if self.cond_t >= T_CONF:
                self.state = "HOLD"; self.anchor = tp.copy(); self.cond_t = 0.0; self.events.append((t, "hold"))
                self.pocket = self._hold_pocket(pose, tp) if self.park else None; self.parked = self.pocket is None
        self.t_now = t
        if self.state == "FOLLOW":
            # no progress for 4 s although the picker is away and nobody stands in front: recovery manoeuvre (5 s)
            hist = getattr(self, "lp_hist", []); hist.append((t, Lp, np.array(pose[:2], float))); self.lp_hist = [h for h in hist if t - h[0] <= 4.0]
            front = [q for q in others if float(N.footprint_dist(q["p"], pose)) < 0.8]
            moved = float(np.linalg.norm(self.lp_hist[0][2] - pose[:2]))
            if (Lp > D_STAR + 0.5 and t - self.lp_hist[0][0] > 3.9 and self.lp_hist[0][1] - Lp < 0.3 and moved < 0.3 and not front
                    and t > getattr(self, "recover_until", -1.0) + 2.0):
                self.recover_until = t + 5.0; self.events.append((t, "recover")); self.lp_hist = []
            v_ref = float(np.clip(0.9 * (Lp - D_STAR) + sp, 0.0, self.prm.v_max))
            vc, wc, info = self._drive(pose, v, w, nf, self.f_star, people, pts, target=tp, v_ref=v_ref)
            self._deadlock_check(t, pose, vc, info, Lp, others)
            return vc, wc, self.state
        # HOLD: optional parking at the side of a narrow passage, then stand still
        if self.pocket is not None and not self.parked:
            q, yaw = self.pocket
            nfp = N.NavFunction(q) if getattr(self, "_nfp_goal", None) is None or np.linalg.norm(self._nfp_goal - q) > 0.05 else self._nfp
            self._nfp, self._nfp_goal = nfp, np.array(q)
            if np.linalg.norm(pose[:2] - q) < 0.12:
                e = (yaw - pose[2] + math.pi) % (2 * math.pi) - math.pi
                if abs(e) > math.pi / 2:
                    e = (e + math.pi + math.pi) % (2 * math.pi) - math.pi                 # either direction along the axis
                ok = abs(e) >= 0.12 and N.rotation_free(pose, people, pts, float(np.clip(e, -0.3, 0.3)), self.prm)
                if not ok:
                    self.parked = True                                  # aligned, or turning would sweep into someone
                else:
                    return 0.0, float(np.clip(2.0 * e, -1.2, 1.2)), "HOLD"
            else:
                vc, wc, info = self._drive(pose, v, w, nfp, 0.0, people, pts, v_ref=0.4)
                if not info.get("blocked"):
                    return min(vc, 0.4), wc, "HOLD"
                self.parked = True
        return 0.0, 0.0, self.state

    # ----------------------------------------------------------------------------------------- interaction rules
    def _head_on(self, pose, others, wlim=1.7, need_corridor=False):
        width, ax, dl, dr = N.passage(np.asarray(pose[:2]), pose[2])
        if width > wlim:
            return False
        if need_corridor and max(dl, dr) - N.HALF[1] >= 0.9:          # already leaves a free corridor next to the base
            return False
        for q in others:
            rel = q["p"] - pose[:2]; d = float(np.linalg.norm(rel))
            if d > 4.0 or d < 0.5 or not q.get("walking", True):
                continue
            along = float(rel @ ax); lat = abs(float(rel @ np.array([-ax[1], ax[0]])))
            closing = -float(q["v"] @ (rel / d))
            if lat < 0.8 and closing > 0.3 and (along > 0 or abs(along) < 4.0):
                self.yield_who = q.get("id"); return True
        return False

    def _yield(self, t, pose, v, w, people, pts, others):
        q = next((o for o in people if o.get("id") == self.yield_who), None)
        if q is not None:
            rel = q["p"] - pose[:2]; d = float(np.linalg.norm(rel)); opening = float(q["v"] @ rel) / max(d, 1e-3) > 0.1
        passed = q is None or (opening and d > 1.0) or d > 4.5
        if passed or t - self.yield_t0 > 8.0:
            self.state = "HOLD"; self.anchor = None; self.pocket = None; self.events.append((t, "yield_end"))
            return None
        if self.pocket is None:
            width, ax, dl, dr = N.passage(np.asarray(pose[:2]), pose[2])
            side = 1 if dl >= dr else -1
            self.pocket = N.side_pocket(np.asarray(pose[:2]), ax, side, need=0.75, along=(0.0, -0.4, -0.8)) or (pose[:2].copy(), pose[2])
            self._nfy = N.NavFunction(self.pocket[0])
        if np.linalg.norm(pose[:2] - self.pocket[0]) < 0.12:
            return 0.0, 0.0, "YIELD"
        vc, wc, info = self._drive(pose, v, w, self._nfy, 0.0, people, pts, v_ref=0.4)
        return min(vc, 0.4), wc, "YIELD"

    def _deadlock_check(self, t, pose, vc, info, Lp, others):
        if not self.deadlock:
            return
        stuck = (info.get("blocked") or vc < 0.05) and Lp > D_STAR + 0.5
        front = [q for q in others if np.linalg.norm(q["p"] - pose[:2]) < 1.6 and float((q["p"] - pose[:2]) @ np.array([math.cos(pose[2]), math.sin(pose[2])])) > 0]
        self.block_t = self.block_t + 0.1 if (stuck and front) else 0.0
        if self.block_t > 3.0:
            q = min(front, key=lambda o: np.linalg.norm(o["p"] - pose[:2]))
            width, ax, dl, dr = N.passage(np.asarray(pose[:2]), pose[2])
            rel = q["p"] - pose[:2]; nrm = np.array([-ax[1], ax[0]]); side = -1 if float(rel @ nrm) > 0 else 1
            pk = N.side_pocket(np.asarray(pose[:2]), ax, side, need=0.75, along=(0.0, -0.5, -1.0, -1.5, -2.0))
            if pk is None:                                       # no pocket: back up along the own heading
                back = pose[:2] - 1.2 * np.array([math.cos(pose[2]), math.sin(pose[2])]); pk = (back, pose[2])
            self.state = "RETREAT"; self.retreat_t0 = t; self.pocket = pk; self._nfr = N.NavFunction(pk[0]); self.block_t = 0.0
            self.retreat_who = q.get("id"); self.events.append((t, "deadlock"))

    def _retreat(self, t, pose, v, w, people, pts, others):
        q = next((o for o in others if o.get("id") == self.retreat_who), None)
        clear = q is None or np.linalg.norm(q["p"] - pose[:2]) > 2.0
        if (clear and t - self.retreat_t0 > 2.0) or t - self.retreat_t0 > 8.0:
            self.state = "FOLLOW"; self.pocket = None; self.events.append((t, "retreat_end")); return None
        if np.linalg.norm(pose[:2] - self.pocket[0]) < 0.12:
            return 0.0, 0.0, "RETREAT"
        prm = _with(self.prm, v_min=-0.35)
        vc, wc, info = N.evaluate(pose, v, w, self._nfr, 0.0, people, pts, v_ref=0.3, prm=prm)
        return float(np.clip(vc, -0.35, 0.4)), wc, "RETREAT"

    def _track_history(self, t, people):
        H = getattr(self, "_hist", {})
        for q in people:
            h = H.setdefault(q.get("id"), {"walk_t": -9.0, "still_t0": None})
            if np.linalg.norm(q["v"]) > 0.4:
                h["walk_t"] = t; h["still_t0"] = None; h["walk_v"] = np.asarray(q["v"], float).copy()
            elif np.linalg.norm(q["v"]) < 0.12 and h["still_t0"] is None:
                h["still_t0"] = t
        self._hist = H

    def _blocked_person(self, t, pose, people):
        """A person who walked towards the robot and stopped next to it (within 0.9 m of the base) for 1.5 s: most
        likely waiting for the robot to clear the way (a visit to the basket is announced on the display)."""
        for q in people:
            h = self._hist.get(q.get("id"))
            if h is None or h["still_t0"] is None:
                continue
            d = float(N.footprint_dist(q["p"], pose))
            if d < 0.9 and t - h["still_t0"] > 1.5 and h["still_t0"] - h["walk_t"] < 1.0 and t - getattr(self, "_mw_t", -99) > 6.0:
                self._mw_t = t
                return q
            # a person (the picker included) standing within 1.5 m who faces the robot for 2.5 s (body orientation from
            # the skeleton) is waiting for the robot to clear the way
            hd = q.get("heading")
            if hd is not None and d < 1.5 and t - h["still_t0"] > 2.5 and t - getattr(self, "_mw_t", -99) > 6.0:
                to_r = math.atan2(pose[1] - q["p"][1], pose[0] - q["p"][0])
                if math.cos(to_r - hd) > math.cos(math.radians(50)):
                    self._mw_t = t; h["walk_v"] = np.array([math.cos(hd), math.sin(hd)])
                    return q
        return None

    def _make_way_spot(self, pose, tp, q):
        """Spot that clears the way of a blocked person: the person is assumed to continue through the robot's
        current position; candidates (rings of 0.3-1.5 m) are scored by the clearance they leave along that line."""
        p = np.asarray(pose[:2], float); a = np.asarray(q["p"], float)
        h = self._hist.get(q.get("id"), {}); u = h.get("walk_v", p - a)     # intended direction: last walking velocity
        if np.linalg.norm(u) < 1e-3:
            return None
        u = u / np.linalg.norm(u); best, bc = None, 1e9; d_pa = float(np.linalg.norm(p - a))
        for r in (0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0):
            for ang in np.linspace(-math.pi, math.pi, 24, endpoint=False):
                c = p + r * np.array([math.cos(ang), math.sin(ang)])
                if float(N.dist_static(c[None])[0]) < N.RHO + 0.05 or np.linalg.norm(c - a) < max(0.8, d_pa + 0.1):
                    continue
                if not (0.9 <= float(np.linalg.norm(c - tp)) <= 4.0) or not L.los(c, tp, 0.05) or not L.los(p, c, N.HALF[1]):
                    continue
                rel = c - a; lat = abs(float(rel[0] * u[1] - rel[1] * u[0])); ahead = float(rel @ u)
                clear = lat - N.HALF[1] if ahead > -0.3 else 2.0
                keep = any(np.hypot(c[0] - x, c[1] - y) < rr for x, y, rr in L.KEEP_OUT)
                cost = 0.8 * r + 4.0 * max(0.0, 0.75 - clear) + 5.0 * keep
                if cost < bc:
                    yaw = math.atan2(u[1], u[0]); best, bc = (c, yaw if math.cos(yaw - pose[2]) >= 0 else yaw + math.pi), cost
        return best

    def _free_spot(self, pose, tp, near):
        """Nearest spot (rings of 0.4-2.4 m) where the base leaves every nearby person an exit, keeps 0.9-4.0 m from the
        picker and is not in a keep-out zone. Returns (point, yaw) or None."""
        p = np.asarray(pose[:2], float); best, bc = None, 1e9
        for r in (0.4, 0.7, 1.0, 1.4, 1.8, 2.4):
            for a in np.linspace(-math.pi, math.pi, 16, endpoint=False):
                q = p + r * np.array([math.cos(a), math.sin(a)])
                if float(N.dist_static(q[None])[0]) < N.RHO + 0.05:
                    continue
                dtp = float(np.linalg.norm(q - tp))
                if not (0.9 <= dtp <= 4.0) or any(np.hypot(q[0] - x, q[1] - y) < rr for x, y, rr in L.KEEP_OUT):
                    continue
                if any(float(np.linalg.norm(o["p"] - q)) < N.RHO + 0.35 for o in near):
                    continue
                for yaw in (pose[2], math.atan2(tp[1] - q[1], tp[0] - q[0])):
                    qq = np.array([q[0], q[1], yaw])
                    if float(N.footprint_clearance(qq[None])[0]) < 0.05 or any(N.traps(o["p"], qq) for o in near):
                        continue
                    c = r + 0.3 * abs(dtp - 1.6)
                    if c < bc:
                        best, bc = (q, yaw), c
                    break
            if best is not None and r >= 1.0:
                break
        return best

    def _hold_pocket(self, pose, tp):
        """Hold spot (passability-aware parking): if the robot would stop inside a passage narrower than 2.3 m, a
        doorway or the dispatch zone, choose a nearby spot (rings of 0.3-1.5 m) that keeps a free corridor of at least
        0.9 m next to the base, lies outside the keep-out zones, keeps 1.0-2.6 m from the picker with a free line of
        sight, and is cheap to reach. Returns (point, yaw) or None (stay)."""
        p = np.asarray(pose[:2], float)
        def blocking(q):
            w, ax, dl, dr = N.passage(q)
            corridor = max(dl, dr) - N.HALF[1]
            keep = any(np.hypot(q[0] - x, q[1] - y) < r for x, y, r in L.KEEP_OUT)
            return w, ax, corridor, keep
        w0, ax0, cor0, keep0 = blocking(p)
        if not keep0 and (w0 > 2.3 or cor0 >= 0.9):
            return None
        best, bc = None, 3.0 * max(0.0, 0.9 - cor0) + 5.0 * keep0
        for r in (0.3, 0.6, 0.9, 1.2, 1.5):
            for a in np.linspace(-math.pi, math.pi, 16, endpoint=False):
                q = p + r * np.array([math.cos(a), math.sin(a)])
                if float(N.dist_static(q[None])[0]) < N.RHO + 0.05:
                    continue
                dtp = float(np.linalg.norm(q - tp))
                if not (1.0 <= dtp <= 2.6) or not L.los(q, tp, 0.05):
                    continue
                w, ax, cor, keep = blocking(q)
                c = 0.8 * r + 3.0 * max(0.0, 0.9 - cor) + 5.0 * keep
                if c < bc - 0.3:
                    yaw = math.atan2(ax[1], ax[0])
                    if math.cos(yaw - pose[2]) < 0:
                        yaw += math.pi
                    best, bc = (q, yaw), c
        return best

def _with(prm, **kw):
    p = N.Params()
    for k, v in vars(type(prm)).items():
        if not k.startswith("_"):
            setattr(p, k, getattr(prm, k))
    for k, v in kw.items():
        setattr(p, k, v)
    return p

