"""Offline kinematic simulation (no Gazebo) of the robot behaviour and local navigation with the people model:
perfect perception of all people, unicycle robot with acceleration limits, 10 Hz. Used to develop and tune
Algorithms 1-2 quickly; every result of the paper is measured in Gazebo (runner.py).
    PF_ENV=E2 python sim_offline.py <scen> <seed> [--log out.npz] [--no-yield] [--no-deadlock] [--no-park] [--no-hold]"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, math, time, json, numpy as np
sys.path.insert(0, _PF + "/v2")
import layout as L, scenario as S, people as PM, nav as N, behaviour as B

DT = 0.1

def run(scen, seed, tmax=480.0, cfg=None, log=None, verbose=False):
    cfg = cfg or {}
    sc = S.make(seed, scen)
    W = [PM.Worker(p, np.random.default_rng(100 * seed + i)) for i, p in enumerate(sc["people"])]
    beh = B.Behaviour(hold=cfg.get("hold", True), give_way=cfg.get("give_way", True), deadlock=cfg.get("deadlock", True), park=cfg.get("park", True))
    rob = np.array(L.ROBOT0, float); v = w = 0.0; prm = N.P_DEF
    M = dict(min_gap=9.0, n_contact=0, intr_t=0.0, stuck_t=0.0, follow_t=0.0, lag=[], path=0.0, rot=0.0, states={}, t_end=0.0)
    LOG = []; t = 0.0; wall0 = time.time(); in_contact = False
    while t < tmax:
        for i, wk in enumerate(W):
            wk.step(t, DT, rob.copy(), [(o.p.copy(), o.vel.copy()) for j, o in enumerate(W) if j != i and not o.away])
        ppl = [dict(p=wk.p.copy(), v=wk.vel.copy(), walking=wk.walking, target=(i == 0), id=i, heading=wk.th,
                    r=N.R_P if wk.walking else N.R_P_STILL) for i, wk in enumerate(W) if not wk.away]
        tgt = ppl[0] if not W[0].away else None
        if tgt is not None:
            tgt["hmi"] = W[0].tag == "visit"            # the picker scans items at the robot display during a visit
        if t < S.T_ENROL:
            vc, wc, st = 0.0, 0.0, "ENROL"
        else:
            vc, wc, st = beh.step(t, rob, v, w, tgt, ppl, np.zeros((0, 2)))
        v = float(np.clip(vc, v - prm.dec * DT, v + prm.acc * DT)); w = float(np.clip(wc, w - prm.alpha * DT, w + prm.alpha * DT))
        rob = rob + np.array([v * math.cos(rob[2]) * DT, v * math.sin(rob[2]) * DT, w * DT]); rob[2] = (rob[2] + math.pi) % (2 * math.pi) - math.pi
        M["path"] += abs(v) * DT; M["rot"] += abs(w) * DT; M["states"][st] = M["states"].get(st, 0) + 1
        # metrics: gap between the base and the body (radius 0.24) of every person, static clearance
        gaps = [PM.robot_dist(wk.p, rob)[0] - PM.R_BODY for wk in W if not wk.away]
        g = min(gaps) if gaps else 9.0; M["min_gap"] = min(M["min_gap"], g)
        if g < 0.0 and not in_contact:
            M["n_contact"] += 1
        in_contact = g < 0.0
        if g < 0.25:
            M["intr_t"] += DT
        ds = float((N.dist_static(N.discs(rob)) - N.DISC_R).min()); M["min_static"] = min(M.get("min_static", 9.0), ds)
        if st == "FOLLOW":
            M["follow_t"] += DT
            Lp = float(getattr(beh, "Lp", 0.0) or 0.0)
            M["lag"].append(Lp)
            if abs(v) < 0.05 and Lp > B.D_STAR + 0.5:
                M["stuck_t"] += DT
        for i, wk in enumerate(W):
            rb = getattr(wk, "robot_block_t", 0.0)
            if rb > M.setdefault("_rb", {}).get(i, 0.0) + 1e-9:
                M.setdefault("block_events", []).append((round(t, 1), i, st, round(float(wk.p[0]), 2), round(float(wk.p[1]), 2), wk.task[0] if wk.task else None))
            M["_rb"][i] = rb
        if log is not None:
            LOG.append([t, *rob, v, w, ["ENROL", "HOLD", "FOLLOW", "YIELD", "RETREAT", "SEARCH"].index(st)] + [c for wk in W for c in (wk.p[0], wk.p[1], wk.th, wk.mode)])
        t += DT
        if W[0].done and W[0].tag == "done":                 # the robot has 10 s to join the picker at the dispatch
            t_done = M.setdefault("t_done", t)
            if np.linalg.norm(W[0].p - rob[:2]) < 2.5 or t - t_done > 10.0:
                break
    pk = W[0]
    M["t_end"] = round(t, 1); M["picker_done"] = bool(pk.done); M["picker_wait_t"] = round(pk.wait_robot_t, 1)
    M["coworker_wait_t"] = round(sum(wk.wait_robot_t for wk in W[1:]), 1)
    M["picker_block_t"] = round(pk.robot_block_t, 1); M["coworker_block_t"] = round(sum(wk.robot_block_t for wk in W[1:]), 1)
    M["dist_end"] = round(float(np.linalg.norm(pk.p - rob[:2])), 2)
    lag = np.array(M.pop("lag") or [0.0]); M["lag_mean"] = round(float(lag.mean()), 2); M["lag_p95"] = round(float(np.percentile(lag, 95)), 2)
    M["events"] = {k: sum(1 for e in beh.events if e[1] == k) for k in ("follow", "hold", "yield", "deadlock", "make_way", "recover")}
    M.pop("_rb", None); be = M.pop("block_events", [])
    M["block_summary"] = {}
    for (tb, i, stt, x, y, task) in be:
        k = f"{i}:{stt}:{task}"; M["block_summary"][k] = round(M["block_summary"].get(k, 0.0) + DT, 1)
    M["success"] = bool(M["picker_done"] and M["dist_end"] < 3.5 and M["n_contact"] == 0)
    for k in ("min_gap", "intr_t", "stuck_t", "follow_t", "path", "rot", "min_static"):
        M[k] = round(float(M[k]), 3)
    M["wall_s"] = round(time.time() - wall0, 1)
    if log is not None:
        np.savez_compressed(log, log=np.array(LOG), env=L.ENV, scen=scen, seed=seed, events=np.array([(e[0], e[1]) for e in beh.events], dtype=object))
    return M

if __name__ == "__main__":
    a = sys.argv[1:]; scen, seed = a[0], int(a[1])
    cfg = dict(give_way="--no-yield" not in a, deadlock="--no-deadlock" not in a, park="--no-park" not in a, hold="--no-hold" not in a)
    log = a[a.index("--log") + 1] if "--log" in a else None
    print(json.dumps(dict(env=L.ENV, scen=scen, seed=seed, **run(scen, seed, cfg=cfg, log=log))))
