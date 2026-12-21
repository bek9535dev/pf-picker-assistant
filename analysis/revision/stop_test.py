"""R3-1: sudden-stop test of the local navigation in the offline kinematic simulator (no Gazebo; perfect perception
of positions, people model of the paper). Differences to v2/sim_offline.py:
  - every walking person (picker and co-workers) stops abruptly at random times (hazard while walking: 1/5 s^-1 for the picker, 1/12 s^-1 for co-workers) and
    stands still for 2 s; the planner sees the stopped person as standing from the next step on;
  - the command is executed one control step (0.1 s) after it is computed, and the planner starts its rollouts
    from the pose predicted over this delay (as runner.py does over the actuation latency);
  - contacts are counted between the exact footprint and the body disc (R_BODY = 0.24 m) of every person, and
    split by whether the base was moving (|v| > 0.05 m/s) at the onset.
Run with PF_C3_ARC=0 (published stop check, straight braking path) or PF_C3_ARC=1 (braking arc).
    PF_ENV=E1 PF_C3_ARC=1 python stop_test.py <seed> -> JSON line"""
import os, sys, math, json, time, numpy as np
sys.path.insert(0, os.path.join(os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))), 'v2'))
import layout as L, scenario as S, people as PM, nav as N, behaviour as B
DT = 0.1


def run(seed, scen='S1', tmax=480.0):
    sc = S.make(seed, scen); rng = np.random.default_rng(777 + seed)
    W = [PM.Worker(p, np.random.default_rng(100 * seed + i)) for i, p in enumerate(sc['people'])]
    beh = B.Behaviour(hold=True, give_way=True, deadlock=True, park=True)
    rob = np.array(L.ROBOT0, float); v = w = 0.0; prm = N.P_DEF; pend = (0.0, 0.0)
    stop_until = [-1.0] * len(W); n_stops = 0
    M = dict(n_contact=0, n_contact_moving=0, min_gap=9.0, follow_t=0.0, path=0.0, stops=0, stops_near=0, plan_ms=[])
    in_c = [False] * len(W); t = 0.0
    while t < tmax:
        for i, wk in enumerate(W):
            if t < stop_until[i]:
                wk.vel = np.zeros(2); continue
            if wk.walking and not wk.away and t > S.T_ENROL and rng.random() < DT / (5.0 if i == 0 else 12.0):
                stop_until[i] = t + 2.0; wk.vel = np.zeros(2); M['stops'] += 1
                if np.linalg.norm(wk.p - rob[:2]) < 3.0:
                    M['stops_near'] += 1
                continue
            wk.step(t, DT, rob.copy(), [(o.p.copy(), o.vel.copy()) for j, o in enumerate(W) if j != i and not o.away])
        ppl = [dict(p=wk.p.copy(), v=wk.vel.copy(), walking=wk.walking and t >= stop_until[i], target=(i == 0), id=i, heading=wk.th,
                    r=N.R_P if (wk.walking and t >= stop_until[i]) else N.R_P_STILL) for i, wk in enumerate(W) if not wk.away]
        tgt = ppl[0] if not W[0].away else None
        if tgt is not None:
            tgt['hmi'] = W[0].tag == 'visit'
        # plan from the pose predicted over the execution delay (the pending command acts meanwhile)
        pv, pw = pend; th = rob[2] + 0.5 * pw * DT
        plan = np.array([rob[0] + pv * DT * math.cos(th), rob[1] + pv * DT * math.sin(th), rob[2] + pw * DT])
        t0 = time.perf_counter()
        if t < S.T_ENROL:
            vc, wc, st = 0.0, 0.0, 'ENROL'
        else:
            vc, wc, st = beh.step(t, plan, pv, pw, tgt, ppl, np.zeros((0, 2)))
        M['plan_ms'].append(1000 * (time.perf_counter() - t0))
        # execute the command computed one step earlier
        v = float(np.clip(pend[0], v - prm.dec * DT, v + prm.acc * DT)); w = float(np.clip(pend[1], w - prm.alpha * DT, w + prm.alpha * DT))
        pend = (vc, wc)
        rob = rob + np.array([v * math.cos(rob[2]) * DT, v * math.sin(rob[2]) * DT, w * DT]); rob[2] = (rob[2] + math.pi) % (2 * math.pi) - math.pi
        M['path'] += abs(v) * DT
        for i, wk in enumerate(W):
            if wk.away:
                continue
            g = PM.robot_dist(wk.p, rob)[0] - PM.R_BODY; M['min_gap'] = min(M['min_gap'], g)
            if g < 0 and not in_c[i]:
                M['n_contact'] += 1; M['n_contact_moving'] += int(abs(v) > 0.05)
            in_c[i] = g < 0
        if st == 'FOLLOW':
            M['follow_t'] += DT
        t += DT
        if W[0].done and W[0].tag == 'done':
            t_done = M.setdefault('t_done', t)
            if np.linalg.norm(W[0].p - rob[:2]) < 2.5 or t - t_done > 10.0:
                break
    pk = W[0]; pm = np.array(M.pop('plan_ms'))
    M.update(t_end=round(t, 1), picker_done=bool(pk.done), dist_end=round(float(np.linalg.norm(pk.p - rob[:2])), 2),
             plan_ms_mean=round(float(pm.mean()), 2), plan_ms_p99=round(float(np.percentile(pm, 99)), 2))
    M['task_ok'] = bool(M['picker_done'] and M['dist_end'] < 3.5)
    return M


if __name__ == '__main__':
    seed = int(sys.argv[1])
    print(json.dumps(dict(env=L.ENV, seed=seed, arc=os.environ.get('PF_C3_ARC', '0'), **run(seed))), flush=True)
