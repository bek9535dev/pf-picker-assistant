"""Episode generator v2 (environment from PF_ENV: E1 rack aisles, E2 multi-room, E3 bulk/mixed).

Every episode has one picker (the target) and five co-workers. Each person walks with the motion-captured gait of a
different real person of the CMU database (a different subject for every person of an episode); the picker uses one
recorded trial during the enrolment and another trial of the same subject afterwards, so that the robot never sees
the enrolment recording again (within-person variability of real walking).

Picker routine: enrolment in front of the robot (standing, a slow full turn, walking about 3.5 m away and back), then
n pick stops (6-8) at shelving faces or pallet loads of one or two zones, visited in nearest-first walking order, each
with picking (picking animation), optional small repositioning along the face and optional visits to the robot basket,
and finally the dispatch point.
Co-workers: picking at random locations, walking to distant points of the hall, pairs that meet and talk, two
co-workers working in the zones of the picker (encounters), with individual personal-space margins and speeds.

Scenarios (appearance)
  S1  casual clothing  - everybody dresses differently (shirt colour, sleeves, vest, trousers, shoes, hair)
  S2  uniform          - everybody wears the company uniform (navy shirt, hi-vis vest, dark trousers, black safety
                         shoes); hair, skin tone and body height differ as in the population
  S3  uniform + look   - everybody wears the uniform and has the picker's hair, skin tone and body height (+-2 cm):
                         only the way of walking (and the motion history) identifies the picker
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, math, os, numpy as np
import layout as L
import clothing as CL

CLIPS = _PF + "/models/mocap/clips"
SCEN_ID = {"S1": 1, "S2": 2, "S3": 3}
ENV_ID = {"E1": 1, "E2": 2, "E3": 3}
N_COWORKERS = 5
T_ENROL = 30.0                     # duration of the enrolment protocol; the picker waits until the robot is ready

def clip_pool():
    meta = json.load(open(f"{CLIPS}/clips.json"))
    ok = [m for m in meta if 1.15 <= m["stride_m"] <= 1.95 and 0.95 <= m["speed_mps"] <= 1.9 and m["sway_m"] < 0.13
          and 85 <= m["cadence_steps_per_min"] <= 135]
    by = {}
    for m in ok:
        by.setdefault(m["subject"], []).append(m)
    return by

POOL = clip_pool()

def stride_ratio(clip, scale):
    """Animation seconds per metre walked by a worker of size `scale` with this clip."""
    return clip["cycle_time"] / (clip["stride_m"] * scale)

def _enrol_walk_target():
    """Point about 3.5 m from the enrolment point, visible from the robot, as far from the robot as possible."""
    E = np.array(L.ENROL); R = np.array(L.ROBOT0[:2]); best, bd = None, -1
    for r in (3.5, 3.0, 2.5):
        for a in np.linspace(-math.pi, math.pi, 72, endpoint=False):
            q = E + r * np.array([math.cos(a), math.sin(a)])
            if L.free_point(q, 0.6) and L.los(E, q, 0.7) and L.los(R, q, 0.1):     # open floor, not through a door
                d = float(np.linalg.norm(q - R))
                if d > bd:
                    best, bd = q, d
        if best is not None:
            return tuple(best)
    return tuple(E)

ENROL_WALK = _enrol_walk_target()

def _route(stops, start):
    """Nearest-first walking order (geodesic distances) of the pick stops from the start point."""
    rest = list(stops); out = []; cur = start
    while rest:
        D = L.geo_from(cur); k = int(np.argmin([L.geo_at(D, s[1]) for s in rest])); s = rest.pop(k); out.append(s); cur = s[1]
    return out

def picker_tasks(rng):
    E = L.ENROL; rob = L.ROBOT0
    to_robot = math.atan2(rob[1] - E[1], rob[0] - E[0])
    tasks = [("face", to_robot, "enrol"), ("stand", 5.0, "enrol")]
    for k in range(1, 5):                                           # slow full turn in front of the robot (about 8 s)
        tasks.append(("face", to_robot + k * math.pi / 2, "enrol", 0.8))
    tasks += [("goto", ENROL_WALK, "enrol_walk"), ("goto", E, "enrol_walk"), ("face", to_robot, "enrol"),
              ("stand_until", T_ENROL, "enrol"), ("walk_b",)]
    zones = [z for z in L.ZONES if any(f["zone"] == z and f["kind"] in L.PICK_KINDS for f in L.FACES)]
    nz = int(rng.choice([1, 2, 2, 3])) if len(zones) > 1 else 1
    zsel = [int(z) for z in rng.choice(zones, min(nz, len(zones)), replace=False)]
    n = int(rng.integers(6, 9)); stops = [L.pick_spot(rng, int(rng.choice(zsel))) for _ in range(n)]
    stops = _route(stops, E)
    for z, q, hd in stops:
        tasks += [("goto", q, "transit"), ("face", hd, "pick"), ("pick", float(rng.uniform(6.0, 16.0)), "pick")]
        if rng.random() < 0.5:                                      # small repositioning along the face
            q2 = L.face_slide(q, hd, rng, float(rng.choice([-1, 1]) * rng.uniform(0.4, 1.0)))
            tasks += [("goto", q2, "micro"), ("face", hd, "pick"), ("pick", float(rng.uniform(4.0, 10.0)), "pick")]
        if rng.random() < 0.35:
            tasks.append(("visit_robot", float(rng.uniform(2.0, 4.0)), "visit"))
    if os.environ.get("PF_HANDOVER", "1") == "1":                 # closed-loop evaluation: handover of the basket to the robot
        tasks += [("goto", L.DISPATCH, "transit"), ("handover", 4.0, "dispatch", None, 30.0)]
    else:                                                          # recorded dataset (26 Nov 2026): 4 s at the dispatch point
        tasks += [("goto", L.DISPATCH, "transit"), ("stand", 4.0, "dispatch")]
    return tasks, zsel

ROADMAP = L.build_graph(spacing=0.8, clearance=0.5)[0]

def coworker_tasks(rng, zones=None, t_total=480.0):
    """Activities until the end of the episode: picking, walking to distant points, idle standing."""
    tasks, t = [], 0.0
    while t < t_total:
        r = rng.random(); z = int(rng.choice(zones)) if zones is not None and rng.random() < 0.7 else None
        if r < 0.6:
            _, q, hd = L.pick_spot(rng, z)
            T = float(rng.uniform(5.0, 15.0)); tasks += [("goto", q, "walk"), ("face", hd, "pick"), ("pick", T, "pick")]; t += T + 12
        elif r < 0.9:
            q = ROADMAP[int(rng.integers(len(ROADMAP)))]
            tasks.append(("goto", (float(q[0]), float(q[1])), "walk")); t += 15
        else:
            T = float(rng.uniform(3.0, 8.0)); tasks.append(("stand", T, "idle")); t += T
    return tasks

def talk_pair(rng):
    """Two co-workers meet at a free point and talk (facing each other), then continue."""
    for _ in range(200):
        q = ROADMAP[int(rng.integers(len(ROADMAP)))]
        for a in (0.0, math.pi / 2):
            u = np.array([math.cos(a), math.sin(a)])
            if L.free_point(q + 0.45 * u, 0.4) and L.free_point(q - 0.45 * u, 0.4) and np.linalg.norm(q - np.array(L.ENROL)) > 3.0:
                T = float(rng.uniform(8.0, 20.0))
                return ([("goto", tuple(q - 0.45 * u), "walk"), ("talk", T, "talk", a)],
                        [("goto", tuple(q + 0.45 * u), "walk"), ("talk", T, "talk", a + math.pi)])
    return [], []

def make(seed, scen, env=None):
    env = env or L.ENV
    assert env == L.ENV, "PF_ENV must select the environment before layout is imported"
    rng = np.random.default_rng(1000 * seed + 10 * ENV_ID[env] + SCEN_ID[scen])
    subjects = list(POOL); multi = [s for s in subjects if len(POOL[s]) >= 2]
    s_pick = str(rng.choice(multi)); others = [s for s in subjects if s != s_pick]
    s_cw = [str(x) for x in rng.choice(others, N_COWORKERS, replace=False)]
    ca, cb = [POOL[s_pick][i] for i in rng.choice(len(POOL[s_pick]), 2, replace=False)]
    skin_t = str(rng.choice(list(CL.SKIN))); h_t = float(rng.uniform(1.65, 1.85)); hair_t = str(rng.choice(list(CL.HAIR)))
    look_t = dict(CL.UNIFORM, hair=hair_t) if scen in ("S2", "S3") else CL.random_casual(rng)
    tasks, zones = picker_tasks(rng)
    people = [dict(role="picker", look=look_t, skin=skin_t, height=h_t, clip=ca, clip_b=cb, subject=s_pick, robot_margin=0.30,
                   start=L.ENROL, start_heading=math.atan2(L.ROBOT0[1] - L.ENROL[1], L.ROBOT0[0] - L.ENROL[0]), start_delay=0.0, tasks=tasks)]
    pair = talk_pair(rng)
    D0 = L.geo_from(L.ENROL)
    starts = [q for q in ROADMAP if L.geo_at(D0, q) > 4.0]
    for i in range(N_COWORKERS):
        if scen == "S3":
            h = h_t + float(rng.uniform(-0.02, 0.02)); look = dict(CL.UNIFORM, hair=hair_t); skin = skin_t
        elif scen == "S2":
            h = float(rng.uniform(1.60, 1.90)); look = dict(CL.UNIFORM, hair=str(rng.choice(list(CL.HAIR)))); skin = str(rng.choice(list(CL.SKIN)))
        else:
            h = float(rng.uniform(1.60, 1.90)); look = CL.random_casual(rng, avoid=look_t); skin = str(rng.choice(list(CL.SKIN)))
        kind = ["regular", "hurried", "avoidant", "regular", "regular"][i]
        margin = {"regular": 0.45, "hurried": 0.35, "avoidant": 0.70}[kind]
        wt = coworker_tasks(rng, zones if i < 2 else None)           # two co-workers work in the zones of the picker
        if i in (2, 3) and pair[0]:                                   # the talking pair
            wt = (pair[0] if i == 2 else pair[1]) + wt
        q = starts[int(rng.integers(len(starts)))]
        clip = POOL[s_cw[i]][int(rng.integers(len(POOL[s_cw[i]])))]
        people.append(dict(role="coworker", kind=kind, look=look, skin=skin, height=h, clip=clip, clip_b=clip,
                           subject=s_cw[i], robot_margin=margin, start=(float(q[0]), float(q[1])), start_heading=float(rng.uniform(-math.pi, math.pi)),
                           start_delay=float(rng.uniform(0.0, 15.0)), tasks=wt, parking=(-6.0 + 3.0 * i, 30.0)))
    for p in people:
        p["scale"] = p["height"] / CL.BASE_HEIGHT
        f = float(rng.uniform(0.82, 0.95)) * (1.12 if p.get("kind") == "hurried" else 1.0)
        p["v_pref"] = float(np.clip(p["clip"]["speed_mps"] * p["scale"] * f, 0.85, 1.5))
        p["v_pref_b"] = float(np.clip(p["clip_b"]["speed_mps"] * p["scale"] * f, 0.85, 1.5))
        p["turn_rate"] = float(rng.uniform(1.6, 2.6)); p["speed_var"] = float(rng.uniform(0.02, 0.07)); p["phase"] = float(rng.uniform(0, 6.28))
        p["sr_a"] = stride_ratio(p["clip"], p["scale"]); p["sr_b"] = stride_ratio(p["clip_b"], p["scale"])
    # work-in-place motion of every person (one of the picking clips), drawn from a separate generator so that the rest
    # of the episode does not depend on the size of the clip set
    acts = json.load(open(f"{CLIPS}/actions.json")); picks = sorted(k for k, v in acts.items() if v.get("kind") == "picking")
    rp = np.random.default_rng(7919 * seed + 31 * ENV_ID[env] + SCEN_ID[scen])
    for p in people:
        p["pick_clip"] = str(rp.choice(picks))
    return dict(seed=seed, scen=scen, env=env, people=people)
