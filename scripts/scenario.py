"""Episode generator: the picker (target) and the other workers with individual clothing, body height and
motion signature; picking routines with small repositioning moves and visits to the robot basket.

Scenarios
  S1  mixed clothing   - co-workers dress differently from the picker
  S2  uniform          - everybody wears the company uniform; body heights follow the population distribution
  S3  uniform + height - everybody wears the uniform and has the picker's skin tone and body height (+-2 cm);
                         only the motion signature can separate the picker from the co-workers
"""
import math, numpy as np
import layout as L, assets as AS

V, NAMES, ADJ = L.build_graph()
IDX = {n: i for i, n in enumerate(NAMES)}
ROBOT0 = (-9.8, -1.1, 0.0)        # robot start pose (next to the dispatch zone)
TSTART = (-7.5, -1.1)             # where the picker stands during enrolment (back towards the robot)
ANIM_CYCLE = 5.79                 # animation seconds of one gait cycle (two steps) of walk.dae
SCEN_ID = {"S1": 1, "S2": 2, "S3": 3}

def stride_ratio(step):
    return ANIM_CYCLE / (2.0 * step)

STEP_K, STEP_EXP = 0.40, 0.4      # step length at the preferred speed = 0.40 x body height x individual factor;
                                  # at other speeds the step length scales with (v / v_pref)^0.4

def motion_signature(rng):
    """Individual walking dynamics drawn from the population distribution. The step factor is the individual deviation
    of the step length from the height-proportional value (step length is set in make() from the body height)."""
    return dict(v_pref=float(rng.uniform(0.75, 1.35)), acc=float(rng.uniform(0.35, 1.2)), dec=float(rng.uniform(0.6, 1.6)),
                turn_rate=float(rng.uniform(1.2, 3.0)), speed_noise=float(rng.uniform(0.02, 0.10)), step_factor=float(rng.uniform(0.91, 1.09)))

def step_at(p, v):
    """Step length of person p at walking speed v (m)."""
    return p["step"] * (max(v, 0.3) / p["v_pref"]) ** STEP_EXP

def aisle_point(a, x, side=0):
    """Point on the centre line of aisle a (side=0) or 0.3 m towards the shelving row above (+1) or below (-1)."""
    return (float(x), float(L.AISLE_Y[a]) + 0.3 * side)

def shelf_heading(a, side):
    """Heading that faces the shelving row above (side=+1) or below (side=-1) aisle a."""
    return math.pi / 2 if side > 0 else -math.pi / 2

def picker_tasks(rng, n_picks, scen):
    """Picker routine. Every task carries a ground-truth work tag:
    enrol (standing in front of the robot for registration), transit (walking between pick locations),
    pick (standing at the shelf), micro (small repositioning along the shelf), visit (putting items into the basket)."""
    tasks = [("stand", 5.5, "enrol")]
    aisles = [int(a) for a in rng.permutation([1, 2, 3, 4])[:n_picks]]
    for a in aisles:
        x = float(rng.uniform(-6.5, 6.0))
        side = 1 if rng.random() < 0.5 else -1
        tasks.append(("goto", aisle_point(a, x, side), "transit"))
        n_moves = int(rng.integers(1, 4))
        for m in range(n_moves):
            tasks += [("face", shelf_heading(a, side), "pick"), ("stand", float(rng.uniform(3.0, 7.0)), "pick")]
            if m < n_moves - 1:                     # small repositioning along the shelf
                x = float(np.clip(x + rng.choice([-1, 1]) * rng.uniform(0.3, 0.9), -7.3, 7.3))
                if rng.random() < 0.4:
                    side = -side
                tasks.append(("goto", aisle_point(a, x, side), "micro"))
        if rng.random() < 0.6:
            tasks.append(("visit_robot", float(rng.uniform(1.5, 3.0)), "visit"))
    tasks += [("goto", (L.FRONT_X + 0.4, L.AISLE_Y[2]), "transit"), ("goto", (L.DISPATCH[0] + 0.3, L.DISPATCH[1] + 0.5), "transit"),
              ("stand", 3.0, "dispatch")]
    return tasks, aisles

def worker_tasks(rng, through=None):
    """Co-worker routine: walk between aisle points with short picking stops; `through` forces aisles shared with the picker.
    The routine ends at the back door of the hall, where the co-worker leaves the scene."""
    tasks = []
    aisles = list(through) if through else [int(rng.integers(0, 6)) for _ in range(4)]
    for a in aisles:
        x = float(rng.uniform(-6.5, 6.5))
        side = 1 if a == 0 else (-1 if a == 5 else (1 if rng.random() < 0.5 else -1))
        if rng.random() < 0.6:
            tasks += [("goto", aisle_point(a, x, side)), ("face", shelf_heading(a, side)), ("stand", float(rng.uniform(2.0, 6.0)))]
        else:
            tasks.append(("goto", aisle_point(a, x)))
        end = L.BACK_X - 0.5 if rng.random() < 0.5 else L.FRONT_X + 0.5
        tasks.append(("goto", (end + float(rng.uniform(-0.3, 0.3)), L.AISLE_Y[a])))
    tasks.append(("goto", (L.BACK_X + 0.6, float(rng.choice([-4.4, 0.0, 4.4])) + float(rng.uniform(-0.4, 0.4)))))
    return tasks

def make(seed, scen):
    rng = np.random.default_rng(1000 * seed + SCEN_ID[scen])
    uniform = scen in ("S2", "S3")
    skin = str(rng.choice(list(AS.SKIN)))
    h_t = float(rng.uniform(1.65, 1.85))
    if uniform:
        t_look = ("uniform", "uniform", skin)
    else:
        t_look = (str(rng.choice(AS.CASUAL_SHIRTS)), str(rng.choice(AS.CASUAL_TROUSERS)), skin)
    sig = motion_signature(rng)
    tasks, aisles = picker_tasks(rng, 3, scen)
    people = [dict(role="picker", shirt=t_look[0], trousers=t_look[1], skin=t_look[2], height=h_t, **sig,
                   start=TSTART, start_heading=0.0, start_delay=0.0, tasks=tasks)]
    n_other = {"S1": 3, "S2": 4, "S3": 4}[scen]
    for i in range(n_other):
        s = motion_signature(rng)
        if scen == "S3":
            h = h_t + float(rng.uniform(-0.02, 0.02)); look = ("uniform", "uniform", skin)
        elif scen == "S2":
            h = float(rng.uniform(1.60, 1.90)); look = ("uniform", "uniform", str(rng.choice(list(AS.SKIN))))
        else:
            h = float(rng.uniform(1.60, 1.90))
            look = (str(rng.choice([c for c in AS.CASUAL_SHIRTS if c != t_look[0]])), str(rng.choice(AS.CASUAL_TROUSERS)), str(rng.choice(list(AS.SKIN))))
        through = [aisles[(i + j) % len(aisles)] for j in range(3)] if i < 2 else None
        wt = worker_tasks(rng, through)
        first = wt[0][1]
        start = (float(np.clip(first[0] + rng.uniform(-3, 3), -7.5, 7.5)), first[1])
        people.append(dict(role="coworker", shirt=look[0], trousers=look[1], skin=look[2], height=h, **s,
                           start=start, start_heading=float(rng.choice([0.0, math.pi])),
                           start_delay=float(rng.uniform(0.0, 8.0)), tasks=wt, parking=(-6.0 + 3.0 * i, 30.0)))
    for p in people:
        p["step"] = STEP_K * p["height"] * p["step_factor"]          # step length at the preferred speed
        p["scale"] = p["height"] / AS.BASE_HEIGHT; p["stride_ratio"] = stride_ratio(p["step"])
    return dict(seed=seed, scen=scen, people=people, payload=float(rng.choice([0.0, 8.0])))

def world_people(sc):
    return [dict(shirt=p["shirt"], trousers=p["trousers"], skin=p["skin"], scale=p["scale"], stride_ratio=p["stride_ratio"],
                 x=p["start"][0], y=p["start"][1], yaw=p["start_heading"]) for p in sc["people"]]
