"""Motion-capture gaits of real people (CMU Graphics Lab Motion Capture Database, BVH conversion by B. Hahne) for the
simulated workers.

For every selected walking trial the steady part of the walk is cut into a loopable in-place clip of an integer number
of gait cycles (left heel strike to left heel strike): the walking direction is rotated onto the forward axis, the
constant-speed progression is removed from the root while the within-cycle surge, the lateral sway and the vertical
bob of the pelvis are kept. The clip therefore preserves the individual gait of the recorded person (cadence, step
length relative to leg length, pelvis motion, arm swing). The metadata of every clip contains the ground-truth gait
parameters mapped onto the skin of the simulated worker (walk.dae, CMU skeleton).

    python mocap.py            -> models/mocap/clips/<trial>.bvh and models/mocap/clips/clips.json
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, os, re, numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.signal import find_peaks

ROOT = _PF + "/models/mocap"
SKIN_THIGH, SKIN_SHANK = 0.4362, 0.4460          # walk.dae bone lengths at unit scale (m); skin height 1.563 m
SKIN_LEG = SKIN_THIGH + SKIN_SHANK

def parse(path):
    txt = open(path).read(); head, motion = txt.split("MOTION")
    joints, stack, cur = [], [], None
    for line in head.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT"):
            cur = dict(name=w[1], parent=stack[-1] if stack else -1, offset=None, channels=[]); joints.append(cur)
        elif w[0] == "End":
            cur = dict(name=joints[stack[-1]]["name"] + "_end", parent=stack[-1], offset=None, channels=[], end=True); joints.append(cur)
        elif w[0] == "{":
            stack.append(len(joints) - 1)
        elif w[0] == "}":
            stack.pop()
        elif w[0] == "OFFSET":
            cur["offset"] = np.array(w[1:4], float)
        elif w[0] == "CHANNELS":
            cur["channels"] = w[2:]
    ml = motion.strip().splitlines()
    nf = int(ml[0].split()[1]); dt = float(ml[1].split()[2])
    F = np.array([list(map(float, l.split())) for l in ml[2:2 + nf]])
    return dict(head=head, joints=joints, frames=F, dt=dt)

def channel_index(B):
    idx, k = [], 0
    for j in B["joints"]:
        idx.append(k); k += len(j["channels"])
    return idx

def rotations(B, F=None):
    """Local rotation of every joint per frame (scipy Rotation, BVH intrinsic order as listed in CHANNELS)."""
    F = B["frames"] if F is None else F
    out, idx = [], channel_index(B)
    for j, i0 in zip(B["joints"], idx):
        ch = [c for c in j["channels"] if c.endswith("rotation")]
        if not ch:
            out.append(None); continue
        cols = [i0 + j["channels"].index(c) for c in ch]
        order = "".join(c[0] for c in ch)                 # e.g. 'ZYX' (intrinsic)
        out.append(Rot.from_euler(order, F[:, cols], degrees=True))
    return out

def fk(B, F=None):
    """Global positions of all joints (BVH units) per frame."""
    F = B["frames"] if F is None else F
    R = rotations(B, F); idx = channel_index(B); n = len(F)
    pos = [None] * len(B["joints"]); grot = [None] * len(B["joints"])
    for k, j in enumerate(B["joints"]):
        if j["parent"] < 0:
            p = F[:, idx[k]:idx[k] + 3] + j["offset"]
            pos[k] = p; grot[k] = R[k]
        else:
            pp, pr = pos[j["parent"]], grot[j["parent"]]
            pos[k] = pp + pr.apply(np.tile(j["offset"], (n, 1)))
            grot[k] = pr * R[k] if R[k] is not None else pr
    return {j["name"]: p for j, p in zip(B["joints"], pos)}

def leg_length(B):
    off = {j["name"]: j["offset"] for j in B["joints"]}
    return float(np.linalg.norm(off["LeftLeg"]) + np.linalg.norm(off["LeftFoot"]))

def make_clip(path, n_cycles=2):
    B = parse(path); F = B["frames"][1:].copy(); dt = B["dt"]      # frame 0 is the added T-pose
    P = fk(B, F); hip = P["Hips"]
    d = hip[-1, [0, 2]] - hip[0, [0, 2]]; th = np.arctan2(d[0], d[1])        # walking direction in the X-Z plane (from +Z)
    rot_y = Rot.from_euler("y", -th)
    # forward offset of the left foot relative to the pelvis in the walking frame: maxima = left heel strike
    rel = rot_y.apply(P["LeftFoot"] - hip); fwd = rel[:, 2]
    pk, _ = find_peaks(fwd, distance=int(0.6 / dt), prominence=0.5)
    if len(pk) < n_cycles + 1:
        return None
    hip_w = rot_y.apply(hip)
    speed = np.array([(hip_w[pk[i + 1], 2] - hip_w[pk[i], 2]) / ((pk[i + 1] - pk[i]) * dt) for i in range(len(pk) - 1)])
    med = np.median(speed)
    best, bi = 1e9, None
    for i in range(len(pk) - n_cycles):
        sp = speed[i:i + n_cycles]
        cost = np.abs(sp - med).sum() / med + (0.2 if pk[i] * dt < 0.4 else 0.0)
        if cost < best:
            best, bi = cost, i
    a, b = pk[bi], pk[bi + n_cycles]
    C = F[a:b].copy(); n = len(C)
    # root: remove the progression along the line through the start and the end of the clip (original axes; the
    # recorded walking direction is undone by the yaw offset of the actor controller, see meta["direction_deg"])
    idx = channel_index(B); i0 = idx[0]; ch = B["joints"][0]["channels"]
    px, py, pz = (i0 + ch.index(c) for c in ("Xposition", "Yposition", "Zposition"))
    t = np.arange(n) / n                                   # end point excluded: the loop continues at the start pose
    total = F[b, [px, py, pz]] - C[0, [px, py, pz]]
    C[:, px] -= C[0, px] + total[0] * t; C[:, pz] -= C[0, pz] + total[2] * t
    total = rot_y.apply(total)
    # ground-truth gait parameters on the skin of the simulated worker
    k = SKIN_LEG / leg_length(B)                          # metres of the skin per BVH unit of this person
    Pc = {k_: rot_y.apply(v) for k_, v in fk(B, C).items()}; hip_c = Pc["Hips"]
    stride_u = float(total[2] / n_cycles); cyc_t = (b - a) * dt / n_cycles
    hand = Pc["LeftHand"][:, 2] - hip_c[:, 2]
    meta = dict(trial=os.path.basename(path)[:-4], subject=os.path.basename(path).split("_")[0], n_cycles=n_cycles, frames=int(n),
                frame_time=dt, cycle_time=cyc_t, cadence_steps_per_min=120.0 / cyc_t, stride_bvh=stride_u,
                leg_bvh=leg_length(B), m_per_unit=k, stride_m=stride_u * k, speed_mps=stride_u * k / cyc_t,
                step_length_rel=stride_u / 2 / leg_length(B), bob_m=float(np.ptp(hip_c[:, 1]) * k), sway_m=float(np.ptp(hip_c[:, 0]) * k),
                surge_m=float(np.ptp(hip_c[:, 2]) * k), arm_swing_m=float(np.ptp(hand) * k), direction_deg=float(np.degrees(th)),
                speed_cv_cycles=float(np.std(speed) / med))
    return B, C, meta

def write_clip(B, C, path):
    with open(path, "w") as f:
        f.write(B["head"]); f.write(f"MOTION\nFrames: {len(C)}\nFrame Time: {B['dt']:.7f}\n")
        for row in C:
            f.write(" ".join(f"{v:.5f}" for v in row) + "\n")

def main():
    rows = [l.split("\t") for l in open(f"{ROOT}/cmu_index.tsv").read().splitlines()]
    sel = [(a, b.strip()) for a, b in rows if re.fullmatch(r"(slow |brisk |fast )?walk(ing)?", b.strip().lower())]
    os.makedirs(f"{ROOT}/clips", exist_ok=True); out = []
    for trial, desc in sel:
        src = f"{ROOT}/cmu/{trial.split('_')[0].zfill(3)}/{trial}.bvh"
        if not os.path.exists(src):
            continue
        r = make_clip(src)
        if r is None:
            print("skip", trial); continue
        B, C, meta = r; meta["description"] = desc
        write_clip(B, C, f"{ROOT}/clips/{trial}.bvh"); out.append(meta)
    json.dump(out, open(f"{ROOT}/clips/clips.json", "w"), indent=1)
    import pandas as pd
    D = pd.DataFrame(out)
    print(len(D), "clips of", D.subject.nunique(), "subjects")
    print(D[["trial", "description", "cycle_time", "cadence_steps_per_min", "stride_m", "speed_mps", "step_length_rel", "bob_m", "sway_m", "arm_swing_m"]].round(3).to_string(index=False))


ACTIONS = {"standing": [("77_02", 3.0, 4.7), ("82_08", 2.6, 5.4)],      # "standing", "stand still": upright idle standing (lean < 8 deg)
           "talking": [("18_08", 1.0, 14.0), ("19_08", 1.0, 14.0)],       # conversation with hand gestures
           # subject 26 clips (bend, pick up / lift) are retargeted onto the skin as sitting on the floor: not used
           "picking": [("15_06", 1.0, 9.0), ("15_07", 0.9, 9.0),          # lean forward and reach; lean forward, tiptoe, reach (high shelf)
                       ("02_06", 11.4, 7.0), ("13_29", 32.0, 5.5),        # bend over, scoop up, rise, lift arm; squats
                       ("69_71", 3.0, 2.6), ("14_20", 1.0, 8.0)]}         # squat, pick up object; reach up, bend over

def heading(B, C):
    """Mean facing direction of the root (from +Z in the X-Z plane, degrees)."""
    R = rotations(B, C)[0]; f = R.apply(np.tile([0.0, 0.0, 1.0], (len(C), 1)))
    return float(np.degrees(np.arctan2(f[:, 0].mean(), f[:, 2].mean())))

def make_action_clip(trial, start, dur, blend=0.5):
    """Loopable in-place clip of a stationary activity: segment, removal of the root drift, cross-fade into the start pose."""
    B = parse(f"{ROOT}/cmu/{trial.split('_')[0].zfill(3)}/{trial}.bvh"); dt = B["dt"]
    a = 1 + int(start / dt); b = min(len(B["frames"]), a + int(dur / dt)); C = B["frames"][a:b].copy(); n = len(C)
    idx = channel_index(B); i0 = idx[0]; ch = B["joints"][0]["channels"]
    px, pz = i0 + ch.index("Xposition"), i0 + ch.index("Zposition")
    t = np.arange(n) / (n - 1)
    for c in (px, pz):
        C[:, c] -= C[0, c] + (C[-1, c] - C[0, c]) * t
    nb = int(blend / dt); w = np.linspace(0, 1, nb)                  # cross-fade of the last frames into the first frame
    R = rotations(B, C)
    for k, (j, j0) in enumerate(zip(B["joints"], idx)):
        if R[k] is None:
            continue
        rch = [c for c in j["channels"] if c.endswith("rotation")]; cols = [j0 + j["channels"].index(c) for c in rch]
        order = "".join(c[0] for c in rch)
        q_end = R[k][n - nb:]; q0 = R[k][0]
        mixed = [Rot.from_quat(_slerp(q_end[i].as_quat(), q0.as_quat(), w[i])) for i in range(nb)]
        C[n - nb:, cols] = np.array([m.as_euler(order, degrees=True) for m in mixed])
    py = i0 + ch.index("Yposition")
    C[n - nb:, py] = C[n - nb:, py] * (1 - w) + C[0, py] * w
    return B, C, dict(trial=trial, start=start, duration=n * dt, heading_deg=heading(B, C), frame_time=dt)

def _slerp(q1, q2, u):
    if np.dot(q1, q2) < 0:
        q2 = -q2
    d = np.clip(np.dot(q1, q2), -1, 1); th = np.arccos(d)
    if th < 1e-6:
        return q1
    return (np.sin((1 - u) * th) * q1 + np.sin(u * th) * q2) / np.sin(th)

def main_actions():
    out = {}
    for kind, lst in ACTIONS.items():
        for trial, s0, dur in lst:
            B, C, meta = make_action_clip(trial, s0, dur); meta["kind"] = kind
            name = f"{kind}_{trial}"; write_clip(B, C, f"{ROOT}/clips/{name}.bvh"); out[name] = meta
            print(name, round(meta["duration"], 1), "s heading", round(meta["heading_deg"], 1))
    json.dump(out, open(f"{ROOT}/clips/actions.json", "w"), indent=1)

if __name__ == "__main__":
    import sys
    main_actions() if "--actions" in sys.argv else main()
