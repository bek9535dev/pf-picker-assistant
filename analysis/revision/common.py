"""Shared helpers for the revision analyses (sensors-4787216): BVH kinematics of the motion-capture clips, footprint
geometry and loading of the closed-loop episode records."""
import numpy as np, os, glob, json, pandas as pd
from scipy.spatial import ConvexHull

ROOT = os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
CLIPS = ROOT + '/models/mocap/clips'
BASE = os.environ.get('PF_EVAL', ROOT + '/results_v2/eval')
OUT = os.environ.get('PF_REV_OUT', ROOT + '/results/revision')
METHODS = ['PROPOSED', 'NO_SKEL', 'RULE_INTENT', 'NO_HOLD', 'APP_REID', 'APP_REID_REJ', 'BOOST', 'BOOST_REJ', 'POS_GATE']
HALF = (0.25, 0.22)            # footprint half extents incl. wheels (runner.foot_dist, nav.HALF)
TOTE_TOP = 0.62                # height of the top of the tote (URDF: base 0.13 + basket 0.325 + 0.125 m, rounded up)
LIMB = 0.05                    # radius of limbs/torso around the joint centres


def parse_bvh(path):
    txt = open(path).read().split('MOTION')
    joints, stack, pend = [], [], None
    for line in txt[0].split('\n'):
        s = line.strip()
        if s.startswith('ROOT') or s.startswith('JOINT'):
            joints.append(dict(name=s.split()[1], parent=stack[-1] if stack else None, offset=None, ch=[])); pend = len(joints) - 1
        elif s.startswith('End Site'):
            joints.append(dict(name=joints[stack[-1]]['name'] + '_end', parent=stack[-1], offset=None, ch=[])); pend = len(joints) - 1
        elif s == '{':
            stack.append(pend)
        elif s == '}':
            stack.pop()
        elif s.startswith('OFFSET'):
            joints[stack[-1]]['offset'] = np.array(list(map(float, s.split()[1:4])))
        elif s.startswith('CHANNELS'):
            joints[stack[-1]]['ch'] = s.split()[2:]
    m = txt[1].strip().split('\n'); nf = int(m[0].split()[1]); ft = float(m[1].split()[-1])
    data = np.array([list(map(float, l.split())) for l in m[2:2 + nf] if l.strip()])
    return joints, data, ft


def _rot(axis, deg):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a); o, z = np.ones_like(a), np.zeros_like(a)
    M = {'X': [[o, z, z], [z, c, -s], [z, s, c]], 'Y': [[c, z, s], [z, o, z], [-s, z, c]], 'Z': [[c, -s, z], [s, c, z], [z, z, o]]}[axis]
    return np.stack([np.stack(r, -1) for r in M], -2)


def fk(path):
    J, D, ft = parse_bvh(path); nf = len(D); col = 0; G = [None] * len(J); P = np.zeros((nf, len(J), 3))
    for i, j in enumerate(J):
        R = np.tile(np.eye(3), (nf, 1, 1)); t = np.zeros((nf, 3))
        for c in j['ch']:
            v = D[:, col]; col += 1
            if c.endswith('position'):
                t[:, 'XYZ'.index(c[0])] = v
            else:
                R = R @ _rot(c[0], v)
        if j['parent'] is None:
            G[i] = R; P[:, i] = t + j['offset']
        else:
            p = j['parent']; P[:, i] = P[:, p] + np.einsum('nij,j->ni', G[p], j['offset']); G[i] = G[p] @ R
    return J, P, ft


def body_hulls(zmax=TOTE_TOP, step=0.03):
    """Per clip: convex hull (body frame, in units of stature) of all joints below zmax (for a 1.75 m person), densified.
    Body frame: x lateral, y forward; yaw of the hips from the left-right hip axis of every frame."""
    H = {}
    for f in sorted(glob.glob(CLIPS + '/*.bvh')):
        J, P, ft = fk(f); y = P[..., 1]; foot = y.min(1, keepdims=True)
        hidx = [i for i, j in enumerate(J) if j['name'].lower().startswith('head')]
        stat = np.percentile(y[:, hidx].max(1) - foot[:, 0], 95)
        li = [i for i, j in enumerate(J) if j['name'] == 'LeftUpLeg'][0]; ri = [i for i, j in enumerate(J) if j['name'] == 'RightUpLeg'][0]
        lat = P[:, li, [0, 2]] - P[:, ri, [0, 2]]; ang = np.arctan2(lat[:, 1], lat[:, 0])
        rel = np.stack([P[..., 0] - P[:, 0:1, 0], P[..., 2] - P[:, 0:1, 2]], -1) / stat
        c, s = np.cos(-ang)[:, None], np.sin(-ang)[:, None]
        bx = c * rel[..., 0] - s * rel[..., 1]; by = s * rel[..., 0] + c * rel[..., 1]
        z = (y - foot) / stat
        msk = z <= zmax / 1.75
        pts = np.stack([bx[msk], by[msk]], -1); poly = pts[ConvexHull(pts).vertices]
        dense = []
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / (step / 1.75))))
            dense.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        H[os.path.basename(f)[:-4]] = np.concatenate(dense)
    return H


def rect_dist(px, py, rx, ry, ryaw):
    dx, dy = px - rx, py - ry; c, s = np.cos(ryaw), np.sin(ryaw)
    xr = c * dx + s * dy; yr = -s * dx + c * dy
    return np.hypot(np.maximum(np.abs(xr) - HALF[0], 0), np.maximum(np.abs(yr) - HALF[1], 0))


def rdcsv(d, name):
    p = os.path.join(d, name)
    return pd.read_csv(p if os.path.exists(p) else p + '.gz')


def episodes(method):
    return sorted(glob.glob(f'{BASE}/{method}/*/'))


def frame_points(zmax=TOTE_TOP, n_frames=40):
    """Per clip: body-frame joint positions (units of stature) of n_frames frames spread over the clip, joints below zmax.
    Returns dict clip -> list of (k_i, 2) arrays (one per frame)."""
    F = {}
    for f in sorted(glob.glob(CLIPS + '/*.bvh')):
        J, P, ft = fk(f); y = P[..., 1]; foot = y.min(1, keepdims=True)
        hidx = [i for i, j in enumerate(J) if j['name'].lower().startswith('head')]
        stat = np.percentile(y[:, hidx].max(1) - foot[:, 0], 95)
        li = [i for i, j in enumerate(J) if j['name'] == 'LeftUpLeg'][0]; ri = [i for i, j in enumerate(J) if j['name'] == 'RightUpLeg'][0]
        lat = P[:, li, [0, 2]] - P[:, ri, [0, 2]]; ang = np.arctan2(lat[:, 1], lat[:, 0])
        rel = np.stack([P[..., 0] - P[:, 0:1, 0], P[..., 2] - P[:, 0:1, 2]], -1) / stat
        c, s = np.cos(-ang)[:, None], np.sin(-ang)[:, None]
        bx = c * rel[..., 0] - s * rel[..., 1]; by = s * rel[..., 0] + c * rel[..., 1]
        z = (y - foot) / stat
        out = []
        for k in np.linspace(0, len(P) - 1, n_frames).astype(int):
            m = z[k] <= zmax / 1.75
            # include points along each bone (parent-child) below zmax, every ~3 cm
            pts = [np.stack([bx[k, m], by[k, m]], -1)]
            for i, j in enumerate(J):
                p = j['parent']
                if p is None or not (m[i] or m[p]):
                    continue
                a = np.array([bx[k, p], by[k, p]]); b = np.array([bx[k, i], by[k, i]])
                pts.append(a + (b - a) * np.linspace(0, 1, 6)[:, None])
            out.append(np.concatenate(pts))
        F[os.path.basename(f)[:-4]] = out
    return F
