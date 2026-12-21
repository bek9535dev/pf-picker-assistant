"""R3-2, gait-phase bounds of whole-body contact: for every 0.1-s step with a person near the robot, the footprint
distance of the person's body (joints and bones below the top of the tote, 5 cm limb radius) is evaluated for 40
frames spread over the person's current clip. 'certain' contact: all frames intersect the footprint (contact whatever
the phase of the motion); 'possible' contact: at least one frame does. The actual contact lies between the two."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
FR = frame_points()


def dist_frames(g, ii, frames, hgt):
    h = g.heading.values[ii]; fx, fy, lx, ly = np.cos(h), np.sin(h), -np.sin(h), np.cos(h)
    D = np.empty((len(ii), len(frames)))
    for k, pts in enumerate(frames):
        pts = pts * hgt
        X = g.x.values[ii, None] + pts[None, :, 0] * lx[:, None] + pts[None, :, 1] * fx[:, None]
        Y = g.y.values[ii, None] + pts[None, :, 0] * ly[:, None] + pts[None, :, 1] * fy[:, None]
        D[:, k] = rect_dist(X, Y, g.rx.values[ii, None], g.ry.values[ii, None], g.yaw.values[ii, None]).min(1) - LIMB
    return D


def episode(ep):
    G = rdcsv(ep, 'people_ground_truth.csv'); R = rdcsv(ep, 'robot_state.csv'); E = json.load(open(ep + 'episode.json'))
    spec = E['spec']
    G = G.merge(R[['t', 'x', 'y', 'yaw', 'v', 'behaviour']].drop_duplicates('t').rename(columns={'x': 'rx', 'y': 'ry'}), on='t')
    if 'left_hall' in G:
        G = G[G.left_hall == 0]
    out = []
    for pid, g in G.groupby('person_id'):
        p = spec['people'][pid]; hgt = p['height']; g = g.sort_values('t').reset_index(drop=True)
        dmin = np.full(len(g), 9.0); dmax = np.full(len(g), 9.0)
        near = np.hypot(g.x.values - g.rx.values, g.y.values - g.ry.values) < 1.4
        isp = g.phase.values == 'pick'
        walkF = FR[p['clip']['trial']] + FR[p.get('clip_b', p['clip'])['trial']]
        for msk, frames in ((near & isp, FR[p['pick_clip']]), (near & ~isp, walkF)):
            ii = np.where(msk)[0]
            for k0 in range(0, len(ii), 1500):
                jj = ii[k0:k0 + 1500]; D = dist_frames(g, jj, frames, hgt)
                dmin[jj] = D.min(1); dmax[jj] = D.max(1)
        out.append(pd.DataFrame(dict(t=g.t.values, pid=pid, dpos=dmin, dcert=dmax, v=g.v.values, beh=g.behaviour.values, phase=g.phase.values)))
    return pd.concat(out)


def onsets(D, col):
    ev = []
    for pid, g in D.groupby('pid'):
        inc = False
        for t, d, v, b, ph in zip(g.t, g[col], g.v, g.beh, g.phase):
            if d < 0 and not inc:
                inc = True; ev.append(dict(t=t, pid=pid, v=v, beh=b, phase=ph))
            elif inc and d > 0.1:
                inc = False
    return ev


if __name__ == '__main__':
    EV = []
    for m in METHODS:
        for ep in episodes(m):
            D = episode(ep); name = os.path.basename(ep.rstrip('/'))
            EV += [dict(method=m, ep=name, kind='possible', **e) for e in onsets(D, 'dpos')]
            EV += [dict(method=m, ep=name, kind='certain', **e) for e in onsets(D, 'dcert')]
        print(m, flush=True)
    pd.DataFrame(EV).to_csv(OUT + '/contacts_phase_events.csv', index=False)
