"""R3-2: contacts of the 1215 closed-loop episodes recomputed at leg level (as published: footprint within 0.15 m of
the pelvis) and at whole-body level (convex hull of all motion-capture joints below the top of the tote, per clip and
posture, oriented by the ground-truth heading, plus 5 cm limb radius); robot speed at every contact onset."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

H = body_hulls()


def episode(ep):
    G = rdcsv(ep, 'people_ground_truth.csv'); R = rdcsv(ep, 'robot_state.csv'); E = json.load(open(ep + 'episode.json'))
    spec, M = E['spec'], E['metrics']
    G = G.merge(R[['t', 'x', 'y', 'yaw', 'v', 'w', 'behaviour']].drop_duplicates('t').rename(columns={'x': 'rx', 'y': 'ry'}), on='t')
    if 'left_hall' in G:
        G = G[G.left_hall == 0]
    out = []
    for pid, g in G.groupby('person_id'):
        p = spec['people'][pid]; hgt = p['height']; g = g.sort_values('t')
        walk = np.concatenate([H[p['clip']['trial']], H[p.get('clip_b', p['clip'])['trial']]]) * hgt
        pick = H[p['pick_clip']] * hgt
        d_leg = rect_dist(g.x.values, g.y.values, g.rx.values, g.ry.values, g.yaw.values) - 0.15
        d_body = np.full(len(g), 9.0)
        near = np.hypot(g.x.values - g.rx.values, g.y.values - g.ry.values) < 1.4     # hull reach < 0.7 m + footprint 0.33 m
        isp = g.phase.values == 'pick'
        for msk, pts in ((near & isp, pick), (near & ~isp, walk)):
            idx = np.where(msk)[0]
            for k0 in range(0, len(idx), 2000):
                ii = idx[k0:k0 + 2000]; h = g.heading.values[ii]
                fx, fy, lx, ly = np.cos(h), np.sin(h), -np.sin(h), np.cos(h)
                X = g.x.values[ii, None] + pts[None, :, 0] * lx[:, None] + pts[None, :, 1] * fx[:, None]
                Y = g.y.values[ii, None] + pts[None, :, 0] * ly[:, None] + pts[None, :, 1] * fy[:, None]
                d_body[ii] = rect_dist(X, Y, g.rx.values[ii, None], g.ry.values[ii, None], g.yaw.values[ii, None]).min(1) - LIMB
        out.append(pd.DataFrame(dict(t=g.t.values, pid=pid, d_leg=d_leg, d_body=d_body, v=g.v.values, w=g.w.values,
                                     beh=g.behaviour.values, phase=g.phase.values, pspeed=g.speed.values)))
    return pd.concat(out), M


def onsets(D, col):
    ev = []
    for pid, g in D.groupby('pid'):
        inc = False
        for t, d, v, w, b, ph, ps in zip(g.t, g[col], g.v, g.w, g.beh, g.phase, g.pspeed):
            if d < 0 and not inc:
                inc = True; ev.append(dict(t=t, pid=pid, v=v, w=w, beh=b, phase=ph, pspeed=ps))
            elif inc and d > 0.1:
                inc = False
    return ev


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); rows, EV = [], []
    for m in METHODS:
        for ep in episodes(m):
            D, M = episode(ep); name = os.path.basename(ep.rstrip('/'))
            el, eb = onsets(D, 'd_leg'), onsets(D, 'd_body')
            EV += [dict(method=m, ep=name, kind='leg', **e) for e in el] + [dict(method=m, ep=name, kind='body', **e) for e in eb]
            rows.append(dict(method=m, ep=name, logged_n=M.get('n_contact'), n_leg=len(el), n_body=len(eb),
                             min_leg=float(D.d_leg.min()), min_body=float(D.d_body.min()),
                             body_t=0.1 * float((D.d_body < 0).sum()), leg_t=0.1 * float((D.d_leg < 0).sum())))
            del D
        print(m, flush=True)
    pd.DataFrame(rows).to_csv(OUT + '/contacts_episode.csv', index=False)
    pd.DataFrame(EV).to_csv(OUT + '/contacts_events.csv', index=False)
