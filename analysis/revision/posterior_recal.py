"""R2-C / R1-10: recalibration of the posterior of the proposed identification model.

On the posterior snapshots of the ambiguity events (every 1 s; published de-duplicated replay, results replay_v3),
the posterior is recomputed with three calibration parameters fitted on the calibration split by minimising the
negative log-likelihood of the true hypothesis (the candidate carrying the picker, or the null hypothesis):
  P_i ~ exp(a log w_i + S_i / T),  P_0 ~ exp(a log w_0 + beta)
  T: temperature of the summed cue evidence, a: exponent of the prior masses, beta: offset of the null hypothesis.
Variants: published (T=1, a=1, beta=0); temperature only; full three-parameter map; and isotonic regression of P_b
fitted on the calibration split (post-hoc, decision-free). ECE (10 bins), Brier score, 95% session-bootstrap CIs.
    python posterior_recal.py -> out/recal_summary.csv, out/recal_reliability.csv, out/recal_params.json"""
import json, glob, math, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
ROOT = os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
R = ROOT + '/results_v2/replay_v3'; OUT = os.environ.get('PF_REV_OUT', ROOT + '/results/revision'); RNG = np.random.default_rng(20261218)


def load(split):
    S = []
    for f in sorted(glob.glob(f'{R}/{split}_E[123]*_snap.jsonl')):
        for line in open(f):
            d = json.loads(line)
            if d.get('m', 'PROPOSED') == 'PROPOSED' and d['cands']:
                S.append(d)
    return S


def arrays(S):
    """Flatten snapshots: per candidate log-prior, evidence, label; per snapshot null log-prior."""
    lw, e, lab, sid, lw0, sess = [], [], [], [], [], []
    for k, d in enumerate(S):
        for c in d['cands']:
            lw.append(c['lw']); e.append(c['e']); lab.append(c['lab']); sid.append(k)
        lw0.append(d['lw0']); sess.append(d['s'])
    return dict(lw=np.array(lw), e=np.array(e), lab=np.array(lab), sid=np.array(sid), lw0=np.array(lw0), sess=np.array(sess), n=len(S))


def post(A, T=1.0, a=1.0, beta=0.0):
    sc = a * A['lw'] + A['e'] / T; s0 = a * A['lw0'] + beta
    m = np.maximum(np.maximum.reduceat(sc, np.r_[0, np.flatnonzero(np.diff(A['sid'])) + 1]), s0)
    ex = np.exp(sc - m[A['sid']]); den = np.bincount(A['sid'], ex, A['n']) + np.exp(s0 - m)
    p = ex / den[A['sid']]; p0 = np.exp(s0 - m) / den
    return p, p0


def outcomes(A, p, p0):
    """P_b of the most probable candidate and whether it carries the picker; P_0 and whether no candidate does."""
    n = A['n']; pb = np.zeros(n); yb = np.zeros(n, int); y0 = np.ones(n, int); ptrue = p0.copy()
    best = {}
    for i, (k, pp, l) in enumerate(zip(A['sid'], p, A['lab'])):
        if k not in best or pp > best[k][0]:
            best[k] = (pp, l)
        if l == 0:
            y0[k] = 0
    ptrue_c = np.bincount(A['sid'], np.where(A['lab'] == 0, p, 0.0), n)
    ptrue = np.where(y0 == 0, ptrue_c, p0)
    for k, (pp, l) in best.items():
        pb[k] = pp; yb[k] = int(l == 0)
    return pb, yb, p0, y0, ptrue


def nll(A, T, a, beta):
    p, p0 = post(A, T, a, beta); _, _, _, _, pt = outcomes(A, p, p0)
    return -np.mean(np.log(np.clip(pt, 1e-12, 1)))


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); k = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); e = 0.0; rel = []
    for i in range(bins):
        m = k == i
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean()); rel.append(dict(bin=i, n=int(m.sum()), conf=p[m].mean(), acc=y[m].mean()))
    return e, rel


def boot(p, y, sess, nb=2000):
    us = np.unique(sess); idx = {s: np.flatnonzero(sess == s) for s in us}; B = []
    for _ in range(nb):
        ii = np.concatenate([idx[s] for s in RNG.choice(us, len(us))]); B.append(ece(p[ii], y[ii])[0])
    return np.percentile(B, [2.5, 97.5])


if __name__ == '__main__':
    C, Tt = arrays(load('calib')), arrays(load('test'))
    print('snapshots calib', C['n'], 'test', Tt['n'])
    fT = minimize(lambda x: nll(C, math.exp(x[0]), 1.0, 0.0), [0.0], method='Nelder-Mead')
    f3 = minimize(lambda x: nll(C, math.exp(x[0]), x[1], x[2]), [0.0, 1.0, 0.0], method='Nelder-Mead', options=dict(maxiter=2000, xatol=1e-4, fatol=1e-7))
    V = {'published': (1.0, 1.0, 0.0), 'temperature': (math.exp(fT.x[0]), 1.0, 0.0), 'three-parameter': (math.exp(f3.x[0]), f3.x[1], f3.x[2])}
    rows, rel_rows = [], []
    pb_c, yb_c, _, _, _ = outcomes(C, *post(C, *V['published']))
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(pb_c, yb_c)
    for name, par in V.items():
        for split, A in (('calib', C), ('test', Tt)):
            p, p0 = post(A, *par); pb, yb, p0_, y0, pt = outcomes(A, p, p0); sess = A['sess']
            eb, rb = ece(pb, yb); e0, r0 = ece(p0_, y0)
            rows.append(dict(variant=name, split=split, T=par[0], a=par[1], beta=par[2], n=A['n'], mean_pb=pb.mean(), acc_b=yb.mean(),
                             ece_b=eb, ece_b_ci=boot(pb, yb, sess) if split == 'test' else None, brier_b=np.mean((pb - yb) ** 2),
                             mean_p0=p0_.mean(), freq_0=y0.mean(), ece_0=e0, ece_0_ci=boot(p0_, y0, sess) if split == 'test' else None,
                             nll=-np.mean(np.log(np.clip(pt, 1e-12, 1)))))
            for r in rb:
                rel_rows.append(dict(variant=name, split=split, target='best', **r))
            for r in r0:
                rel_rows.append(dict(variant=name, split=split, target='null', **r))
    p, p0 = post(Tt, *V['published']); pb, yb, _, _, _ = outcomes(Tt, p, p0); pi = iso.predict(pb); ei, ri = ece(pi, yb)
    rows.append(dict(variant='isotonic on P_b', split='test', n=Tt['n'], mean_pb=pi.mean(), acc_b=yb.mean(), ece_b=ei,
                     ece_b_ci=boot(pi, yb, Tt['sess']), brier_b=np.mean((pi - yb) ** 2)))
    for r in ri:
        rel_rows.append(dict(variant='isotonic on P_b', split='test', target='best', **r))
    S = pd.DataFrame(rows); S.to_csv(f'{OUT}/recal_summary.csv', index=False); pd.DataFrame(rel_rows).to_csv(f'{OUT}/recal_reliability.csv', index=False)
    json.dump({k: list(v) for k, v in V.items()}, open(f'{OUT}/recal_params.json', 'w'), indent=1)
    pd.set_option('display.width', 250); print(S.round(3).to_string())
