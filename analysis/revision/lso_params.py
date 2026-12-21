"""R3-6: leave-subject-out recalibration of the person-dependent quantities of the identification model.

The 16 motion-capture subjects are split into 4 folds. For each fold, the population statistics of the motion
signature (cruise speed, laser step length) and of the skeleton (trunk lean) are recomputed from the calibration-split
windows of the other subjects only (same estimator as identity_calib.spread_stats), and the cue selection rule is
re-applied; every other calibrated quantity (tracker swap priors, null probabilities, colour and re-appearance maps,
commit schedule) is kept, since it does not depend on the identity of the people. The test sessions whose picker
belongs to the fold form that fold's test set (picker never seen in calibration, as a person whose motion clips the
calibration statistics do not contain).
    python lso_params.py -> out/lso/params_fold<k>.json, out/lso/split_fold<k>/ (links), out/lso/folds.csv"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))), 'v2'))
ROOT = os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))); OUT = os.environ.get('PF_REV_OUT', ROOT + '/results/revision') + '/lso'; os.makedirs(OUT, exist_ok=True)
import perception as PC, skeleton as SK
from identity_calib import spread_stats
P0 = json.load(open(f'{ROOT}/data/v2/identity_model.json'))
MW = pd.read_csv(f'{ROOT}/results/calib_motion_windows.csv'); SW = pd.read_csv(f'{ROOT}/results/calib_skeleton_windows.csv')
PE = pd.read_csv(os.environ.get('PF_REV_OUT', ROOT + '/results/revision') + '/dataset_people.csv')
# check: all subjects reproduce the published statistics
ms = spread_stats(MW, ['v_cruise', 'step']); print('reproduced', {k: (round(v['mu_pop'], 4), round(v['s_pop'], 4), round(v['s_w'], 4)) for k, v in ms.items()},
                                               'published', {k: (round(P0['motion'][k]['mu_pop'], 4), round(P0['motion'][k]['s_pop'], 4), round(P0['motion'][k]['s_win'], 4)) for k in ms})
ss = spread_stats(SW, ['lean']); print('lean reproduced', ss['lean'], 'published', P0['skel']['lean'])
tp = PE[(PE.split == 'test') & (PE.role == 'picker')]
subs = tp.subject.value_counts().index.tolist() + [s for s in sorted(PE.subject.unique()) if s not in tp.subject.unique()]
fold_of = {s: i % 4 for i, s in enumerate(subs)}
rows = []
for f in range(4):
    held = [s for s in fold_of if fold_of[s] == f]
    P = json.loads(json.dumps(P0))
    mw = MW[~MW.subject.isin(held)]; sw = SW[~SW.subject.isin(held)]
    for k, s in spread_stats(mw, PC.FEATURES).items():
        if k in P['motion']:
            P['motion'][k].update(mu_pop=s['mu_pop'], s_pop=s['s_pop'], s_win=s['s_w'], n_windows=s['n_windows'])
    for k, s in spread_stats(sw, SK.SK_FEATURES).items():
        if k in P['skel']:
            P['skel'][k].update(mu_pop=s['mu_pop'], s_pop=s['s_pop'], s_w=s['s_w'], n_windows=s['n_windows'])
    P['use_motion'] = [k for k in PC.FEATURES if k in P['motion'] and np.isfinite(P['motion'][k]['s_win']) and P['motion'][k]['s_pop'] > 1.2 * P['motion'][k]['s_win']]
    P['use_skel'] = [k for k in SK.SK_FEATURES if k in P['skel'] and k != 'height' and np.isfinite(P['skel'][k]['s_w']) and P['skel'][k]['s_pop'] > 1.2 * P['skel'][k]['s_w']]
    json.dump(P, open(f'{OUT}/params_fold{f}.json', 'w'), indent=1)
    sess = sorted(tp[tp.subject.isin(held)].session)
    d = f'{OUT}/split_fold{f}'; os.makedirs(d, exist_ok=True)
    for s in sess:
        if not os.path.exists(f'{d}/{s}'):
            os.symlink(os.environ.get('PF_DATASET', ROOT + '/dataset_v2/sessions') + f'/{s}', f'{d}/{s}')
    rows.append(dict(fold=f, held_subjects=' '.join(map(str, held)), n_test_sessions=len(sess), use_motion=' '.join(P['use_motion']), use_skel=' '.join(P['use_skel']),
                     v_mu=P['motion']['v_cruise']['mu_pop'], v_spop=P['motion']['v_cruise']['s_pop'], v_sw=P['motion']['v_cruise']['s_win'],
                     step_mu=P['motion']['step']['mu_pop'], lean_mu=P['skel']['lean']['mu_pop'],
                     calib_windows_left=len(mw), calib_persons_left=mw.groupby(['session', 'person']).ngroups))
F = pd.DataFrame(rows); F.to_csv(f'{OUT}/folds.csv', index=False); print(F.to_string())
# overlap of the motion clips themselves between the calibration and test splits (people level)
