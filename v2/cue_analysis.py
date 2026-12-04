"""Offline analysis of the identity cues on the recorded v2 sessions (dataset_v2/sessions/<env>_<scen>_seed<seed>).

For every session the 3D skeleton sequences recorded by the robot (YOLO11-pose keypoints lifted with the depth image)
are grouped by the ground-truth person and cut into walking windows (track speed above 0.5 m/s, 3-6 s, at least 12
skeletons). Every window gives the skeleton gait signature of skeleton.features. The picker's enrolment signature is
computed from the windows of the enrolment walk (t < T_ENROL).

Verification pairs
  genuine   picker enrolment signature  vs  picker windows after the enrolment (another recorded trial of the same
            real person: within-person variability of walking + estimation noise)
  impostor  picker enrolment signature  vs  co-worker windows of the same session, and vs the pickers' windows of
            other sessions of the same environment and scenario whose picker is a different CMU subject
Per cue: |difference| normalised by the population standard deviation; AUC of genuine vs impostor (higher = more
discriminative). Combined: sum of squared normalised differences over the available cues (diagonal Mahalanobis).
    python cue_analysis.py [sessions dir] -> results_v2/cue_analysis.csv / .json"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, glob, json, numpy as np, pandas as pd
sys.path.insert(0, _PF + "/v2")
import skeleton as SK

ROOT = _PF + ""
KP = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
T_ENROL = 30.0
CUES = SK.SK_FEATURES

def windows(df, wlen=4.0, step=2.0):
    """Walking windows of one person's skeleton rows (sorted by t)."""
    out = []
    if len(df) < 12:
        return out
    t = df.t.values; sp = np.hypot(df.vx.values, df.vy.values)
    P = df[[f"{k}_{a}" for k in KP for a in ("x", "y", "z")]].values.reshape(-1, 17, 3); V = df[["vx", "vy"]].values
    t0 = t[0]
    while t0 + 3.0 <= t[-1]:
        m = (t >= t0) & (t < t0 + wlen) & (sp > 0.5)
        if m.sum() >= 12:
            f = SK.features([(tt, pp, vv) for tt, pp, vv in zip(t[m], P[m], V[m])])
            if f:
                f["t0"] = float(t0); out.append(f)
        t0 += step
    return out

def session_windows(d):
    sk = pd.read_csv(f"{d}/skeletons.csv"); ep = json.load(open(f"{d}/episode.json"))
    spec = ep["spec"]; people = spec.get("people", [])
    rows = []
    for pid, g in sk[sk.label >= 0].groupby("label"):
        g = g.sort_values("t")
        subj = people[pid]["subject"] if pid < len(people) else str(pid)
        for f in windows(g):
            rows.append(dict(session=os.path.basename(d), env=spec.get("environment"), scen=spec.get("scenario"), person=int(pid), subject=subj, **f))
    return rows

def auc(g, i):
    g = np.asarray(g); i = np.asarray(i)
    if len(g) == 0 or len(i) == 0:
        return np.nan
    # probability that an impostor distance exceeds a genuine distance (ties count 1/2)
    return float((np.sum(i[None, :] > g[:, None]) + 0.5 * np.sum(i[None, :] == g[:, None])) / (len(g) * len(i)))

def analyse(W):
    res = []
    for (env, scen), D in W.groupby(["env", "scen"]):
        sd = {c: D[c].std() for c in CUES if c in D}
        G = {c: [] for c in CUES + ["combined"]}; I = {c: [] for c in CUES + ["combined"]}
        enrol = {}
        for s, S in D.groupby("session"):
            e = S[(S.person == 0) & (S.t0 < T_ENROL - 2)]
            if len(e):
                enrol[s] = (e[[c for c in CUES if c in e]].median(), S[S.person == 0].subject.iloc[0])
        for s, (sig, subj) in enrol.items():
            S = D[D.session == s]
            gen = S[(S.person == 0) & (S.t0 >= T_ENROL)]
            imp = pd.concat([S[S.person > 0], D[(D.session != s) & (D.person == 0) & (D.subject != subj) & (D.t0 >= T_ENROL)]])
            for lab, X in (("g", gen), ("i", imp)):
                for _, r in X.iterrows():
                    acc = []
                    for c in CUES:
                        if c in r and np.isfinite(r[c]) and np.isfinite(sig.get(c, np.nan)) and sd.get(c, 0) > 0:
                            z = abs(r[c] - sig[c]) / sd[c]; (G if lab == "g" else I)[c].append(z); acc.append(z * z)
                    if len(acc) >= 3:
                        (G if lab == "g" else I)["combined"].append(float(np.mean(acc)))
        for c in CUES + ["combined"]:
            res.append(dict(env=env, scen=scen, cue=c, n_gen=len(G[c]), n_imp=len(I[c]), auc=round(auc(G[c], I[c]), 3)))
    return pd.DataFrame(res)

if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/dataset_v2/sessions"
    rows = []
    for d in sorted(glob.glob(f"{base}/*")):
        if os.path.exists(f"{d}/skeletons.csv") and os.path.exists(f"{d}/episode.json"):
            rows += session_windows(d)
    W = pd.DataFrame(rows); os.makedirs(f"{ROOT}/results_v2", exist_ok=True)
    W.to_csv(f"{ROOT}/results_v2/skeleton_windows.csv", index=False)
    R = analyse(W); R.to_csv(f"{ROOT}/results_v2/cue_analysis.csv", index=False)
    print(len(W), "windows from", W.session.nunique() if len(W) else 0, "sessions")
    print(R.pivot_table(index="cue", columns=["env", "scen"], values="auc").round(3).to_string())
