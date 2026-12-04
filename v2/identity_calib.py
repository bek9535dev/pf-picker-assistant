"""Calibration of the parameters of the proposed identification model on the calibration split of the v2 dataset
(ground-truth identities of the recorded sessions; the evaluation sessions and the closed-loop seeds are not used).

  motion    per cue: within-person spread of 15 s window estimates (s_win), population mean and spread of the
            person means (mu_pop, s_pop), typical number of supporting samples (n_ref); a cue is used when the
            population spread exceeds 1.2 times the within-person spread
  skel      per skeleton gait cue (4 s walking windows of the 3D skeleton): within-person spread (s_w), population
            mean and spread (mu_pop, s_pop); same selection rule
  height    single-measurement spread of the camera body height, bias, population spread
  colour    log-likelihood ratio of the clothing-colour distance to the picker template (logistic regression on
            balanced same / different pairs)
  prior     identity-swap probability of the laser tracker in close encounters of the picker (min separation
            below / above 0.5 m), with a Beta(1,1) prior
    python identity_calib.py <first seed> <last seed> [out json]  -> data/v2/identity_model_calib.json, results_v2/calib_*.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, glob, json, math, types, numpy as np, pandas as pd
sys.path.insert(0, _PF + "/v2")
os.environ.setdefault("PF_ENV", "E1")
import perception as PC, skeleton as SK
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = _PF + ""; DATA = f"{ROOT}/data/v2"; RES = f"{ROOT}/results_v2"
KP = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
COL = [f"colour_{i:02d}" for i in range(30)]
T_ENROL = 30.0


def sessions(lo, hi):
    out = []
    for d in sorted(glob.glob(f"{ROOT}/dataset_v2/sessions/E*_S*_seed*")):
        s = int(d.rsplit("seed", 1)[1])
        if lo <= s <= hi and os.path.exists(f"{d}/result.json") and os.path.getsize(f"{d}/result.json") > 10:
            out.append(d)
    return out


def person_track(tr, st, lab):
    """Pseudo-track of one person from the laser-track states labelled with the person, with the isolation flag."""
    g = tr[tr.label == lab].sort_values(["t", "hits"]).drop_duplicates("t", keep="last")
    iso = g["isolated"].values if "isolated" in g else np.ones(len(g))
    hist = list(zip(g.t, g.x, g.y, g.vx, g.vy, iso))
    s = st[st.label == lab].sort_values("t")
    return types.SimpleNamespace(hist=hist, steps=list(zip(s.t, s.step_length)))


def motion_windows(D):
    rows = []
    for d in D:
        sp = json.load(open(f"{d}/episode.json"))["spec"]; tr = pd.read_csv(f"{d}/laser_tracks.csv"); st = pd.read_csv(f"{d}/step_estimates.csv")
        for lab, p in enumerate(sp["people"]):
            pt = person_track(tr, st, lab)
            if len(pt.hist) < 50:
                continue
            t = pt.hist[0][0] + 15.0
            while t <= pt.hist[-1][0] + 1e-6:
                sub = types.SimpleNamespace(hist=[h for h in pt.hist if t - 15.0 <= h[0] < t], steps=[s for s in pt.steps if t - 15.0 <= s[0] < t])
                f = PC.motion_features(sub, t, win=15.0)
                r = dict(session=os.path.basename(d), person=lab, subject=p.get("subject"), t_end=t)
                for k in PC.FEATURES:
                    r[k] = f[k][0] if f[k] else np.nan; r["n_" + k] = f[k][1] if f[k] else 0
                rows.append(r); t += 5.0
    return pd.DataFrame(rows)


def spread_stats(W, cues, key=("session", "person"), min_n=2):
    """Within-person spread (deviation of a window from the person's mean), population mean / spread of person means."""
    out = {}
    for k in cues:
        if k not in W:
            continue
        d = W.dropna(subset=[k])
        if len(d) < 10:
            continue
        g = d.groupby(list(key))[k]
        dev = (d[k] - g.transform("mean"))[g.transform("count") >= min_n]
        cnt = g.transform("count")[g.transform("count") >= min_n]
        s_w = float(np.sqrt(np.sum(dev ** 2) / max(1, len(dev) - d.groupby(list(key)).ngroups))) if len(dev) > 5 else np.nan
        means = g.mean(); out[k] = dict(mu_pop=float(means.mean()), s_pop=float(means.std()), s_w=s_w, n_windows=int(len(d)), n_persons=int(len(means)))
    return out


def skeleton_windows(D):
    import cue_analysis as CA
    rows = []
    for d in D:
        rows += CA.session_windows(d)
    return pd.DataFrame(rows)


def camera_cues(D):
    hrows, arows = [], []
    for d in D:
        sp = json.load(open(f"{d}/episode.json"))["spec"]; ppl = sp["people"]; cam = pd.read_csv(f"{d}/camera_measurements.csv")
        c = cam[cam.label >= 0]
        for r in c.dropna(subset=["height"]).itertuples():
            hrows.append(dict(session=os.path.basename(d), person=int(r.label), h=float(r.height), h_true=float(ppl[int(r.label)]["height"])))
        A = c.dropna(subset=["colour_00"])
        tmpl = A[(A.label == 0) & (A.t < T_ENROL - 5.0)]
        if len(tmpl) < 3:
            continue
        m = tmpl[COL].values.mean(0); later = A[A.t >= T_ENROL - 5.0]
        dd = np.linalg.norm(later[COL].values.astype(float) - m[None], axis=1)
        for lab, dv in zip(later.label.values, dd):
            arows.append(dict(session=os.path.basename(d), same=int(lab == 0), d=float(dv)))
    return pd.DataFrame(hrows), pd.DataFrame(arows)


def swaps(D):
    ev = []
    for d in D:
        tr = pd.read_csv(f"{d}/laser_tracks.csv"); T = tr[tr.hits >= 3]; active = {}
        for t, g in T.groupby("t"):
            p0 = g[g.label == 0]
            if p0.empty:
                continue
            r0 = p0.iloc[0]
            o = g[g.track_id != r0.track_id]
            if o.empty:
                continue
            dd = np.hypot(o.x.values - r0.x, o.y.values - r0.y)
            for oid, lab, dv in zip(o.track_id.values, o.label.values, dd):
                if dv < 0.8:
                    a = active.setdefault((int(r0.track_id), int(oid)), dict(t0=t, min_sep=dv, other=int(lab)))
                    a["min_sep"] = min(a["min_sep"], dv); a["t1"] = t
        for (tid, oid), a in active.items():
            before = T[(T.track_id == tid) & (T.t < a["t0"]) & (T.t >= a["t0"] - 2)].label
            after = T[(T.track_id == tid) & (T.t > a.get("t1", a["t0"]) + 1.0) & (T.t <= a.get("t1", a["t0"]) + 4)].label
            if before.empty or after.empty or (before == 0).mean() <= 0.5:
                continue
            ap = after[after >= 0]
            if ap.empty:
                continue
            ev.append(dict(session=os.path.basename(d), min_sep=round(float(a["min_sep"]), 3), other=a["other"], swapped=int((ap >= 1).mean() > 0.5)))
    return pd.DataFrame(ev)


def occlusions(D):
    """Occlusion gaps of the picker's track (not observed for more than 0.4 s, then observed again by the same
    track): does the re-observed track still carry the picker? involved = another track within 0.8 m during the gap."""
    rows = []
    for d in D:
        lt = pd.read_csv(f"{d}/laser_tracks.csv"); lt = lt[lt.hits >= 3]
        byt = {t: g[["track_id", "x", "y"]].values for t, g in lt.groupby("t")}
        for tid, g in lt.groupby("track_id"):
            g = g.sort_values("t"); t = g.t.values; lab = g.label.values; x = g.x.values; y = g.y.values
            stale = (t - g.t_seen.values) > 0.4; i = 1
            while i < len(t):
                if stale[i] and not stale[i - 1] and lab[i - 1] == 0:
                    j = i
                    while j < len(t) and stale[j]:
                        j += 1
                    if j < len(t):
                        inv = False
                        for k in range(i - 1, j + 1):
                            o = byt[t[k]]; o = o[o[:, 0] != tid]
                            if len(o) and np.hypot(o[:, 1] - x[k], o[:, 2] - y[k]).min() < 0.8:
                                inv = True; break
                        after = lab[j:j + 10]; after = after[after >= 0]
                        if len(after):
                            rows.append(dict(session=os.path.basename(d), gap=round(float(t[j] - t[i - 1]), 2), involved=int(inv), swapped=int((after >= 1).mean() > 0.5)))
                    i = j
                i += 1
    return pd.DataFrame(rows)


def main(lo, hi, out):
    D = sessions(lo, hi); print(len(D), "calibration sessions, seeds", lo, "-", hi, flush=True)
    P = {}
    MW = motion_windows(D); MW.to_csv(f"{RES}/calib_motion_windows.csv", index=False)
    ms = spread_stats(MW, PC.FEATURES)
    P["motion"] = {}
    for k, s in ms.items():
        P["motion"][k] = dict(mu_pop=s["mu_pop"], s_pop=s["s_pop"], s_win=s["s_w"], n_ref=float(MW.loc[MW[k].notna(), "n_" + k].median()), n_windows=s["n_windows"])
        print(f"motion {k:9s} mu {s['mu_pop']:.3f} s_pop {s['s_pop']:.3f} s_win {s['s_w']:.3f} ratio {s['s_pop'] / max(s['s_w'], 1e-9):.2f} n {s['n_windows']}", flush=True)
    P["use_motion"] = [k for k in PC.FEATURES if k in P["motion"] and np.isfinite(P["motion"][k]["s_win"]) and P["motion"][k]["s_pop"] > 1.2 * P["motion"][k]["s_win"]]
    SW = skeleton_windows(D); SW.to_csv(f"{RES}/calib_skeleton_windows.csv", index=False)
    ss = spread_stats(SW, SK.SK_FEATURES)
    P["skel"] = {k: dict(s_w=s["s_w"], mu_pop=s["mu_pop"], s_pop=s["s_pop"], n_windows=s["n_windows"]) for k, s in ss.items()}
    for k, s in ss.items():
        print(f"skel {k:10s} mu {s['mu_pop']:.3f} s_pop {s['s_pop']:.3f} s_w {s['s_w']:.3f} ratio {s['s_pop'] / max(s['s_w'], 1e-9):.2f} n {s['n_windows']} persons {s['n_persons']}", flush=True)
    P["use_skel"] = [k for k in SK.SK_FEATURES if k in P["skel"] and k != "height" and np.isfinite(P["skel"][k]["s_w"]) and P["skel"][k]["s_pop"] > 1.2 * P["skel"][k]["s_w"]]
    H, A = camera_cues(D)
    H["err"] = H.h - H.h_true
    s_meas = float(H.groupby(["session", "person"]).h.transform(lambda x: x - x.median()).std())
    P["height"] = dict(s_meas=s_meas, bias=float(H.err.median()), mu_pop=float(H.groupby(["session", "person"]).h_true.first().mean()),
                       s_pop=float(H.groupby(["session", "person"]).h_true.first().std()))
    # person-level error: the median camera height of a person (>= 5 measurements) vs. the true height, after the bias;
    # the cue is used only if it passes the same selection rule as the gait features (population spread > 1.2 x error)
    pm = H.groupby(["session", "person"]).agg(hm=("h", "median"), ht=("h_true", "first"), n=("h", "size")); pm = pm[pm.n >= 5]
    P["height"]["s_person"] = float((pm.hm - pm.ht).std())
    P["use_height"] = bool(P["height"]["s_pop"] > 1.2 * P["height"]["s_person"])
    print("height", {k: round(v, 3) for k, v in P["height"].items()}, "n", len(H), flush=True)
    pos, neg = A[A.same == 1], A[A.same == 0]; n = min(len(pos), len(neg))
    bal = pd.concat([pos.sample(n, random_state=1), neg.sample(n, random_state=1)])
    lr = LogisticRegression().fit(bal[["d"]].values, bal.same.values)
    P["app"] = dict(w0=float(lr.intercept_[0]), w1=float(lr.coef_[0, 0]), n_pairs=int(2 * n), auc=float(roc_auc_score(A.same, -A.d)))
    print("colour", {k: round(v, 3) for k, v in P["app"].items()}, flush=True)
    EV = swaps(D); EV.to_csv(f"{RES}/calib_tracker_swaps.csv", index=False)
    near, far = EV[EV.min_sep < 0.5], EV[EV.min_sep >= 0.5]
    p_near = (near.swapped.sum() + 1) / (len(near) + 2); p_far = (far.swapped.sum() + 1) / (len(far) + 2)
    P["prior"] = dict(sep_far=float(np.clip(math.log((1 - p_far) / p_far), 0.5, 4.0)), sep_near=float(np.clip(math.log((1 - p_near) / p_near), 0.0, 3.0)),
                      sep_thr=0.5, p_swap_near=float(p_near), p_swap_far=float(p_far), n_near=int(len(near)), n_far=int(len(far)))
    OC = occlusions(D); OC.to_csv(f"{RES}/calib_occlusions.csv", index=False); iso = OC[OC.involved == 0]
    P["prior"].update(p_swap_lost=float((iso.swapped.sum() + 1) / (len(iso) + 2)), n_lost=int(len(iso)))
    print("prior", P["prior"], flush=True)
    P["calibration"] = dict(seeds=[lo, hi], sessions=len(D))
    print("cues used: motion", P["use_motion"], "skeleton", P["use_skel"])
    json.dump(P, open(out, "w"), indent=1); print("->", out)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else f"{DATA}/identity_model_calib.json")
