"""Learning the parameters of the identification model from the dataset sessions (ground-truth identities) and
offline evaluation of every cue.

Outputs (data/):
  identity_model.json          parameters used by identity.py
  motion_windows.csv           motion-signature features of every person in sliding windows
  cue_verification.csv         verification scores (picker model vs. later window of the picker or of a co-worker)
  cue_auc.csv                  ROC AUC and equal error rate of every cue and of the fusion, per scenario and window
  tracker_swaps.csv            close encounters of the picker with co-workers and identity swaps of the laser tracker
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import glob, json, math, os, types, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
import perception as PC, identity as ID

ROOT = _PF + ""; OUT = f"{ROOT}/data"; os.makedirs(OUT, exist_ok=True)
SESS = sorted(glob.glob(f"{ROOT}/dataset/sessions/*/episode.json"))
FEAT = PC.FEATURES

def person_track(tr, st, lab):
    """Pseudo-track of one person: laser-track states labelled with the person (one row per time stamp), with the
    isolation flag (no other confirmed track within 1.5 m) as computed online by the tracker."""
    g = tr[tr.label == lab].sort_values(["t", "hits"]).drop_duplicates("t", keep="last")
    T = tr[tr.hits >= 3]; byt = {t: v[["x", "y", "track_id"]].values for t, v in T.groupby("t")}
    iso = []
    for t, x, y, tid in zip(g.t, g.x, g.y, g.track_id):
        o = byt.get(t)
        if o is None:
            iso.append(1.0); continue
        o = o[o[:, 2] != tid]
        iso.append(float(len(o) == 0 or np.hypot(o[:, 0] - x, o[:, 1] - y).min() > 1.5))
    hist = list(zip(g.t, g.x, g.y, g.vx, g.vy, iso))
    s = st[st.label == lab].sort_values("t")
    return types.SimpleNamespace(hist=hist, steps=list(zip(s.t, s.step_length)))

def load(sdir):
    E = json.load(open(f"{sdir}/episode.json"))
    tr = pd.read_csv(f"{sdir}/laser_tracks.csv"); st = pd.read_csv(f"{sdir}/step_estimates.csv")
    cam = pd.read_csv(f"{sdir}/camera_measurements.csv")
    return E, tr, st, cam

def windows(pt, t0, t1, W, step):
    out = []
    t = t0 + W
    while t <= t1 + 1e-6:
        sub = types.SimpleNamespace(hist=[h for h in pt.hist if t - W <= h[0] < t], steps=[s for s in pt.steps if t - W <= s[0] < t])
        out.append((t, PC.motion_features(sub, t, win=W)))
        t += step
    return out

def auc_eer(y, s):
    y = np.asarray(y); s = np.asarray(s)
    if len(set(y)) < 2:
        return np.nan, np.nan
    a = roc_auc_score(y, s); fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr))); return float(a), float((fpr[i] + fnr[i]) / 2)

def main():
    rows = []; sessions = []
    for f in SESS:
        sdir = os.path.dirname(f); E, tr, st, cam = load(sdir); sc = E["spec"]["scenario"]; seed = E["spec"]["seed"]
        sessions.append((sdir, E, tr, st, cam))
        for lab, p in enumerate(E["spec"]["people"]):
            pt = person_track(tr, st, lab)
            if len(pt.hist) < 50:
                continue
            for (t, fe) in windows(pt, pt.hist[0][0], pt.hist[-1][0], 15.0, 5.0):
                r = dict(scenario=sc, seed=seed, person=lab, role=p["role"], t_end=t,
                         true_v_pref=p["v_pref"], true_step=p["step"] / p["v_pref"] ** 0.4, true_acc=p["acc"], true_dec=p["dec"], true_speed_noise=p["speed_noise"])
                for k in FEAT:
                    r[k] = fe[k][0] if fe[k] else np.nan; r[f"n_{k}"] = fe[k][1] if fe[k] else 0
                rows.append(r)
    MW = pd.DataFrame(rows); MW.to_csv(f"{OUT}/motion_windows.csv", index=False)
    print("windows", len(MW), "sessions", len(sessions))

    # ---- motion cue statistics: within-person spread of window estimates and population spread
    P = {"motion": {}, "use_motion": []}
    for k in FEAT:
        d = MW.dropna(subset=[k])
        g = d.groupby(["scenario", "seed", "person"])[k]
        dev = (d[k] - g.transform("mean"))[g.transform("count") >= 2]
        s_win = float(np.sqrt(np.mean(dev ** 2))) if len(dev) > 5 else np.nan
        means = g.mean(); mu_pop = float(means.mean()); s_pop = float(means.std())
        n_ref = float(d[f"n_{k}"].median())
        P["motion"][k] = dict(mu_pop=mu_pop, s_pop=s_pop, s_win=s_win, n_ref=n_ref, n_windows=int(len(d)))
        print(f"{k:9s} mu_pop {mu_pop:.3f} s_pop {s_pop:.3f} s_win {s_win:.3f} n_ref {n_ref:.1f} windows {len(d)} ratio {s_pop / max(s_win, 1e-9):.2f}")

    # ---- camera cues: body height and clothing colour
    hrows, arows = [], []
    for (sdir, E, tr, st, cam) in sessions:
        sc = E["spec"]["scenario"]; ppl = E["spec"]["people"]
        c = cam[cam.label >= 0]
        for _, r in c.dropna(subset=["height"]).iterrows():
            hrows.append(dict(scenario=sc, person=int(r.label), seed=E["spec"]["seed"], h=r.height, h_true=ppl[int(r.label)]["height"]))
        A = c.dropna(subset=["colour_00"])
        tmpl = A[(A.label == 0) & (A.t < 25.0)]
        if len(tmpl) < 3:
            continue
        m = tmpl[[f"colour_{i:02d}" for i in range(30)]].values.mean(0)
        later = A[A.t >= 25.0]
        for _, r in later.iterrows():
            arows.append(dict(scenario=sc, seed=E["spec"]["seed"], same=int(r.label == 0), d=float(np.linalg.norm(r[[f"colour_{i:02d}" for i in range(30)]].values.astype(float) - m))))
    H = pd.DataFrame(hrows); AD = pd.DataFrame(arows)
    H["err"] = H.h - H.h_true
    s_meas = float(H.groupby(["seed", "scenario", "person"]).h.transform(lambda x: x - x.median()).std())
    P["height"] = dict(s_meas=s_meas, bias=float(H.err.median()), mu_pop=1.75, s_pop=float(np.std(H.groupby(["seed", "scenario", "person"]).h_true.first())))
    print("height: single-measurement sd", round(s_meas, 3), "bias", round(P["height"]["bias"], 3), "pop sd", round(P["height"]["s_pop"], 3), "n", len(H))
    # pairs balanced per class for an unbiased log-likelihood ratio
    pos, neg = AD[AD.same == 1], AD[AD.same == 0]
    n = min(len(pos), len(neg)); rs = np.random.default_rng(0)
    bal = pd.concat([pos.sample(n, random_state=1), neg.sample(n, random_state=1)])
    lr = LogisticRegression().fit(bal[["d"]].values, bal.same.values)
    P["app"] = dict(w0=float(lr.intercept_[0]), w1=float(lr.coef_[0, 0]), n_pairs=int(2 * n))
    print("colour LLR: w0 %.2f w1 %.2f" % (P["app"]["w0"], P["app"]["w1"]))
    for sc, g in AD.groupby("scenario"):
        print("  colour AUC", sc, round(auc_eer(g.same, -g.d)[0], 3), "n", len(g))

    # ---- laser tracker: close encounters of the picker and identity swaps
    ev = []
    for (sdir, E, tr, st, cam) in sessions:
        sc = E["spec"]["scenario"]
        T = tr[tr.hits >= 3]
        pk = T[T.label == 0]
        by_t = {t: g for t, g in T.groupby("t")}
        active = {}
        for t, g in by_t.items():
            p0 = g[g.label == 0]
            if p0.empty:
                continue
            r0 = p0.iloc[0]
            for _, o in g[(g.track_id != r0.track_id)].iterrows():
                d = math.hypot(o.x - r0.x, o.y - r0.y)
                key = (int(r0.track_id), int(o.track_id))
                if d < 0.8:
                    a = active.setdefault(key, dict(t0=t, min_sep=d, scen=sc, seed=E["spec"]["seed"], other_label=int(o.label)))
                    a["min_sep"] = min(a["min_sep"], d); a["t1"] = t
        for (tid, oid), a in active.items():
            before = T[(T.track_id == tid) & (T.t < a["t0"]) & (T.t >= a["t0"] - 2)].label
            after = T[(T.track_id == tid) & (T.t > a.get("t1", a["t0"]) + 1.0) & (T.t <= a.get("t1", a["t0"]) + 4)].label
            if before.empty or after.empty:
                continue
            # identity swap: the track that carried the picker now carries a co-worker (clutter labels -1 ignored)
            after_p = after[after >= 0]
            if (before == 0).mean() <= 0.5 or after_p.empty:
                continue
            swapped = int((after_p >= 1).mean() > 0.5)
            ev.append(dict(scenario=a["scen"], seed=a["seed"], min_sep=round(a["min_sep"], 3), swapped=swapped, other_label=a["other_label"]))
    EV = pd.DataFrame(ev); EV.to_csv(f"{OUT}/tracker_swaps.csv", index=False)
    if len(EV):
        near = EV[EV.min_sep < 0.5]; far = EV[EV.min_sep >= 0.5]
        p_near = (near.swapped.sum() + 1) / (len(near) + 2); p_far = (far.swapped.sum() + 1) / (len(far) + 2)
        print("encounters", len(EV), "near", len(near), "swaps", int(near.swapped.sum()), "| far", len(far), "swaps", int(far.swapped.sum()))
    else:
        p_near, p_far = 0.3, 0.05
    P["prior"] = dict(sep_far=float(np.clip(math.log((1 - p_far) / p_far), 0.5, 4.0)), sep_near=float(np.clip(math.log((1 - p_near) / p_near), 0.0, 3.0)),
                      sep_thr=0.5, p_swap_near=float(p_near), p_swap_far=float(p_far))
    print("prior", P["prior"])

    # ---- cue selection: motion cues whose population spread exceeds the within-person spread
    P["use_motion"] = [k for k in FEAT if np.isfinite(P["motion"][k]["s_win"]) and P["motion"][k]["s_pop"] > 1.2 * P["motion"][k]["s_win"]]
    print("motion cues used:", P["use_motion"])
    json.dump(P, open(f"{OUT}/identity_model.json", "w"), indent=1)

    # ---- offline verification: picker model from the first 40 s of the session, test windows afterwards
    ver = []
    for (sdir, E, tr, st, cam) in sessions:
        sc = E["spec"]["scenario"]; seed = E["spec"]["seed"]
        pk = person_track(tr, st, 0)
        if len(pk.hist) < 100:
            continue
        t_split = pk.hist[0][0] + 40.0
        TM = ID.TargetModel()
        TM.hist = [h for h in pk.hist if h[0] < t_split]; TM.steps = [s for s in pk.steps if s[0] < t_split]
        cpk = cam[(cam.label == 0) & (cam.t < t_split)]
        TM.app = list(cpk.dropna(subset=["colour_00"])[[f"colour_{i:02d}" for i in range(30)]].values)
        TM.h = list(cpk.height.dropna().values)
        for lab, p in enumerate(E["spec"]["people"]):
            pt = person_track(tr, st, lab)
            c = cam[cam.label == lab]
            for W in (5.0, 10.0, 20.0):
                t = t_split + W
                while t <= (pt.hist[-1][0] if pt.hist else 0):
                    sub = types.SimpleNamespace(hist=[h for h in pt.hist if t - W <= h[0] < t and h[0] >= t_split],
                                                steps=[s for s in pt.steps if t - W <= s[0] < t and s[0] >= t_split],
                                                app_obs=[(r.t, r[[f"colour_{i:02d}" for i in range(30)]].values.astype(float)) for _, r in c[(c.t >= t - W) & (c.t < t)].dropna(subset=["colour_00"]).iterrows()],
                                                h_obs=list(zip(c[(c.t >= t - W) & (c.t < t)].dropna(subset=["height"]).t, c[(c.t >= t - W) & (c.t < t)].dropna(subset=["height"]).height)))
                    if len(sub.hist) >= 10:
                        TM._t_cache = -9
                        e_all, llr = ID.evidence(sub, t - W, t, TM, True, P)
                        moving = np.mean([math.hypot(h[3], h[4]) > 0.3 for h in sub.hist])
                        r = dict(scenario=sc, seed=seed, person=lab, same=int(lab == 0), window=W, t=t, moving_frac=round(float(moving), 3),
                                 fused=sum(llr.values()), motion=sum(v for k, v in llr.items() if k in FEAT),
                                 appearance=sum(v for k, v in llr.items() if k in ("colour", "height")))
                        for k in FEAT + ["colour", "height"]:
                            r[k] = llr.get(k, np.nan)
                        ver.append(r)
                    t += W / 2
    V = pd.DataFrame(ver); V.to_csv(f"{OUT}/cue_verification.csv", index=False)
    res = []
    for (sc, W), g in V.groupby(["scenario", "window"]):
        for cue in FEAT + ["colour", "height", "motion", "appearance", "fused"]:
            gg = g.dropna(subset=[cue])
            gg = gg if cue in ("motion", "appearance", "fused") else gg
            a, e = auc_eer(gg.same, gg[cue]) if len(gg) > 10 else (np.nan, np.nan)
            res.append(dict(scenario=sc, window=W, cue=cue, auc=a, eer=e, n=len(gg), n_pos=int(gg.same.sum())))
    R = pd.DataFrame(res); R.to_csv(f"{OUT}/cue_auc.csv", index=False)
    print(R.pivot_table(index=["cue"], columns=["scenario", "window"], values="auc").round(3).to_string())

if __name__ == "__main__":
    main()
