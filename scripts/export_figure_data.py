"""Export the data behind every figure and table of the manuscript to figures_source/data/ as plain CSV files.

The plotting scripts in figures_source/ read only these CSV files, so the figures and tables can be edited (colours,
labels, layout, values) without the simulation, the dataset or ROS 2.

    python export_figure_data.py            # after analyze.py (closed-loop results) and train_identity.py (cues)
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, math, os, shutil, numpy as np, pandas as pd
from sklearn.metrics import roc_curve

ROOT = _PF + ""; FS = f"{ROOT}/figures_source"; D = f"{FS}/data"
os.makedirs(D, exist_ok=True)
ORDER = ["PROPOSED", "NO_MOTION", "NO_HOLD", "FIXED_CAM", "NO_SIDE", "APP_REID", "BOOST", "POS_GATE"]
LABEL = {"PROPOSED": "Proposed", "NO_MOTION": "No motion (ablation)", "NO_HOLD": "No hold (ablation)",
         "FIXED_CAM": "Fixed camera (ablation)", "NO_SIDE": "No hold pose (ablation)", "APP_REID": "Appearance re-ID",
         "BOOST": "Online boosting", "POS_GATE": "Position gating"}
SCEN = {"S1": "S1: mixed clothing", "S2": "S2: uniform", "S3": "S3: uniform, equal height"}

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def methods_csv():
    pd.DataFrame([dict(method=m, label=LABEL[m], order=i) for i, m in enumerate(ORDER)]).to_csv(f"{D}/methods.csv", index=False)

# ------------------------------------------------------------------------------------------------ Figure 4 / Table 2
def cues():
    MW = pd.read_csv(f"{ROOT}/data/motion_windows.csv"); V = pd.read_csv(f"{ROOT}/data/cue_verification.csv")
    A = pd.read_csv(f"{ROOT}/data/cue_auc.csv"); P = json.load(open(f"{ROOT}/data/identity_model.json"))
    MW[["scenario", "seed", "person", "role", "t_end", "true_v_pref", "v_cruise", "n_v_cruise", "true_step", "step", "n_step"]] \
        .to_csv(f"{D}/Figure4a_laser_estimates.csv", index=False)
    d = MW[MW.scenario == "S3"].dropna(subset=["v_cruise", "step"])
    seeds = sorted(d.groupby("seed").size().sort_values(ascending=False).index[:2])   # the two sessions with most windows
    d[d.seed.isin(seeds)][["scenario", "seed", "person", "role", "t_end", "v_cruise", "step"]] \
        .to_csv(f"{D}/Figure4b_S3_motion_signatures.csv", index=False)
    # ROC curves: motion cues from the pairwise comparison of window estimates (cue_pairs.py), body height, clothing
    # colour and the fused score from the verification against a picker model (10 s observation windows)
    PW = pd.read_csv(f"{ROOT}/data/cue_pairwise.csv"); PA = pd.read_csv(f"{ROOT}/data/cue_pairwise_auc.csv")
    rows = []
    for sc in ("S1", "S2", "S3"):
        for cue in ("v_cruise", "step", "motion"):
            gg = PW[PW.scenario == sc].dropna(subset=[cue])
            if gg.same.nunique() < 2:
                continue
            f, t, _ = roc_curve(gg.same, gg[cue]); a = PA[(PA.scenario == sc) & (PA.cue == cue)].auc.values
            rows += [dict(protocol="pairwise windows (15 s)", scenario=sc, cue=cue, fpr=round(float(x), 5), tpr=round(float(y), 5),
                          auc=round(float(a[0]), 4)) for x, y in zip(f, t)]
        g = V[(V.scenario == sc) & (V.window == 10.0)]
        for cue in ("height", "colour", "fused"):
            gg = g.dropna(subset=[cue])
            if gg.same.nunique() < 2:
                continue
            f, t, _ = roc_curve(gg.same, gg[cue]); a = A[(A.scenario == sc) & (A.window == 10.0) & (A.cue == cue)].auc.values
            rows += [dict(protocol="picker model (10 s)", scenario=sc, cue=cue, fpr=round(float(x), 5), tpr=round(float(y), 5),
                          auc=round(float(a[0]), 4) if len(a) else np.nan) for x, y in zip(f, t)]
    pd.DataFrame(rows).to_csv(f"{D}/Figure4c_ROC.csv", index=False)
    au = [dict(protocol="pairwise windows (15 s)", scenario=r.scenario, cue=r.cue, auc=r.auc, n=r.n_pairs) for r in PA.itertuples() if r.scenario != "all"]
    au += [dict(protocol="picker model (10 s)", scenario=r.scenario, cue=r.cue, auc=r.auc, n=r.n) for r in A[A.window == 10.0].itertuples()
           if r.cue in ("height", "colour", "appearance", "fused")]
    pd.DataFrame(au).to_csv(f"{D}/Figure4d_AUC.csv", index=False)
    A.rename(columns={"window": "window_s"}).to_csv(f"{D}/Table2_source_picker_model_auc.csv", index=False)
    # Table 2: spread ratio of the motion features, whether the cue is used by the model, and the AUC per scenario:
    # motion features from the pairwise comparison of 15-s window estimates, the other cues from the verification
    # against a picker model learned from the first 40 s (observation windows of 5, 10 and 20 s)
    names = [("v_cruise", "Cruise speed"), ("step", "Normalised step length"), ("acc", "Start-up acceleration"),
             ("dec", "Stopping deceleration"), ("v_std", "Speed fluctuation"), ("motion", "Motion signature (speed + step)"),
             ("height", "Body height"), ("colour", "Clothing colour"), ("appearance", "Height + colour"),
             ("fused", "All cues (proposed model)")]
    rows = []
    for k, name in names:
        r = dict(cue=k, cue_label=name)
        m = P["motion"].get(k)
        r["spread_ratio"] = round(m["s_pop"] / m["s_win"], 3) if m and m["s_win"] == m["s_win"] and m["s_win"] > 0 else np.nan
        r["used_in_model"] = "yes" if (k in P["use_motion"] or k in ("height", "colour")) else ("no" if k in P["motion"] else "")
        pw = k in ("v_cruise", "step", "motion")
        r["protocol"] = "pairwise 15 s windows" if pw else ("picker model" if k in ("height", "colour", "appearance", "fused") else "")
        for sc in ("S1", "S2", "S3"):
            if pw:
                v = PA[(PA.scenario == sc) & (PA.cue == k)].auc
                r[f"auc_{sc}"] = round(float(v.iloc[0]), 4) if len(v) else np.nan
            else:
                for W in (5.0, 10.0, 20.0):
                    v = A[(A.scenario == sc) & (A.window == W) & (A.cue == k)].auc
                    if W == 10.0:
                        r[f"auc_{sc}"] = round(float(v.iloc[0]), 4) if len(v) and v.iloc[0] == v.iloc[0] and r["protocol"] else np.nan
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{D}/Table2_cue_verification.csv", index=False)
    # model parameters (for the methods section and for re-use)
    rows = []
    for k, m in P["motion"].items():
        rows.append(dict(group="motion", name=k, **{kk: m[kk] for kk in ("mu_pop", "s_pop", "s_win", "n_ref") if kk in m}))
    rows.append(dict(group="height", name="height", **P["height"]))
    rows.append(dict(group="colour", name="colour", **P["app"]))
    rows.append(dict(group="prior", name="tracker", **P["prior"]))
    pd.DataFrame(rows).to_csv(f"{D}/Table_model_parameters.csv", index=False)

# ------------------------------------------------------------------------------------------------ Figure 5 / Tables 3-4
def closed_loop():
    E = pd.read_csv(f"{ROOT}/results/episode_metrics.csv")
    E.to_csv(f"{D}/episode_metrics.csv", index=False)
    rows = []
    mets = [("success", "Success rate (%)"), ("wrong_pct", "Wrong-person time (% of episode)"),
            ("uncertain_t", "Time with ambiguous identity (s)"), ("lost_t", "Time with lost picker (s)"),
            ("repos_path", "Base motion while the picker works (m)"), ("in_view_pct", "Picker in camera image (%)"),
            ("min_clear", "Minimum clearance (m)"), ("n_contact_moving", "Contacts caused by the moving robot per episode"),
            ("n_contact_rest", "Contacts with the robot at rest per episode"), ("picker_wait_t", "Picker waiting for the robot (s)"), ("coworker_wait_t", "Co-workers blocked (s)"),
            ("t_end", "Episode time (s)")]
    for sc in ("S1", "S2", "S3"):
        for m in ORDER:
            g = E[(E.method == m) & (E.scen == sc)]
            if g.empty:
                continue
            for met, lab in mets:
                if met == "success":
                    n = len(g); k = int(g.success.sum()); lo, hi = wilson(k, n); y = 100 * k / n; e0, e1 = 100 * lo, 100 * hi
                    ci = "Wilson 95%"
                else:
                    x = g[met].astype(float).dropna(); n = len(x); y = x.mean()
                    se = x.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0; e0, e1 = y - 1.96 * se, y + 1.96 * se; ci = "mean +- 1.96 SE"
                rows.append(dict(scenario=sc, scenario_label=SCEN[sc], method=m, method_label=LABEL[m], metric=met, metric_label=lab,
                                 value=round(y, 4), ci_low=round(e0, 4), ci_high=round(e1, 4), n=n, interval=ci))
    pd.DataFrame(rows).to_csv(f"{D}/Figure5_closed_loop.csv", index=False)
    # Table 3: per scenario and method (numbers only; formatting in tables_to_latex.py)
    cols = ["success", "wrong_pct", "uncertain_t", "lost_t", "in_view_pct", "repos_path", "repos_starts", "min_clear",
            "n_contact_moving", "n_contact_rest", "picker_wait_t", "coworker_wait_t", "t_end"]
    rows = []
    for sc in ("S1", "S2", "S3"):
        for m in ORDER:
            g = E[(E.method == m) & (E.scen == sc)]
            if g.empty:
                continue
            k, n = int(g.success.sum()), len(g); lo, hi = wilson(k, n)
            r = dict(scenario=sc, method=m, method_label=LABEL[m], n=n, success_k=k, success_pct=round(100 * k / n, 2),
                     success_ci_low=round(100 * lo, 2), success_ci_high=round(100 * hi, 2))
            for c in cols[1:]:
                r[c] = round(float(g[c].mean()), 4)
            rows.append(r)
    pd.DataFrame(rows).to_csv(f"{D}/Table3_closed_loop_results.csv", index=False)
    # Table 4: safety and efficiency, pooled over the three scenarios (means; contacts: totals over all episodes)
    rows = []
    for m in ORDER:
        g = E[E.method == m]
        if g.empty:
            continue
        rows.append(dict(method=m, method_label=LABEL[m], n=len(g), min_clear=round(g.min_clear.mean(), 4),
                         min_clear_min=round(g.min_clear.min(), 4), intr_t=round(g.intr_t.mean(), 4),
                         contacts_moving=int(g.n_contact_moving.sum()), contacts_rest=int(g.n_contact_rest.sum()),
                         path=round(g.path.mean(), 4), picker_wait_t=round(g.picker_wait_t.mean(), 4),
                         coworker_wait_t=round(g.coworker_wait_t.mean(), 4), coworker_wait_t_median=round(g.coworker_wait_t.median(), 4),
                         timeouts=int((g.reason == "timeout").sum())))
    pd.DataFrame(rows).to_csv(f"{D}/Table4_safety_efficiency.csv", index=False)
    T = pd.read_csv(f"{ROOT}/results/paired_tests.csv")
    T["method"] = T.comparison.str.replace("PROPOSED vs ", "", regex=False); T["method_label"] = T.method.map(LABEL)
    T[["method", "method_label", "metric", "n", "proposed", "other", "stat", "p", "p_holm"]].to_csv(f"{D}/Table5_paired_tests.csv", index=False)
    f = f"{ROOT}/results/identity_decisions_summary.csv"
    if os.path.exists(f):
        shutil.copy(f, f"{D}/Table_identity_decisions.csv")

# ------------------------------------------------------------------------------------------------ Figure 6
def _runs(mask):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out

def episode(scen="S3", seed=None, methods=("PROPOSED", "APP_REID")):
    import sys
    sys.path.insert(0, f"{ROOT}/scripts"); import layout as L
    E = pd.read_csv(f"{ROOT}/results/episode_metrics.csv")
    if seed is None:   # a successful episode of the proposed method where the appearance baseline followed a co-worker longest
        Pm = E[(E.method == methods[0]) & (E.scen == scen) & (E.success == 1)].set_index("seed")
        B = E[(E.method == methods[1]) & (E.scen == scen)].set_index("seed")
        cand = [s for s in Pm.index if s in B.index]
        seed = int(max(cand, key=lambda s: B.loc[s, "wrong_pct"])) if cand else int(E[E.scen == scen].seed.min())
    tl, pa = [], []
    for m in methods:
        f = f"{ROOT}/results/trajectories/{m}_{scen}_{seed}.csv"
        if not os.path.exists(f):
            continue
        T = pd.read_csv(f)
        tl.append(pd.DataFrame(dict(method=m, method_label=LABEL[m], t=T.t, picker_distance=T.picker_distance,
                                    base_speed=np.abs(T.v).round(4), picker_activity=T.picker_tag, identity_state=T.identity_state,
                                    behaviour=T.behaviour, target_label=T.target_label,
                                    following_coworker=((T.identity_state == "TRACK") & (T.target_label >= 1)).astype(int))))
        pa.append(pd.DataFrame(dict(method=m, method_label=LABEL[m], t=T.t, robot_x=T.x, robot_y=T.y, picker_x=T.picker_x, picker_y=T.picker_y)))
    pd.concat(tl).to_csv(f"{D}/Figure6ab_timeline.csv", index=False)
    pd.concat(pa).to_csv(f"{D}/Figure6c_paths.csv", index=False)
    pd.DataFrame([dict(x0=x0, x1=x1, y0=y0, y1=y1, kind=k) for (x0, x1, y0, y1), k in L.rects_static()]) \
        .to_csv(f"{D}/warehouse_layout.csv", index=False)
    json.dump(dict(scenario=scen, seed=seed, methods=list(methods), x_range=[L.X0, L.X1], y_range=[L.Y0, L.Y1]),
              open(f"{D}/Figure6_episode.json", "w"), indent=1)
    return seed

if __name__ == "__main__":
    import sys
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    methods_csv()
    if w in ("cues", "all"):
        cues()
    if w in ("loop", "all"):
        closed_loop(); print("Figure 6 episode seed", episode())
    print("exported to", D)
