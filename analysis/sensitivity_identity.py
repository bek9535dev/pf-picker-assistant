"""One-at-a-time sensitivity of the proposed identification model in open loop (Part A4.3 of the revision).

Every parameter is varied alone (x0.5, x0.75, x1.25, x1.5 of the published value, or a grid for thresholds that are
bounded), all others stay at the published values; the proposed model is replayed on the test split (54 sessions,
de-duplicated replay) and the shares of correct / wrong / uncertain / lost time and the wrong switches per hour are
recorded. Nothing is selected from these runs: they show how much the reported open-loop result depends on each
constant. The selection factor of the cue selection rule (1.2 in sigma_p > 1.2 s_w) is varied by recomputing the set
of selected cues from the calibrated statistics of the calibration split.
    python sensitivity_identity.py run [workers]   -> results_v2/sens_id/<param>_<value>_<env>.csv
    python sensitivity_identity.py summary          -> results_v2/sensitivity_identity.csv
"""
import os, sys, json, glob, subprocess, itertools, numpy as np, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = f"{ROOT}/results_v2/sens_id"; PF = f"{ROOT}/data/v2/identity_model.json"
P0 = json.load(open(PF))
F = (0.5, 0.75, 1.25, 1.5)
GRID = {   # parameter: (published value, varied values, how it is applied)
    "r_inv": (0.8, [0.8 * f for f in F], "sens"), "loss_t": (0.4, [0.4 * f for f in F], "sens"),
    "t_born": (3.0, [3.0 * f for f in F], "sens"), "gate_scale": (1.0, list(F), "sens"),
    "r_slope": (1.5, [1.5 * f for f in F], "sens"), "eps": (0.05, [0.05 * f for f in F], "sens"),
    "clip_scale": (1.0, list(F), "sens"), "sep": (0.9, [0.9 * f for f in F], "sens"),
    "sel_factor": (1.2, [1.2 * f for f in F], "params"),
    "eta0": (0.85, [0.75, 0.80, 0.90, 0.95], "eta"), "eta1": (0.7, [0.5, 0.6, 0.8, 0.85], "eta"),
    "t_eta": (15.0, [15.0 * f for f in F], "eta"), "lambda_min": (-1.0, [-2.0, -1.5, -0.5, 0.0], "lam"),
}


def selected(factor):
    """Cues that pass sigma_p > factor * s_w with the calibrated statistics."""
    sys.path.insert(0, f"{ROOT}/v2"); import perception as PC, skeleton as SK      # same candidate lists as identity_calib.py
    mot = [k for k in PC.FEATURES if k in P0["motion"] and np.isfinite(P0["motion"][k]["s_win"]) and P0["motion"][k]["s_pop"] > factor * P0["motion"][k]["s_win"]]
    sk = [k for k in SK.SK_FEATURES if k in P0["skel"] and k != "height" and np.isfinite(P0["skel"][k]["s_w"]) and P0["skel"][k]["s_pop"] > factor * P0["skel"][k]["s_w"]]
    h = P0["height"]["s_pop"] > factor * P0["height"].get("s_person", P0["height"]["s_meas"])
    return mot, sk, h


def jobs():
    J = [("published", 0, {})]
    for k, (v0, vals, how) in GRID.items():
        for v in vals:
            J.append((k, round(v, 4), dict(how=how, value=v)))
    return J


def run_one(name, val, spec, env):
    tag = f"{name}_{val}_{env}"; out = f"{OUT}/{tag}.csv"
    if os.path.exists(out):
        return
    e = dict(os.environ, PF_ENV=env, PF_DEDUP="1", PF_REPLAY_OUT=out)
    how = spec.get("how")
    if how == "sens":
        e["PF_SENS"] = json.dumps({name: spec["value"]})
    elif how == "eta":
        c = dict(eta0=P0["commit"]["eta0"], eta1=P0["commit"]["eta1"], t_eta=P0["commit"]["t_eta"]); c[name] = spec["value"]
        e["PF_ETA"] = f"{c['eta0']},{c['eta1']},{c['t_eta']}"
    elif how == "lam":
        e["PF_LAMBDA_MIN"] = str(spec["value"])
    elif how == "params":
        mot, sk, h = selected(spec["value"]); P = dict(P0); P["use_motion"] = mot; P["use_skel"] = sk; P["use_height"] = bool(h)
        pf = f"{OUT}/params_sel_{val}.json"; json.dump(P, open(pf, "w")); e["PF_ID_PARAMS"] = pf
        print(f"sel_factor {val}: motion {mot}, skeleton {sk}, height {h}", flush=True)
    log = open(f"{ROOT}/logs/v2/sens_{tag}.log", "w")
    subprocess.run(["nice", "-n", "19", "python", "replay_identity.py", "PROPOSED", f"{ROOT}/dataset_v2/splits/test"],
                   cwd=f"{ROOT}/v2", env=e, stdout=log, stderr=subprocess.STDOUT)


def summary():
    rows = []
    for name, val, spec in jobs():
        fs = [f"{OUT}/{name}_{val}_{env}.csv" for env in ("E1", "E2", "E3")]
        if not all(os.path.exists(f) for f in fs):
            continue
        D = pd.concat([pd.read_csv(f) for f in fs]); K = ["correct", "wrong", "uncertain", "lost"]; T = D[K].values.sum()
        rows.append(dict(param=name, value=val, published=GRID.get(name, (None,))[0], n_sessions=len(D),
                         **{k: 100 * D[k].sum() / T for k in K}, wrong_switches_h=D.wrong_switches.sum() / (T / 3600)))
    S = pd.DataFrame(rows); S.to_csv(f"{ROOT}/results_v2/sensitivity_identity.csv", index=False); print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "run":
        from concurrent.futures import ThreadPoolExecutor
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        todo = [(n, v, s, env) for n, v, s in jobs() for env in ("E1", "E2", "E3")]
        with ThreadPoolExecutor(nw) as ex:
            list(ex.map(lambda a: run_one(*a), todo))
        print("SENS DONE")
    else:
        summary()
