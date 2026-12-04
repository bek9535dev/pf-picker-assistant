"""Calibration of the null-hypothesis mass of the proposed identity model on the calibration split: the probability
q0(n) that the picker is none of the n candidates of an ambiguity event, estimated as the fraction of the event
snapshots (1 s apart) with n candidates of which none carries the picker, with a Beta(1,1) prior; n >= 4 pooled.
Input: PF_INTER_DUMP of a replay on the calibration split (every candidate carrying a person, per snapshot).
    python identity_null.py [params json] -> prior.q_null in the parameter file, results_v2/calib_null{TAG}.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, glob, json, pandas as pd
ROOT = _PF + ""
TAG = __import__("os").environ.get("PF_CALIB_TAG", "")   # alternative calibration runs (e.g. "_dedup"); empty = published
PF = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/v2/identity_model_calib.json"
D = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{ROOT}/results_v2/calib_dump{TAG}/inter_*.jsonl"))], ignore_index=True)
G = D.groupby(["s", "ev", "age"]).agg(n=("pk", "size"), any_pk=("pk", "max")).reset_index(); G["nb"] = G.n.clip(upper=4)
T = G.groupby("nb").agg(snapshots=("any_pk", "size"), none=("any_pk", lambda x: int((x == 0).sum()))).reset_index()
T["q_null"] = (T["none"] + 1) / (T.snapshots + 2); print(T.to_string(index=False))
T.to_csv(f"{ROOT}/results_v2/calib_null{TAG}.csv", index=False)
P = json.load(open(PF)); P["prior"]["q_null"] = [round(float(v), 4) for v in T.sort_values("nb").q_null]
json.dump(P, open(PF, "w"), indent=1); print("q_null", P["prior"]["q_null"])
