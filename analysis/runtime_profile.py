"""Runtime of the modules on one CPU core without the simulator (Discussion, 'Computational cost'):
(1) update of the identification model, replaying three recorded sessions of E1 (PROPOSED);
(2) one call of the local navigation (nav.evaluate, 121 rollouts) in two episodes of the offline simulator;
(3) one inference of the pose network (ONNX Runtime, one thread, 480x480). Writes results_v2/runtime.json."""
import os, sys, time, json, io, contextlib, warnings
import numpy as np
warnings.filterwarnings("ignore")
ROOT = os.environ.get("PF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PF_ENV"] = "E1"; os.environ.setdefault("PF_TRACE_OUT", "/tmp/pf_runtime_trace.jsonl")
sys.path.insert(0, f"{ROOT}/v2"); os.chdir(f"{ROOT}/v2")
def stats(T): T = np.array(T) * 1000; return dict(n=len(T), mean_ms=float(T.mean()), median_ms=float(np.median(T)), p95_ms=float(np.percentile(T, 95)))
out = {}
import replay_identity as R, identity as ID
TI = []; orig = ID.make
def make(*a, **k):
    M = orig(*a, **k); u = M.update
    def timed(*aa, **kk):
        t0 = time.perf_counter(); r = u(*aa, **kk); TI.append(time.perf_counter() - t0); return r
    M.update = timed; return M
ID.make = make
for s in ("E1_S1_seed110", "E1_S2_seed110", "E1_S3_seed110"):
    R.replay(f"{ROOT}/dataset_v2/sessions/{s}", "PROPOSED")
out["identity_update"] = stats(TI)
import nav as N
TN = []; ev = N.evaluate
def tn(*a, **k):
    t0 = time.perf_counter(); r = ev(*a, **k); TN.append(time.perf_counter() - t0); return r
N.evaluate = tn
src = open("sim_offline.py").read().split('if __name__ == "__main__":')[1].replace("\n    ", "\n")
import sim_offline as SO
for scen, seed in (("S1", 202), ("S3", 203)):
    sys.argv = ["sim_offline.py", scen, str(seed)]
    with contextlib.redirect_stdout(io.StringIO()):
        try: exec(src, vars(SO))
        except SystemExit: pass
out["nav_evaluate"] = stats(TN)
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s = ort.InferenceSession(f"{ROOT}/models/yolo/yolo11n-pose.onnx", so, providers=["CPUExecutionProvider"])
i = s.get_inputs()[0]; x = np.random.rand(1, 3, 480, 480).astype(np.float32)
for _ in range(5): s.run(None, {i.name: x})
TP = []
for _ in range(60):
    t0 = time.perf_counter(); s.run(None, {i.name: x}); TP.append(time.perf_counter() - t0)
out["pose_network"] = stats(TP)
json.dump(out, open(f"{ROOT}/results_v2/runtime.json", "w"), indent=1); print(json.dumps(out, indent=1))
