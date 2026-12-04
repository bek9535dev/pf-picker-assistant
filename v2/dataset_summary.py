"""Dataset summary: one row per recorded session (dataset_v2/sessions/*/result.json) with the navigation version of the
recording robot (start time of the episode from the batch logs vs. the update times in dataset_v2/NAV_VERSIONS.md).
    python dataset_summary.py -> results_v2/dataset_sessions.csv, dataset_summary.csv"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import glob, json, os, re, datetime as dt, pandas as pd, numpy as np
ROOT = _PF + ""; SES = f"{ROOT}/dataset_v2/sessions"
UPD = [("nav_v2", "04:45:03"), ("nav_v3", "05:52:44"), ("nav_v3b", "06:41:00")]
start = {}
for f in sorted(glob.glob(f"{ROOT}/logs/v2/batch_w*.log")):
    for ln in open(f, errors="ignore"):
        m = re.match(r"(\d\d:\d\d:\d\d) worker \d+ collect (E\d_S\d_seed\d+)", ln)
        if m: start[m.group(2)] = m.group(1)
rows = []
for f in sorted(glob.glob(f"{SES}/E*_S*_seed*/result.json")):
    tag = os.path.basename(os.path.dirname(f)); d = json.load(open(f))
    mt = dt.datetime.fromtimestamp(os.path.getmtime(f)); wall = d.get("steps_done", 0) * d.get("step_ms", 100) / 1000.0
    t0 = mt - dt.timedelta(seconds=wall + 20)                      # approximate start (date from the file time)
    if tag in start:                                               # exact clock time from the batch log, same date
        hh = dt.datetime.strptime(start[tag], "%H:%M:%S").time(); c = dt.datetime.combine(t0.date(), hh)
        if c > mt: c -= dt.timedelta(days=1)
        t0 = c
    ver = "nav_v1"
    for v, hms in UPD:
        if t0 >= dt.datetime.combine(dt.date(2026, 11, 26), dt.datetime.strptime(hms, "%H:%M:%S").time()): ver = v
    env, scen, seed = tag.split("_")
    rows.append(dict(session=tag, env=env, scen=scen, seed=int(seed[4:]), start=t0.strftime("%m-%d %H:%M:%S"), nav=ver,
                     success=int(bool(d.get("success"))), reason=d.get("reason"), n_contact=d.get("n_contact", 0),
                     min_clear=d.get("min_clear"), intr_t=d.get("intr_t"), lost_t=d.get("lost_t"), in_view=d.get("in_view_frac"),
                     lag_mean=d.get("lag_mean"), t_end=d.get("t_end"), dist_end=d.get("dist_end")))
D = pd.DataFrame(rows); D.to_csv(f"{ROOT}/results_v2/dataset_sessions.csv", index=False)
D["contact"] = (D.n_contact > 0).astype(int)
S = D.groupby("nav").agg(sessions=("session", "size"), success=("success", "mean"), contact=("contact", "mean"),
                         contacts=("n_contact", "sum"), min_clear=("min_clear", "median"), intr_t=("intr_t", "mean"),
                         lost_t=("lost_t", "mean"), in_view=("in_view", "mean"), t_end=("t_end", "mean")).round(3)
S.to_csv(f"{ROOT}/results_v2/dataset_summary.csv"); print(S.to_string())
print(D.groupby(["scen"]).agg(success=("success", "mean"), contact=("contact", "mean"), lost=("lost_t", "mean")).round(3).to_string())
print(D[D.success == 0][["session", "nav", "reason", "dist_end", "n_contact", "lost_t"]].to_string(index=False))
