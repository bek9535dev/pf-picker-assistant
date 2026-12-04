"""Navigation version of the recording robot for every dataset session, from the start times in the collection batch
logs (logs/v2/batch_w*.log; times without dates, the collection started on 25 Nov 2026 and ran past midnight) and the
deployment times of the navigation updates (dataset_v2/NAV_VERSIONS.md):
  v1 before 26 Nov 04:45:03, v2 until 05:52:44, v3 until 06:41:00, v4 afterwards.  -> results_v2/nav_versions.csv"""
import os, re, glob, datetime as dt, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
UPD = [dt.datetime(2026, 11, 26, 4, 45, 3), dt.datetime(2026, 11, 26, 5, 52, 44), dt.datetime(2026, 11, 26, 6, 41, 0)]
rows = {}
for f in sorted(glob.glob(f"{ROOT}/logs/v2/batch_w*.log")):
    day = dt.date(2026, 11, 25); prev = None
    for line in open(f):
        m = re.match(r"(\d\d):(\d\d):(\d\d) worker \d+ collect (E\d_S\d_seed\d+)", line)
        if not m:
            continue
        t = dt.time(*map(int, m.group(1, 2, 3)))
        if prev is not None and t < prev:
            day += dt.timedelta(days=1)
        prev = t; start = dt.datetime.combine(day, t)
        rows[m.group(4)] = start                                   # a re-run overwrites the earlier start
S = pd.DataFrame([dict(session=k, start=v, version="v%d" % (1 + sum(v >= u for u in UPD))) for k, v in rows.items()]).sort_values("session")
have = {os.path.basename(d) for d in glob.glob(f"{ROOT}/dataset_v2/sessions/E*")}
S = S[S.session.isin(have)]
S["seed"] = S.session.str.extract(r"seed(\d+)").astype(int); S["split"] = S.seed.map(lambda s: "calib" if s <= 110 else "test")
S.to_csv(f"{ROOT}/results_v2/nav_versions.csv", index=False)
print(len(S), "of", len(have), "sessions"); print(pd.crosstab(S.split, S.version))
