#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# Full calibration of the proposed identity model on the calibration split (seeds 101-110), reproducible:
#   1. identity_calib.py      cue statistics, swap priors, cue selection          -> data/v2/identity_model_calib.json
#   2. replay with dumps      candidate colour statistics and re-appearance places of the ambiguity events
#   3. identity_colour_agg.py isotonic colour evidence map                       -> "colour_agg"
#   4. identity_reapp.py      isotonic re-appearance place maps                  -> "reapp"
#      identity_interact.py   isotonic map of the dwell at the robot             -> "interact"
#   5. identity_tune.sh       commit-threshold schedule (eta0, eta1, T_eta)        -> "commit" (identity_tune_summary.py)
#   identity_calibrate_all.sh [skip_stats]
cd $PF_ROOT/v2; PF=$PF_ROOT/data/v2/identity_model_calib.json; CAL=$PF_ROOT/dataset_v2/splits/calib
[ "$1" == "skip_stats" ] || python identity_calib.py 101 110 $PF
python - <<PY
import json; P = json.load(open("$PF")); [P.pop(k, None) for k in ("colour_agg", "reapp", "interact", "commit")]; json.dump(P, open("$PF", "w"), indent=1)
PY
rm -f ../results_v2/calib_dump/colour_*.jsonl ../results_v2/calib_dump/reapp_*.jsonl ../results_v2/calib_dump/inter_*.jsonl
for env in E1 E2 E3; do
  while [ $(jobs -r | wc -l) -ge 2 ]; do sleep 2; done
  PF_REAPP=0 PF_INTERACT=1 PF_CAND_DUMP=../results_v2/calib_dump/colour_$env.jsonl PF_REAPP_DUMP=../results_v2/calib_dump/reapp_$env.jsonl PF_INTER_DUMP=../results_v2/calib_dump/inter_$env.jsonl PF_ENV=$env PF_ID_PARAMS=$PF \
    PF_REPLAY_OUT=../results_v2/calib_dump/replay_$env.csv nice python replay_identity.py PROPOSED $CAL > ../logs/v2/calib_dump_$env.log 2>&1 &
done
wait
python identity_colour_agg.py $PF && python identity_reapp.py $PF && python identity_interact.py $PF && python identity_null.py $PF
echo "CALIBRATION DONE $(date +%T)"
