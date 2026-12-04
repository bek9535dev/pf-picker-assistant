#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# recalibrate_dedup.sh <part: dump|fit|test> [env] [scen]: recalibration of the dump-based quantities of the proposed model
# (colour map, re-appearance maps, null-hypothesis masses q0(n)) with the de-duplicated replay, as an ANALYSIS: the
# published (frozen) parameters are not changed. The cue statistics, swap priors and the commit schedule are kept.
#   dump <env> <scen>: replay with the calibration dumps on one part of the calibration split
#   fit:               fits the maps and q0 -> data/v2/identity_model_calib_dedup.json, results_v2/calib_*_dedup.csv
#   test <env> <scen>: open-loop replay of the recalibrated model on the test split -> results_v2/replay_dedupcal/
cd "$(dirname "$0")/../v2"; source ${PF_ENV_FILE:-$PF_ROOT/env.sh} > /dev/null 2>&1
PF=../data/v2/identity_model_calib_dedup.json; DD=../results_v2/calib_dump_dedup; mkdir -p $DD ../results_v2/replay_dedupcal
if [ ! -f $PF ]; then
  python - <<PY
import json; P = json.load(open("../data/v2/identity_model.json"))
for k in ("colour_agg", "reapp", "interact"): P.pop(k, None)
json.dump(P, open("$PF", "w"), indent=1)
PY
fi
case $1 in
dump)
  env=$2; scen=$3; [ -f $DD/done_${env}_${scen} ] && exit 0
  # as identity_calibrate_all.sh: the dumps are made without the maps, q0 and the commit schedule being fitted
  python -c "import json; P = json.load(open('$PF')); P.pop('commit', None); json.dump(P, open('$DD/params_dump.json', 'w'))"
  T=$(mktemp -d); for d in ../dataset_v2/splits/calib/${env}_${scen}_*; do ln -s "$(readlink -f $d)" $T/; done
  PF_DEDUP=1 PF_REAPP=0 PF_INTERACT=1 PF_CAND_DUMP=$DD/colour_${env}_${scen}.jsonl PF_REAPP_DUMP=$DD/reapp_${env}_${scen}.jsonl \
    PF_INTER_DUMP=$DD/inter_${env}_${scen}.jsonl PF_ENV=$env PF_ID_PARAMS=$DD/params_dump.json PF_REPLAY_OUT=$DD/replay_${env}_${scen}.csv \
    nice -n 19 python replay_identity.py PROPOSED $T > ../logs/v2/recal_dump_${env}_${scen}.log 2>&1 && touch $DD/done_${env}_${scen}
  rm -rf $T ;;
fit)
  export PF_CALIB_TAG=_dedup
  python identity_colour_agg.py $PF && python identity_reapp.py $PF && python identity_interact.py $PF && python identity_null.py $PF ;;
test)
  env=$2; scen=$3; O=../results_v2/replay_dedupcal; [ -f $O/test_${env}_${scen}.csv ] && exit 0
  T=$(mktemp -d); for d in ../dataset_v2/splits/test/${env}_${scen}_*; do ln -s "$(readlink -f $d)" $T/; done
  PF_DEDUP=1 PF_ENV=$env PF_ID_PARAMS=$PF PF_STEP_OUT=$O/test_${env}_${scen}_steps.csv.gz PF_CALIB_DUMP=$O/test_${env}_${scen}_snap.jsonl \
    PF_REPLAY_OUT=$O/test_${env}_${scen}.csv.part nice -n 19 python replay_identity.py PROPOSED $T > ../logs/v2/recal_test_${env}_${scen}.log 2>&1 \
    && mv $O/test_${env}_${scen}.csv.part $O/test_${env}_${scen}.csv
  rm -rf $T ;;
esac
