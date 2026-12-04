#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# replay_v3.sh <split: calib|test> [methods] [workers]: open-loop replay with de-duplicated laser-track rows, frozen
# published parameters, per-step confidence features (risk-coverage) and posterior snapshots (calibration analysis)
# -> results_v2/replay_v3/<split>_<env>.csv, <split>_<env>_steps.csv.gz, <split>_<env>_snap.jsonl
cd "$(dirname "$0")/../v2"; source ${PF_ENV_FILE:-$PF_ROOT/env.sh} > /dev/null 2>&1
SPLIT=$1; METHODS=${2:-PROPOSED,NO_SKEL,NO_MOTION,APP_REID,BOOST,POS_GATE}; NW=${3:-2}; O=../results_v2/replay_v3; mkdir -p $O ../logs/v2
for env in E1 E2 E3; do
  while [ $(jobs -r | wc -l) -ge $NW ]; do sleep 5; done
  rm -f $O/${SPLIT}_${env}_steps.csv.gz $O/${SPLIT}_${env}_snap.jsonl
  PF_DEDUP=1 PF_ENV=$env PF_STEP_OUT=$O/${SPLIT}_${env}_steps.csv.gz PF_CALIB_DUMP=$O/${SPLIT}_${env}_snap.jsonl \
    PF_REPLAY_OUT=$O/${SPLIT}_${env}.csv nice -n 19 python replay_identity.py $METHODS ../dataset_v2/splits/$SPLIT > ../logs/v2/replay_v3_${SPLIT}_${env}.log 2>&1 &
done
wait; echo "REPLAY_V3 DONE $SPLIT $(date +%T)"
