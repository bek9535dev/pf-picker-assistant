#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# replay_v3_part.sh <split> <env> <scen> [methods]: as replay_v3.sh for the sessions of one environment and scenario
# -> results_v2/replay_v3/<split>_<env>_<scen>{.csv,_steps.csv.gz,_snap.jsonl}; skipped if the .csv exists
cd "$(dirname "$0")/../v2"; source ${PF_ENV_FILE:-$PF_ROOT/env.sh} > /dev/null 2>&1
SPLIT=$1; env=$2; scen=$3; METHODS=${4:-PROPOSED,NO_SKEL,NO_MOTION,APP_REID,BOOST,POS_GATE}; O=../results_v2/replay_v3; mkdir -p $O
[ -f $O/${SPLIT}_${env}_${scen}.csv ] && exit 0
T=$(mktemp -d); for d in ../dataset_v2/splits/$SPLIT/${env}_${scen}_*; do ln -s "$(readlink -f $d)" $T/; done
rm -f $O/${SPLIT}_${env}_${scen}_steps.csv.gz $O/${SPLIT}_${env}_${scen}_snap.jsonl
PF_DEDUP=1 PF_ENV=$env PF_STEP_OUT=$O/${SPLIT}_${env}_${scen}_steps.csv.gz PF_CALIB_DUMP=$O/${SPLIT}_${env}_${scen}_snap.jsonl \
  PF_REPLAY_OUT=$O/${SPLIT}_${env}_${scen}.csv.part nice -n 19 python replay_identity.py $METHODS $T > ../logs/v2/replay_v3_${SPLIT}_${env}_${scen}.log 2>&1 \
  && mv $O/${SPLIT}_${env}_${scen}.csv.part $O/${SPLIT}_${env}_${scen}.csv
rm -rf $T
