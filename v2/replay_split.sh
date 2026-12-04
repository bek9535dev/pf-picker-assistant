#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# replay_split.sh <split dir> <tag> [methods] [workers] -> results_v2/replay/<tag>_<env>.csv (+ identity event traces)
cd $PF_ROOT/v2
SPLIT=$1; TAG=$2; METHODS=${3:-PROPOSED,NO_SKEL,NO_MOTION,APP_REID,BOOST,POS_GATE}; NW=${4:-2}
for env in E1 E2 E3; do
  while [ $(jobs -r | wc -l) -ge $NW ]; do sleep 2; done
  PF_ID_TRACE=1 PF_TRACE_OUT=../results_v2/replay/${TAG}_${env}_trace.jsonl PF_ENV=$env \
    PF_ID_PARAMS=${PF_ID_PARAMS:-$PF_ROOT/data/v2/identity_model.json} PF_REPLAY_OUT=../results_v2/replay/${TAG}_${env}.csv \
    nice -n ${NICE:-5} python replay_identity.py $METHODS $SPLIT > ../logs/v2/replay_${TAG}_${env}.log 2>&1 &
done
wait; echo REPLAY DONE $TAG
