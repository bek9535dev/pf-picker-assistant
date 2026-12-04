#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# identity_tune.sh <split dir> <tag> "<eta configs>" [methods] [workers]
# Replays the identity methods on the sessions linked in <split dir> for every commit-threshold schedule
# (eta0,eta1,T_eta[,lambda_min]), environments in parallel (PF_ENV selects the layout of one process) -> results_v2/tune/<tag>_<cfg>_<env>.csv
cd $PF_ROOT/v2
SPLIT=$1; TAG=$2; CFGS=$3; METHODS=${4:-PROPOSED}; NW=${5:-2}
for cfg in $CFGS; do
  for env in E1 E2 E3; do
    while [ $(jobs -r | wc -l) -ge $NW ]; do sleep 2; done
    eta=$(echo $cfg | cut -d, -f1-3); lam=$(echo $cfg | cut -s -d, -f4)
    PF_LAMBDA_MIN=${lam:-0} PF_ETA=$eta PF_ENV=$env PF_ID_PARAMS=${PF_ID_PARAMS:-$PF_ROOT/data/v2/identity_model_calib.json} \
      PF_REPLAY_OUT=../results_v2/tune/${TAG}_${cfg//,/_}_${env}.csv nice -n ${NICE:-0} python replay_identity.py $METHODS $SPLIT > ../logs/v2/tune_${TAG}_${cfg//,/_}_${env}.log 2>&1 &
  done
done
wait; echo TUNE DONE
