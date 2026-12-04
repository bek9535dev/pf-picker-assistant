#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# jweights.sh <split> <env> <scen>: replays the proposed model with every commit schedule of the published selection
# grid (results_v2/tune/calib_summary.csv) on one part of a split, with the de-duplicated replay (A3.3 of the revision)
# -> results_v2/jweights/<split>_<cfg>_<env>_<scen>.csv;  analysis/jweights_summary.py selects the schedule per weight pair
cd "$(dirname "$0")/../v2"; source ${PF_ENV_FILE:-$PF_ROOT/env.sh} > /dev/null 2>&1
SPLIT=$1; env=$2; scen=$3; O=../results_v2/jweights; mkdir -p $O
CFGS="0.85,0.7,15,-1 0.9,0.7,20,-1 0.9,0.7,20,0 0.85,0.7,15,0 0.9,0.6,15,-1 0.9,0.6,15,0 0.95,0.6,25,0 0.95,0.8,25,-1"
T=$(mktemp -d); for d in ../dataset_v2/splits/$SPLIT/${env}_${scen}_*; do ln -s "$(readlink -f $d)" $T/; done
for cfg in $CFGS; do
  out=$O/${SPLIT}_${cfg//,/_}_${env}_${scen}.csv; [ -f $out ] && continue
  eta=$(echo $cfg | cut -d, -f1-3); lam=$(echo $cfg | cut -d, -f4)
  PF_DEDUP=1 PF_LAMBDA_MIN=$lam PF_ETA=$eta PF_ENV=$env PF_REPLAY_OUT=$out.part nice -n 19 python replay_identity.py PROPOSED $T \
    > ../logs/v2/jw_${SPLIT}_${cfg//,/_}_${env}_${scen}.log 2>&1 && mv $out.part $out
done
rm -rf $T
