#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# Runs when the dataset collection is complete (144 sessions): picker-state features and training, identity tuning.
cd $PF_ROOT/v2
until [ $(ls ../dataset_v2/sessions/E*_S*_seed1*/result.json 2>/dev/null | wc -l) -ge 144 ] && ! pgrep -f collect_batch.sh > /dev/null; do sleep 30; done
echo "$(date +%T) collection complete"; ./make_splits.sh
python picker_state.py features 2>&1 | tail -2
for cv in env clip; do python picker_state_train.py $cv all 2>&1 | grep -v Warning | tail -14; done
python picker_state_train.py env noskel 2>&1 | grep -v Warning | tail -14
echo "$(date +%T) picker state done"
rm -f ../results_v2/tune/calib_*
./identity_tune.sh $PF_ROOT/dataset_v2/splits/calib calib "0.95,0.6,25 0.95,0.8,25 0.9,0.8,15 0.9,0.7,25 0.85,0.75,15 0.95,0.95,25 0.8,0.8,25" PROPOSED 2
python identity_tune_summary.py calib
echo "$(date +%T) ALL DONE"
