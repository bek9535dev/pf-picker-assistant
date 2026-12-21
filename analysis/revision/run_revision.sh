#!/bin/bash
# Analyses of the revision of the article (Sensors, sensors-4787216). Inputs:
#   PF_EVAL     records of the 1215 closed-loop episodes (Zenodo dataset, 05_Closed_loop_episodes_*), default results_v2/eval
#   PF_DATASET  the 144 recorded sessions (Zenodo dataset), default dataset_v2/sessions; splits in dataset_v2/splits/{calib,test}
#   results_v2/replay_v3  published de-duplicated open-loop replay with posterior snapshots (07_Results_other)
# Outputs: results/revision (PF_REV_OUT), results_v2/replay_rev, results_v2/stop_test, results_v2/runtime
set -e
export PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}; cd $PF_ROOT/analysis/revision
O=$PF_ROOT/results_v2/replay_rev; mkdir -p $O $PF_ROOT/results/revision
python contacts.py; python contacts2.py; python braking.py; python posterior_recal.py; python lso_params.py
for e in E1 E2 E3; do PF_ENV=$e python static_exact.py; PF_ENV=$e python static_clearance2.py; done
replay() { tag=$1; split=$2; meth=$3; shift 3; for e in E1 E2 E3; do (cd $PF_ROOT/v2 && env "$@" PF_DEDUP=1 PF_ENV=$e PF_REPLAY_OUT=$O/${tag}_$e.csv python replay_identity.py $meth $split); done; }
T=$PF_ROOT/dataset_v2/splits/test; C=$PF_ROOT/dataset_v2/splits/calib
replay test_uniform_prior $T PROPOSED PF_ABL=uniform_prior
replay test_no_null $T PROPOSED PF_ABL=no_null
replay test_boost_gait $T BOOST PF_BOOST_GAIT=1
for x in 0.70 0.75 0.80 0.85 0.90; do replay calib_fixed_$x $C PROPOSED PF_ETA=$x,$x,15; done
for x in 0.70 0.80 0.85; do replay test_fixed_$x $T PROPOSED PF_ETA=$x,$x,15; done
for f in 0 1 2 3; do replay lso_fold$f $PF_ROOT/results/revision/lso/split_fold$f PROPOSED PF_ID_PARAMS=$PF_ROOT/results/revision/lso/params_fold$f.json; done
RC=1.3896688392120657,0.6738095153659382,0.3296718472707738
for s in 0.85,0.7,15 0.8,0.6,15 0.8,0.5,15 0.7,0.6,15 0.7,0.5,15; do replay calib_recal_${s//,/_} $C PROPOSED PF_RECAL=$RC PF_ETA=$s; done
mkdir -p $PF_ROOT/results_v2/stop_test
for a in 0 1; do for e in E1 E2 E3; do for s in $(seq 202 216); do PF_ENV=$e PF_C3_ARC=$a python stop_test.py $s > $PF_ROOT/results_v2/stop_test/${e}_${s}_arc$a.json; done; done; done
mkdir -p $PF_ROOT/results_v2/runtime
for s in E1_S1 E1_S2 E1_S3 E2_S1 E2_S2 E2_S3 E3_S1 E3_S2 E3_S3; do python full_step_bench.py PROPOSED ${PF_DATASET:-$PF_ROOT/dataset_v2/sessions}/${s}_seed111 $PF_ROOT/results_v2/runtime/PROPOSED_${s}_t1.csv 1; done
