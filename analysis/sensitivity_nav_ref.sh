#!/bin/bash
# sensitivity_nav_ref.sh [workers]: repeats the reference setting of sensitivity_nav.sh (all navigation constants at
# their selected values) on the same 15 episodes (E1, S1-S3, seeds 202-206) to measure the run-to-run variability of the
# closed loop in Gazebo, against which the one-at-a-time changes are judged. -> results_v2/sens_nav/reference_rerun/PROPOSED/
cd "$(dirname "$0")/../v2"
NW=${1:-2}
export PF_NAV="{}" EVAL_OUT=../results_v2/sens_nav/reference_rerun
./eval_batch.sh 3 400 PROPOSED 202 206 E1 >> ../logs/v2/sens_nav_w3.log 2>&1 &
sleep 20
[ "$NW" -ge 2 ] && ./eval_batch.sh 4 400 PROPOSED 202 206 E1 >> ../logs/v2/sens_nav_w4.log 2>&1 &
wait
echo "SENS_NAV_REF DONE $(date +%T)"
