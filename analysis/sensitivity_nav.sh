#!/bin/bash
# sensitivity_nav.sh [workers]: one-at-a-time sensitivity of the local navigation and the hold-follow behaviour in
# closed loop (Part A4.5 of the revision). The proposed method is run in warehouse E1, scenarios S1-S3, seeds 202-206,
# with one parameter at x0.75 and x1.25 of its published value (all others published): c_p (people gap at rest, 0.12 m),
# k_v (speed gain of the gap, 0.3 s), c_s (static clearance, 0.08 m), d* (following distance, 1.3 m), d_max (walking
# distance that always triggers following, 3.0 m). R_h and d_out enter only the rule-based leave intention of the
# RULE_INTENT ablation, not the proposed method, and are not varied. -> results_v2/sens_nav/<param>_<value>/PROPOSED/
cd "$(dirname "$0")/../v2"
NW=${1:-2}
CFGS="c_people:0.09 c_people:0.15 k_speed:0.225 k_speed:0.375 c_static:0.06 c_static:0.10 d_star:0.975 d_star:1.625 d_max:2.25 d_max:3.75"
for cfg in $CFGS; do
  k=${cfg%%:*}; v=${cfg##*:}
  export PF_NAV="{\"$k\": $v}" EVAL_OUT=../results_v2/sens_nav/${k}_${v}
  ./eval_batch.sh 3 400 PROPOSED 202 206 E1 >> ../logs/v2/sens_nav_w3.log 2>&1 &
  sleep 20
  [ "$NW" -ge 2 ] && ./eval_batch.sh 4 400 PROPOSED 202 206 E1 >> ../logs/v2/sens_nav_w4.log 2>&1 &
  wait
done
echo "SENS_NAV DONE $(date +%T)"
