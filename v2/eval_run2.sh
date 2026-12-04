#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# eval_run2.sh <episodes per worker> [first seed] [last seed]: two evaluation workers in parallel (lock directories
# make the batches resumable); interrupted episodes are cleaned before the start.
cd $PF_ROOT/v2
./eval_cleanup.sh
M=${EVAL_METHODS:-"PROPOSED APP_REID BOOST POS_GATE NO_SKEL RULE_INTENT NO_HOLD APP_REID_REJ BOOST_REJ"}
./eval_batch.sh 1 $1 "$M" ${2:-201} ${3:-205} >> ../logs/v2/eval_w1.log 2>&1 &
sleep 20
./eval_batch.sh 2 $1 "$M" ${2:-201} ${3:-205} >> ../logs/v2/eval_w2.log 2>&1 &
wait; echo "EVAL RUN DONE $(date +%T) $(ls ../results_v2/eval/locks/*/done 2>/dev/null | wc -l) episodes"
