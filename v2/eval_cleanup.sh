#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# eval_cleanup.sh: remove the locks of evaluation episodes that were interrupted (no "done" marker, no live batch)
# and kill leftover simulator processes. Run only when no evaluation batch is running.
cd $PF_ROOT/results_v2/eval/locks 2>/dev/null || exit 0
pgrep -f eval_batch.sh > /dev/null && { echo "a batch is running; nothing removed"; exit 1; }
pkill -9 -f gzserver 2>/dev/null; pkill -9 -f "runner.py" 2>/dev/null
for d in */; do
  d=${d%/}
  if [ -f $d/done ]; then       # finished, but without episode metrics (runner error): run again
    m=${d%%_E*}; rest=${d#${m}_}; grep -q '"success"' ../$m/$rest.json 2>/dev/null && continue
  fi
  m=${d%%_E*}; rest=${d#${m}_}
  echo "stale: $d"; rm -rf $d ../$m/$rest ../$m/$rest.json
done
echo "done: $(ls -d */ 2>/dev/null | wc -l) episodes completed"
