#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# collect_cleanup.sh: remove the locks of sessions that were interrupted (no "done" marker and no live batch process),
# and kill leftover simulator processes. Run only when no collection batch is running.
cd $PF_ROOT/dataset_v2/locks 2>/dev/null || exit 0
pgrep -f collect_batch.sh > /dev/null && { echo "a batch is running; nothing removed"; exit 1; }
pkill -9 -f gzserver 2>/dev/null; pkill -9 -f "runner.py" 2>/dev/null
for d in */; do
  d=${d%/}
  [ -f $d/done ] && continue
  echo "stale: $d"; rm -rf $d ../sessions/$d
done
echo "done: $(ls -d */ 2>/dev/null | wc -l) sessions completed"
