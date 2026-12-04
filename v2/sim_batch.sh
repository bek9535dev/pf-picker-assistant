#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# sim_batch.sh <out.jsonl> <seeds> [extra args]: offline runs of all environments and scenarios, 2 in parallel
cd $PF_ROOT/v2; source ${PF_ENV_FILE:-$PF_ROOT/env.sh}
OUT=$1; SEEDS=$2; shift 2; EXTRA="$@"
: > $OUT
for E in E1 E2 E3; do for S in S1; do for s in $SEEDS; do echo "$E $S $s"; done; done; done | \
  xargs -P 2 -L 1 bash -c 'PF_ENV=$0 timeout 1200 python sim_offline.py $1 $2 '"$EXTRA"' 2>/dev/null | tail -1 >> '"$OUT"
echo done
