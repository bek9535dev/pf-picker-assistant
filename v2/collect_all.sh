#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# collect_all.sh <worker> <first seed> <last seed>: ORACLE data-collection sessions of all environments and scenarios
cd $PF_ROOT/v2
./run_collect.sh $1 "E1 E2 E3" "S1 S2 S3" $2 $3
