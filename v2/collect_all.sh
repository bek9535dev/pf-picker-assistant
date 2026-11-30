#!/bin/bash
# collect_all.sh <worker> <first seed> <last seed>: ORACLE data-collection sessions of all environments and scenarios
cd /home/claude/pf_sensors/v2
./run_collect.sh $1 "E1 E2 E3" "S1 S2 S3" $2 $3
