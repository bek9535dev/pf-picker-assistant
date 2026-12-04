#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# run_collect.sh <worker id> "<scenarios>" <first seed> <last seed>: dataset collection sessions (ground-truth identity,
# hold-follow behaviour, active camera), written to dataset/sessions/<scenario>_seed<seed>/. Several workers may run in
# parallel (separate Gazebo master ports and ROS domains); a lock directory prevents duplicate sessions.
cd $PF_ROOT/scripts; source ${PF_ENV_FILE:-$PF_ROOT/env.sh}
export ROS_DOMAIN_ID=$((20 + $1)); export GAZEBO_MASTER_URI=http://localhost:$((11345 + $1))
for seed in $(seq $3 $4); do
  for scen in $2; do
    D=../dataset/sessions/${scen}_seed${seed}
    mkdir -p ../dataset/locks
    mkdir ../dataset/locks/${scen}_seed${seed} 2>/dev/null || continue
    rm -rf $D; mkdir -p $D
    W=$(python episode_world.py $scen $seed)
    echo "$(date +%H:%M:%S) worker $1 collect $scen $seed"
    for attempt in 1 2 3; do
      timeout -k 10 900 ./run_gz.sh $W runner.py --method ORACLE --scen $scen --seed $seed --record $D --out ../dataset/sessions > ../logs/collect_${scen}_${seed}.log 2>&1
      grep -q '^{' ../logs/collect_${scen}_${seed}.log && break
      echo "  attempt $attempt failed: $(tail -1 ../logs/collect_${scen}_${seed}.log | cut -c1-80)"; pkill -9 -f "gzserver.*episode_${scen}_${seed}.world"; sleep 5
    done
    grep '^{' ../logs/collect_${scen}_${seed}.log | tail -1 | cut -c1-200
  done
done
echo "COLLECTION DONE (worker $1)"
