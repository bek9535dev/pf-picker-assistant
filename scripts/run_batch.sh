#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# run_batch.sh <worker id> "<methods>" "<scenarios>" <first seed> <last seed>: closed-loop experiment episodes.
# Results are appended to results/episodes.jsonl; trajectories go to results/trajectories/. Lock directories allow
# several workers in parallel.
cd $PF_ROOT/scripts; source ${PF_ENV_FILE:-$PF_ROOT/env.sh}
export ROS_DOMAIN_ID=$((40 + $1)); export GAZEBO_MASTER_URI=http://localhost:$((11355 + $1))
mkdir -p ../results/locks ../logs/episodes
for seed in $(seq $4 $5); do
  for scen in $3; do
    W=../worlds/episode_${scen}_${seed}.world
    [ -f $W ] || python episode_world.py $scen $seed > /dev/null
    for m in $2; do
      mkdir ../results/locks/${m}_${scen}_${seed} 2>/dev/null || continue
      echo "$(date +%H:%M:%S) worker $1: $m $scen $seed"
      for attempt in 1 2 3; do
        timeout -k 10 1000 ./run_gz.sh $W runner.py --method $m --scen $scen --seed $seed > ../logs/episodes/${m}_${scen}_${seed}.log 2>&1
        grep -q '^{' ../logs/episodes/${m}_${scen}_${seed}.log && break
        echo "  attempt $attempt failed"; pkill -9 -f "gzserver.*episode_${scen}_${seed}.world"; sleep 5
      done
      grep '^{' ../logs/episodes/${m}_${scen}_${seed}.log | tail -1 | cut -c1-260
    done
  done
done
echo "BATCH DONE (worker $1)"
