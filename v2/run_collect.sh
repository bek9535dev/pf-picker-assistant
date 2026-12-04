#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# run_collect.sh <worker id> "<envs>" "<scenarios>" <first seed> <last seed>: v2 dataset sessions (ground-truth identity,
# hold-follow behaviour, active camera, YOLO-pose skeletons) -> dataset_v2/sessions/<env>_<scenario>_seed<seed>/.
cd $PF_ROOT/v2; source ${PF_ENV_FILE:-$PF_ROOT/env.sh}
export ROS_DOMAIN_ID=$((20 + $1)); export GAZEBO_MASTER_URI=http://localhost:$((11345 + $1))
mkdir -p ../dataset_v2/locks ../logs/v2
for seed in $(seq $4 $5); do
  for env in $2; do
    for scen in $3; do
      export PF_ENV=$env; tag=${env}_${scen}_seed${seed}
      D=../dataset_v2/sessions/$tag
      mkdir ../dataset_v2/locks/$tag 2>/dev/null || continue
      rm -rf $D; mkdir -p $D
      W=$(python episode_world.py $scen $seed)
      echo "$(date +%H:%M:%S) worker $1 collect $tag"
      for attempt in 1 2; do
        timeout -k 10 1500 ../scripts/run_gz.sh $W $PF_ROOT/v2/runner.py --method ORACLE --scen $scen --seed $seed --record $D --out ../dataset_v2/sessions --tmax 480 > ../logs/v2/collect_$tag.log 2>&1
        grep -q '^{' ../logs/v2/collect_$tag.log && break
        echo "  attempt $attempt failed: $(tail -1 ../logs/v2/collect_$tag.log | cut -c1-100)"; pkill -9 -f "gzserver.*v2_${env}_${scen}_${seed}.world"; sleep 5
      done
      grep '^{' ../logs/v2/collect_$tag.log | tail -1 | cut -c1-220
    done
  done
done
echo "COLLECTION DONE (worker $1)"
