#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# collect_batch.sh <worker id> <max episodes> [first seed] [last seed]
# v2 dataset sessions (ground-truth identity for following, hold-follow behaviour, active camera, YOLO-pose skeletons)
# -> dataset_v2/sessions/<env>_<scenario>_seed<seed>/. Episodes are taken seed-major (all 9 environment-scenario
# combinations of a seed before the next seed), claimed with a lock directory, so that several workers and repeated
# batches share the list; a batch stops after <max episodes>. Stale locks (killed batches) are removed by
# collect_cleanup.sh before a new batch starts.
cd $PF_ROOT/v2; source ${PF_ENV_FILE:-$PF_ROOT/env.sh}
export ROS_DOMAIN_ID=$((20 + $1)); export GAZEBO_MASTER_URI=http://localhost:$((11345 + $1)); export GZ_RTF=${GZ_RTF:-0.5}
mkdir -p ../dataset_v2/locks ../logs/v2
n=0
for seed in $(seq ${3:-101} ${4:-116}); do
  for env in E1 E2 E3; do
    for scen in S1 S2 S3; do
      [ $n -ge $2 ] && { echo "BATCH DONE (worker $1, $n episodes)"; exit 0; }
      export PF_ENV=$env; tag=${env}_${scen}_seed${seed}
      D=../dataset_v2/sessions/$tag
      mkdir ../dataset_v2/locks/$tag 2>/dev/null || continue
      echo $$ > ../dataset_v2/locks/$tag/pid
      rm -rf $D; mkdir -p $D
      W=$(python episode_world.py $scen $seed)
      echo "$(date +%H:%M:%S) worker $1 collect $tag"
      for attempt in 1 2; do
        timeout -k 10 1500 ../scripts/run_gz.sh $W $PF_ROOT/v2/runner.py --method ORACLE --scen $scen --seed $seed --record $D --out ../dataset_v2/sessions --tmax 480 > ../logs/v2/collect_$tag.log 2>&1
        grep -q '^{' ../logs/v2/collect_$tag.log && break
        echo "  attempt $attempt failed: $(tail -1 ../logs/v2/collect_$tag.log | cut -c1-100)"; pkill -9 -f "gzserver.*v2_${env}_${scen}_${seed}.world"; sleep 5
      done
      grep '^{' ../logs/v2/collect_$tag.log | tail -1 > $D/result.json
      touch ../dataset_v2/locks/$tag/done
      python -c "import json,sys; d=json.load(open('$D/result.json')); print('  ', {k: d.get(k) for k in ('success','dist_end','n_contact','lost_t','in_view_frac','lag_mean','t_end')})" 2>/dev/null
      n=$((n + 1))
    done
  done
done
echo "COLLECTION DONE (worker $1, $n episodes)"
