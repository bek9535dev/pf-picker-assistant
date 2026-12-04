#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# eval_batch.sh <worker id> <max episodes> "<methods>" <first seed> <last seed> [envs] [scenarios]
# Closed-loop evaluation episodes (held-out seeds, never used for calibration or training) -> results_v2/eval/<method>/
# <env>_<scen>_seed<seed>.json (episode metrics) and a light record (robot state, tracks, identity events; no images).
# Episodes are taken seed-major and method-interleaved, claimed with lock directories (shared by workers and batches).
cd $PF_ROOT/v2; source ${PF_ENV_FILE:-$PF_ROOT/env.sh}
export ROS_DOMAIN_ID=$((20 + $1)); export GAZEBO_MASTER_URI=http://localhost:$((11345 + $1)); export GZ_RTF=${GZ_RTF:-0.5}
OUT=${EVAL_OUT:-../results_v2/eval}; mkdir -p $OUT/locks ../logs/v2/eval
n=0
for seed in $(seq $4 $5); do
  for env in ${6:-E1 E2 E3}; do
    for scen in ${7:-S1 S2 S3}; do
      for m in $3; do
        [ $n -ge $2 ] && { echo "BATCH DONE (worker $1, $n episodes)"; exit 0; }
        export PF_ENV=$env; tag=${m}_${env}_${scen}_seed${seed}
        mkdir $OUT/locks/$tag 2>/dev/null || continue
        mkdir -p $OUT/$m; D=$OUT/$m/${env}_${scen}_seed${seed}; rm -rf $D; mkdir -p $D
        W0=$(python episode_world.py $scen $seed); W=${W0%.world}_w$1.world; cp $W0 $W   # own copy per worker
        echo "$(date +%H:%M:%S) worker $1 eval $tag"
        for attempt in 1 2; do
          timeout -k 10 1500 ../scripts/run_gz.sh $W $PF_ROOT/v2/runner.py --method $m --scen $scen --seed $seed --record $D --no_images --out $OUT/$m --tmax 480 > ../logs/v2/eval/$tag.log 2>&1
          grep -q '^{' ../logs/v2/eval/$tag.log && break
          echo "  attempt $attempt failed: $(tail -1 ../logs/v2/eval/$tag.log | cut -c1-100)"; pkill -9 -f "gzserver.*v2_${env}_${scen}_${seed}_w$1.world"; sleep 5
        done
        grep '^{' ../logs/v2/eval/$tag.log | tail -1 > $D.json
        rm -rf $D/laser_scans.npz $D/images          # raw scans are not needed for the evaluation (disk allowance)
        touch $OUT/locks/$tag/done
        python -c "import json; d=json.load(open('$D.json')); print('  ', {k: d.get(k) for k in ('success','n_contact','wrong_t','n_wrong_switch','lost_t','lag_mean','t_end')})" 2>/dev/null
        n=$((n + 1))
      done
    done
  done
done
echo "EVAL DONE (worker $1, $n episodes)"
