#!/bin/bash
# video_episode.sh <env> <scen> <seed> <out dir>: one closed-loop episode of the proposed method with the recording
# cameras of video_rec.py (overhead, chase, robot RGB-D) and the full record (laser scans, tracks, robot state).
cd /home/claude/pf_sensors/v2
source ../env.sh >/dev/null 2>&1
export PF_ENV=$1; OUT=$4; mkdir -p $OUT
W=$(python -c "
import sys; sys.path.insert(0, '.')
import scenario as S, world_gen as W, layout as L, video_rec as V
print(W.build(S.make($3, '$2'), '/home/claude/pf_sensors/worlds/v2_video_$1_$2_$3.world', V.top_xml()))")
PF_VIDEO=$OUT timeout -k 10 1800 ../scripts/run_gz.sh $W /home/claude/pf_sensors/v2/runner.py --method PROPOSED --scen $2 --seed $3 \
    --record $OUT/rec --no_images --out $OUT --tmax 480 > $OUT/run.log 2>&1
grep '^{' $OUT/run.log | tail -1 > $OUT/result.json
echo "VIDEO EPISODE DONE $1 $2 $3 $(cat $OUT/result.json | head -c 200)"
