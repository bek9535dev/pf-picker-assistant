#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# resume_batch.sh <worker id> "<methods>" "<scenarios>" <first seed> <last seed>
# Restart one experiment worker after an interruption: stops the simulator processes of this worker, removes the lock
# directories of episodes without a result line and continues with the remaining episodes.
cd $PF_ROOT/scripts
PORT=$((11355 + $1))
for p in $(pgrep -f "run_batch.sh $1 "); do [ "$p" != "$$" ] && kill -9 $p 2>/dev/null; done
pkill -9 -f "GAZEBO_MASTER_URI=http://localhost:$PORT" 2>/dev/null
for p in $(pgrep gzserver); do grep -qz "GAZEBO_MASTER_URI=http://localhost:$PORT" /proc/$p/environ 2>/dev/null && kill -9 $p; done
for p in $(pgrep -f "python runner.py"); do grep -qz "ROS_DOMAIN_ID=$((40 + $1))" /proc/$p/environ 2>/dev/null && kill -9 $p; done
sleep 2
python3 - <<'EOF'
import json, os, shutil, subprocess
R = "$PF_ROOT/results"; done = set()
if os.path.exists(f"{R}/episodes.jsonl"):
    for l in open(f"{R}/episodes.jsonl"):
        d = json.loads(l); done.add(f"{d['method']}_{d['scen']}_{d['seed']}")
running = subprocess.run("pgrep -af 'runner.py --method'", shell=True, capture_output=True, text=True).stdout
for x in os.listdir(f"{R}/locks"):
    m, sc, sd = x.rsplit("_", 2)
    if x not in done and f"--method {m} --scen {sc} --seed {sd}" not in running:
        shutil.rmtree(f"{R}/locks/{x}")
EOF
exec ./run_batch.sh "$@"
