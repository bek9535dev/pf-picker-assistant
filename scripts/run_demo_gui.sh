#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# run_demo_gui.sh [method] [environment] [scenario] [seed] [seconds]
# One episode with the Gazebo window: warehouse, people (picker + co-workers) and the robot.
#   ./run_demo_gui.sh PROPOSED E1 S1 202 300
# Methods: PROPOSED NO_SKEL RULE_INTENT NO_HOLD APP_REID BOOST POS_GATE ORACLE (ORACLE = ground-truth identity)
M=${1:-PROPOSED}; ENV=${2:-E1}; SC=${3:-S1}; SEED=${4:-202}; T=${5:-300}
source $PF_ROOT/env_local.sh
export PF_ENV=$ENV GZ_RTF=${GZ_RTF:-1.0} ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-7}
mkdir -p $PF_ROOT/worlds $PF_ROOT/models/people/meshes_v2
cd $PF_ROOT/v2
W=$(python episode_world.py $SC $SEED) || { echo "world generation failed"; exit 1; }
echo "world: $W"
gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so $W > /tmp/pf_demo_gzserver.log 2>&1 &
GZ=$!; trap 'kill -9 $GZ $GC $PY 2>/dev/null' EXIT INT TERM
sleep 8
gzclient > /tmp/pf_demo_gzclient.log 2>&1 &
GC=$!
mkdir -p /tmp/pf_demo
python runner.py --method $M --scen $SC --seed $SEED --tmax $T --out /tmp/pf_demo --no_images &
PY=$!; wait $PY
echo "result: /tmp/pf_demo"; sleep 3
