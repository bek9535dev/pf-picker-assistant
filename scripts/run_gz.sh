#!/bin/bash
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}; export PF_ROOT
# run_gz.sh <world> <python script> [args...]: start gzserver headless, run the script, stop gzserver.
# gzserver and the script are always stopped on exit (also when this wrapper is terminated by a time-out).
_URI=$GAZEBO_MASTER_URI; _DOM=$ROS_DOMAIN_ID
source ${PF_ENV_FILE:-$PF_ROOT/env.sh}               # re-activation resets GAZEBO_MASTER_URI: restore the worker's port
export GAZEBO_MASTER_URI=${_URI:-http://localhost:11345}; export ROS_DOMAIN_ID=${_DOM:-0}
export DISPLAY=${DISPLAY:-:99}
pgrep -x Xvfb >/dev/null || (Xvfb :99 -screen 0 1280x1024x24 >/dev/null 2>&1 &) ; sleep 1
cd $PF_ROOT/scripts
W=$1; shift
LOG=/tmp/gz_pf_${ROS_DOMAIN_ID:-0}.log
gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so $W > $LOG 2>&1 &
GZ=$!; PY=""
trap 'kill -9 $GZ $PY 2>/dev/null' EXIT INT TERM
sleep 8
python "$@" &
PY=$!
wait $PY
RC=$?
kill -INT $GZ 2>/dev/null; sleep 2; kill -9 $GZ 2>/dev/null
exit $RC
