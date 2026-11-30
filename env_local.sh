# Environment for the user's own computer: Ubuntu 22.04 + ROS 2 Humble (apt) + Gazebo Classic 11.
# Usage: source /home/claude/pf_sensors/env_local.sh   (the folder must be reachable at this path, see README_UZ.md)
source /opt/ros/humble/setup.bash
source /usr/share/gazebo/setup.sh
export PF_ROOT=/home/claude/pf_sensors
export GAZEBO_PLUGIN_PATH=$PF_ROOT/plugin/build:$GAZEBO_PLUGIN_PATH
export GAZEBO_MODEL_PATH=$PF_ROOT/models:$GAZEBO_MODEL_PATH
export GAZEBO_RESOURCE_PATH=$PF_ROOT:/usr/share/gazebo-11:$GAZEBO_RESOURCE_PATH
export GAZEBO_MODEL_DATABASE_URI=""
export ROS_LOCALHOST_ONLY=1
[ -f $PF_ROOT/.venv/bin/activate ] && source $PF_ROOT/.venv/bin/activate
