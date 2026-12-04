# Environment for Ubuntu 22.04 + ROS 2 Humble (apt) + Gazebo Classic 11.  Usage: source env_local.sh
# PF_ROOT defaults to the folder of this file; the repository can be cloned anywhere.
export PF_ROOT=${PF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
source /opt/ros/humble/setup.bash
source /usr/share/gazebo/setup.sh
export GAZEBO_PLUGIN_PATH=$PF_ROOT/plugin/build:$GAZEBO_PLUGIN_PATH
export GAZEBO_MODEL_PATH=$PF_ROOT/models:$GAZEBO_MODEL_PATH
export GAZEBO_RESOURCE_PATH=$PF_ROOT:/usr/share/gazebo-11:$GAZEBO_RESOURCE_PATH
export GAZEBO_MODEL_DATABASE_URI=""
export ROS_LOCALHOST_ONLY=1
[ -f $PF_ROOT/.venv/bin/activate ] && source $PF_ROOT/.venv/bin/activate
