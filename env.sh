# Environment (ROS 2 Humble + Gazebo Classic 11 via RoboStack/micromamba).  Usage: source env.sh
# For an apt installation of ROS 2 Humble use env_local.sh instead. PF_ROOT defaults to the folder of this file.
export PF_ROOT=${PF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-/opt/mm/root}
eval "$(micromamba shell hook -s bash)"
micromamba activate ros
export GAZEBO_PLUGIN_PATH=$PF_ROOT/plugin/build:$GAZEBO_PLUGIN_PATH
export GAZEBO_MODEL_PATH=$PF_ROOT/models
export GAZEBO_RESOURCE_PATH=$PF_ROOT:$CONDA_PREFIX/share/gazebo-11
export GAZEBO_MODEL_DATABASE_URI=""
export LIBGL_ALWAYS_SOFTWARE=1
export ROS_LOCALHOST_ONLY=1
