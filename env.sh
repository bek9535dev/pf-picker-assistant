# Environment for the person-following robot simulation (ROS 2 Humble + Gazebo Classic 11 via RoboStack/micromamba)
export MAMBA_ROOT_PREFIX=/opt/mm/root
eval "$(/opt/mm/bin/micromamba shell hook -s bash)"
micromamba activate ros
export PF_ROOT=/home/claude/pf_sensors
export GAZEBO_PLUGIN_PATH=$PF_ROOT/plugin/build:$GAZEBO_PLUGIN_PATH
export GAZEBO_MODEL_PATH=$PF_ROOT/models
export GAZEBO_RESOURCE_PATH=$PF_ROOT:$CONDA_PREFIX/share/gazebo-11
export GAZEBO_MODEL_DATABASE_URI=""
export LIBGL_ALWAYS_SOFTWARE=1
export ROS_LOCALHOST_ONLY=1
