# Uncertainty-aware person following for a picker-assistant robot

Dataset: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24678452.svg)](https://doi.org/10.5281/zenodo.24678452)
Code (v1.1.0): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24840368.svg)](https://doi.org/10.5281/zenodo.24840368)

Code, calibrated models, simulation assets and result data of the article

> Uncertainty-Aware Identification and Leave-Intention Estimation for a Person-Following Picker-Assistant Robot
> (manuscript submitted for publication).

The robot (2D LiDAR + pan–tilt RGB-D camera) follows one order picker in a warehouse among co-workers who may wear
the same uniform. The repository contains:

| Component | Files |
|---|---|
| Proposed identification model (ambiguity events, null hypothesis, measured switch priors, calibrated cue LLRs, Bayes commit) | `v2/identity.py`, calibration: `v2/identity_calib*.py`, `v2/identity_colour_agg.py`, `v2/identity_reapp.py`, `v2/identity_null.py`, `v2/identity_calibrate_all.sh` |
| Proposed picker-state model (leave intention) | `v2/picker_state.py`, `v2/picker_state_train.py`, models in `data/v2/*.joblib` |
| Proposed Algorithm 1 (hold–follow behaviour) | `v2/behaviour.py`, `v2/runner.py` (verify, coast, search) |
| Proposed Algorithm 2 (local navigation with passive safety and gap opening) | `v2/nav.py` |
| Compared methods (appearance re-identification, online boosting, position gating) and ablations | `v2/runner.py` (method configurations), `v2/replay_identity.py` |
| Simulation (Gazebo 11, ROS 2 Humble): warehouses E1–E3, people with motion-capture clips, scenarios S1–S3 | `v2/envs.py`, `v2/layout.py`, `v2/people.py`, `v2/scenario.py`, `v2/world_gen.py`, `v2/clothing.py`, `plugin/`, `urdf/`, `models/` |
| Evaluation and statistics (bootstrap CIs, Wilcoxon, exact McNemar, Holm) | `v2/eval_run.sh`, `v2/eval_batch.sh`, `v2/eval_summary.py`, `v2/failure_table.py`, `results/EVAL_PROTOCOL.md` |
| Tables and figures of the article | `v2/results_tables.py`, `figures/*.py`, plotted numbers in `figures/data/*.csv` |

## Videos
Complete episodes of the proposed method in real time (overhead view, view from behind the robot, robot RGB-D camera,
2D LiDAR scan with the laser tracks and the states of the model):
[E1, rack aisles, identical uniforms](https://youtu.be/8-qxoW-s1hA) ·
[E2, multi-room, uniforms](https://youtu.be/W_V9ieOve3A) ·
[E3, open hall, casual clothes](https://youtu.be/VV9ZyEPsxVw).
They are produced with `v2/video_episode.sh` and `v2/compose_video.py`.

## Installation
Ubuntu 22.04, ROS 2 Humble, Gazebo Classic 11, Python 3.10 or 3.11. The repository can be cloned to any folder:
every script finds it through `PF_ROOT`, which defaults to the folder of the repository.
```bash
sudo apt install ros-humble-desktop ros-humble-gazebo-ros-pkgs gazebo build-essential cmake python3-venv
git clone https://github.com/bek9535dev/pf-picker-assistant.git && cd pf-picker-assistant
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/get_yolo_pose.sh                      # pose network (not redistributed here, AGPL-3.0)
source /opt/ros/humble/setup.bash && (cd plugin && mkdir -p build && cd build && cmake .. && make -j4)
export PF_ENV_FILE=$PWD/env_local.sh            # apt installation of ROS 2; env.sh is for RoboStack/micromamba
```
The picker-state models were saved with scikit-learn 1.9.1 (`*_np2.joblib`: NumPy 2; the others: NumPy 1.26).
The clothed 3D people models are generated on the first run into `models/people/meshes_v2`.

## Quick start
```bash
./scripts/run_demo_gui.sh PROPOSED E1 S1 202 300     # method environment scenario seed seconds (Gazebo GUI)
```
Methods: `PROPOSED`; ablations `NO_SKEL`, `RULE_INTENT`, `NO_HOLD`; baselines `APP_REID`, `BOOST`, `POS_GATE` and the
same identification baselines with a rejection option `APP_REID_REJ`, `BOOST_REJ` (`v2/reject.py`); upper bound `ORACLE`.

## Reproducing the results
```bash
cd v2
./eval_run2.sh 700 202 216        # 1215 closed-loop episodes (9 methods x 3 environments x 3 scenarios x seeds 202-216)
python eval_summary.py            # eval_summary.csv, eval_paired.csv (Wilcoxon, exact McNemar, Holm), eval_episodes.csv
python failure_table.py; TABLE_OUT=../tables python results_tables.py closed
python ../figures/fig_results.py  # closed-loop figures and their plotted data
python ../analysis/sensitivity_identity.py run 2 && python ../analysis/sensitivity_identity.py summary
python ../analysis/sensitivity_leave.py; ../analysis/sensitivity_nav.sh 2   # one-at-a-time sensitivity analyses
```
New runs write to `results_v2/`; `results/` holds the files used in the article, including the per-episode metrics of
all 1215 closed-loop episodes (`results/eval/<method>/*.json`). The open-loop replay (`replay_split.sh`), the
calibration (`identity_calibrate_all.sh`) and the identity sensitivity need the recorded dataset.

## Data
The recorded dataset (144 sessions with ground truth: laser scans, laser tracks, camera measurements, 3D skeletons,
RGB and depth images, robot states, people ground truth) is archived at Zenodo:
[https://doi.org/10.5281/zenodo.24678452](https://doi.org/10.5281/zenodo.24678452) (CC BY 4.0). Summary results are in `results/`.

## Third-party assets
Warehouse models: AWS RoboMaker small warehouse world (MIT-0) and Gazebo models (`models/LICENSE_osrf_gazebo_models.txt`);
motion-capture clips derived from the CMU Graphics Lab Motion Capture Database (`models/mocap/READMEFIRST_cmu.txt`);
pose network YOLO11n-pose (Ultralytics, AGPL-3.0), downloaded and exported to ONNX by `scripts/get_yolo_pose.sh`.

## Authors
Quvonchbek K. Norqo'ziyev and Akmal A. Abdumalikov (Jizzakh Branch of the National University of Uzbekistan named
after Mirzo Ulugbek), Odilbek U. Asqaraliyev (Tashkent University of Information Technologies named after Muhammad
al-Khwarizmi). Contact: quvonchbek9535@gmail.com

## Citation
See `CITATION.cff`. License of the code: MIT (`LICENSE`); the dataset on Zenodo: CC BY 4.0.
