#!/bin/bash
# get_yolo_pose.sh: downloads the YOLO11n-pose weights (Ultralytics, AGPL-3.0) and exports them to ONNX at
# models/yolo/yolo11n-pose.onnx (input 480x480, as used in the article), the file read by v2/pose.py.
set -e
PF_ROOT=${PF_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}
mkdir -p "$PF_ROOT/models/yolo" && cd "$PF_ROOT/models/yolo"
python -m pip install --quiet "ultralytics==8.4.218" onnx
python - <<'PY'
from ultralytics import YOLO
YOLO("yolo11n-pose.pt").export(format="onnx", imgsz=480)
PY
ls -la yolo11n-pose.onnx
