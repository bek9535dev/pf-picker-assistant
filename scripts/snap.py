"""Grab one image from each world camera: snap.py <output_dir> <camera1> [camera2 ...]"""
import sys, time, os, rclpy, cv2, numpy as np
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
out = sys.argv[1]; names = sys.argv[2:]; os.makedirs(out, exist_ok=True)
rclpy.init(); n = Node("snap", parameter_overrides=[Parameter("use_sim_time", value=True)]); imgs = {}
for k in names:
    n.create_subscription(Image, f"/{k}/image_raw", lambda m, k=k: imgs.__setitem__(k, m), qos_profile_sensor_data)
t = time.time(); got = {}
while time.time() - t < float(os.environ.get("SNAP_T", 40)) and len(got) < len(names):
    rclpy.spin_once(n, timeout_sec=0.2)
    for k, m in list(imgs.items()):
        if k not in got and m.header.stamp.sec >= int(os.environ.get("SNAP_MIN_SEC", 3)):
            a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
            cv2.imwrite(f"{out}/{k}.png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR)); got[k] = 1; print(k, a.shape, m.header.stamp.sec)
