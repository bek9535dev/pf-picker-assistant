"""Render test: worker skins driven by CMU motion-capture BVH walks (static trajectory, root motion from the BVH)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, time, numpy as np, rclpy, cv2
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
sys.path.insert(0, _PF + "/scripts")
import sim_utils as U, world_gen as W, assets as A
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mocap_test"

def world(trials, path, scale):
    actors = ""
    for i, (tr, x) in enumerate(trials):
        skin = A.look_mesh("uniform", "uniform", "skin2", 1.10).replace("model://", "")
        bvh = f"{_PF}/models/mocap/clips/{tr}.bvh"
        actors += (f"<actor name='a{i}'><pose>{x} 0 0 0 0 0</pose><skin><filename>model://{skin}</filename><scale>1.0</scale></skin>"
                   f"<animation name='walk'><filename>{bvh}</filename><scale>{scale}</scale></animation>"
                   f"<script><loop>true</loop><auto_start>true</auto_start><trajectory id='0' type='walk'><waypoint><time>0</time><pose>{x} 0 0 0 0 0</pose></waypoint>"
                   f"<waypoint><time>100</time><pose>{x} 0 0 0 0 0</pose></waypoint></trajectory></script></actor>\n")
    cam = W.cam_xml("side", 0.0, -9.0, 1.2, 0.0, 1.5708, 1280, 720, 1.3, 10)
    s = (f"<?xml version='1.0'?><sdf version='1.6'><world name='default'><include><uri>model://ground_plane</uri></include>"
         f"<include><uri>model://sun</uri></include>{cam}{actors}</world></sdf>")
    open(path, "w").write(s); return path

def main():
    os.makedirs(OUT, exist_ok=True); rclpy.init(); n = Node("cap"); D = {}
    n.create_subscription(Image, "/side/image_raw", lambda m: D.__setitem__("im", m), qos_profile_sensor_data)
    t0 = time.time(); k = 0
    while time.time() - t0 < 40 and k < 6:
        rclpy.spin_once(n, timeout_sec=0.2)
        if "im" in D and time.time() - t0 > 6 + 3 * k:
            cv2.imwrite(f"{OUT}/frame{k}.png", cv2.cvtColor(U.img_rgb(D["im"]), cv2.COLOR_RGB2BGR)); k += 1
    print("frames", k)

if __name__ == "__main__":
    if sys.argv[-1] == "--world":
        trials = [("07_06", -3.0), ("35_01", -1.0), ("16_15", 1.0), ("39_01", 3.0)]
        print(world(trials, _PF + "/worlds/v2_mocap_test.world", float(sys.argv[-2])))
    else:
        main()
