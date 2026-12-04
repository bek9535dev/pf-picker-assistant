"""Appearance line-up: workers with different clothing stand or walk in place in front of a camera (visual check of
the clothing generator and the motion-capture animations).
    python lineup.py --world <name> <mode: casual|uniform> <seed>   -> worlds/lineup_<name>.world
    run_gz.sh worlds/lineup_<name>.world lineup.py <name> <out dir>"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, math, time, json, numpy as np
sys.path.insert(0, _PF + "/v2")
import clothing as CL, world_gen as W

CLIPS = _PF + "/models/mocap/clips"

def actor(i, x, y, yaw, look, skin, height, anim):
    sc = height / CL.BASE_HEIGHT; z0 = 1.0497 * sc
    meta = {m["trial"]: m for m in json.load(open(f"{CLIPS}/clips.json"))}
    act = json.load(open(f"{CLIPS}/actions.json"))
    hd = meta[anim]["direction_deg"] if anim in meta else act[anim]["heading_deg"]
    yaw_a = yaw + W.C_YAW - math.radians(hd)
    return (f"<actor name='p{i}'><pose>{x} {y} {z0} 1.5708 0 {yaw_a}</pose>"
            f"<skin><filename>{CL.look_mesh(look, skin, sc)}</filename><scale>1.0</scale></skin>"
            f"<animation name='a'><filename>{CLIPS}/{anim}.bvh</filename><scale>1.0</scale><interpolate_x>false</interpolate_x></animation>"
            f"<script><loop>true</loop><auto_start>true</auto_start></script></actor>\n")

def world(name, mode, seed):
    rng = np.random.default_rng(seed); s = W.W1.HEAD + W.LIGHTS
    s += ("<model name='floor'><static>true</static><link name='l'><visual name='v'><pose>0 0 -0.01 0 0 0</pose><geometry><box><size>30 30 0.02</size></box></geometry>"
          "<material><ambient>0.55 0.55 0.53 1</ambient><diffuse>0.62 0.62 0.60 1</diffuse></material></visual></link></model>\n")
    walks = [m["trial"] for m in json.load(open(f"{CLIPS}/clips.json"))][::7]
    stands = ["standing_77_02", "standing_82_08"]
    for i in range(8):
        if mode == "uniform":
            look = dict(CL.UNIFORM, hair=str(rng.choice(list(CL.HAIR)))); skin = str(rng.choice(list(CL.SKIN)))
        else:
            look = CL.random_casual(rng); skin = str(rng.choice(list(CL.SKIN)))
        anim = stands[i % 2] if i % 2 == 0 else walks[i % len(walks)]
        s += actor(i, 0.0, -3.5 + i * 1.0, 0.0, look, skin, float(rng.uniform(1.62, 1.88)), anim)
    s += W.W1.cam_xml("lineup", 5.2, 0.0, 1.25, 0.06, math.pi, 1600, 800, 1.25, 8)
    s += "</world></sdf>\n"
    p = f"{_PF}/worlds/lineup_{name}.world"; open(p, "w").write(s); return p

def capture(name, out):
    import rclpy, cv2
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    sys.path.insert(1, _PF + "/scripts"); import sim_utils as U
    rclpy.init(); n = Node("lineup"); D = []
    n.create_subscription(Image, "/lineup/image_raw", lambda m: D.append(m), qos_profile_sensor_data)
    os.makedirs(out, exist_ok=True); t0 = time.time(); k = 0
    while time.time() - t0 < 40 and k < 24:
        rclpy.spin_once(n, timeout_sec=0.05)
        if D and time.time() - t0 > 8:
            cv2.imwrite(f"{out}/{name}_{k:02d}.jpg", cv2.cvtColor(U.img_rgb(D[-1]), cv2.COLOR_RGB2BGR)); k += 1; D.clear()
            time.sleep(0.25)
    print("frames", k)

if __name__ == "__main__":
    if sys.argv[1] == "--world":
        print(world(sys.argv[2], sys.argv[3], int(sys.argv[4])))
    else:
        capture(sys.argv[1], sys.argv[2])
