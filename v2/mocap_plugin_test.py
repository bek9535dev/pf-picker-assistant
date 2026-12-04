"""Gazebo test of the motion-capture workers driven by the actor controller plugin.
    python mocap_plugin_test.py --world C        writes worlds/v2_mocap_plugin.world (yaw constant C, radians)
    run_gz.sh worlds/v2_mocap_plugin.world mocap_plugin_test.py <out dir>
Four walkers (different CMU subjects) walk along +x at their recorded speed; one stands idle, one picks, one talks."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, json, math, time, numpy as np
sys.path.insert(0, _PF + "/scripts")
CL = _PF + "/models/mocap/clips"
WALK = [("07_06", 0.0), ("35_01", 1.4), ("16_15", 2.8), ("39_01", 4.2)]
ACT = [("standing_40_10", 1, (1.5, -1.6)), ("picking_15_06", 2, (3.0, -1.6)), ("talking_18_08", 3, (4.5, -1.6))]
SCALE = 1.12

def world(c):
    import world_gen as W, assets as A
    meta = {m["trial"]: m for m in json.load(open(f"{CL}/clips.json"))}; act = json.load(open(f"{CL}/actions.json"))
    skin = A.look_mesh("uniform", "uniform", "skin2", SCALE)
    def anim(name, f):
        return f"<animation name='{name}'><filename>{f}</filename><scale>1.0</scale></animation>"
    xml = ""
    stand = f"{CL}/standing_40_10.bvh"; sy = math.radians(act["standing_40_10"]["heading_deg"])
    for i, (tr, y) in enumerate(WALK):
        m = meta[tr]; sr = m["cycle_time"] / (m["stride_m"] * SCALE); wy = math.radians(m["direction_deg"])
        xml += (f"<actor name='w{i}'><pose>-4 {y} 0 0 0 0</pose><skin><filename>{skin}</filename><scale>1.0</scale></skin>"
                f"{anim('walking', CL + '/' + tr + '.bvh')}{anim('standing', stand)}"
                f"<plugin name='c{i}' filename='libactor_controller.so'><stride_ratio>{sr}</stride_ratio><root_height>{1.0497 * SCALE:.4f}</root_height>"
                f"<roll>1.5708</roll><walk_yaw>{c - wy}</walk_yaw><stand_yaw>{c - sy}</stand_yaw><x>-4</x><y>{y}</y><yaw>0</yaw></plugin></actor>\n")
    for j, (nm, mode, (x, y)) in enumerate(ACT):
        h = math.radians(act[nm]["heading_deg"]); key = {1: "stand_yaw", 2: "pick_yaw", 3: "talk_yaw"}[mode]
        an = {1: "standing", 2: "picking", 3: "talking"}[mode]
        xml += (f"<actor name='s{j}'><pose>{x} {y} 0 0 0 0</pose><skin><filename>{skin}</filename><scale>1.0</scale></skin>"
                f"{anim('walking', CL + '/07_06.bvh')}{anim('standing', stand)}{anim(an, CL + '/' + nm + '.bvh') if mode != 1 else ''}"
                f"<plugin name='d{j}' filename='libactor_controller.so'><root_height>{1.0497 * SCALE:.4f}</root_height><roll>1.5708</roll>"
                f"<stand_yaw>{c - sy}</stand_yaw><{key}>{c - h}</{key}><x>{x}</x><y>{y}</y><yaw>{math.pi / 2}</yaw></plugin></actor>\n")
    light = ("<light name='sun' type='directional'><pose>0 0 10 0 0 0</pose><diffuse>0.9 0.9 0.9 1</diffuse><direction>-0.3 0.4 -1</direction></light>"
             "<model name='g'><static>true</static><link name='l'><visual name='v'><geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>"
             "<material><ambient>0.5 0.5 0.5 1</ambient><diffuse>0.6 0.6 0.6 1</diffuse></material></visual></link></model>")
    cams = W.cam_xml("side", 0.5, -8.0, 1.3, 0.05, 1.5708, 1280, 720, 1.25, 10) + W.cam_xml("front", 7.5, 1.5, 1.4, 0.05, 3.1416, 1280, 720, 1.1, 10)
    s = f"<?xml version='1.0'?><sdf version='1.6'><world name='default'>{light}{cams}{xml}</world></sdf>"
    p = _PF + "/worlds/v2_mocap_plugin.world"; open(p, "w").write(s); return p

def run(out):
    import rclpy, cv2, sim_utils as U
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from geometry_msgs.msg import Pose
    meta = {m["trial"]: m for m in json.load(open(f"{CL}/clips.json"))}
    os.makedirs(out, exist_ok=True); rclpy.init(); n = Node("t"); D = {}
    for c in ("side", "front"):
        n.create_subscription(Image, f"/{c}/image_raw", lambda m, c=c: D.__setitem__(c, m), qos_profile_sensor_data)
    pubs = [n.create_publisher(Pose, f"/people/w{i}/cmd", 10) for i in range(len(WALK))]
    spubs = [n.create_publisher(Pose, f"/people/s{j}/cmd", 10) for j in range(len(ACT))]
    t0 = time.time(); k = 0; last = 0
    while time.time() - t0 < 45 and k < 8:
        rclpy.spin_once(n, timeout_sec=0.02); t = time.time() - t0
        if t - last >= 0.1:
            last = t
            for i, (tr, y) in enumerate(WALK):
                m = meta[tr]; v = m["speed_mps"] * SCALE; x = -4 + v * max(0.0, t - 3.0) % 9.0
                p = Pose(); p.position.x, p.position.y, p.position.z = x, y, 0.0
                p.orientation.x = m["cycle_time"] / (m["stride_m"] * SCALE); p.orientation.w = 1.0; pubs[i].publish(p)
            for j, (nm, mode, (x, y)) in enumerate(ACT):
                p = Pose(); p.position.x, p.position.y, p.position.z = x, y, float(mode)
                p.orientation.z, p.orientation.w = math.sin(math.pi / 4), math.cos(math.pi / 4); spubs[j].publish(p)
        if all(c in D for c in ("side", "front")) and t > 6 + 1.3 * k:
            for c in ("side", "front"):
                cv2.imwrite(f"{out}/{c}{k}.png", cv2.cvtColor(U.img_rgb(D[c]), cv2.COLOR_RGB2BGR))
            k += 1
    print("frames", k)

if __name__ == "__main__":
    if "--world" in sys.argv:
        print(world(float(sys.argv[sys.argv.index("--world") + 1])))
    else:
        run(sys.argv[1])
