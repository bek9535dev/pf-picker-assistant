"""Rendered figures of the simulated system: the robot (close-up views), the warehouse with the workers and the
images of the robot's RGB-D camera. Usage: fig_scene.py <scenario> <seed> <output dir>   (run through run_gz.sh with
a world written by fig_world())."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, math, time, numpy as np, rclpy, cv2
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Pose, Vector3, Twist
from gazebo_msgs.srv import SpawnEntity
import sim_utils as U, scenario as S, world_gen as W, perception as PC

ROBOT = (-8.7, -1.1, 0.0)
# poses of the workers for the figure: picker in front of the robot, co-workers in the front cross-aisle and the aisle
POSES = [(-7.2, -0.85, math.pi * 0.95, 0), (-8.0, 0.9, -1.3, 1), (-6.4, -1.25, math.pi, 1), (-9.3, -3.0, 0.9, 1), (-5.0, -0.95, math.pi, 1)]
CAMS = [("robot_left", -10.15, -2.65, 1.50, 0.37, 0.82, 1600, 1200, 1.00),      # 3/4 view of the robot from the rear left
        ("robot_front", -7.10, -1.60, 1.30, 0.36, 2.83, 1600, 1200, 1.05),     # 3/4 view from the front right
        ("scene", -10.0, -5.2, 4.2, 0.58, 1.10, 1920, 1200, 1.20),             # robot and workers in the front cross-aisle
        ("hall", -10.1, 6.6, 7.5, 0.56, -0.58, 1920, 1200, 1.25)]              # whole hall

def fig_world(scen, seed, no_people=False):
    sc = S.make(seed, scen); ppl = S.world_people(sc)
    for p, (x, y, yaw, _) in zip(ppl, POSES):
        p["x"], p["y"], p["yaw"] = x, y, yaw
    if no_people:                                  # robot-only views: workers placed out of the view
        for i, p in enumerate(ppl):
            p["x"], p["y"] = 4.0 + i, 5.85
    ex = "".join(W.cam_xml(n, x, y, z, pi, ya, w, h, f, 2) for (n, x, y, z, pi, ya, w, h, f) in CAMS)
    return W.build(ppl, f"{_PF}/worlds/figure_{scen}_{seed}.world", ex)

def main():
    scen, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True)
    pan, tilt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0, float(sys.argv[5]) if len(sys.argv) > 5 else 0.12
    global POSES
    if len(sys.argv) > 6:
        POSES = [(4.0 + i, 5.85, 0.0, 0) for i in range(5)]
    rclpy.init(); n = Node("fig", parameter_overrides=[Parameter("use_sim_time", value=True)]); D = {}
    for c in [c[0] for c in CAMS] + ["camera"]:
        n.create_subscription(Image, f"/{c}/image_raw", lambda m, c=c: D.__setitem__(c, m), qos_profile_sensor_data)
    n.create_subscription(Image, "/camera/depth/image_raw", lambda m: D.__setitem__("depth", m), qos_profile_sensor_data)
    n.create_subscription(LaserScan, "/scan", lambda m: D.__setitem__("scan", m), qos_profile_sensor_data)
    pt = n.create_publisher(Vector3, "/pan_tilt/cmd", 10)
    sc = S.make(seed, scen)
    pubs = [n.create_publisher(Pose, f"/people/person_{i}/cmd", 10) for i in range(len(sc["people"]))]
    cli = n.create_client(SpawnEntity, "/spawn_entity"); cli.wait_for_service(60)
    U.spawn(n, cli, "robot", open(U.ROBOT_URDF).read(), *ROBOT)
    t0 = time.time(); k = 0; t_all = None
    while time.time() - t0 < 150:
        if t_all is None and all(c in D for c in [c[0] for c in CAMS] + ["camera", "depth"]):
            t_all = time.time()
        if t_all is not None and time.time() - t_all > 12:
            break
        rclpy.spin_once(n, timeout_sec=0.05); k += 1
        for i, (x, y, yaw, walk) in enumerate(POSES[:len(pubs)]):
            m = Pose(); step = 0.0015 * k if walk else 0.0
            m.position.x = x + step * math.cos(yaw); m.position.y = y + step * math.sin(yaw); m.position.z = 0.0 if walk else 1.0
            m.orientation.z = math.sin(yaw / 2); m.orientation.w = math.cos(yaw / 2); pubs[i].publish(m)
        v = Vector3(); v.x = pan; v.y = tilt; pt.publish(v)
    for c in [c[0] for c in CAMS] + ["camera"]:
        if c in D:
            cv2.imwrite(f"{out}/{c}.png", cv2.cvtColor(U.img_rgb(D[c]), cv2.COLOR_RGB2BGR))
    if "depth" in D:
        d = U.img_depth(D["depth"]); np.save(f"{out}/camera_depth.npy", d)
        dn = np.nan_to_num(d, nan=0, posinf=0); vis = cv2.applyColorMap((255 * np.clip(dn / 8.0, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[dn <= 0] = 0; cv2.imwrite(f"{out}/camera_depth.png", vis)
    if "scan" in D:
        s = D["scan"]; np.save(f"{out}/scan.npy", np.array(s.ranges, np.float32))
    print("saved", sorted(os.listdir(out)))
    rclpy.shutdown()

if __name__ == "__main__":
    if sys.argv[1] == "world":
        print(fig_world(sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4))
    else:
        main()
