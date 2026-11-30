"""Scene check: robot with pan-tilt camera, workers driven by the motion model; saves camera frames."""
import time, math, os, numpy as np, rclpy, cv2, sys
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Pose, Vector3, Vector3Stamped
from gazebo_msgs.srv import SpawnEntity
import sim_utils as U, scenario as S, people as P
OUT = sys.argv[1]; scen = sys.argv[2]; seed = int(sys.argv[3]); T = float(sys.argv[4])
os.makedirs(OUT, exist_ok=True)
rclpy.init(); n = Node("scene", parameter_overrides=[Parameter("use_sim_time", value=True)]); D = {}
n.create_subscription(Image, "/camera/image_raw", lambda m: D.__setitem__("rgb", m), qos_profile_sensor_data)
n.create_subscription(LaserScan, "/scan", lambda m: D.__setitem__("scan", m), qos_profile_sensor_data)
n.create_subscription(Vector3Stamped, "/pan_tilt/state", lambda m: D.__setitem__("pt", m), 10)
for cam in sys.argv[5:]:
    n.create_subscription(Image, f"/{cam}/image_raw", lambda m, c=cam: D.__setitem__(c, m), qos_profile_sensor_data)
ptp = n.create_publisher(Vector3, "/pan_tilt/cmd", 10)
sc = S.make(seed, scen); W = [P.Worker(p, np.random.default_rng(i)) for i, p in enumerate(sc["people"])]
pub = [n.create_publisher(Pose, f"/people/person_{i}/cmd", 10) for i in range(len(W))]
cli = n.create_client(SpawnEntity, "/spawn_entity"); cli.wait_for_service(60)
print("spawn", U.spawn(n, cli, "robot", open(U.ROBOT_URDF).read(), *S.ROBOT0))
robot = np.array(S.ROBOT0[:2]); t0 = None; k = 0; w0 = time.time()
while time.time() - w0 < 900:
    rclpy.spin_once(n, timeout_sec=0.01)
    now = n.get_clock().now().nanoseconds * 1e-9
    if "scan" not in D: continue
    if t0 is None: t0 = now
    t = now - t0
    if t < k * 0.1: continue
    k += 1
    for i, w in enumerate(W):
        w.step(t, 0.1, robot, [robot] + [o.pos for j, o in enumerate(W) if j != i and not o.away])
        m = Pose(); m.position.x = float(w.pos[0]); m.position.y = float(w.pos[1]); m.position.z = 0.0 if w.walking else 1.0
        m.orientation.z = math.sin(w.th / 2); m.orientation.w = math.cos(w.th / 2); pub[i].publish(m)
    tg = W[0].pos; ang = math.atan2(tg[1] - robot[1], tg[0] - robot[0]) - S.ROBOT0[2]
    dist = float(np.linalg.norm(tg - robot)); tilt = -math.atan2(1.3 - 1.135, dist) * 0 + 0.12
    v = Vector3(); v.x = float(U.wrap(ang)); v.y = float(tilt); ptp.publish(v)
    if k % 50 == 0 and "rgb" in D:
        cv2.imwrite(f"{OUT}/robotcam_{k:04d}.jpg", cv2.cvtColor(U.img_rgb(D["rgb"]), cv2.COLOR_RGB2BGR))
        pt = D.get("pt"); print(round(t, 1), "picker", np.round(tg, 2), W[0].phase, "pan cmd", round(ang, 2), "state", None if pt is None else (round(pt.vector.x, 2), round(pt.vector.y, 2)), "wall", round(time.time() - w0), flush=True)
        for cam in sys.argv[5:]:
            if cam in D: cv2.imwrite(f"{OUT}/{cam}_{k:04d}.jpg", cv2.cvtColor(U.img_rgb(D[cam]), cv2.COLOR_RGB2BGR))
    if t > T: break
