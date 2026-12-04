"""Scene test of the v2 simulation: the workers of an episode move with the people model (10 Hz, simulation time),
the robot stands at its start pose; frames of an overview camera and of the robot RGB-D camera are saved.
    python scene_test.py --world <scen> <seed>      -> worlds/v2_scene_<scen>_<seed>.world
    run_gz.sh worlds/v2_scene_<scen>_<seed>.world scene_test.py <scen> <seed> <out dir> <seconds>"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, math, time, numpy as np
sys.path.insert(0, _PF + "/v2")
import scenario as S, world_gen as W, people as P, layout as L

def _cams():
    r = L.ROBOT0; c, s_ = math.cos(r[2]), math.sin(r[2])
    behind = ("behind", r[0] - 1.2 * c, r[1] - 1.2 * s_, 1.7, 0.12, r[2], 1280, 720, 1.3)
    return [("top", 0.0, 0.0, 17.0, 1.5708, 1.5708, 1280, 860, 1.25), ("overview", -9.9, -6.5, 6.5, 0.72, 0.55, 1280, 720, 1.25), behind]
CAMS = _cams()
if os.environ.get("SCENE_SIDECAM"):                     # extra camera "x,y,z,yaw" (e.g. side view of the enrolment)
    _x, _y, _z, _yw = map(float, os.environ["SCENE_SIDECAM"].split(","))
    CAMS = CAMS + [("sidecam", _x, _y, _z, 0.05, _yw, 1280, 720, 1.0)]
if os.environ.get("SCENE_CLOSE"):                       # close-up cameras for checking the walking animation
    CAMS = [("side", 7.95, 0.0, 1.0, 0.05, 0.0, 1280, 720, 1.5), ("close", -7.6, 0.0, 1.1, 0.06, 0.0, 1280, 720, 0.9)]

def world(scen, seed):
    sc = S.make(seed, scen)
    ex = "".join(W.W1.cam_xml(n, x, y, z, pi, ya, w, h, f, int(os.environ.get("SCENE_RATE", "8"))) for (n, x, y, z, pi, ya, w, h, f) in CAMS)
    ex += ""
    return W.build(sc, f"{_PF}/worlds/v2_scene_{L.ENV}_{scen}_{seed}.world", ex)

def run(scen, seed, out, dur):
    import rclpy, cv2
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from geometry_msgs.msg import Pose
    from rosgraph_msgs.msg import Clock
    from gazebo_msgs.srv import SpawnEntity
    sys.path.insert(1, _PF + "/scripts"); import sim_utils as U
    sc = S.make(seed, scen); os.makedirs(out, exist_ok=True)
    rclpy.init(); n = Node("scene"); D = {}; clk = [0.0]
    n.create_subscription(Clock, "/clock", lambda m: clk.__setitem__(0, m.clock.sec + m.clock.nanosec * 1e-9), qos_profile_sensor_data)
    for c in [c[0] for c in CAMS] + ["camera"]:
        n.create_subscription(Image, f"/{c}/image_raw", lambda m, c=c: D.__setitem__(c, m), qos_profile_sensor_data)
    cli = n.create_client(SpawnEntity, "/spawn_entity"); cli.wait_for_service(60)
    U.spawn(n, cli, "robot", open(U.ROBOT_URDF).read(), *L.ROBOT0)
    Wk = [P.Worker(p, np.random.default_rng(100 * seed + i)) for i, p in enumerate(sc["people"])]
    pubs = [n.create_publisher(Pose, f"/people/person_{i}/cmd", 10) for i in range(len(Wk))]
    robot = np.array(L.ROBOT0); t_prev = None; k = 0; t_last_img = -1; wall0 = time.time(); log = []
    while rclpy.ok() and time.time() - wall0 < dur * 6 + 120:
        rclpy.spin_once(n, timeout_sec=0.01); t = clk[0]
        if t_prev is None:
            t_prev = t; continue
        if t - t_prev < 0.1:
            continue
        dt = t - t_prev; t_prev = t
        for i, w in enumerate(Wk):
            others = [(o.p.copy(), o.vel.copy()) for j, o in enumerate(Wk) if j != i and not o.away]
            w.step(t, dt, robot, others)
            m = Pose(); m.position.x, m.position.y = float(w.p[0]), float(w.p[1]); m.position.z = float(w.mode)
            m.orientation.x = float(w.spec["sr_b"] if w.walk_mode == 4 else w.spec["sr_a"])
            m.orientation.z, m.orientation.w = math.sin(w.th / 2), math.cos(w.th / 2); pubs[i].publish(m)
        log.append([round(t, 2)] + [round(float(v), 3) for w in Wk for v in (w.p[0], w.p[1], w.th, w.mode)])
        if t - t_last_img >= float(os.environ.get("SCENE_DT", "0.5")) and all(c in D for c in [c[0] for c in CAMS] + ["camera"]):
            t_last_img = t
            for c in [c[0] for c in CAMS] + ["camera"]:
                cv2.imwrite(f"{out}/{c}_{k:04d}.jpg", cv2.cvtColor(U.img_rgb(D[c]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            open(f"{out}/frame_times.csv", "a").write(f"{k},{t:.2f}\n"); k += 1
        if t > dur:
            break
    np.savetxt(f"{out}/people_log.csv", np.array(log), delimiter=",", fmt="%.3f")
    print("frames", k, "sim time", round(clk[0], 1), "wall", round(time.time() - wall0, 1), "RTF", round(clk[0] / max(1e-3, time.time() - wall0), 2))

if __name__ == "__main__":
    if sys.argv[1] == "--world":
        print(world(sys.argv[2], int(sys.argv[3])))
    else:
        run(sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
