"""Facing test of the action clips: six actors in a row, all commanded to face +x (to the right in the side camera),
standing 6 s, picking (each actor a different picking clip) 9 s, talking 6 s. Frames of a side camera are saved.
    python clip_facing_test.py --world            -> worlds/clip_facing.world
    run_gz.sh worlds/clip_facing.world clip_facing_test.py <out dir>"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, math, time, json
sys.path.insert(0, _PF + "/v2"); sys.path.append(_PF + "/scripts")
os.environ.setdefault("PF_ENV", "E3")
import numpy as np
import world_gen as W, clothing as CL, scenario as S

N = len(W.PICKS); XS = [1.6 * i for i in range(N)]
WORLD = _PF + "/worlds/clip_facing.world"

def build():
    pool = S.POOL; subj = sorted(pool)[0]; clip = pool[subj][0]
    rng = np.random.default_rng(3); ppl = []
    for i in range(N):
        p = dict(scale=1.0, look=CL.random_casual(rng), skin=list(CL.SKIN)[i % len(CL.SKIN)], clip=clip, clip_b=clip, sr_a=S.stride_ratio(clip, 1.0),
                 x=XS[i], y=0.0, yaw=0.0, pick_clip=W.PICKS[i])
        ppl.append(W.person_xml(i, p, rng_choice=4 * (i % 2) + 8 * (i // 2 % 2)))
    ground = ("<model name='ground'><static>true</static><link name='l'><collision name='c'><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry></collision>"
              "<visual name='v'><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry><material><ambient>0.6 0.6 0.6 1</ambient><diffuse>0.6 0.6 0.6 1</diffuse></material></visual></link></model>")
    cam = W.W1.cam_xml("side", XS[-1] / 2, -9.0, 1.0, 0.0, math.pi / 2, 1600, 600, 1.05, 4)
    s = W.W1.HEAD + W.LIGHTS + ground + "".join(ppl) + cam + "</world></sdf>\n"
    open(WORLD, "w").write(s); print(WORLD, W.PICKS)

def run(out):
    import rclpy, cv2
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from geometry_msgs.msg import Pose
    from rosgraph_msgs.msg import Clock
    rclpy.init(); n = Node("facing"); D = {}; clk = [0.0]; os.makedirs(out, exist_ok=True)
    n.create_subscription(Clock, "/clock", lambda m: clk.__setitem__(0, m.clock.sec + m.clock.nanosec * 1e-9), qos_profile_sensor_data)
    n.create_subscription(Image, "/side/image_raw", lambda m: D.__setitem__("side", m), qos_profile_sensor_data)
    pubs = [n.create_publisher(Pose, f"/people/person_{i}/cmd", 10) for i in range(N)]
    t_last = -1; k = 0; wall0 = time.time(); log = []
    while rclpy.ok() and clk[0] < 25.0 and time.time() - wall0 < 600:
        rclpy.spin_once(n, timeout_sec=0.02); t = clk[0]
        mode = 1 if t < 7 else (2 if t < 13 else (1 if t < 19 else 3))
        for i, pb in enumerate(pubs):
            m = Pose(); m.position.x, m.position.y, m.position.z = XS[i], 0.0, float(mode); m.orientation.w = 1.0; pb.publish(m)
        if t - t_last >= 1.0 and "side" in D:
            t_last = t; im = D["side"]; a = np.frombuffer(im.data, np.uint8).reshape(im.height, im.width, 3)
            cv2.imwrite(f"{out}/side_{k:03d}.jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR)); log.append((k, round(t, 1), mode)); k += 1
    json.dump(dict(picks=W.PICKS, frames=log), open(f"{out}/frames.json", "w")); rclpy.shutdown()

if __name__ == "__main__":
    build() if "--world" in sys.argv else run(sys.argv[1])
