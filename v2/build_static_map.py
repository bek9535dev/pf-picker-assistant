"""Occupancy grid of the static environment at the height of the laser scanner (mapping run in the empty hall).
The robot is placed at poses along all aisles and cross-aisles (four headings each); the scan points (true pose) are
accumulated, and cells hit from at least two poses form the map. It contains the parts of the racks, fixtures and
walls that the rectangles of layout.py do not describe (uprights, base plates), which would otherwise look like legs.
    PF_ENV=E2 python build_static_map.py --world     -> worlds/v2_empty_E2.world
    PF_ENV=E2 run_gz.sh worlds/v2_empty_E2.world build_static_map.py    -> data/v2/static_map_E2.npz"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, os, math, time, numpy as np
sys.path.insert(0, _PF + "/v2")
import layout as L

OUT = f"{_PF}/data/v2/static_map_{L.ENV}.npz"
RES = 0.05; X0, Y0 = L.X0 - 0.5, L.Y0 - 0.5
NX = int((L.X1 - L.X0 + 1.0) / RES); NY = int((L.Y1 - L.Y0 + 1.0) / RES)

def poses():
    """Mapping poses: free nodes of a 1.0 m lattice of the environment (clearance 0.45 m for the base)."""
    V = L.build_graph(spacing=1.0, clearance=0.45)[0]
    return [tuple(v) for v in V]

def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from gazebo_msgs.srv import SpawnEntity, SetEntityState
    import sim_utils as U, perception as PC
    rclpy.init(); n = Node("mapper"); S = {"scan": None, "k": 0}
    def cb(m):
        S["scan"] = m; S["k"] += 1
    n.create_subscription(LaserScan, "/scan", cb, qos_profile_sensor_data)
    cli = n.create_client(SpawnEntity, "/spawn_entity"); cli.wait_for_service(60)
    U.spawn(n, cli, "robot", open(U.ROBOT_URDF).read(), *L.ROBOT0)
    st = n.create_client(SetEntityState, "/gazebo/set_entity_state"); st.wait_for_service(30)
    hits = np.zeros((NX, NY), np.int32); vis = np.zeros((NX, NY), np.int32); PP = poses()
    for i, (x, y) in enumerate(PP):
        for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            req = SetEntityState.Request(); req.state.name = "robot"; req.state.pose.position.x = float(x); req.state.pose.position.y = float(y)
            req.state.pose.position.z = 0.02; req.state.pose.orientation.z = math.sin(yaw / 2); req.state.pose.orientation.w = math.cos(yaw / 2)
            f = st.call_async(req); rclpy.spin_until_future_complete(n, f, timeout_sec=5)
            k0 = S["k"]; t0 = time.time()
            while S["k"] < k0 + 3 and time.time() - t0 < 5:
                rclpy.spin_once(n, timeout_sec=0.05)
            s = S["scan"]; P = PC.scan_points(s.ranges, s.angle_min, s.angle_increment)
            if not len(P):
                continue
            W = PC.to_world(P, np.array([x, y, yaw]))
            ix = ((W[:, 0] - X0) / RES).astype(int); iy = ((W[:, 1] - Y0) / RES).astype(int)
            ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
            h = np.zeros((NX, NY), np.int32); np.add.at(h, (ix[ok], iy[ok]), 1); hits += h; vis += (h > 0)
        if i % 20 == 0:
            print(i, "/", len(PP), flush=True)
    occ = vis >= 2
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, x0=X0, y0=Y0, res=RES, occ=occ, hits=hits, sessions=vis.astype(np.int16))
    print("occupied cells", int(occ.sum()), "->", OUT)

if __name__ == "__main__":
    if "--world" in sys.argv:
        import world_gen as W
        s = W.W1.HEAD + W.LIGHTS + W.static_world() + "</world></sdf>\n"
        p = f"{_PF}/worlds/v2_empty_{L.ENV}.world"; open(p, "w").write(s); print(p)
    else:
        main()
