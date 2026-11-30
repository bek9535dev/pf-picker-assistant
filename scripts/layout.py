"""Warehouse layout inside the AWS RoboMaker small-warehouse shell: shelving rows, aisles, low pallets,
lidar-visible fixtures and the aisle graph. All scripts use this single source of geometry."""
import numpy as np

# Hall (inner wall faces), m. The AWS wall/floor meshes are rotated by 90 deg.
X0, X1 = -10.25, 10.25
Y0, Y1 = -6.88, 6.88

# Shelving: 5 rows x 4 bays (each 3.92 x 0.88 x 2.61 m)
RACK_L, RACK_D = 3.92, 0.88
RACK_CX = [-5.88, -1.96, 1.96, 5.88]
ROW_Y = [-4.4, -2.2, 0.0, 2.2, 4.4]
SHELVES = [(RACK_CX[0] - RACK_L / 2, RACK_CX[-1] + RACK_L / 2, y - RACK_D / 2, y + RACK_D / 2) for y in ROW_Y]

# Low empty pallets (0.14 m) below the scan plane, present in the map
PALLETS = [(-10.3, -9.1, -3.6, -2.8), (-10.3, -9.1, 3.0, 3.8), (9.3, 10.3, -1.6, -0.4), (9.3, 10.3, 2.6, 3.8),
           (-4.6, -3.4, -6.9, -6.1), (2.4, 3.6, 6.1, 6.9)]
PALLET_H = 0.14

# Lidar-visible fixtures (model, x, y, yaw, footprint rectangle)
PROPS = [("aws_robomaker_warehouse_DeskC_01", -9.9, -5.6, 0.0, (-10.35, -9.45, -6.4, -4.8)),
         ("aws_robomaker_warehouse_PalletJackB_01", -9.6, 5.9, 1.5708, (-9.9, -9.3, 5.3, 6.5)),
         ("aws_robomaker_warehouse_ClutteringD_01", 9.75, -5.8, 0.0, (9.25, 10.3, -6.6, -5.0)),
         ("aws_robomaker_warehouse_ClutteringD_01", 9.75, 5.8, 0.0, (9.25, 10.3, 5.0, 6.6)),
         ("aws_robomaker_warehouse_TrashCanC_01", 9.8, -3.3, 1.5708, (9.35, 10.25, -4.05, -2.55)),
         ("aws_robomaker_warehouse_Bucket_01", 9.85, 1.1, 0.0, (9.35, 10.3, 0.45, 1.75))]

# Aisles: centre lines (y) and graph nodes
AISLE_Y = [-5.85, -3.3, -1.1, 1.1, 3.3, 5.85]
AISLE_NODE_X = [-5.88, -1.96, 1.96, 5.88]
FRONT_X, BACK_X = -9.0, 9.0
DISPATCH = (-8.9, 0.0)          # packing / dispatch zone

def rects_static():
    t = 0.4
    walls = [(X0 - t, X1 + t, Y0 - t, Y0), (X0 - t, X1 + t, Y1, Y1 + t), (X0 - t, X0, Y0, Y1), (X1, X1 + t, Y0, Y1)]
    out = [(r, "wall") for r in walls] + [(r, "shelf") for r in SHELVES] + [(r, "pallet") for r in PALLETS]
    out += [(p[4], "fixture") for p in PROPS]
    return out

def build_graph():
    nodes, idx = [], {}
    def add(name, x, y):
        idx[name] = len(nodes); nodes.append((x, y, name))
    for a, y in enumerate(AISLE_Y):
        add(f"F{a}", FRONT_X, y)
        for k, x in enumerate(AISLE_NODE_X):
            add(f"A{a}_{k}", x, y)
        add(f"B{a}", BACK_X, y)
    add("D", DISPATCH[0], DISPATCH[1])
    E = set()
    def link(a, b):
        i, j = idx[a], idx[b]; E.add((min(i, j), max(i, j)))
    for a in range(len(AISLE_Y)):
        seq = [f"F{a}"] + [f"A{a}_{k}" for k in range(len(AISLE_NODE_X))] + [f"B{a}"]
        for u, v in zip(seq[:-1], seq[1:]):
            link(u, v)
        if a + 1 < len(AISLE_Y):
            link(f"F{a}", f"F{a+1}"); link(f"B{a}", f"B{a+1}")
    link("D", "F2"); link("D", "F3")
    V = np.array([(x, y) for x, y, _ in nodes]); names = [n for _, _, n in nodes]
    adj = [[] for _ in names]
    for i, j in sorted(E):
        adj[i].append(j); adj[j].append(i)
    return V, names, adj

def occupancy(res=0.05, inflate=0.0, include_pallets=True):
    nx = int(round((X1 - X0) / res)); ny = int(round((Y1 - Y0) / res))
    xs = X0 + (np.arange(nx) + 0.5) * res; ys = Y0 + (np.arange(ny) + 0.5) * res
    XX, YY = np.meshgrid(xs, ys, indexing="ij"); occ = np.zeros((nx, ny), bool)
    for (r, kind) in rects_static():
        if kind == "pallet" and not include_pallets:
            continue
        x0, x1, y0, y1 = r
        occ |= (XX >= x0 - inflate) & (XX <= x1 + inflate) & (YY >= y0 - inflate) & (YY <= y1 + inflate)
    k = max(1, int(inflate / res))
    occ[:, :k] = True; occ[:, -k:] = True; occ[:k, :] = True; occ[-k:, :] = True
    return occ, xs, ys

def free_point(p, clearance=0.35):
    """True if p is at least `clearance` away from every static rectangle."""
    for (x0, x1, y0, y1), _ in rects_static():
        dx = max(x0 - p[0], 0, p[0] - x1); dy = max(y0 - p[1], 0, p[1] - y1)
        if np.hypot(dx, dy) < clearance:
            return False
    return True
