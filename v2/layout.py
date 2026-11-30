"""Geometry of the active v2 environment (PF_ENV = E1 | E2 | E3, default E1); single source of geometry for the world
generator, the people model, the planners, the scenario generator and the mapping run.

Provides: hall bounds, footprint rectangles, occupancy grids, the distance field, free-point tests, pick faces and pick
spots (generated from the faces of shelving units and pallet loads), zones and the route order of pick stops,
geodesic distances on the free space, the robot start pose, the enrolment point (1.4 m in front of the robot), the
dispatch point and an automatically generated roadmap of free nodes (search and co-worker destinations)."""
import os, math, numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import envs

ENV = os.environ.get("PF_ENV", "E1")
_E = envs.ENVS[ENV]()
X0, X1, Y0, Y1 = envs.X0, envs.X1, envs.Y0, envs.Y1
STATIC_SDF = _E.sdf
ROBOT0 = tuple(_E.robot0)
ENROL = (ROBOT0[0] + 1.4 * math.cos(ROBOT0[2]), ROBOT0[1] + 1.4 * math.sin(ROBOT0[2]))
DISPATCH = tuple(_E.dispatch)
PICK_KINDS = _E.pick_kinds
KEEP_OUT = list(getattr(_E, "keep_out", []))                # places where the robot must not stand (dispatch, doorways)
zone_of = _E.zone
zone_order = _E.zone_order

def rects_static():
    return list(_E.rects)

def occupancy(res=0.05, inflate=0.0, include_pallets=True):
    nx = int(round((X1 - X0) / res)); ny = int(round((Y1 - Y0) / res))
    xs = X0 + (np.arange(nx) + 0.5) * res; ys = Y0 + (np.arange(ny) + 0.5) * res
    occ = np.zeros((nx, ny), bool)
    for (x0, x1, y0, y1), kind in _E.rects:
        i0 = max(0, int(np.floor((x0 - inflate - X0) / res))); i1 = min(nx, int(np.ceil((x1 + inflate - X0) / res)))
        j0 = max(0, int(np.floor((y0 - inflate - Y0) / res))); j1 = min(ny, int(np.ceil((y1 + inflate - Y0) / res)))
        if i1 > i0 and j1 > j0:
            sub = occ[i0:i1, j0:j1]; XX, YY = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
            sub |= (XX >= x0 - inflate) & (XX <= x1 + inflate) & (YY >= y0 - inflate) & (YY <= y1 + inflate)
    k = max(1, int(round(inflate / res)))
    occ[:, :k] = True; occ[:, -k:] = True; occ[:k, :] = True; occ[-k:, :] = True
    return occ, xs, ys

RES_D = 0.05
_OCC0, _XS, _YS = occupancy(RES_D)
DIST = distance_transform_edt(~_OCC0) * RES_D               # distance to the nearest footprint / wall, m

def dist_at(p):
    i = int((p[0] - X0) / RES_D); j = int((p[1] - Y0) / RES_D)
    if not (0 <= i < DIST.shape[0] and 0 <= j < DIST.shape[1]):
        return 0.0
    return float(DIST[i, j])

def free_point(p, clearance=0.35):
    """True if p is at least `clearance` away from every footprint rectangle and wall."""
    return dist_at(p) >= clearance

# ---------------------------------------------------------------------------------------- free space and geodesics
RES_G = 0.1
_occg, GX, GY = occupancy(RES_G, inflate=0.0)
_dg = distance_transform_edt(~_occg) * RES_G
FREE_G = _dg >= 0.30                                           # walkable for a person (body radius + margin)
_lab, _ = label(FREE_G)
_c0 = (int((ROBOT0[0] - X0) / RES_G), int((ROBOT0[1] - Y0) / RES_G))
MAIN = _lab == _lab[_c0]                                       # connected free space of the robot start
def _graph():
    nx, ny = MAIN.shape; idx = -np.ones((nx, ny), int); cells = np.argwhere(MAIN); idx[MAIN] = np.arange(len(cells))
    rows, cols, w = [], [], []
    cost = 1.0 + 2.0 * np.maximum(0.0, 0.6 - _dg)              # prefer the middle of passages (like walking people)
    for dx, dy, d in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
        a = cells; b = a + [dx, dy]; ok = (b[:, 0] >= 0) & (b[:, 0] < nx) & (b[:, 1] >= 0) & (b[:, 1] < ny)
        a, b = a[ok], b[ok]; ok = MAIN[b[:, 0], b[:, 1]]; a, b = a[ok], b[ok]
        ww = d * RES_G * 0.5 * (cost[a[:, 0], a[:, 1]] + cost[b[:, 0], b[:, 1]])
        rows += [idx[a[:, 0], a[:, 1]], idx[b[:, 0], b[:, 1]]]; cols += [idx[b[:, 0], b[:, 1]], idx[a[:, 0], a[:, 1]]]; w += [ww, ww]
    n = len(cells)
    return idx, cells, coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
_IDX, _CELLS, _G = _graph()

def _node(p):
    i = int(np.clip((p[0] - X0) / RES_G, 0, MAIN.shape[0] - 1)); j = int(np.clip((p[1] - Y0) / RES_G, 0, MAIN.shape[1] - 1))
    if _IDX[i, j] >= 0:
        return _IDX[i, j]
    d = np.hypot(_CELLS[:, 0] - i, _CELLS[:, 1] - j); return int(np.argmin(d))

def geo_from(p):
    """Geodesic (walking) distance from p to every free cell (array over the free cells, see geo_at)."""
    return dijkstra(_G, indices=_node(p))

def geo_at(D, q):
    return float(D[_node(q)])

def geo_dist(p, q):
    return geo_at(geo_from(p), q)

# ------------------------------------------------------------------------------------------------ pick faces/spots
def _faces():
    F = []
    for (x0, x1, y0, y1), kind in _E.rects:
        if kind not in PICK_KINDS:
            continue
        for (ax, ay, bx, by, nx, ny) in ((x0, y0, x1, y0, 0, -1), (x0, y1, x1, y1, 0, 1), (x0, y0, x0, y1, -1, 0), (x1, y0, x1, y1, 1, 0)):
            L = math.hypot(bx - ax, by - ay)
            if L < 1.0:                                     # goods are picked from the long faces only
                continue
            # usable parts of the face: standing points 0.35 m in front that are free and in the main free space
            ts = np.linspace(0.15, L - 0.15, max(2, int(L / 0.1)))
            ok = []
            for t in ts:
                q = (ax + (bx - ax) * t / L + nx * 0.35, ay + (by - ay) * t / L + ny * 0.35)
                i, j = int((q[0] - X0) / RES_G), int((q[1] - Y0) / RES_G)
                ok.append(free_point(q, 0.33) and dist_at(q + 0.25 * np.array([nx, ny])) >= 0.3 and 0 <= i < MAIN.shape[0]
                          and 0 <= j < MAIN.shape[1] and MAIN[i, j])          # at least ~0.9 m of aisle in front
            ok = np.array(ok)
            if ok.sum() >= 4:
                F.append(dict(a=(ax, ay), b=(bx, by), n=(nx, ny), L=L, ts=ts[ok], kind=kind, heading=math.atan2(-ny, -nx)))
    return F
FACES = _faces()
for f in FACES:
    f["zone"] = zone_of(((f["a"][0] + f["b"][0]) / 2 + f["n"][0] * 0.35, (f["a"][1] + f["b"][1]) / 2 + f["n"][1] * 0.35))
ZONES = sorted(set(f["zone"] for f in FACES))

def pick_spot(rng, zone=None):
    """A pick location: a free point 0.35 m in front of a shelving face or pallet load, and the heading facing it."""
    F = [f for f in FACES if zone is None or f["zone"] == zone] or FACES
    w = np.array([len(f["ts"]) for f in F], float); f = F[int(rng.choice(len(F), p=w / w.sum()))]
    t = float(rng.choice(f["ts"])) + float(rng.uniform(-0.05, 0.05)); L = f["L"]
    q = (f["a"][0] + (f["b"][0] - f["a"][0]) * t / L + f["n"][0] * 0.35, f["a"][1] + (f["b"][1] - f["a"][1]) * t / L + f["n"][1] * 0.35)
    return f["zone"], q, f["heading"]

def face_slide(q, heading, rng, d):
    """A point displaced by d along the face that q stands in front of (small repositioning while picking)."""
    u = np.array([-math.sin(heading), math.cos(heading)]); p = np.array(q) + u * d
    return tuple(p) if free_point(p, 0.33) else tuple(q)

# ------------------------------------------------------------------------------------------------------- roadmap
def build_graph(spacing=1.0, clearance=0.55):
    """Roadmap of free nodes (lattice with clearance for the robot) and line-of-sight edges between neighbours."""
    nodes = []
    for x in np.arange(X0 + 0.5, X1 - 0.4, spacing):
        for y in np.arange(Y0 + 0.5, Y1 - 0.4, spacing):
            i, j = int((x - X0) / RES_G), int((y - Y0) / RES_G)
            if free_point((x, y), clearance) and MAIN[i, j]:
                nodes.append((x, y))
    V = np.array(nodes); names = [f"N{k}" for k in range(len(V))]; adj = [[] for _ in V]
    for a in range(len(V)):
        for b in range(a + 1, len(V)):
            d = np.linalg.norm(V[a] - V[b])
            if d < spacing * 1.5 and all(free_point(V[a] + (V[b] - V[a]) * s, 0.35) for s in np.linspace(0, 1, 6)):
                adj[a].append(b); adj[b].append(a)
    return V, names, adj

def los(a, b, clearance=0.05):
    a = np.asarray(a, float); b = np.asarray(b, float); n = max(2, int(np.linalg.norm(b - a) / 0.05))
    return all(free_point(a + (b - a) * s, clearance) for s in np.linspace(0, 1, n))
