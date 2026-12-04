"""Occupancy grid of the static environment at the height of the laser scanner, built from the recorded scans of the
dataset sessions after removing every point within 0.5 m of a person (ground truth) -- equivalent to a mapping run in
the empty hall. It contains the parts of the racks, fixtures and walls that the idealised rectangles of layout.py do
not describe (uprights, base plates, low items), which would otherwise be detected as legs.

    python build_static_map.py    ->  data/static_map.npz (origin, resolution, occupancy, hit counts)
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import glob, numpy as np, pandas as pd
import perception as PC, layout as L

SESS = _PF + "/dataset/sessions"; OUT = _PF + "/data/static_map.npz"
RES = 0.05; X0, Y0 = L.X0 - 0.5, L.Y0 - 0.5; NX = int((L.X1 - L.X0 + 1.0) / RES); NY = int((L.Y1 - L.Y0 + 1.0) / RES)

def main():
    hits = np.zeros((NX, NY), np.int32); sess = np.zeros((NX, NY), np.int16)
    for sdir in sorted(glob.glob(f"{SESS}/S*_seed*")):
        Z = np.load(f"{sdir}/laser_scans.npz"); ts = Z["t"]; R = Z["ranges"].astype(float)
        amin, ainc = float(Z["angle_min"]), float(Z["angle_increment"])
        RS = pd.read_csv(f"{sdir}/robot_state.csv"); RS["t"] = RS.t.round(2); RS = RS.drop_duplicates("t").set_index("t")
        GT = pd.read_csv(f"{sdir}/people_ground_truth.csv"); gt = {round(t, 2): g for t, g in GT.groupby("t")}
        h = np.zeros((NX, NY), np.int32)
        for k, t in enumerate(ts):
            t = round(float(t), 2)
            if t not in RS.index or t not in gt:
                continue
            r = RS.loc[t]; P = PC.scan_points(R[k], amin, ainc)
            if not len(P):
                continue
            W = PC.to_world(P, np.array([r.x, r.y, r.yaw]))            # true pose: the map is built once, offline
            g = gt[t]; g = g[g.left_hall == 0]
            if len(g):
                d = np.min(np.hypot(W[:, :1] - g.x.values[None], W[:, 1:] - g.y.values[None]), axis=1)
                W = W[d > 0.5]
            ix = ((W[:, 0] - X0) / RES).astype(int); iy = ((W[:, 1] - Y0) / RES).astype(int)
            ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
            np.add.at(h, (ix[ok], iy[ok]), 1)
        hits += h; sess += (h >= 3).astype(np.int16)
    occ = (sess >= 3) & (hits >= 20)
    np.savez_compressed(OUT, x0=X0, y0=Y0, res=RES, occ=occ, hits=hits, sessions=sess)
    print("occupied cells", int(occ.sum()), "->", OUT)

if __name__ == "__main__":
    main()
