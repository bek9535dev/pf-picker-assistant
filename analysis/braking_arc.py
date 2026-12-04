"""Deviation of the actual braking path from the straight braking path assumed by the stop check (C3) of Algorithm 1.
The base brakes with the deceleration dec and reduces its turn rate with the angular acceleration alpha (nav.Params),
after the reaction time t_r during which (v, w) are kept. For every speed and turn rate in the command limits the
maximum lateral distance between the arc and the straight path along the initial heading is computed, for the same
travelled distance. -> results_v2/braking_arc.csv (max lateral deviation per speed)"""
import sys, os, math, numpy as np, pandas as pd
ROOT = os.environ.get("PF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "v2"))
DEC, ALPHA, WMAX, VMAX, TR, DT = 1.4, 3.0, 1.6, 1.3, 0.15, 0.001        # nav.Params: dec, alpha, w_max, v_max; TAU_B
rows = []
for v0 in np.arange(0.1, VMAX + 1e-9, 0.1):
    worst = (0.0, 0.0)
    for w0 in np.linspace(0, WMAX, 33):
        x = y = th = 0.0; v, w, t, s = v0, w0, 0.0, 0.0; dev = 0.0
        while v > 1e-4:
            if t >= TR:
                v = max(0.0, v - DEC * DT); w = max(0.0, w - ALPHA * DT)
            th += w * DT; x += v * math.cos(th) * DT; y += v * math.sin(th) * DT; t += DT
            dev = max(dev, abs(y))                                     # straight path: the x axis
        worst = max(worst, (dev, w0))
    rows.append(dict(v=round(v0, 1), d_stop=round(v0 * TR + v0 ** 2 / (2 * DEC), 3), max_lateral_dev=round(worst[0], 3), at_w=round(worst[1], 2)))
D = pd.DataFrame(rows); print(D.to_string(index=False))
D.to_csv(os.path.join(ROOT, "results_v2", "braking_arc.csv"), index=False)
