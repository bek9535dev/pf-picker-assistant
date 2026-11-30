"""Static warehouse equipment for the v2 environments.

Every builder returns (sdf, rects): the SDF of a static model (detailed visuals; simplified collisions that the 2D
laser scanner sees at its scan height of 0.225 m and that stop the robot) and the axis-aligned footprint rectangles
[((x0, x1, y0, y1), kind)] used by the people model, the global planner and the scenario generator.
Models: AWS RoboMaker small-warehouse (MIT-0) and OSRF gazebo_models cardboard_box / euro_pallet (CC BY 3.0); all other
equipment is built from primitives here (light-duty shelving, roll cages, picking carts, packing tables, wrapped pallet
loads, partition walls with door openings, columns, safety barriers, totes, floor markings)."""
import math, numpy as np

BOX_MESH = "model://cardboard_box/meshes/cardboard_box.dae"; BOX_UNIT = 0.397          # mesh is a 0.397 m cube
PALLET_MESH = "model://euro_pallet/meshes/pallet.dae"                                # 0.795 x 1.2 x 0.144 m (scale 0.1)
STEEL = (0.45, 0.47, 0.50); BLUE = (0.10, 0.25, 0.60); ORANGE = (0.90, 0.40, 0.05); YELLOW = (0.95, 0.78, 0.05)

def _mat(rgb, a=1.0):
    return (f"<material><ambient>{rgb[0]*0.8:.3f} {rgb[1]*0.8:.3f} {rgb[2]*0.8:.3f} {a}</ambient>"
            f"<diffuse>{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} {a}</diffuse><specular>0.05 0.05 0.05 1</specular></material>")

class Model:
    """Collects visuals and collisions in the model frame (x, y, yaw) and the world footprint rectangles."""
    def __init__(self, name, x, y, yaw=0.0):
        self.name, self.x, self.y, self.yaw = name, x, y, yaw; self.v = []; self.c = []; self.k = 0; self.rects = []
    def box(self, x, y, z, sx, sy, sz, rgb, collide=False, a=1.0, yaw=0.0):
        self.k += 1; p = f"<pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>"; g = f"<geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>"
        self.v.append(f"<visual name='v{self.k}'>{p}{g}{_mat(rgb, a)}{'<transparency>%.2f</transparency>' % (1 - a) if a < 1 else ''}</visual>")
        if collide:
            self.c.append(f"<collision name='c{self.k}'>{p}{g}</collision>")
    def cyl(self, x, y, z, r, h, rgb, collide=False):
        self.k += 1; p = f"<pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>"; g = f"<geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>"
        self.v.append(f"<visual name='v{self.k}'>{p}{g}{_mat(rgb)}</visual>")
        if collide:
            self.c.append(f"<collision name='c{self.k}'>{p}{g}</collision>")
    def mesh(self, uri, x, y, z, yaw=0.0, scale=(1, 1, 1)):
        self.k += 1
        self.v.append(f"<visual name='v{self.k}'><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose><geometry><mesh><uri>{uri}</uri>"
                      f"<scale>{scale[0]:.4f} {scale[1]:.4f} {scale[2]:.4f}</scale></mesh></geometry></visual>")
    def collide_box(self, x, y, z, sx, sy, sz):
        self.k += 1
        self.c.append(f"<collision name='c{self.k}'><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose><geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry></collision>")
    def footprint(self, lx, ly, kind, cx=0.0, cy=0.0):
        """Footprint rectangle (local half-size lx, ly around local cx, cy) -> world axis-aligned rectangle."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        pts = [(cx + a * lx, cy + b * ly) for a in (-1, 1) for b in (-1, 1)]
        W = [(self.x + c * px - s * py, self.y + s * px + c * py) for px, py in pts]
        xs, ys = [w[0] for w in W], [w[1] for w in W]
        self.rects.append(((min(xs), max(xs), min(ys), max(ys)), kind))
    def sdf(self):
        return (f"<model name='{self.name}'><static>true</static><pose>{self.x:.4f} {self.y:.4f} 0 0 0 {self.yaw:.4f}</pose><link name='l'>"
                + "".join(self.c) + "".join(self.v) + "</link></model>\n")
    def out(self):
        return self.sdf(), self.rects

def cardboard(m, x, y, z, sx, sy, sz, yaw=0.0):
    """Textured cardboard box (bottom at z)."""
    m.mesh(BOX_MESH, x, y, z, yaw, (sx / BOX_UNIT, sy / BOX_UNIT, sz / BOX_UNIT))

def _fill_level(m, rng, x0, x1, y0, y1, z, hmax, p_empty=0.15, totes=0.3):
    """Boxes and totes standing on one shelf level between x0..x1 (local), depth y0..y1, up to height hmax."""
    x = x0 + 0.02
    while x < x1 - 0.2:
        w = float(rng.uniform(0.25, 0.6)); w = min(w, x1 - x - 0.02)
        if w < 0.2:
            break
        if rng.random() > p_empty:
            d = float(min(y1 - y0 - 0.04, rng.uniform(0.3, 0.6))); h = float(min(hmax - 0.03, rng.uniform(0.18, 0.45)))
            yc = 0.5 * (y0 + y1) + float(rng.uniform(-0.03, 0.03))
            if rng.random() < totes:                                   # plastic tote (open box) with a coloured body
                col = [(0.10, 0.30, 0.65), (0.75, 0.12, 0.10), (0.15, 0.50, 0.20), (0.55, 0.55, 0.58), (0.85, 0.65, 0.05)][int(rng.integers(5))]
                h = min(h, 0.3); m.box(x + w / 2, yc, z + 0.01, w, d, 0.02, col)
                for (ox, oy, sx, sy) in ((0, -d / 2 + 0.01, w, 0.02), (0, d / 2 - 0.01, w, 0.02), (-w / 2 + 0.01, 0, 0.02, d), (w / 2 - 0.01, 0, 0.02, d)):
                    m.box(x + w / 2 + ox, yc + oy, z + h / 2, sx, sy, h, col)
            else:
                cardboard(m, x + w / 2, yc, z, w, d, h, float(rng.uniform(-0.05, 0.05)))
        x += w + float(rng.uniform(0.02, 0.08))

def shelf_unit(name, x, y, yaw, rng, L=2.0, D=0.6, H=2.0, levels=4, post=ORANGE, beam=BLUE):
    """Pallet-rack style light-duty shelving unit (length L along local x, depth D) with goods on every level."""
    m = Model(name, x, y, yaw); nb = max(1, int(round(L / 1.0)))
    xs = np.linspace(-L / 2, L / 2, nb + 1)
    for px in xs:
        for py in (-D / 2 + 0.03, D / 2 - 0.03):
            m.box(px, py, H / 2, 0.06, 0.06, H, post, collide=True)
        m.box(px, 0, 0.15, 0.04, D - 0.06, 0.03, post); m.box(px, 0, H * 0.55, 0.04, D - 0.06, 0.03, post)   # side bracing
    zl = np.linspace(0.12, H - 0.25, levels)
    for i, z in enumerate(zl):
        for py in (-D / 2 + 0.03, D / 2 - 0.03):
            m.box(0, py, z, L, 0.05, 0.08, beam)
        m.box(0, 0, z + 0.045, L - 0.04, D - 0.04, 0.018, (0.62, 0.62, 0.60))           # deck
        top = (zl[i + 1] - z - 0.1) if i + 1 < levels else 0.5
        for k in range(nb):
            _fill_level(m, rng, xs[k] + 0.04, xs[k + 1] - 0.04, -D / 2 + 0.05, D / 2 - 0.05, z + 0.055, top)
    m.collide_box(0, 0, 0.18, L, D - 0.1, 0.36)                     # goods on the lowest level (from the floor)
    m.footprint(L / 2, D / 2, "shelf")
    return m.out()

def pallet_load(name, x, y, yaw, rng, layers=3, wrap=True, box=None, missing=0.1):
    """Euro pallet (0.8 x 1.2 m, along local x = 1.2 m) loaded with cardboard boxes, optionally stretch-wrapped."""
    m = Model(name, x, y, yaw)
    m.mesh(PALLET_MESH, 0.6, 0.3975, 0.0, math.pi / 2, (0.1, 0.1, 0.1))
    bx, by, bz = box or [(0.4, 0.3975, 0.3), (0.6, 0.4, 0.25), (0.3, 0.265, 0.25), (0.4, 0.265, 0.35)][int(rng.integers(4))]
    nx, ny = int(1.2 // bx), int(0.795 // by); top = 0.144
    for l in range(layers):
        for i in range(nx):
            for j in range(ny):
                if l == layers - 1 and rng.random() < missing:
                    continue
                cardboard(m, -0.6 + bx * (i + 0.5), -0.3975 + by * (j + 0.5), top + l * bz, bx - 0.006, by - 0.006, bz - 0.004)
    h = top + layers * bz
    if wrap:
        m.box(0, 0, 0.144 + layers * bz * 0.47, 1.21, 0.805, layers * bz * 0.94, (0.92, 0.93, 0.95), a=0.35)
    m.collide_box(0, 0, h / 2, 1.2, 0.8, h)
    m.footprint(0.6, 0.4, "pallet_load")
    return m.out()

def empty_pallets(name, x, y, yaw, n=5):
    m = Model(name, x, y, yaw)
    for k in range(n):
        m.mesh(PALLET_MESH, 0.6, 0.3975, 0.144 * k, math.pi / 2, (0.1, 0.1, 0.1))
    m.collide_box(0, 0, 0.072 * n, 1.2, 0.8, 0.144 * n); m.footprint(0.6, 0.4, "pallet_stack")
    return m.out()

def roll_cage(name, x, y, yaw, rng, fill=0.6):
    """Roll container 0.8 x 0.72 x 1.75 m (wire mesh on three sides, castors), partly filled with boxes."""
    m = Model(name, x, y, yaw); L, D, H = 0.8, 0.72, 1.75; z0 = 0.17
    m.box(0, 0, z0, L, D, 0.03, (0.35, 0.36, 0.38))
    for px in (-L / 2 + 0.02, L / 2 - 0.02):
        for py in (-D / 2 + 0.02, D / 2 - 0.02):
            m.cyl(px, py, 0.07, 0.05, 0.12, (0.1, 0.1, 0.1), collide=True)              # castors (seen by the laser)
            m.box(px, py, z0 + H / 2, 0.025, 0.025, H, STEEL); m.collide_box(px, py, (z0 + H) / 2, 0.025, 0.025, z0 + H)
    for side, (sx, sy, ox, oy) in enumerate([(L, 0.01, 0, -D / 2), (L, 0.01, 0, D / 2), (0.01, D, -L / 2, 0)]):
        n = 9 if sx > 0.1 else 8
        for k in range(1, n):
            f = k / n
            if sx > 0.1:
                m.box(-L / 2 + f * L, oy, z0 + H / 2, 0.008, 0.008, H, STEEL)
            else:
                m.box(ox, -D / 2 + f * D, z0 + H / 2, 0.008, 0.008, H, STEEL)
        for zz in np.linspace(z0 + 0.2, z0 + H - 0.05, 6):
            m.box(ox, oy, zz, max(sx, 0.008), max(sy, 0.008), 0.008, STEEL)
    z = z0 + 0.02
    while z < z0 + H * fill:
        h = float(rng.uniform(0.2, 0.35)); cardboard(m, float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.08, 0.08)), z, 0.6, 0.5, h, float(rng.uniform(-0.1, 0.1)))
        z += h
    m.footprint(L / 2, D / 2, "cart")
    return m.out()

def picking_cart(name, x, y, yaw, rng):
    """Two-level picking cart 1.0 x 0.55 m with a push handle and totes (low deck below the scan plane: the laser
    sees four castor legs, similar to a person's legs)."""
    m = Model(name, x, y, yaw); L, D = 1.0, 0.55
    for px in (-L / 2 + 0.04, L / 2 - 0.04):
        for py in (-D / 2 + 0.04, D / 2 - 0.04):
            m.cyl(px, py, 0.06, 0.045, 0.12, (0.1, 0.1, 0.1)); m.box(px, py, 0.5, 0.03, 0.03, 0.8, STEEL); m.collide_box(px, py, 0.45, 0.06, 0.06, 0.9)
    for z in (0.17, 0.75):
        m.box(0, 0, z, L, D, 0.03, (0.20, 0.35, 0.60))
    m.box(-L / 2 - 0.02, 0, 0.95, 0.03, D, 0.03, (0.15, 0.15, 0.15)); m.box(-L / 2 - 0.02, 0, 0.55, 0.03, 0.03, 0.8, STEEL)
    for z in (0.185, 0.765):
        _fill_level(m, rng, -L / 2 + 0.03, L / 2 - 0.03, -D / 2 + 0.03, D / 2 - 0.03, z, 0.45, p_empty=0.3, totes=0.7)
    m.footprint(L / 2 + 0.04, D / 2, "cart")
    return m.out()

def packing_table(name, x, y, yaw, rng, L=1.8, D=0.8):
    """Packing bench: worktop on four legs, monitor, tape dispenser, open boxes, a shelf with box blanks."""
    m = Model(name, x, y, yaw); H = 0.9
    for px in (-L / 2 + 0.05, L / 2 - 0.05):
        for py in (-D / 2 + 0.05, D / 2 - 0.05):
            m.box(px, py, H / 2, 0.05, 0.05, H, (0.25, 0.25, 0.27), collide=True)
    m.box(0, 0, H, L, D, 0.04, (0.72, 0.62, 0.45)); m.box(0, 0, 0.25, L - 0.1, D - 0.1, 0.02, (0.4, 0.4, 0.42))
    m.box(0.3, D / 2 - 0.12, H + 0.25, 0.5, 0.03, 0.3, (0.05, 0.05, 0.05)); m.box(0.3, D / 2 - 0.12, H + 0.05, 0.08, 0.08, 0.1, (0.1, 0.1, 0.1))
    m.box(-0.5, 0.0, H + 0.07, 0.2, 0.08, 0.1, (0.8, 0.1, 0.1))
    for k in range(int(rng.integers(1, 4))):
        cardboard(m, float(rng.uniform(-0.7, 0.0)), float(rng.uniform(-0.2, 0.1)), H + 0.02, 0.35, 0.3, 0.2, float(rng.uniform(-0.3, 0.3)))
    for k in range(int(rng.integers(2, 6))):
        cardboard(m, float(rng.uniform(-0.6, 0.6)), 0.0, 0.26 + 0.05 * k, 0.6, 0.45, 0.04)
    m.footprint(L / 2, D / 2, "table")
    return m.out()

def wall(name, x0, y0, x1, y1, doors=(), H=3.2, T=0.15, rgb=(0.86, 0.86, 0.82), stripe=(0.95, 0.78, 0.05)):
    """Partition wall from (x0, y0) to (x1, y1) (axis-aligned) with door openings [(s0, s1)] along its length, door
    frames and a yellow kick stripe."""
    horiz = abs(y1 - y0) < 1e-6; Lw = abs(x1 - x0) if horiz else abs(y1 - y0)
    m = Model(name, min(x0, x1) if horiz else x0, y0 if horiz else min(y0, y1), 0.0 if horiz else math.pi / 2)
    cuts = [0.0] + [v for d in sorted(doors) for v in d] + [Lw]
    for a, b in zip(cuts[0::2], cuts[1::2]):
        if b - a < 0.01:
            continue
        m.box((a + b) / 2, 0, H / 2, b - a, T, H, rgb, collide=True); m.box((a + b) / 2, 0, 0.15, b - a, T + 0.01, 0.3, stripe)
        m.footprint((b - a) / 2, T / 2, "wall", cx=(a + b) / 2)
    for (a, b) in doors:
        m.box((a + b) / 2, 0, 2.2 + (H - 2.2) / 2, b - a, T, H - 2.2, rgb)              # lintel
        for e in (a, b):
            m.box(e, 0, 1.1, 0.06, T + 0.04, 2.2, (0.35, 0.36, 0.40))
        m.box((a + b) / 2, 0, 0.002, b - a, T + 0.3, 0.004, (0.1, 0.1, 0.1))           # threshold strip
    return m.out()

def column(name, x, y, rgb=(0.75, 0.75, 0.73)):
    m = Model(name, x, y); m.box(0, 0, 3.0, 0.4, 0.4, 6.0, rgb, collide=True)
    for k in range(6):
        m.box(0, 0, 0.1 + k * 0.2, 0.44, 0.44, 0.1, YELLOW if k % 2 == 0 else (0.05, 0.05, 0.05))
    m.footprint(0.22, 0.22, "column")
    return m.out()

def barrier(name, x0, y0, x1, y1):
    """Yellow safety barrier (posts every 1.5 m and two rails); laser sees the posts."""
    m = Model(name, x0, y0, math.atan2(y1 - y0, x1 - x0)); Lb = math.hypot(x1 - x0, y1 - y0); n = max(1, int(Lb / 1.5))
    for k in range(n + 1):
        m.box(k * Lb / n, 0, 0.55, 0.08, 0.08, 1.1, YELLOW, collide=True)
    for z in (0.5, 1.0):
        m.box(Lb / 2, 0, z, Lb, 0.05, 0.08, YELLOW)
    m.footprint(Lb / 2 + 0.05, 0.06, "barrier", cx=Lb / 2)
    return m.out()

def aws_prop(name, kind, x, y, yaw, half):
    """AWS small-warehouse model with its local half extents (hx, hy) for the footprint."""
    m = Model(name, x, y, yaw)
    m.v.append(f"<visual name='v'><geometry><mesh><uri>model://{kind}/meshes/{kind}_visual.DAE</uri></mesh></geometry></visual>")
    m.c.append(f"<collision name='c'><geometry><mesh><uri>model://{kind}/meshes/{kind}_collision.DAE</uri></mesh></geometry></collision>")
    m.footprint(half[0], half[1], "fixture")
    return m.out()

def floor_line(name, x0, y0, x1, y1, w=0.08, rgb=YELLOW, dashed=False):
    m = Model(name, x0, y0, math.atan2(y1 - y0, x1 - x0)); Lb = math.hypot(x1 - x0, y1 - y0)
    if dashed:
        for k in range(int(Lb / 0.6)):
            m.box(k * 0.6 + 0.2, 0, 0.003, 0.4, w, 0.004, rgb)
    else:
        m.box(Lb / 2, 0, 0.003, Lb, w, 0.004, rgb)
    return m.sdf(), []

def floor_zone(name, x0, x1, y0, y1, rgb, w=0.08):
    s = ""
    for k, (a, b, c, d) in enumerate([(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]):
        s += floor_line(f"{name}_{k}", a, b, c, d, w, rgb)[0]
    return s, []

def floor_patch(name, x0, x1, y0, y1, rgb):
    """Coloured floor coating (painted zone), visual only."""
    m = Model(name, (x0 + x1) / 2, (y0 + y1) / 2); m.box(0, 0, 0.002, x1 - x0, y1 - y0, 0.003, rgb)
    return m.sdf(), []
