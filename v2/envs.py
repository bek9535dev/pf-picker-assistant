"""The three v2 environments inside the 20.5 x 13.8 m hall shell (AWS RoboMaker small warehouse walls and floor).

  E1  rack aisles     four double-sided pallet-rack rows (3.92 x 0.88 x 2.61 m bays) forming five 2.0-2.1 m picking
                      aisles with front and back cross-aisles; dispatch desk, packing bench, roll cages, pallet loads.
  E2  multi-room      three rooms connected by doors: a storage room with light-duty shelving (four double rows,
                      1.8 m aisles), a pallet-storage room with floor-stacked pallet loads and a packing room with
                      benches, roll cages and the dispatch; doors of 1.2-1.4 m are the bottlenecks.
  E3  bulk / mixed    open hall with structural columns, block-stacked pallet loads (single and double height),
                      gondola shelving rows oriented across the hall, a staging area with roll cages and carts.

Every environment returns the static SDF, the footprint rectangles of all equipment, the robot start pose, the
enrolment point (1.4 m in front of the robot), the dispatch point, signs and the zone function used to order pick
stops. Equipment contents (boxes, totes) are generated with a fixed seed, so a given environment is identical in all
episodes (its occupancy grid is mapped once)."""
import math, numpy as np
import props as P

X0, X1, Y0, Y1 = -10.25, 10.25, -6.88, 6.88

def _shell():
    """Hall walls and floor (the AWS floor slab is 0.124 m thick: it is lowered so that its top is at z = 0)."""
    walls = [((X0 - 0.4, X1 + 0.4, Y0 - 0.4, Y0), "wall"), ((X0 - 0.4, X1 + 0.4, Y1, Y1 + 0.4), "wall"),
             ((X0 - 0.4, X0, Y0, Y1), "wall"), ((X1, X1 + 0.4, Y0, Y1), "wall")]
    s = ("<model name='floor'><static>true</static><pose>0 0 -0.1243 0 0 1.5708</pose><link name='l'><collision name='c'><geometry><mesh><uri>"
         "model://aws_robomaker_warehouse_GroundB_01/meshes/aws_robomaker_warehouse_GroundB_01_collision.DAE</uri></mesh></geometry></collision>"
         "<visual name='v'><geometry><mesh><uri>model://ground_clean/meshes/ground_clean_visual.DAE</uri></mesh></geometry></visual></link></model>\n"
         "<model name='walls'><static>true</static><pose>0 0 0 0 0 1.5708</pose><link name='l'><collision name='c'><geometry><mesh><uri>"
         "model://aws_robomaker_warehouse_WallB_01/meshes/aws_robomaker_warehouse_WallB_01_collision.DAE</uri></mesh></geometry></collision>"
         "<visual name='v'><geometry><mesh><uri>model://aws_robomaker_warehouse_WallB_01/meshes/aws_robomaker_warehouse_WallB_01_visual.DAE</uri></mesh></geometry></visual></link></model>\n")
    return s, walls

def _sign(name, uri, x, y, z, yaw):
    return (f"<model name='{name}'><static>true</static><pose>{x} {y} {z} 0 0 {yaw}</pose><link name='l'><visual name='v'><geometry><mesh>"
            f"<uri>{uri}</uri></mesh></geometry></visual></link></model>\n")

def _lights(pts, level=0.30):
    return "".join(f"<light type='point' name='ceiling_light_{i}'><cast_shadows>false</cast_shadows><pose>{x} {y} 6.5 0 0 0</pose><diffuse>{level} {level} {level - 0.02} 1</diffuse>"
                   f"<specular>0.05 0.05 0.05 1</specular><attenuation><range>20</range><constant>0.6</constant><linear>0.02</linear><quadratic>0.002</quadratic></attenuation></light>\n"
                   for i, (x, y) in enumerate(pts))

class Env:
    def __init__(self, name):
        self.name = name; self.sdf = ""; self.rects = []; self.meta = {}
    def add(self, out):
        s, r = out; self.sdf += s; self.rects += r

# ----------------------------------------------------------------------------------------------------------- E1
def E1():
    e = Env("E1"); rng = np.random.default_rng(11); s, w = _shell(); e.sdf += s; e.rects += w
    RACK_L, RACK_D = 3.92, 0.88; RACK_CX = [-5.88, -1.96, 1.96, 5.88]; ROW_Y = [-4.35, -1.45, 1.45, 4.35]
    k = 0
    for r, y in enumerate(ROW_Y):
        for c, x in enumerate(RACK_CX):
            kind = "aws_robomaker_warehouse_ShelfD_01" if (r + c) % 2 == 0 else "aws_robomaker_warehouse_ShelfE_01"
            sd, rr = P.aws_prop(f"shelf_{k}", kind, x, y, 0.0, (RACK_L / 2, RACK_D / 2)); e.sdf += sd
            e.rects += [(rr[0][0], "shelf")]; k += 1
    # front cross-aisle (x -10.25 .. -7.84): dispatch desk, packing bench, roll cages, a picking cart
    e.add(P.aws_prop("desk", "aws_robomaker_warehouse_DeskC_01", -9.8, -3.6, 0.0, (0.441, 0.778)))
    e.add(P.packing_table("pack_bench", -8.75, -6.43, 0.0, rng, L=1.6, D=0.8))
    for i, y in enumerate((6.35, 5.5)):
        e.add(P.roll_cage(f"cage_f{i}", -9.82, y, math.pi / 2, rng))
    e.add(P.picking_cart("cart_f0", -9.85, 3.9, math.pi / 2, rng))
    # back cross-aisle (x 7.84 .. 10.25): pallet loads, empty pallets, pallet jack, trash bin, bucket
    e.add(P.pallet_load("load_b0", 9.8, -6.1, math.pi / 2, rng, layers=4)); e.add(P.pallet_load("load_b1", 9.8, 6.1, math.pi / 2, rng, layers=3))
    e.add(P.empty_pallets("empty_b0", 9.8, -1.5, math.pi / 2, 6))
    e.add(P.aws_prop("pallet_jack", "aws_robomaker_warehouse_PalletJackB_01", 9.6, 3.2, 0.0, (0.64, 0.28)))
    e.add(P.aws_prop("trash", "aws_robomaker_warehouse_TrashCanC_01", 9.8, -3.6, math.pi / 2, (0.72, 0.45)))
    e.add(P.aws_prop("bucket", "aws_robomaker_warehouse_Bucket_01", 9.75, 0.8, 0.0, (0.47, 0.61)))
    for i, y in enumerate(ROW_Y):                                              # yellow floor lines along the rows
        for sg in (-1, 1):
            e.sdf += P.floor_line(f"fl_{i}_{sg + 1}", RACK_CX[0] - RACK_L / 2 - 0.15, y + sg * (RACK_D / 2 + 0.10), RACK_CX[-1] + RACK_L / 2 + 0.15, y + sg * (RACK_D / 2 + 0.10))[0]
    AISLE_Y = [(Y0 + ROW_Y[0] - RACK_D / 2) / 2, -2.9, 0.0, 2.9, (Y1 + ROW_Y[-1] + RACK_D / 2) / 2]
    for a, y in enumerate(AISLE_Y):
        e.sdf += _sign(f"aisle_sign_f{a}", f"model://signs/meshes/aisle_{a}.dae", -8.14, y, 2.95, 0.0)
        e.sdf += _sign(f"aisle_sign_b{a}", f"model://signs/meshes/aisle_{a}.dae", 8.14, y, 2.95, math.pi)
    for nm, x, y, yaw in [("dispatch", X0 + 0.06, -5.0, math.pi), ("safety", X0 + 0.06, 3.0, math.pi), ("speed", X1 - 0.06, -1.5, 0.0), ("zone_b", X1 - 0.06, 1.5, 0.0)]:
        e.sdf += _sign(f"poster_{nm}", f"model://signs/meshes/{nm}.dae", x, y, 2.3, yaw)
    e.sdf += P.floor_zone("dispatch_zone", -9.75, -8.65, -6.0, -4.9, (0.1, 0.65, 0.25))[0]
    e.sdf += P.floor_zone("parking_zone", -9.65, -8.75, 0.75, 1.65, (0.15, 0.35, 0.85))[0]
    e.sdf += _lights([(-6, -3), (-6, 3), (6, -3), (6, 3), (0, 0)])
    e.robot0 = (-9.2, 1.2, -math.pi / 2); e.dispatch = (-9.2, -5.45)
    e.keep_out = [(-9.2, -5.45, 1.0)]
    e.pick_kinds = ("shelf",)
    e.zone = lambda p: int(np.argmin([abs(p[1] - y) for y in AISLE_Y]))       # picking aisle index
    e.zone_order = lambda z, p: (z, p[0] if z % 2 == 0 else -p[0])           # serpentine route through the aisles
    return e

# ----------------------------------------------------------------------------------------------------------- E2
def E2():
    e = Env("E2"); rng = np.random.default_rng(22); s, w = _shell(); e.sdf += s; e.rects += w
    WX = 0.5                                            # partition between room A (west) and rooms B/C (east)
    # room A: four double rows of light-duty shelving (units 1.85 x 0.6 m, back to back), 1.79 m aisles
    ROW_Y = [-4.49, -1.50, 1.49, 4.48]; UX = [-7.675, -5.825, -3.975, -2.125]
    for r, y in enumerate(ROW_Y):
        for c, x in enumerate(UX):
            for sg in (-1, 1):
                post = [P.ORANGE, P.BLUE][(r + c) % 2]; beam = [P.BLUE, P.ORANGE][(r + c) % 2]
                e.add(P.shelf_unit(f"unit_{r}_{c}_{sg + 1}", x, y + sg * 0.3, 0.0 if sg > 0 else math.pi, rng, L=1.85, D=0.6, H=2.2, levels=5, post=post, beam=beam))
    e.add(P.wall("wall_ab", WX, Y0, WX, Y1, doors=[(-3.6 - Y0, -2.4 - Y0), (2.4 - Y0, 3.6 - Y0)]))   # doors at y -3.0 and 3.0
    e.add(P.wall("wall_bc", WX + 0.075, 0.0, X1, 0.0, doors=[(5.0 - WX - 0.075, 6.4 - WX - 0.075)]))
    # room B (north-east): packing benches, dispatch, roll cages, picking carts, a column
    e.add(P.packing_table("bench_0", 4.3, 6.4, 0.0, rng)); e.add(P.packing_table("bench_1", 6.6, 6.4, 0.0, rng))
    e.add(P.packing_table("bench_2", 9.8, 4.4, math.pi / 2, rng))
    for i, x in enumerate((7.6, 8.5, 9.4)):
        e.add(P.roll_cage(f"cage_b{i}", x, 0.55, 0.0, rng))
    e.add(P.picking_cart("cart_b0", 1.4, 6.2, 0.0, rng)); e.add(P.picking_cart("cart_b1", 1.4, 5.3, 0.0, rng))
    e.add(P.column("column_b", 5.6, 3.6))
    e.add(P.pallet_load("load_b", 9.6, 2.2, math.pi / 2, rng, layers=3))
    # room C (south-east): floor-stacked pallet loads along the south wall and a central double block
    for i, x in enumerate((1.6, 2.9, 4.2, 5.5, 6.8, 8.1, 9.4)):
        e.add(P.pallet_load(f"load_c{i}", x, -6.3, 0.0, rng, layers=int(rng.integers(2, 5))))
    for i, x in enumerate((3.6, 4.9, 6.2, 7.5)):
        for j, y in enumerate((-3.4, -2.6)):
            e.add(P.pallet_load(f"load_m{i}_{j}", x, y, 0.0, rng, layers=int(rng.integers(2, 5))))
    e.add(P.empty_pallets("empty_c", 9.6, -1.0, math.pi / 2, 5))
    e.add(P.aws_prop("pallet_jack", "aws_robomaker_warehouse_PalletJackB_01", 9.6, -3.6, math.pi / 2, (0.64, 0.28)))
    for nm, x, y, yaw in [("dispatch", X1 - 0.06, 2.0, 0.0), ("safety", X0 + 0.06, 3.0, math.pi), ("speed", X1 - 0.06, -3.5, 0.0), ("zone_b", WX + 0.09, 5.0, 0.0)]:
        e.sdf += _sign(f"poster_{nm}", f"model://signs/meshes/{nm}.dae", x, y, 2.3, yaw)
    for a, y in enumerate([-5.985, -2.995, 0.0, 2.985, 5.98]):
        e.sdf += _sign(f"aisle_sign_{a}", f"model://signs/meshes/aisle_{a}.dae", -8.9, y, 2.75, 0.0)
    e.sdf += P.floor_patch("floor_b", WX + 0.08, X1, 0.08, Y1, (0.45, 0.52, 0.48))[0]
    e.sdf += P.floor_patch("floor_c", WX + 0.08, X1, Y0, -0.08, (0.50, 0.50, 0.47))[0]
    e.sdf += P.floor_zone("dispatch_zone", 7.4, 8.6, 1.4, 2.6, (0.1, 0.65, 0.25))[0]
    e.sdf += P.floor_zone("parking_zone", 3.15, 4.05, 2.55, 3.45, (0.15, 0.35, 0.85))[0]
    e.sdf += P.floor_line("walk_b", WX + 0.2, 4.9, 3.0, 4.9, 0.06, (0.95, 0.95, 0.95), dashed=True)[0]
    e.sdf += _lights([(-7, -3.5), (-7, 3.5), (-2, -3.5), (-2, 3.5), (5.5, 3.5), (5.5, -3.5), (9, 3.5), (9, -3.5)], 0.27)
    e.robot0 = (3.6, 3.0, math.pi); e.dispatch = (8.0, 2.0)
    e.keep_out = [(8.0, 2.0, 1.0), (WX, -3.0, 0.9), (WX, 3.0, 0.9), (5.7, 0.0, 0.9)]          # dispatch and doorways
    e.pick_kinds = ("shelf", "pallet_load")
    e.zone = lambda p: (0 if p[0] < WX else (1 if p[1] < 0 else 2))
    e.zone_order = lambda z, p: (z, p[1], p[0])
    return e

# ----------------------------------------------------------------------------------------------------------- E3
def E3():
    e = Env("E3"); rng = np.random.default_rng(33); s, w = _shell(); e.sdf += s; e.rects += w
    for i, (x, y) in enumerate([(-3.6, -1.0), (1.6, -1.0), (4.9, -1.0), (8.0, -1.0), (-3.6, 4.4), (1.6, 4.4)]):
        e.add(P.column(f"column_{i}", x, y))
    # west: block-stacked pallet loads (two block columns with a 1.85 m lane), some double height, unwrapped ones
    for bi, x in enumerate((-9.45, -6.4)):
        for j, y in enumerate((-5.9, -4.65, 2.6, 3.85, 5.1)):
            e.add(P.pallet_load(f"blk_{bi}_{j}", x, y, 0.0, rng, layers=int(rng.integers(3, 6)), wrap=rng.random() < 0.7))
    for j, y in enumerate((-3.0, -1.75)):
        e.add(P.pallet_load(f"blk_w_{j}", -9.45, y, 0.0, rng, layers=int(rng.integers(2, 5))))
    e.add(P.barrier("barrier_0", -4.6, 1.2, -4.6, 5.6))
    # centre: staging lanes with roll cages, carts and waiting pallet loads
    for i, (x, y) in enumerate([(-3.2, 2.3), (-2.3, 2.3), (-1.4, 2.3)]):
        e.add(P.roll_cage(f"cage_s{i}", x, y, 0.0, rng, fill=float(rng.uniform(0.3, 0.9))))
    e.add(P.picking_cart("cart_s0", 0.2, 2.4, 0.0, rng)); e.add(P.picking_cart("cart_s1", -3.0, -4.4, math.pi / 2, rng))
    for i, (x, y) in enumerate([(-1.8, -4.4), (-0.6, -4.4)]):
        e.add(P.pallet_load(f"stage_{i}", x, y, math.pi / 2, rng, layers=2, wrap=False))
    e.sdf += P.floor_zone("stage_zone", -3.8, -0.8, 1.7, 2.9, (0.95, 0.78, 0.05))[0]
    e.sdf += P.floor_zone("stage_zone2", -2.6, 0.2, -5.2, -3.6, (0.95, 0.78, 0.05))[0]
    # east: gondola shelving rows oriented along y (units 1.85 x 0.6 m, two-sided), aisles 1.8 and 2.0 m,
    # accessed from the central walkway
    for r, x in enumerate((3.4, 6.4, 9.6)):
        for c, y in enumerate((-5.3, -3.45, 1.5, 3.35, 5.2)):
            for sg in ((-1, 1) if r < 2 else (-1,)):
                e.add(P.shelf_unit(f"gond_{r}_{c}_{sg + 1}", x + sg * 0.3, y, math.pi / 2 if sg > 0 else -math.pi / 2, rng, L=1.85, D=0.6, H=1.7,
                                   levels=4, post=(0.85, 0.85, 0.85), beam=(0.20, 0.45, 0.30)))
    e.add(P.packing_table("bench_0", 1.0, 6.4, 0.0, rng))
    e.add(P.aws_prop("desk", "aws_robomaker_warehouse_DeskC_01", -3.4, 6.35, math.pi / 2, (0.441, 0.778)))
    e.add(P.aws_prop("pallet_jack", "aws_robomaker_warehouse_PalletJackB_01", -4.0, -6.3, 0.0, (0.64, 0.28)))
    e.add(P.aws_prop("trash", "aws_robomaker_warehouse_TrashCanC_01", -0.9, 6.4, 0.0, (0.72, 0.45)))
    e.sdf += P.floor_patch("walkway", -10.2, 10.2, -0.35, 0.35, (0.30, 0.45, 0.35))[0]
    e.sdf += P.floor_line("walk_l", -10.2, -0.4, 10.2, -0.4, 0.06, (0.95, 0.95, 0.95))[0] + P.floor_line("walk_r", -10.2, 0.4, 10.2, 0.4, 0.06, (0.95, 0.95, 0.95))[0]
    for nm, x, y, yaw in [("dispatch", 0.8, Y0 + 0.06, math.pi / 2), ("safety", X0 + 0.06, 0.5, math.pi), ("speed", X1 - 0.06, -0.5, 0.0), ("zone_b", -5.0, Y1 - 0.06, -math.pi / 2)]:
        e.sdf += _sign(f"poster_{nm}", f"model://signs/meshes/{nm}.dae", x, y, 2.3, yaw)
    e.sdf += P.floor_zone("dispatch_zone", 0.2, 1.4, -6.5, -5.3, (0.1, 0.65, 0.25))[0]
    e.sdf += P.floor_zone("parking_zone", -1.45, -0.55, -2.55, -1.65, (0.15, 0.35, 0.85))[0]
    e.sdf += _lights([(-7, -3.5), (-7, 3.5), (0, -3.5), (0, 3.5), (7, -3.5), (7, 3.5)], 0.32)
    e.robot0 = (-1.0, -2.1, math.pi / 2); e.dispatch = (0.8, -5.9)
    e.keep_out = [(0.8, -5.9, 1.0)]
    e.pick_kinds = ("shelf", "pallet_load")
    e.zone = lambda p: (0 if p[0] < -4.6 else (2 if p[0] > 2.6 else 1))
    e.zone_order = lambda z, p: (z, round(p[0] / 1.5), p[1] if int(round(p[0] / 1.5)) % 2 else -p[1])
    return e

ENVS = {"E1": E1, "E2": E2, "E3": E3}
