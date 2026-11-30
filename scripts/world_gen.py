"""Gazebo world generator: static warehouse (shelving, pallets, fixtures, aisle signs, floor markings, lights) and
the workers of an episode (animated actors with individual clothing and height, shin colliders for the laser scanner)."""
import math, layout as L, assets as AS

def mesh_model(name, uri, x, y, z=0.0, yaw=0.0, collide=True):
    col = f"<collision name='c'><geometry><mesh><uri>{uri.replace('_visual', '_collision')}</uri></mesh></geometry></collision>" if collide else ""
    return (f"<model name='{name}'><static>true</static><pose>{x} {y} {z} 0 0 {yaw}</pose><link name='l'>{col}"
            f"<visual name='v'><geometry><mesh><uri>{uri}</uri></mesh></geometry></visual></link></model>\n")

def aws(name, kind, x, y, yaw=0.0, z=0.0, collide=True):
    return mesh_model(name, f"model://{kind}/meshes/{kind}_visual.DAE", x, y, z, yaw, collide)

def box_visual(name, x, y, z, sx, sy, sz, rgb, collide=False, yaw=0.0):
    mat = f"<material><ambient>{rgb[0]} {rgb[1]} {rgb[2]} 1</ambient><diffuse>{rgb[0]} {rgb[1]} {rgb[2]} 1</diffuse></material>"
    col = f"<collision name='c'><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>" if collide else ""
    return (f"<model name='{name}'><static>true</static><pose>{x} {y} {z} 0 0 {yaw}</pose><link name='l'>{col}"
            f"<visual name='v'><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>{mat}</visual></link></model>\n")

def pallet(name, rect):
    x0, x1, y0, y1 = rect; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; lx, ly = x1 - x0, y1 - y0
    along_x = lx >= ly; Lg, Wd = (lx, ly) if along_x else (ly, lx); yaw = 0.0 if along_x else math.pi / 2
    wood, dark = (0.70, 0.53, 0.33), (0.55, 0.40, 0.24); parts = []
    for oy in (-Wd / 2 + 0.05, 0.0, Wd / 2 - 0.05):                    # stringers
        parts.append((0, oy, 0.05, Lg, 0.10, 0.10, dark))
    for k in range(7):                                                  # deck boards
        parts.append((-Lg / 2 + 0.05 + k * (Lg - 0.10) / 6, 0, 0.12, 0.10, Wd, 0.022, wood))
    s = f"<model name='{name}'><static>true</static><pose>{cx} {cy} 0 0 0 {yaw}</pose><link name='l'>"
    s += f"<collision name='c'><pose>0 0 {L.PALLET_H / 2} 0 0 0</pose><geometry><box><size>{Lg} {Wd} {L.PALLET_H}</size></box></geometry></collision>"
    for i, (ox, oy, oz, sx, sy, sz, c) in enumerate(parts):
        s += (f"<visual name='v{i}'><pose>{ox} {oy} {oz} 0 0 0</pose><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>"
              f"<material><ambient>{c[0]} {c[1]} {c[2]} 1</ambient><diffuse>{c[0]} {c[1]} {c[2]} 1</diffuse></material></visual>")
    return s + "</link></model>\n"

def static_world():
    s = aws("floor", "aws_robomaker_warehouse_GroundB_01", 0, 0, math.pi / 2)
    s += aws("walls", "aws_robomaker_warehouse_WallB_01", 0, 0, math.pi / 2)
    k = 0
    for r, y in enumerate(L.ROW_Y):
        for c, x in enumerate(L.RACK_CX):
            kind = "aws_robomaker_warehouse_ShelfD_01" if (r + c) % 2 == 0 else "aws_robomaker_warehouse_ShelfE_01"
            s += aws(f"shelf_{k}", kind, x, y); k += 1
    for i, rect in enumerate(L.PALLETS):
        s += pallet(f"pallet_{i}", rect)
    for i, (kind, x, y, yaw, _) in enumerate(L.PROPS):
        s += aws(f"fixture_{i}", kind, x, y, yaw)
    # floor markings: yellow lines along the shelving rows, green dispatch square
    xa, xb = L.RACK_CX[0] - L.RACK_L / 2, L.RACK_CX[-1] + L.RACK_L / 2
    for i, y in enumerate(L.ROW_Y):
        for sgn in (-1, 1):
            s += box_visual(f"floor_line_{i}_{sgn + 1}", (xa + xb) / 2, y + sgn * (L.RACK_D / 2 + 0.10), 0.003, xb - xa + 0.3, 0.06, 0.004, (0.95, 0.80, 0.05))
    dx, dy = L.DISPATCH
    for j, (ox, oy, sx, sy) in enumerate([(0, -0.7, 1.4, 0.06), (0, 0.7, 1.4, 0.06), (-0.7, 0, 0.06, 1.4), (0.7, 0, 0.06, 1.4)]):
        s += box_visual(f"dispatch_line_{j}", dx + ox, dy + oy, 0.003, sx, sy, 0.004, (0.1, 0.65, 0.25))
    # hanging aisle signs at both ends of every aisle, wall posters
    for a, y in enumerate(L.AISLE_Y):
        s += mesh_model(f"aisle_sign_front_{a}", f"model://signs/meshes/aisle_{a}.dae", xa - 0.3, y, 2.95, 0.0, False)
        s += mesh_model(f"aisle_sign_back_{a}", f"model://signs/meshes/aisle_{a}.dae", xb + 0.3, y, 2.95, math.pi, False)
        s += box_visual(f"sign_hanger_{a}", xa - 0.3, y, 3.6, 0.02, 0.02, 0.7, (0.2, 0.2, 0.2))
    for nm, x, y, yaw in [("dispatch", L.X0 + 0.06, 0.0, math.pi), ("safety", L.X0 + 0.06, -3.6, math.pi), ("speed", L.X0 + 0.06, 3.6, math.pi),
                          ("zone_b", L.X1 - 0.06, 0.0, 0.0), ("safety", L.X1 - 0.06, -3.6, 0.0)]:
        s += mesh_model(f"poster_{nm}_{x:.0f}_{y:.0f}", f"model://signs/meshes/{nm}.dae", x, y, 2.3, yaw, False)
    return s

def person_xml(i, p):
    """p: dict(shirt, trousers, skin, scale, stride_ratio, x, y, yaw)."""
    n = f"person_{i}"; sc = p["scale"]; z0 = 1.05 * sc
    look = AS.look_mesh(p["shirt"], p["trousers"], p["skin"], sc)
    s = (f"<actor name='{n}'><pose>{p['x']} {p['y']} {z0} 1.5708 0 {p['yaw'] + 1.5708}</pose>"
         f"<skin><filename>{look}</filename><scale>1.0</scale></skin>"
         f"<animation name='walking'><filename>{look}</filename><scale>1.0</scale><interpolate_x>true</interpolate_x></animation>"
         f"<animation name='standing'><filename>{AS.stand_mesh(sc)}</filename><scale>1.0</scale></animation>"
         f"<plugin name='controller_{i}' filename='libactor_controller.so'><stride_ratio>{p['stride_ratio']}</stride_ratio><root_height>{z0}</root_height>"
         f"<left_shin_model>{n}_shin_l</left_shin_model><right_shin_model>{n}_shin_r</right_shin_model>"
         f"<x>{p['x']}</x><y>{p['y']}</y><yaw>{p['yaw']}</yaw></plugin></actor>\n")
    for side in ("l", "r"):
        s += (f"<model name='{n}_shin_{side}'><static>true</static><pose>{p['x']} {p['y']} 0 0 0 0</pose><link name='l'>"
              f"<collision name='c'><pose>0 0 0.42 0 0 0</pose><geometry><cylinder><radius>0.065</radius><length>0.8</length></cylinder></geometry></collision>"
              f"</link></model>\n")
    return s

HEAD = """<?xml version="1.0"?>
<sdf version="1.6"><world name="warehouse">
<physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor><real_time_update_rate>250</real_time_update_rate></physics>
<scene><ambient>0.22 0.22 0.22 1</ambient><background>0.7 0.7 0.7 1</background><shadows>false</shadows><grid>false</grid></scene>
<light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose><diffuse>0.45 0.45 0.43 1</diffuse><specular>0.1 0.1 0.1 1</specular><direction>0.3 0.2 -1</direction></light>
<plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so"><ros><namespace>/gazebo</namespace></ros><update_rate>20</update_rate></plugin>
"""
LIGHTS = "".join(f"<light type='point' name='ceiling_light_{i}'><cast_shadows>false</cast_shadows><pose>{x} {y} 6.5 0 0 0</pose><diffuse>0.30 0.30 0.28 1</diffuse><specular>0.05 0.05 0.05 1</specular><attenuation><range>20</range><constant>0.6</constant><linear>0.02</linear><quadratic>0.002</quadratic></attenuation></light>\n"
                 for i, (x, y) in enumerate([(-6, -3), (-6, 3), (6, -3), (6, 3)]))

def build(people, path, extra=""):
    s = HEAD + LIGHTS + static_world() + "".join(person_xml(i, p) for i, p in enumerate(people)) + extra + "</world></sdf>\n"
    open(path, "w").write(s)
    return path

def cam_xml(name, x, y, z, pitch, yaw, w=1280, h=800, fov=1.1, rate=2):
    return (f"<model name='view_{name}'><static>true</static><pose>{x} {y} {z} 0 {pitch} {yaw}</pose><link name='l'>"
            f"<sensor type='camera' name='{name}'><update_rate>{rate}</update_rate><camera><horizontal_fov>{fov}</horizontal_fov>"
            f"<image><width>{w}</width><height>{h}</height></image><clip><near>0.05</near><far>80</far></clip></camera>"
            f"<plugin name='{name}_p' filename='libgazebo_ros_camera.so'><camera_name>{name}</camera_name><frame_name>{name}</frame_name></plugin>"
            f"</sensor></link></model>\n")
