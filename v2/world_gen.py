"""Gazebo world generator v2: static environment of layout v2 (PF_ENV) and the workers of an episode as animated actors driven by
motion-captured gaits (BVH clips of real people) with idle, picking and talking motions, plus two shin colliders per
worker for the laser scanner."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import math, json, sys, os
import layout as L
sys.path.append(_PF + "/scripts")
import assets as AS
import clothing as CL
import importlib.util
_spec = importlib.util.spec_from_file_location("world_gen_v1", _PF + "/scripts/world_gen.py")
W1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(W1)   # helpers of the first version (meshes, header)

CLIPS = _PF + "/models/mocap/clips"
ACT = json.load(open(f"{CLIPS}/actions.json"))
C_YAW = math.pi / 2                    # heading of a recorded clip -> actor yaw offset (calibrated in Gazebo)

def static_world():
    """Static equipment, floor, walls, signs and lights of the active environment (layout.STATIC_SDF)."""
    return L.STATIC_SDF

PICKS = sorted(k for k, v in ACT.items() if v.get("kind") == "picking")   # work-in-place clips (reach, bend, lift, squat)

def person_xml(i, p, rng_choice=0):
    """p: person spec of scenario.make() with the current pose (x, y, yaw)."""
    n = f"person_{i}"; sc = p["scale"]; z0 = 1.0497 * sc
    look = CL.look_mesh(p["look"], p["skin"], sc)
    pick = p.get("pick_clip") or PICKS[(rng_choice // 2) % len(PICKS)]
    talk = ["talking_18_08", "talking_19_08"][(rng_choice // 4) % 2]
    stand = ["standing_77_02", "standing_82_08"][(rng_choice // 8) % 2]
    def an(name, f):
        return f"<animation name='{name}'><filename>{CLIPS}/{f}.bvh</filename><scale>1.0</scale></animation>"
    # Gazebo plays every clip facing the skin's forward axis whatever the recorded root heading (verified for all
    # standing, picking and talking clips with clip_facing_test.py), so no per-clip heading correction is applied
    yaw_of = lambda deg: C_YAW
    s = (f"<actor name='{n}'><pose>{p['x']} {p['y']} {z0} 1.5708 0 {p['yaw'] + 1.5708}</pose>"
         f"<skin><filename>{look}</filename><scale>1.0</scale></skin>"
         + an("walking", p["clip"]["trial"]) + an("walking_b", p["clip_b"]["trial"])
         + an("standing", stand) + an("picking", pick) + an("talking", talk) +
         f"<plugin name='controller_{i}' filename='libactor_controller.so'><stride_ratio>{p['sr_a']}</stride_ratio><root_height>{z0:.4f}</root_height>"
         f"<roll>1.5708</roll><bone_axes>zxy</bone_axes><walk_yaw>{yaw_of(p['clip']['direction_deg']):.4f}</walk_yaw><walk_b_yaw>{yaw_of(p['clip_b']['direction_deg']):.4f}</walk_b_yaw>"
         f"<stand_yaw>{yaw_of(ACT[stand]['heading_deg']):.4f}</stand_yaw><pick_yaw>{yaw_of(ACT[pick]['heading_deg']):.4f}</pick_yaw>"
         f"<talk_yaw>{yaw_of(ACT[talk]['heading_deg']):.4f}</talk_yaw>"
         f"<left_shin_model>{n}_shin_l</left_shin_model><right_shin_model>{n}_shin_r</right_shin_model>"
         f"<x>{p['x']}</x><y>{p['y']}</y><yaw>{p['yaw']}</yaw></plugin></actor>\n")
    for side in ("l", "r"):
        s += (f"<model name='{n}_shin_{side}'><static>true</static><pose>{p['x']} {p['y']} 0 0 0 0</pose><link name='l'>"
              f"<collision name='c'><pose>0 0 0.42 0 0 0</pose><geometry><cylinder><radius>0.065</radius><length>0.8</length></cylinder></geometry>"
              f"<surface><contact><collide_without_contact>true</collide_without_contact></contact></surface></collision>"
              f"</link></model>\n")
    return s

LIGHTS = ""                            # the lights are part of the environment SDF

def build(sc, path, extra=""):
    ppl = []
    for i, p in enumerate(sc["people"]):
        q = dict(p); q["x"], q["y"] = p["start"]; q["yaw"] = p["start_heading"]; ppl.append(person_xml(i, q, i + sc["seed"]))
    rtf = float(os.environ.get("GZ_RTF", "1.0"))                   # real-time factor (lower when several simulations share the CPUs)
    head = W1.HEAD.replace("<real_time_update_rate>250</real_time_update_rate>", f"<real_time_update_rate>{int(round(250 * rtf))}</real_time_update_rate>")
    s = head + LIGHTS + static_world() + "".join(ppl) + extra + "</world></sdf>\n"
    open(path, "w").write(s)
    return path
