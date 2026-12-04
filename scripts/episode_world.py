"""Write the Gazebo world of an episode: episode_world.py <scenario> <seed> [cameras: 1]"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, scenario as S, world_gen as W
scen, seed = sys.argv[1], int(sys.argv[2]); cams = len(sys.argv) > 3
sc = S.make(seed, scen)
ex = ""
if cams:
    ex = W.cam_xml("overview", -10.0, -6.6, 7.0, 0.62, 0.62, 1280, 800, 1.2, 1) + W.cam_xml("top", 0.0, 0.0, 17.0, 1.5708, 0.0, 1300, 900, 1.15, 1) \
         + W.cam_xml("aisle", -9.6, -2.6, 1.7, 0.12, 0.35, 1280, 800, 1.1, 1)
print(W.build(S.world_people(sc), f"{_PF}/worlds/episode_{scen}_{seed}.world", ex))
