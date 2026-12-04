"""World file of one v2 episode (environment from PF_ENV):
    PF_ENV=E2 python episode_world.py <scen> <seed>  ->  worlds/v2_<env>_<scen>_<seed>.world"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.path.insert(0, _PF + "/v2")
import scenario as S, world_gen as W, layout as L
scen, seed = sys.argv[1], int(sys.argv[2])
print(W.build(S.make(seed, scen), f"{_PF}/worlds/v2_{L.ENV}_{scen}_{seed}.world"))
