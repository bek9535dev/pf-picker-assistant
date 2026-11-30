"""World file of one v2 episode (environment from PF_ENV):
    PF_ENV=E2 python episode_world.py <scen> <seed>  ->  worlds/v2_<env>_<scen>_<seed>.world"""
import sys
sys.path.insert(0, "/home/claude/pf_sensors/v2")
import scenario as S, world_gen as W, layout as L
scen, seed = sys.argv[1], int(sys.argv[2])
print(W.build(S.make(seed, scen), f"/home/claude/pf_sensors/worlds/v2_{L.ENV}_{scen}_{seed}.world"))
