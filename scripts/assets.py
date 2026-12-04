"""Worker appearance assets: the Gazebo skinned walking model (walk.dae) recoloured per clothing item and
rescaled per body height (COLLADA <unit meter>). Files are generated on demand into models/people/meshes."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, re

MEDIA = os.path.join(os.environ.get("CONDA_PREFIX", "/opt/mm/root/envs/ros"), "share/gazebo-11/media/models")
OUT = _PF + "/models/people/meshes"
BASE_HEIGHT = 1.563      # height of walk.dae at unit scale, m (measured from depth images)

SKIN = {"skin1": (0.86, 0.66, 0.52), "skin2": (0.80, 0.55, 0.39), "skin3": (0.62, 0.42, 0.30), "skin4": (0.42, 0.28, 0.20)}
SHIRT = {"green": (0.10, 0.25, 0.08), "red": (0.55, 0.06, 0.06), "white": (0.78, 0.78, 0.76), "black": (0.05, 0.05, 0.06),
         "blue": (0.10, 0.22, 0.55), "yellow": (0.80, 0.65, 0.10), "brown": (0.35, 0.18, 0.10), "grey": (0.38, 0.38, 0.40),
         "purple": (0.33, 0.12, 0.45), "teal": (0.05, 0.40, 0.42), "pink": (0.85, 0.45, 0.55), "navy": (0.06, 0.09, 0.22),
         "uniform": (0.95, 0.42, 0.04)}                       # company uniform: high-visibility orange shirt
TROUSERS = {"jeans": (0.06, 0.09, 0.35), "black": (0.05, 0.05, 0.05), "khaki": (0.45, 0.38, 0.24), "grey": (0.25, 0.25, 0.27),
            "beige": (0.62, 0.55, 0.42), "olive": (0.25, 0.28, 0.12), "uniform": (0.13, 0.14, 0.17)}
CASUAL_SHIRTS = [k for k in SHIRT if k != "uniform"]
CASUAL_TROUSERS = [k for k in TROUSERS if k != "uniform"]

def _recolor(s, effect, rgb):
    def rep(m):
        blk = re.sub(r'(<color sid="diffuse">)[^<]*(</color>)', lambda q: f"{q.group(1)}{rgb[0]} {rgb[1]} {rgb[2]} 1{q.group(2)}", m.group(0))
        return re.sub(r'(<color sid="ambient">)[^<]*(</color>)', lambda q: f"{q.group(1)}{rgb[0]*0.6:.4f} {rgb[1]*0.6:.4f} {rgb[2]*0.6:.4f} 1{q.group(2)}", blk)
    return re.sub(rf'<effect id="{effect}".*?</effect>', rep, s, flags=re.S)

def look_name(shirt, trousers, skin):
    return f"{shirt}-shirt_{trousers}-trousers_{skin}"

def look_mesh(shirt, trousers, skin, scale):
    """Return the model:// URI of the recoloured walking mesh scaled to `scale` (height = scale * BASE_HEIGHT)."""
    name = f"{look_name(shirt, trousers, skin)}_h{int(round(scale * 1000))}"
    path = f"{OUT}/{name}.dae"
    if not os.path.exists(path):
        os.makedirs(OUT, exist_ok=True)
        s = open(f"{MEDIA}/walk.dae").read()
        s = _recolor(_recolor(_recolor(s, "skin-mat-effect", SKIN[skin]), "sweater-green-effect", SHIRT[shirt]), "jeans-blue-effect", TROUSERS[trousers])
        s = s.replace('<unit name="meter" meter="1"/>', f'<unit name="meter" meter="{scale:.4f}"/>')
        open(path, "w").write(s)
    return f"model://people/meshes/{name}.dae"

def stand_mesh(scale):
    name = f"stand_h{int(round(scale * 1000))}"
    path = f"{OUT}/{name}.dae"
    if not os.path.exists(path):
        os.makedirs(OUT, exist_ok=True)
        s = open(f"{MEDIA}/stand.dae").read()
        open(path, "w").write(s.replace('<unit name="meter" meter="1"/>', f'<unit name="meter" meter="{scale:.4f}"/>'))
    return f"model://people/meshes/{name}.dae"
