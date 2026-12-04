"""Clothing and appearance of the simulated workers (v2).

The Gazebo skinned human (walk.dae, the CMU skeleton) has three materials: skin, sweater and jeans. The mesh is
re-partitioned by the bind-pose position of every polygon into shoes (feet), hair (top and back of the head), sleeves
(forearms: long or short sleeves) and torso (shirt or a high-visibility vest over the shirt); each part gets its own
material. An appearance is the combination
    shirt colour, sleeves (long/short), vest (none/hi-vis yellow/hi-vis orange/dark), trousers, shoes, hair, skin tone
and the body height (unit scale of the COLLADA file). Files are generated on demand into models/people/meshes_v2.
"""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os, re, hashlib, numpy as np

MEDIA = os.path.join(os.environ.get("CONDA_PREFIX", "/opt/mm/root/envs/ros"), "share/gazebo-11/media/models")
if not os.path.exists(f"{MEDIA}/walk.dae"):                       # Ubuntu packages (apt): /usr/share/gazebo-11
    MEDIA = "/usr/share/gazebo-11/media/models"
OUT = _PF + "/models/people/meshes_v2"
BASE_HEIGHT = 1.563

SKIN = {"skin1": (0.86, 0.66, 0.52), "skin2": (0.80, 0.55, 0.39), "skin3": (0.62, 0.42, 0.30), "skin4": (0.42, 0.28, 0.20)}
SHIRT = {"green": (0.10, 0.25, 0.08), "red": (0.55, 0.06, 0.06), "white": (0.78, 0.78, 0.76), "black": (0.05, 0.05, 0.06),
         "blue": (0.10, 0.22, 0.55), "yellow": (0.80, 0.65, 0.10), "brown": (0.35, 0.18, 0.10), "grey": (0.38, 0.38, 0.40),
         "purple": (0.33, 0.12, 0.45), "teal": (0.05, 0.40, 0.42), "pink": (0.85, 0.45, 0.55), "navy": (0.06, 0.09, 0.22),
         "maroon": (0.35, 0.05, 0.10), "sky": (0.35, 0.55, 0.80), "mustard": (0.70, 0.55, 0.15), "charcoal": (0.18, 0.18, 0.20),
         "forest": (0.08, 0.30, 0.15), "lavender": (0.60, 0.55, 0.75), "sand": (0.75, 0.68, 0.55), "denim": (0.25, 0.35, 0.55),
         "uniform": (0.07, 0.10, 0.24)}                       # company uniform: navy work shirt (with the hi-vis vest)
TROUSERS = {"jeans": (0.06, 0.09, 0.35), "black": (0.05, 0.05, 0.05), "khaki": (0.45, 0.38, 0.24), "grey": (0.25, 0.25, 0.27),
            "beige": (0.62, 0.55, 0.42), "olive": (0.25, 0.28, 0.12), "navy": (0.08, 0.10, 0.25), "brown": (0.30, 0.20, 0.12),
            "light_jeans": (0.30, 0.40, 0.60), "uniform": (0.13, 0.14, 0.17)}
VEST = {"none": None, "hivis_yellow": (0.85, 0.92, 0.10), "hivis_orange": (1.0, 0.42, 0.04), "dark": (0.10, 0.12, 0.14)}
SHOES = {"black": (0.04, 0.04, 0.04), "brown": (0.28, 0.16, 0.08), "dark_grey": (0.20, 0.20, 0.22), "tan": (0.50, 0.36, 0.20)}   # work shoes / safety boots
HAIR = {"black": (0.04, 0.03, 0.03), "dark_brown": (0.16, 0.10, 0.05), "brown": (0.33, 0.21, 0.11), "blond": (0.72, 0.60, 0.34),
        "grey": (0.55, 0.55, 0.55)}
CASUAL_SHIRTS = [k for k in SHIRT if k != "uniform"]
CASUAL_TROUSERS = [k for k in TROUSERS if k != "uniform"]
UNIFORM = dict(shirt="uniform", sleeves="long", vest="hivis_yellow", trousers="uniform", shoes="black")

def random_casual(rng, avoid=None):
    """A casual appearance (scenario S1). `avoid`: appearance whose shirt colour and vest are not repeated."""
    while True:
        lk = dict(shirt=str(rng.choice(CASUAL_SHIRTS)), sleeves=str(rng.choice(["long", "short"])),
                  vest=str(rng.choice(["none", "none", "none", "hivis_yellow", "hivis_orange", "dark"])),
                  trousers=str(rng.choice(CASUAL_TROUSERS)), shoes=str(rng.choice(list(SHOES))), hair=str(rng.choice(list(HAIR))))
        if avoid is None or (lk["shirt"] != avoid["shirt"] and lk["vest"] != avoid["vest"]):
            return lk

_SRC = None
def _source():
    global _SRC
    if _SRC is None:
        s = open(f"{MEDIA}/walk.dae").read()
        pos = np.array(re.search(r'<float_array id="_6-mesh-positions-array" count="\d+">([^<]+)<', s).group(1).split(), float).reshape(-1, 3)
        _SRC = (s, pos)
    return _SRC

def _polys(s, mat):
    m = re.search(rf'<polylist material="{mat}" count="(\d+)">(.*?)</polylist>', s, re.S)
    head = m.group(2)[:m.group(2).find("<vcount>")]
    vc = np.array(re.search(r'<vcount>([^<]+)</vcount>', m.group(2)).group(1).split(), int)
    p = np.array(re.search(r'<p>([^<]+)</p>', m.group(2)).group(1).split(), int).reshape(-1, 3)
    start = np.concatenate([[0], np.cumsum(vc)[:-1]])
    return m.group(0), head, vc, p, start

def _polylist(head, mat, vc, p, start, sel):
    idx = np.where(sel)[0]
    if not len(idx):
        return ""
    rows = np.concatenate([p[start[i]:start[i] + vc[i]] for i in idx])
    return (f'<polylist material="{mat}" count="{len(idx)}">{head}<vcount>{" ".join(map(str, vc[idx]))} </vcount>\n'
            f'          <p>{" ".join(map(str, rows.ravel()))}</p>\n        </polylist>')

def _effect(name, rgb, spec=0.08, shin=20):
    return (f'<effect id="{name}-effect"><profile_COMMON><technique sid="common"><phong>'
            f'<emission><color sid="emission">0 0 0 1</color></emission>'
            f'<ambient><color sid="ambient">{rgb[0]*0.6:.4f} {rgb[1]*0.6:.4f} {rgb[2]*0.6:.4f} 1</color></ambient>'
            f'<diffuse><color sid="diffuse">{rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f} 1</color></diffuse>'
            f'<specular><color sid="specular">{spec} {spec} {spec} 1</color></specular>'
            f'<shininess><float sid="shininess">{shin}</float></shininess></phong></technique></profile_COMMON></effect>\n')

def look_mesh(look, skin, scale):
    """model:// URI of the mesh with appearance `look` (dict of clothing items), skin tone and unit scale."""
    key = "_".join(f"{k}-{look[k]}" for k in ("shirt", "sleeves", "vest", "trousers", "shoes", "hair")) + f"_{skin}_h{int(round(scale * 1000))}"
    name = "w_" + hashlib.md5(key.encode()).hexdigest()[:12]
    path = f"{OUT}/{name}.dae"
    if os.path.exists(path):
        return f"model://people/meshes_v2/{name}.dae"
    s, pos = _source()
    parts = {"skin": SKIN[skin], "shirt": SHIRT[look["shirt"]], "trousers": TROUSERS[look["trousers"]],
             "shoes": SHOES[look["shoes"]], "hair": HAIR[look["hair"]]}
    vest = VEST[look["vest"]]
    if vest is not None:
        parts["vest"] = vest
    # skin polygons: feet -> shoes, top and back of the head -> hair, the rest stays skin
    blk, head, vc, p, st = _polys(s, "skin-mat")
    c = np.array([pos[p[st[i]:st[i] + vc[i], 0]].mean(0) for i in range(len(vc))])
    shoes = c[:, 2] < -0.62
    hair = ((c[:, 2] > 0.795) | ((c[:, 1] > 0.005) & (c[:, 2] > 0.665)) | ((c[:, 2] > 0.765) & (np.abs(c[:, 0]) > 0.055))) & (np.abs(c[:, 0]) < 0.13)
    new_skin = _polylist(head, "p-skin", vc, p, st, ~shoes & ~hair) + _polylist(head, "p-shoes", vc, p, st, shoes) + _polylist(head, "p-hair", vc, p, st, hair)
    s2 = s.replace(blk, new_skin)
    # sweater polygons: forearms (short sleeves -> skin), torso (vest), the rest shirt
    blk, head, vc, p, st = _polys(s, "sweater-green")
    c = np.array([pos[p[st[i]:st[i] + vc[i], 0]].mean(0) for i in range(len(vc))])
    fore = np.abs(c[:, 0]) > 0.36
    torso = np.abs(c[:, 0]) < 0.20
    if look["sleeves"] == "short":
        new = _polylist(head, "p-skin", vc, p, st, fore)
        rest = ~fore
    else:
        new = ""; rest = np.ones(len(vc), bool)
    if vest is not None:
        new += _polylist(head, "p-vest", vc, p, st, rest & torso); rest = rest & ~torso
    new += _polylist(head, "p-shirt", vc, p, st, rest)
    s2 = s2.replace(blk, new)
    blk, head, vc, p, st = _polys(s, "jeans-blue")
    s2 = s2.replace(blk, _polylist(head, "p-trousers", vc, p, st, np.ones(len(vc), bool)))
    # materials, effects and bindings
    eff = "".join(_effect(f"p-{k}", v, 0.15 if k == "skin" else 0.06) for k, v in parts.items())
    mats = "".join(f'<material id="p-{k}-material" name="p-{k}-material"><instance_effect url="#p-{k}-effect"/></material>\n' for k in parts)
    s2 = s2.replace("</library_effects>", eff + "</library_effects>").replace("</library_materials>", mats + "</library_materials>")
    binds = "".join(f'<instance_material symbol="p-{k}" target="#p-{k}-material"/>' for k in parts)
    s2 = re.sub(r'(<instance_material symbol="skin-mat" target="#skin-mat-material">.*?</instance_material>)', lambda m: m.group(1) + binds, s2, flags=re.S)
    s2 = s2.replace('<unit name="meter" meter="1"/>', f'<unit name="meter" meter="{scale:.4f}"/>')
    os.makedirs(OUT, exist_ok=True); open(path, "w").write(s2)
    return f"model://people/meshes_v2/{name}.dae"
