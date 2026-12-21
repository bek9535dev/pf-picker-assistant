"""R3-8: wall-clock time of the complete on-board control step without the simulator.

The control step of runner.py (perception of the laser scan and of the camera frame including the pose network,
identification, rejection gate, picker-state model, hold-follow behaviour with the local navigation, gaze) is executed
on the recorded sensor streams of dataset sessions (laser scans at 10 Hz, RGB-D frames, robot pose and pan-tilt
angles), with ROS replaced by stubs and without Gazebo and the people simulation. The robot follows its recorded path
(open loop); the commands are computed and discarded. Every step receives a camera frame (camera at 10 Hz, pose network
on every frame: the most demanding configuration); the recorded frames (one per second) are reused for the steps in
between, the computation does not depend on which frame is used.
    python full_step_bench.py <method> <session dir> <out.csv> [threads]
"""
import sys, os, types, time, json, math
import numpy as np, pandas as pd, cv2

METHOD, SESS, OUTF = sys.argv[1], sys.argv[2], sys.argv[3]
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 else 1
PF = os.environ.get('PF_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
os.environ['PF_ROOT'] = PF
spec = json.load(open(SESS + '/episode.json'))['spec']
os.environ['PF_ENV'] = spec['environment']

# ---- ROS stubs -------------------------------------------------------------------------------------------------
class _Any:
    def __init__(self, *a, **k): pass
    def __getattr__(self, k): return _Any()
    def __call__(self, *a, **k): return _Any()
def _mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
class Node:
    def __init__(self, *a, **k): pass
    def create_subscription(self, *a, **k): return None
    def create_publisher(self, *a, **k): return types.SimpleNamespace(publish=lambda *a, **k: None)
    def create_client(self, *a, **k): return None
_mod('rclpy', init=lambda *a, **k: None, ok=lambda: False, spin_once=lambda *a, **k: None, shutdown=lambda: None)
_mod('rclpy.node', Node=Node); _mod('rclpy.parameter', Parameter=_Any); _mod('rclpy.qos', qos_profile_sensor_data=None)
for n in ('sensor_msgs', 'nav_msgs', 'geometry_msgs', 'std_msgs', 'gazebo_msgs'):
    _mod(n)
_mod('sensor_msgs.msg', LaserScan=_Any, Image=_Any); _mod('nav_msgs.msg', Odometry=_Any)
_mod('geometry_msgs.msg', Twist=lambda: types.SimpleNamespace(linear=types.SimpleNamespace(), angular=types.SimpleNamespace()),
     Pose=_Any, Vector3=lambda: types.SimpleNamespace(), Vector3Stamped=_Any)
_mod('std_msgs.msg', String=lambda **k: None); _mod('gazebo_msgs.srv', SpawnEntity=_Any)

sys.argv = ['runner.py', '--method', METHOD, '--scen', spec['scenario'], '--seed', str(spec['seed'])]
sys.path.insert(0, PF + '/v2'); os.chdir(PF + '/v2')
import pose as POSE
_PD = POSE.PoseDetector.__init__
def _pd_init(self, *a, **k):
    k['threads'] = THREADS; _PD(self, *a, **k)
POSE.PoseDetector.__init__ = _pd_init
import picker_state as PSM
PSM.Online.__init__.__defaults__ = (PF + '/data/v2/picker_state_model_np2.joblib',)
import runner as RN
if RN.CFG.get('ps_model'):
    RN.CFG['ps_model'] = RN.CFG['ps_model'].replace('.joblib', '_np2.joblib')
import sim_utils as U
U.img_rgb = lambda m: m; U.img_depth = lambda m: m

# ---- recorded streams --------------------------------------------------------------------------------------------
R = pd.read_csv(SESS + '/robot_state.csv').drop_duplicates('t').reset_index(drop=True)
G = pd.read_csv(SESS + '/people_ground_truth.csv')
Z = np.load(SESS + '/laser_scans.npz'); st = Z['t']; rg = Z['ranges'].astype(np.float32)
imgs = sorted(f for f in os.listdir(SESS + '/images') if f.startswith('rgb_')) if os.path.isdir(SESS + '/images') else []
RGB = [cv2.cvtColor(cv2.imread(f'{SESS}/images/{f}'), cv2.COLOR_BGR2RGB) for f in imgs]
DEP = []
for f in imgs:
    d = cv2.imread(f'{SESS}/images/depth_{f[4:8]}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    d = cv2.resize(d, (640, 480), interpolation=cv2.INTER_NEAREST); d[d <= 0] = np.nan; DEP.append(d)
Gt = {t: g for t, g in G.groupby('t')}

class W0:
    def __init__(self): self.pos = np.zeros(2); self.vel = np.zeros(2); self.tag = 'idle'; self.away = False; self.walking = False; self.th = 0.0
if RN.CFG.get('ps_model'):
    pass
n = RN.Runner()
n.W = [W0() for _ in spec['people']]
n.step_people = lambda pose_true: None
n.metrics = lambda *a, **k: None
n.scan_event = lambda *a, **k: None
_pd = n.pose_det; POSE_MS = [0.0]
def _timed_pose(img):
    t0 = time.perf_counter(); r = _pd(img); POSE_MS[0] += 1000 * (time.perf_counter() - t0); return r
n.pose_det = _timed_pose
pose_now = [np.array([R.x[0], R.y[0], R.yaw[0]])]
n.pose_true = lambda: pose_now[0]
rows = []
for k, r in R.iterrows():
    if k >= int(os.environ.get("MAXSTEPS", 10**9)): break
    t = float(r.t); n.t = t; n.k = k + 1
    pose_now[0] = np.array([r.x, r.y, r.yaw])
    # simulator side (not timed): people ground truth for the labels, sensor messages of this step
    g = Gt.get(r.t)
    if g is not None:
        for _, q in g.iterrows():
            w = n.W[int(q.person_id)]; w.pos = np.array([q.x, q.y]); w.tag = q.tag; w.away = bool(q.get('left_hall', 0)); w.th = q.heading
    n.gt_hist = [(t, [w.pos.copy() for w in n.W])]
    j = int(np.argmin(np.abs(st - t)))
    stamp = types.SimpleNamespace(sec=int(t), nanosec=int((t - int(t)) * 1e9))
    n.scan = types.SimpleNamespace(ranges=rg[j], angle_min=float(Z['angle_min']), angle_increment=float(Z['angle_increment']), header=types.SimpleNamespace(stamp=stamp))
    n.odom_buf = [(t, r.x, r.y, r.yaw)]; n.pt_buf = [(t, r.pan, r.tilt)]; n.pt_now = (r.pan, r.tilt)
    if RGB:
        i = min(int(t), len(RGB) - 1)
        n.rgb = RGB[i]; n.depth = DEP[i]
        n.rgb = types.SimpleNamespace(**{'header': types.SimpleNamespace(stamp=stamp)}) if False else n.rgb
    # ---- the on-board computation of one control step (timed) ----
    t0 = time.perf_counter()
    pose_est = pose_now[0] + n.e
    # perceive() reads the frame stamp from the message header: provide it through a light wrapper
    class Img(np.ndarray): pass
    if RGB:
        rgb = n.rgb.view(Img); rgb.header = types.SimpleNamespace(stamp=stamp); dep = DEP[i]
        n.rgb = rgb; n.depth = dep
    POSE_MS[0] = 0.0
    t_a = time.perf_counter()
    n.perceive(pose_est, pose_now[0])
    t_b = time.perf_counter()
    n.ident.update(n.tracker, t, pose_est, (lambda p: n.label_of(p, pose_est, pose_now[0])), n)
    if n.rej is not None:
        n.rej.update(n.tracker, t, pose_est)
    n.pose_est_now = pose_est
    v, w = n.control(pose_est)
    n.gaze(pose_est)
    t_c = time.perf_counter()
    n.v, n.w = float(r.v), float(r.w)       # the recorded motion continues (open loop)
    rows.append(dict(t=t, total_ms=1000 * (t_c - t0), perceive_ms=1000 * (t_b - t_a), pose_ms=POSE_MS[0], decide_ms=1000 * (t_c - t_b)))
D = pd.DataFrame(rows); D['method'] = METHOD; D['session'] = os.path.basename(SESS.rstrip('/')); D['threads'] = THREADS
D.to_csv(OUTF, index=False)
print(METHOD, os.path.basename(SESS), len(D), D.total_ms.mean().round(1), np.percentile(D.total_ms, 95).round(1), (D.total_ms > 100).mean().round(4))
