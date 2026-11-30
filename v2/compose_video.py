"""Compose the demonstration video of one recorded episode (video_episode.sh) into a 1920x1080 MP4:
overhead view | chase view / robot RGB-D camera | LiDAR scan with the laser tracks, the identity state and the
behaviour of the robot. Title and end cards. Real-time playback.
    python compose_video.py <episode dir> <out.mp4> "<title line>" "<subtitle line>" """
import sys, os, json, subprocess
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageDraw, ImageFont

D, OUT, TITLE, SUB = sys.argv[1:5]
W, H, PW, PH = 1920, 1080, 960, 540
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def F(sz, b=False): return ImageFont.truetype(FONTB if b else FONT, sz)
BG = (24, 26, 30); WHITE = (240, 240, 236); GREY = (160, 160, 155)
C_TARGET = (255, 140, 60); C_OTHER = (90, 200, 255); C_PICKER = (190, 120, 255)
STATE_COL = {"TRACK": (70, 150, 240), "AMBIG": (240, 160, 40), "LOST": (230, 70, 70)}

ft = pd.read_csv(f"{D}/frame_times.csv")
rs = pd.read_csv(f"{D}/rec/robot_state.csv")
tk = pd.read_csv(f"{D}/rec/laser_tracks.csv")
gt = pd.read_csv(f"{D}/rec/people_ground_truth.csv")
sc = np.load(f"{D}/rec/laser_scans.npz"); s_t = sc["t"]; s_r = sc["ranges"]
a0 = float(sc["angle_min"]); da = float(sc["angle_increment"]); ang = a0 + da * np.arange(s_r.shape[1])
res = json.load(open(f"{D}/result.json")) if os.path.getsize(f"{D}/result.json") > 2 else {}
tk_groups = {t: g for t, g in tk.groupby("t")}; tk_times = np.array(sorted(tk_groups))
pk = gt[gt.role == "picker"]

caps = {c: cv2.VideoCapture(f"{D}/{c}.mp4") for c in ("top", "chase", "robot")}
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "10", "-i", "-",
                       "-vf", "fps=30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", OUT + ".part.mp4"], stdin=subprocess.PIPE)

def put(canvas, img_bgr, x, y, w, h, label):
    ih, iw = img_bgr.shape[:2]; s = min(w / iw, h / ih); nw, nh = int(iw * s), int(ih * s)
    im = Image.fromarray(cv2.cvtColor(cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    canvas.paste(im, (x + (w - nw) // 2, y + (h - nh) // 2))
    d = ImageDraw.Draw(canvas); tw = d.textlength(label, font=F(20)) + 20
    d.rectangle([x, y, x + tw, y + 34], fill=(0, 0, 0)); d.text((x + 10, y + 6), label, font=F(20), fill=WHITE)

def lidar_panel(t, r):
    im = Image.new("RGB", (PW, PH), (12, 14, 18)); d = ImageDraw.Draw(im)
    S = 38.0; cx, cy = PW // 2, int(PH * 0.56)                                  # robot at (cx, cy), facing up
    for rr in (2, 4, 6, 8):
        d.ellipse([cx - rr * S, cy - rr * S, cx + rr * S, cy + rr * S], outline=(45, 50, 58))
        d.text((cx + 4, cy - rr * S + 2), f"{rr} m", font=F(14), fill=(90, 95, 105))
    i = min(np.searchsorted(s_t, t), len(s_t) - 1); rg = s_r[i]; ok = np.isfinite(rg) & (rg < 8.0)
    px = cx - rg[ok] * np.sin(ang[ok]) * S; py = cy - rg[ok] * np.cos(ang[ok]) * S
    for x, y in zip(px, py):
        d.rectangle([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(235, 235, 120))
    xe, ye, th = r.x_est, r.y_est, r.yaw_est; c, s = np.cos(th), np.sin(th)
    def to_px(wx, wy):
        dx, dy = wx - xe, wy - ye; fx = c * dx + s * dy; ly = -s * dx + c * dy
        return cx - ly * S, cy - fx * S
    j = tk_times[min(np.searchsorted(tk_times, t), len(tk_times) - 1)]
    for _, q in tk_groups[j].iterrows():
        x, y = to_px(q.x, q.y); tgt = int(q.track_id) == int(r.target_track)
        col = C_TARGET if tgt else C_OTHER; R = 0.3 * S
        d.ellipse([x - R, y - R, x + R, y + R], outline=col, width=4 if tgt else 2)
        if tgt:
            d.text((x + R + 4, y - 10), "followed track", font=F(16, True), fill=col)
    k = np.searchsorted(pk.t.values, t); k = min(k, len(pk) - 1)
    x, y = to_px(pk.x.values[k], pk.y.values[k]); R = 0.42 * S
    d.ellipse([x - R, y - R, x + R, y + R], outline=C_PICKER, width=2)
    d.text((x - 30, y + R + 2), "picker (true)", font=F(14), fill=C_PICKER)
    d.rectangle([cx - 0.22 * S, cy - 0.25 * S, cx + 0.22 * S, cy + 0.25 * S], fill=(200, 60, 50), outline=WHITE)
    d.polygon([(cx, cy - 0.45 * S), (cx - 7, cy - 0.25 * S), (cx + 7, cy - 0.25 * S)], fill=WHITE)
    d.rectangle([0, 0, 330, 34], fill=(0, 0, 0)); d.text((10, 6), "2D LiDAR scan and laser tracks", font=F(20), fill=WHITE)
    st = str(r.identity_state); col = STATE_COL.get(st, GREY)
    d.rectangle([0, PH - 74, PW, PH], fill=(0, 0, 0))
    d.text((14, PH - 68), f"t = {t:5.1f} s", font=F(22), fill=WHITE)
    d.text((170, PH - 68), "identity:", font=F(22), fill=GREY); d.text((280, PH - 68), st, font=F(22, True), fill=col)
    d.text((420, PH - 68), "behaviour:", font=F(22), fill=GREY); d.text((550, PH - 68), str(r.behaviour), font=F(22, True), fill=WHITE)
    d.text((760, PH - 68), f"P_b = {r.confidence:.2f}", font=F(22), fill=WHITE)
    d.text((14, PH - 36), "followed track  ", font=F(16), fill=C_TARGET); d.text((150, PH - 36), "other people", font=F(16), fill=C_OTHER)
    d.text((270, PH - 36), "picker (ground truth, for the viewer)", font=F(16), fill=C_PICKER)
    return im

def card(lines, n):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); y = 330
    for txt, sz, b, col in lines:
        tw = d.textlength(txt, font=F(sz, b)); d.text(((W - tw) / 2, y), txt, font=F(sz, b), fill=col); y += sz + 26
    a = np.asarray(im).tobytes()
    for _ in range(n):
        ff.stdin.write(a)

card([(TITLE, 46, True, WHITE), (SUB, 30, False, (200, 200, 195)), ("", 10, False, WHITE),
      ("Proposed method: uncertainty-aware identification of the picker, leave-intention model,", 26, False, GREY),
      ("hold-follow behaviour (Algorithm 1) and human-aware local navigation (Algorithm 2)", 26, False, GREY),
      ("Simulation in Gazebo 11 / ROS 2 Humble; 2D LiDAR and pan-tilt RGB-D camera; real-time playback", 24, False, GREY)], 50)
rt = rs.t.values
MAXF = int(os.environ.get("MAXF", "0")); SNAP = os.environ.get("SNAP")
# panel guide
g = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(g)
d.text((120, 150), "What the four panels show", font=F(42, True), fill=WHITE)
rows = [("Top left", "overhead camera of the whole warehouse (for the viewer; not used by the robot)"),
        ("Top right", "camera that follows the robot from behind (for the viewer)"),
        ("Bottom left", "the robot's own RGB-D camera on the pan-tilt head: it looks at the picker or at the candidates"),
        ("Bottom right", "the robot's 2D LiDAR scan (yellow), the laser tracks of people (circles), the followed track (orange),"),
        ("", "and the state of the proposed identification model (TRACK / AMBIG / LOST) and of the behaviour"),
        ("", "(HOLD while the picker works, FOLLOW when the picker leaves, VERIFY, SEARCH)"),
        ("Note", "the purple circle marks the true picker for the viewer only; the robot does not know it")]
y = 260
for a_, b_ in rows:
    d.text((120, y), a_, font=F(28, True), fill=(255, 200, 120)); d.text((360, y), b_, font=F(28), fill=(225, 225, 220)); y += 58
ga = np.asarray(g).tobytes()
for _ in range(80):
    ff.stdin.write(ga)
# real-time resampling: one output frame per 0.1 s of simulation time, showing the latest recorded camera frames
fts = ft.t.values; cur = {c: None for c in caps}; fi = -1; nout = 0
T_END = fts[-1]
for tick in np.arange(fts[0], T_END + 1e-6, 0.1):
    while fi + 1 < len(fts) and fts[fi + 1] <= tick + 1e-6:
        fi += 1
        for c, cap in caps.items():
            ok, im = cap.read()
            if ok:
                cur[c] = im
    if any(v is None for v in cur.values()):
        continue
    if MAXF and nout >= MAXF:
        break
    t = float(tick); r = rs.iloc[min(np.searchsorted(rt, t), len(rs) - 1)]
    canvas = Image.new("RGB", (W, H), BG)
    put(canvas, cur["top"], 0, 0, PW, PH, "Overhead view of the warehouse")
    put(canvas, cur["chase"], PW, 0, PW, PH, "View from behind the robot")
    put(canvas, cur["robot"], 0, PH, PW, PH, "Robot RGB-D camera on the pan-tilt head")
    canvas.paste(lidar_panel(t, r), (PW, PH))
    d = ImageDraw.Draw(canvas); d.line([(PW, 0), (PW, H)], fill=BG, width=4); d.line([(0, PH), (W, PH)], fill=BG, width=4)
    if SNAP and nout == MAXF - 1:
        canvas.save(SNAP)
    ff.stdin.write(np.asarray(canvas).tobytes()); nout += 1
end = [("Episode result", 40, True, WHITE)]
if res:
    fl = res.get("final_label", -2); fin = "the picker" if fl == 0 else ("another person" if fl > 0 else "nobody (identity not recovered)")
    end += [(f"picker finished the order: {'yes' if res.get('picker_done') else 'no'}   |   episode length {res.get('t_end', 0):.0f} s   |   contacts with people: {res.get('n_contact', 0)}", 28, False, GREY),
            (f"time following another person: {res.get('wrong_t', 0):.1f} s   |   time holding in ambiguity: {res.get('uncertain_t', 0):.0f} s", 28, False, GREY),
            (f"followed at the end: {fin}   |   success (robot ends next to the picker): {'yes' if res.get('success') else 'no'}", 28, False, GREY)]
end += [("", 10, False, WHITE), ("One illustrative episode; the statistics over 315 episodes are reported in the article.", 24, False, (200, 200, 195))]
card(end, 60)
ff.stdin.close(); rc = ff.wait()
if rc == 0:
    os.replace(OUT + ".part.mp4", OUT); print("written", OUT)
