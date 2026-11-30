"""Demo video of scene-test frames: top view (left), overview (top right), view from behind the robot and the robot
RGB-D camera (bottom right), caption bar. Real-time playback (frames 0.1 s of simulation apart).
    python make_demo.py <out.mp4> <fps> <dir>:<caption>[:<t0>:<t1>] ..."""
import sys, glob, os, subprocess, cv2, numpy as np

W, H = 1920, 1080

def panel(img, w, h, label):
    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (12 + 11 * len(label), 30), (0, 0, 0), -1)
    cv2.putText(im, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return im

def frames(d, caption, k0, k1, tmp, n0):
    n = n0
    ks = sorted(int(os.path.basename(f)[4:8]) for f in glob.glob(f"{d}/top_*.jpg"))
    T = dict(np.loadtxt(f"{d}/frame_times.csv", delimiter=",")) if os.path.exists(f"{d}/frame_times.csv") else {}
    for k in ks[k0:k1]:
        f = {c: cv2.imread(f"{d}/{c}_{k:04d}.jpg") for c in ("top", "overview", "behind", "camera")}
        if any(v is None for v in f.values()):
            continue
        canvas = np.full((H, W, 3), 30, np.uint8)
        canvas[0:860, 0:1280] = panel(f["top"], 1280, 860, "Top view")
        canvas[0:405, 1280:1920] = panel(f["overview"], 640, 405, "Overview camera")
        canvas[405:765, 1280:1920] = panel(f["behind"], 640, 360, "View from behind the robot")
        canvas[765:1080, 1390:1810] = panel(f["camera"], 420, 315, "Robot RGB-D camera")
        y = 900
        for line in caption.split("|"):
            cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 1, cv2.LINE_AA); y += 34
        cv2.putText(canvas, f"t = {T.get(k, k * 0.1):5.1f} s   (real-time playback)", (20, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 120), 1, cv2.LINE_AA)
        cv2.imwrite(f"{tmp}/f_{n:05d}.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]); n += 1
    return n

if __name__ == "__main__":
    out, fps = sys.argv[1], sys.argv[2]; tmp = out + "_frames"; os.makedirs(tmp, exist_ok=True)
    for f in glob.glob(f"{tmp}/*.jpg"):
        os.remove(f)
    n = 0
    for arg in sys.argv[3:]:
        parts = arg.split("::"); d, cap = parts[0], parts[1]
        k0, k1 = (int(parts[2]), int(parts[3])) if len(parts) > 3 else (0, None)
        n = frames(d, cap, k0, k1, tmp, n)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", f"{tmp}/f_%05d.jpg", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", "-pix_fmt", "yuv420p", out], check=True)
    print(out, n, "frames")
