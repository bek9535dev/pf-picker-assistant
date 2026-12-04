"""Person detection and 2D body keypoints with YOLO11n-pose (Ultralytics, COCO 17 keypoints) on the CPU through
ONNX Runtime, and lifting of the keypoints to 3D with the registered depth image of the RGB-D camera.

COCO keypoints: 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders, 7-8 elbows, 9-10 wrists, 11-12 hips, 13-14 knees,
15-16 ankles (left, right)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, cv2, onnxruntime as ort

MODEL = _PF + "/models/yolo/yolo11n-pose.onnx"
KP = dict(nose=0, l_sh=5, r_sh=6, l_el=7, r_el=8, l_wr=9, r_wr=10, l_hip=11, r_hip=12, l_kn=13, r_kn=14, l_an=15, r_an=16)

class PoseDetector:
    def __init__(self, model=MODEL, size=480, conf=0.35, iou=0.5, threads=1):
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name; self.size = size; self.conf = conf; self.iou = iou

    def __call__(self, rgb):
        """rgb: HxWx3 uint8 (RGB). Returns a list of detections: dict(box=(x0, y0, x1, y1), score, kp=(17, 3) [u, v, conf])."""
        h, w = rgb.shape[:2]; r = min(self.size / h, self.size / w)
        nh, nw = int(round(h * r)), int(round(w * r)); top, left = (self.size - nh) // 2, (self.size - nw) // 2
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        img[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.s.run(None, {self.inp: x})[0][0].T                    # (N, 56)
        out = out[out[:, 4] > self.conf]
        if not len(out):
            return []
        b = out[:, :4]; xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        keep = cv2.dnn.NMSBoxes([[float(a), float(c), float(e - a), float(f - c)] for a, c, e, f in xyxy], out[:, 4].tolist(), self.conf, self.iou)
        dets = []
        for i in np.array(keep).reshape(-1):
            box = (xyxy[i] - [left, top, left, top]) / r
            kp = out[i, 5:].reshape(17, 3).copy(); kp[:, 0] = (kp[:, 0] - left) / r; kp[:, 1] = (kp[:, 1] - top) / r
            dets.append(dict(box=tuple(np.clip(box, 0, [w, h, w, h]).tolist()), score=float(out[i, 4]), kp=kp))
        return dets

def lift(kp, depth, K, min_conf=0.5, win=2):
    """3D keypoints in the camera optical frame (x right, y down, z forward), NaN where the keypoint is not visible.
    The depth of a keypoint is the median of a (2 win + 1)^2 window (robust at limb edges)."""
    fx, fy, cx, cy = K; h, w = depth.shape; P = np.full((17, 3), np.nan)
    for j, (u, v, c) in enumerate(kp):
        if c < min_conf:
            continue
        ui, vi = int(round(u)), int(round(v))
        if not (win <= ui < w - win and win <= vi < h - win):
            continue
        d = depth[vi - win:vi + win + 1, ui - win:ui + win + 1].ravel(); d = d[np.isfinite(d) & (d > 0.2) & (d < 12)]
        if len(d) < 3:
            continue
        z = float(np.median(d)); P[j] = ((u - cx) * z / fx, (v - cy) * z / fy, z)
    return P

if __name__ == "__main__":
    import sys, time
    im = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); det = PoseDetector()
    det(im); t = time.time()
    for _ in range(10):
        d = det(im)
    print(f"{(time.time() - t) / 10 * 1000:.0f} ms/frame, {len(d)} persons, scores", [round(x['score'], 2) for x in d])
    for x in d:
        print([round(v) for v in x["box"]], "ankles", x["kp"][15].round(1), x["kp"][16].round(1))
