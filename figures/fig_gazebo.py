"""Simulated warehouses and appearance scenarios rendered in Gazebo 11: overview cameras of E1-E3 (top) and the robot's
RGB-D camera in E1 with casual clothes (S1), uniforms (S2) and uniforms with matched appearance and height (S3)."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
R = _PF + "/results_v2"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 6.5})
top = [(f"{R}/scene_E1/overview_0005.jpg", "(a) E1 rack aisles"), (f"{R}/scene_E2/overview_0002.jpg", "(b) E2 multi-room"),
       (f"{R}/scene_E3/overview_0002.jpg", "(c) E3 bulk and mixed storage")]
bot = [(f"{R}/scene_E1/camera_0005.jpg", "(d) robot camera, S1 casual clothes"), (f"{R}/scene_uniform_S2/camera_0020.jpg", "(e) robot camera, S2 uniform"),
       (f"{R}/scene_uniform_S3/camera_0020.jpg", "(f) robot camera, S3 uniform, matched height")]
fig, axs = plt.subplots(2, 3, figsize=(170 / 25.4, 86 / 25.4), gridspec_kw=dict(height_ratios=[720 / 1280, 480 / 640]))
fig.subplots_adjust(left=0.005, right=0.995, top=0.955, bottom=0.005, wspace=0.03, hspace=0.1)
for ax, (f, t) in zip(list(axs[0]) + list(axs[1]), top + bot):
    im = Image.open(f); ax.imshow(im); ax.set_title(t, fontsize=6.6, loc="left", pad=2); ax.axis("off")
fig.savefig(_PF + "/figures_v3/fig_gazebo.png", dpi=700, facecolor="white"); fig.savefig(_PF + "/figures_v3/fig_gazebo.pdf", dpi=300)
im = Image.open(_PF + "/figures_v3/fig_gazebo.png").convert("RGB"); im.save(_PF + "/figures_v3/fig_gazebo.png", dpi=(700, 700))
print("ok")
