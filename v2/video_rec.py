"""Video recording of a closed-loop episode (demonstration only; not used in the evaluation).
Enabled by PF_VIDEO=<dir>: runner.py adds a chase camera to the robot model and an overhead camera to the world, and
this module writes, at every control step (10 Hz of simulation time), the frames of the overhead camera, the chase
camera and the robot RGB-D camera to three MP4 files plus a CSV of the frame times."""
import os, cv2, numpy as np
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data

CHASE_XML = """
  <link name="chase_cam_link"/>
  <joint name="chase_cam_joint" type="fixed"><parent link="base_link"/><child link="chase_cam_link"/>
    <origin xyz="-2.8 0 2.3" rpy="0 0.52 0"/></joint>
  <gazebo reference="chase_cam_link">
    <sensor name="chase_cam" type="camera"><update_rate>10</update_rate>
      <camera><horizontal_fov>1.35</horizontal_fov><image><width>960</width><height>540</height></image>
        <clip><near>0.1</near><far>60</far></clip></camera>
      <plugin filename="libgazebo_ros_camera.so" name="chase_cam_plugin"><camera_name>chase</camera_name><frame_name>chase_cam_link</frame_name></plugin>
    </sensor>
  </gazebo>
"""

def top_xml():
    return ("<model name='view_top'><static>true</static><pose>0 0 17.5 0 1.5708 1.5708</pose><link name='l'>"
            "<sensor type='camera' name='top'><update_rate>10</update_rate><camera><horizontal_fov>1.22</horizontal_fov>"
            "<image><width>960</width><height>645</height></image><clip><near>0.1</near><far>80</far></clip></camera>"
            "<plugin name='top_p' filename='libgazebo_ros_camera.so'><camera_name>top</camera_name><frame_name>top</frame_name></plugin>"
            "</sensor></link></model>\n")

def add_chase(urdf):
    return urdf.replace("</robot>", CHASE_XML + "</robot>")

def _img(m):
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding.lower().startswith("rgb") else a.copy()

class Recorder:
    def __init__(self, node, out):
        self.out = out; os.makedirs(out, exist_ok=True); self.msg = {}; self.W = {}; self.n = 0
        for c in ("top", "chase"):
            node.create_subscription(Image, f"/{c}/image_raw", lambda m, c=c: self.msg.__setitem__(c, m), qos_profile_sensor_data)
        self.tf = open(f"{out}/frame_times.csv", "w"); self.tf.write("frame,t\n")

    def frame(self, node):
        if node.rgb is None or any(c not in self.msg for c in ("top", "chase")):
            return
        imgs = {"top": _img(self.msg["top"]), "chase": _img(self.msg["chase"]), "robot": _img(node.rgb)}
        for c, im in imgs.items():
            if c not in self.W:
                self.W[c] = cv2.VideoWriter(f"{self.out}/{c}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (im.shape[1], im.shape[0]))
            self.W[c].write(im)
        self.tf.write(f"{self.n},{node.t:.2f}\n"); self.n += 1

    def close(self):
        for w in self.W.values():
            w.release()
        self.tf.close()
