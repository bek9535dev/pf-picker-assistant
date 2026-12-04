"""Helpers for Gazebo/ROS 2: spawning entities and decoding images."""
import os as _os
_PF = _os.environ.get("PF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import math, numpy as np, rclpy
from gazebo_msgs.srv import SpawnEntity

ROBOT_URDF = _PF + "/urdf/robot.urdf"

def spawn(node, cli, name, xml, x, y, yaw=0.0, timeout=20.0):
    req = SpawnEntity.Request(); req.name = name; req.xml = xml
    req.initial_pose.position.x = float(x); req.initial_pose.position.y = float(y); req.initial_pose.position.z = 0.02
    req.initial_pose.orientation.z = math.sin(yaw / 2); req.initial_pose.orientation.w = math.cos(yaw / 2)
    fut = cli.call_async(req); rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
    return fut.result() is not None and fut.result().success

def img_rgb(msg):
    return np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, 3)

def img_depth(msg):
    return np.frombuffer(bytes(msg.data), np.float32).reshape(msg.height, msg.width)

def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
