"""Chạy chính TrajectoryNode với config/trajectory_params.yaml của robot, ROS được giả lập (không cần cài ROS).
Kiểm tra: đúng thông số camera TRƯỚC của robot, không nhầm camera khác, và ra quỹ đạo IMM hệ odom."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

PARAMS = yaml.safe_load((Path(__file__).parents[1] / "config" / "trajectory_params.yaml").read_text(
    encoding="utf-8"))["trajectory_node"]["ros__parameters"]
FRONT = (454.13995361328125, 453.8622131347656, 328.9217834472656, 186.5237274169922)   # camera_intrinsics.log
REAR = (453.7851257324219, 453.6475524902344, 321.25506591796875, 179.57740783691406)
NODE = "human_detection.nodes.trajectory_node"


class FakeNode:
    def __init__(self, name):
        self.params, self.subs, self.pubs, self.log = {}, {}, {}, MagicMock()

    def declare_parameter(self, name, default):
        self.params[name] = PARAMS.get(name, default)

    def get_parameter(self, name):
        return NS(value=self.params[name])

    def create_subscription(self, _type, topic, cb, _qos):
        self.subs[topic] = cb

    def create_publisher(self, _type, topic, _qos):
        self.pubs[topic] = MagicMock()
        return self.pubs[topic]

    def create_timer(self, *_):
        pass

    def get_logger(self):
        return self.log


@pytest.fixture
def node(monkeypatch):
    names = ("rclpy", "rclpy.node", "rclpy.qos", "geometry_msgs", "geometry_msgs.msg", "nav_msgs", "nav_msgs.msg",
             "sensor_msgs", "sensor_msgs.msg", "std_msgs", "std_msgs.msg", "visualization_msgs",
             "visualization_msgs.msg", "vision_msgs", "vision_msgs.msg")
    for n in names:
        m = ModuleType(n)
        m.__getattr__ = lambda attr: MagicMock()
        monkeypatch.setitem(sys.modules, n, m)
    sys.modules["rclpy.node"].Node = FakeNode
    sys.modules["std_msgs.msg"].String = lambda data: NS(data=data)
    monkeypatch.delitem(sys.modules, NODE, raising=False)
    yield importlib.import_module(NODE).TrajectoryNode()
    sys.modules.pop(NODE, None)


def stamp(t):
    return NS(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


def info(k, frame):
    fx, fy, cx, cy = k
    return NS(header=NS(frame_id=frame), k=[fx, 0, cx, 0, fy, cy, 0, 0, 1], width=640, height=360)


def used(node):
    i = node._intr
    return i.fx, i.fy, i.cx, i.cy


def test_fallback_is_robot_front_camera(node):
    assert used(node) == pytest.approx(FRONT)


@pytest.mark.parametrize("topic", ["/image_front/camera_info", "/camera_front/camera_info", "/camera_info"])
def test_either_topic_name_works(node, topic):
    k = (455.0, 455.0, 329.0, 187.0)
    node.subs[topic](info(k, "camera_front_link"))
    assert used(node) == k and node._info_topic == topic


def test_other_camera_is_rejected(node):
    node.subs["/camera_info"](info(REAR, "camera_rear_link"))
    assert used(node) == pytest.approx(FRONT) and node._info_topic is None
    assert node.log.warn.called


def test_first_valid_topic_is_kept(node):
    node.subs["/image_front/camera_info"](info(FRONT, "camera_front_link"))
    node.subs["/camera_info"](info(REAR, "camera_front_link"))
    assert used(node) == FRONT


def test_robot_pipeline_outputs_imm_trajectory(node):
    """Robot tiến 0,5 m/s, người đứng yên cách camera 3 m lúc đầu, lệch trái 0,5 m: toạ độ odom phải đứng yên."""
    node.subs["/image_front/camera_info"](info(FRONT, "camera_front_link"))
    fx, _, cx, _ = FRONT
    for i in range(20):
        t = 100 + i / 10
        rx, z = 0.5 * i / 10, 3.0 - 0.5 * i / 10
        node.subs["/odom"](NS(header=NS(stamp=stamp(t), frame_id="odom"),
                              pose=NS(pose=NS(position=NS(x=rx, y=0.0), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))),
                              twist=NS(twist=NS(linear=NS(x=0.5, y=0.0), angular=NS(z=0.0)))))
        depth = np.full((360, 640), int(z * 1000), np.uint16)
        node.subs["/depth_front"](NS(header=NS(stamp=stamp(t)), data=depth.tobytes(), width=640, height=360,
                                     step=1280, encoding="16UC1", is_bigendian=0))
        det = NS(id="7", results=[], bbox=NS(center=NS(position=NS(x=cx - fx * 0.5 / z, y=180.0)),
                                            size_x=80.0, size_y=300.0))
        node.subs["/people/tracks"](NS(header=NS(stamp=stamp(t)), detections=[det]))
    out = json.loads(node.pubs["/people/trajectories"].publish.call_args[0][0].data)
    p = out["people"][0]
    assert out["status"] == "OK" and p["id"] == 7 and set(p["modes"]) == {"CV", "CA", "CT"}
    assert p["x"] == pytest.approx(3.0 + 0.29735, abs=0.05) and p["y"] == pytest.approx(0.5, abs=0.05)
    assert p["speed"] < 0.1 and len(p["future"]) == 8 and p["future"][-1]["t"] == pytest.approx(2.0)


def test_real_odom_sample(node):
    """Mẫu /odom thật của robot (odom/odom_mau_that.txt): frame map, quay ~88 độ, đang tiến 0,6066 m/s."""
    t = 1792051624.838156877
    st = NS(sec=1792051624, nanosec=838156877)
    node.subs["/odom"](NS(header=NS(stamp=st, frame_id="map"), child_frame_id="base_link",
                          pose=NS(pose=NS(position=NS(x=-2.7046, y=3.1421, z=0.0),
                                          orientation=NS(x=0.0, y=0.0, z=0.6976, w=0.7165))),
                          twist=NS(twist=NS(linear=NS(x=0.6066, y=-0.0153, z=0.0),
                                            angular=NS(x=0.0, y=0.0, z=-0.0096)))))
    node.subs["/people/tracks"](NS(header=NS(stamp=st), detections=[]))
    out = json.loads(node.pubs["/people/trajectories"].publish.call_args[0][0].data)
    assert out["status"] == "OK" and out["frame"] == "map"
    assert out["robot"] == {"x": -2.705, "y": 3.142, "yaw_deg": pytest.approx(88.5, abs=0.1), "vx": 0.607}
    # người cách tâm robot 2 m phía trước: robot nhìn dọc +y của map
    assert node._odom.pose_at(t).base_to_world(2.0, 0.0) == pytest.approx((-2.651, 5.141), abs=0.01)
