"""Bài test tổng hợp trên robot: TrajectoryNode thật (ROS giả lập) -> giao diện test_cam_gui; và people_tracking.launch.py."""

import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest

from human_detection.tools.robot_test_core import CSV_HEADER, GestureState, RobotTestSession
from human_detection.tracking.types import TrackedPerson
from test_trajectory_node import FRONT, info, node, stamp  # noqa: F401  (node = fixture)

PKG = Path(__file__).parents[1]
IMG = np.zeros((360, 640, 3), np.uint8)


def drive(node, session, g, n=60, v=0.5, person_v=0.0, odom=True, hz=10):  # noqa: F811
    """Robot tiến v (m/s); người bắt đầu cách camera 5 m, lệch trái 0,5 m, đi person_v dọc trục x."""
    fx, _, cx, _ = FRONT
    rows = []
    node.subs["/image_front/camera_info"](info(FRONT, "camera_front_link"))
    for i in range(n):
        t = 100 + i / hz
        rx, z = v * i / hz, 5.0 + (person_v - v) * i / hz
        if odom:
            node.subs["/odom"](NS(header=NS(stamp=stamp(t), frame_id="map"),
                                  pose=NS(pose=NS(position=NS(x=rx, y=0.0), orientation=NS(x=0., y=0., z=0., w=1.))),
                                  twist=NS(twist=NS(linear=NS(x=v, y=0.0), angular=NS(z=0.0)))))
        depth = np.full((360, 640), int(z * 1000), np.uint16)
        node.subs["/depth_front"](NS(header=NS(stamp=stamp(t)), data=depth.tobytes(), width=640, height=360,
                                     step=1280, encoding="16UC1", is_bigendian=0))
        u = cx - fx * 0.5 / z
        det = NS(id="7", results=[], bbox=NS(center=NS(position=NS(x=u, y=180.0)), size_x=80.0, size_y=300.0))
        node.subs["/people/tracks"](NS(header=NS(stamp=stamp(t)), detections=[det]))
        tracks = [TrackedPerson(7, (u - 40, 30, u + 40, 330), 0.9)]
        session.on_tracks(tracks)
        msg = json.loads(node.pubs["/people/trajectories"].publish.call_args[0][0].data)
        rows += session.update(msg, g, 0.1)
        assert session.draw_map(360).shape == (360, 420, 3)
    return rows


def test_three_parts_together_with_moving_robot(node):  # noqa: F811
    s, g = RobotTestSession(), GestureState(command="MoveForward", raw_label="MoveForward", raw_prob=0.9,
                                            target_id=7, target_state="LOCKED", risk_level="SAFE")
    s.on_target(7)
    for c in ("None", "Start", "Start", "MoveForward"):
        s.on_command(c)
    rows = drive(node, s, g)
    assert all(len(r) == len(CSV_HEADER) for r in rows)
    last = dict(zip(CSV_HEADER, rows[-1]))
    assert last["track_id"] == 7 and last["is_commander"] == 1 and last["gesture"] == "MoveForward"
    assert last["x"] == pytest.approx(5.29735, abs=0.05) and last["rel_x"] == pytest.approx(5.29735 - 2.95, abs=0.05)
    assert np.median(s.speed_when[True]) < 0.05                      # người đứng yên dù robot chạy
    assert s.robot_path == pytest.approx(2.95, abs=0.01)
    assert s.command_changes == {"Start": 1, "MoveForward": 1} and s.commanders == [7]
    hist = np.array([xy for _, xy in s.history[7]])
    assert np.ptp(hist, axis=0).max() < 0.05
    text = s.report("odom=/odom")
    assert "'map'" in text and "Doc duoc depth: 60/60" in text and "ID7=60" in text


def test_prediction_beats_standing_still_for_walking_person(node):  # noqa: F811
    s = RobotTestSession()
    drive(node, s, GestureState(), v=0.3, person_v=-0.5)
    pred = [p for p in s.stats.preds if p[2] == 1.0 and p[1] < 104 and p[1] > 102]
    err = [math.dist(p[3:5], s.stats._actual(p[0], p[1], p[1] + 1.0)) for p in pred]
    assert len(err) > 10 and np.mean(err) < 0.1


def test_missing_odom_is_shown_not_hidden(node):  # noqa: F811
    s, g = RobotTestSession(), GestureState(risk_level="SAFE", risk_by_id={7: "SAFE"})
    rows = drive(node, s, g, n=5, odom=False)
    assert s.last_status == "NO_ODOM" and not s.trajs and g.risk_level == "UNKNOWN"
    assert all(len(r) == len(CSV_HEADER) and r[1] == "NO_ODOM" for r in rows)
    assert "Duoi 95%" in s.report()


def test_empty_report():
    assert "Khong nhan duoc" in RobotTestSession().report()


def test_robot_rate_still_gives_trajectory_and_errors(node):  # noqa: F811
    """Robot thật chỉ ~2,5 Hz (đo 28/12): vẫn phải ra quỹ đạo và báo cáo vẫn phải có sai số."""
    s = RobotTestSession()
    drive(node, s, GestureState(), n=20, v=0.0, person_v=-0.4, hz=2.5)
    assert s.trajs and s.trajs[0].speed == pytest.approx(0.4, abs=0.1)
    err = [math.dist(p[3:5], a) for p in s.stats.preds if p[2] == 1.0 and p[1] > 104
           and (a := s.stats._actual(p[0], p[1], p[1] + 1.0))]
    assert len(err) >= 5 and np.mean(err) < 0.15
    assert "Duoi 5 Hz" in s.report()


@pytest.fixture
def gui(node, monkeypatch, tmp_path):  # noqa: F811
    sys.modules.pop("human_detection.tools.test_cam_gui", None)
    mod = importlib.import_module("human_detection.tools.test_cam_gui")
    monkeypatch.setattr(mod, "OUT", str(tmp_path))
    g = mod.Gui()
    g.count_publishers = lambda n: 1
    g.get_topic_names_and_types = lambda: [("/odometry/filtered", ["nav_msgs/msg/Odometry"])]
    return g


def test_gui_shows_and_records_all_three(node, gui, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr("time.time", lambda: 1000.0)

    class Relay(RobotTestSession):            # đẩy bản tin của drive() qua các callback của giao diện
        def update(self, msg, g, delay=None):
            gui.on_img(NS(data=IMG.tobytes(), height=360, width=640, step=1920, encoding="bgr8"))
            gui.on_name(NS(data="Start"))
            gui.on_raw(NS(data=json.dumps({"label": "Start", "prob": 0.9, "probs": {"Start": 0.9}})))
            gui.on_target(NS(data=7))
            gui.on_state(NS(data="LOCKED"))
            gui.on_tracks(NS(detections=[NS(id="7", bbox=NS(center=NS(position=NS(x=300., y=180.)),
                                                            size_x=80., size_y=300.))]))
            gui.on_traj(NS(data=json.dumps(msg)))
            gui.on_risk(NS(data=json.dumps({"level": "WARN", "people": [{"id": 7, "level": "WARN"}]})))
            return super().update(msg, g, delay)

    gui.start_rec()
    drive(node, Relay(), GestureState(), n=30)
    assert "m/s" in gui.sess.label(7)
    assert gui.draw().shape == (540, 960 + 330 + 420, 3)
    gui.stop_rec()
    out = Path(gui.folder)
    lines = (out / "test.csv").read_text("utf-8").splitlines()
    assert len(lines) > 25 and "LOCKED" in lines[-1] and "WARN" in lines[-1] and "Start" in lines[-1]
    text = (out / "bao_cao.txt").read_text("utf-8")
    assert "Start=1" in text and "ID7=30" in text
    assert len((out / "traj.jsonl").read_text("utf-8").splitlines()) == 30
    from human_detection.tools.eval_trajectory import read_frames
    assert len(read_frames([str(out / "quan_sat.csv")])[0][0]) > 20


def test_gui_tells_what_is_missing(node, gui):  # noqa: F811
    assert gui.draw().shape[1] == 960 + 330 + 420              # chưa có gì vẫn vẽ được
    gui.on_traj(NS(data=json.dumps({"stamp": 1.0, "status": "NO_ODOM", "frame": "odom", "people": []})))
    gui.draw()
    assert "/odometry/filtered" in gui.hint


@pytest.fixture
def launch_setup(monkeypatch):
    values = dict.fromkeys(("odom_topic", "cam_x", "cam_y", "cam_z", "cam_yaw_deg", "cam_pitch_deg"), "")
    mods = {"ament_index_python": {}, "ament_index_python.packages": {"get_package_share_directory": lambda _: str(PKG)},
            "launch": {"LaunchDescription": list}, "launch_ros": {},
            "launch.actions": {"DeclareLaunchArgument": lambda n, **k: n, "OpaqueFunction": lambda **k: k},
            "launch.substitutions": {"LaunchConfiguration": lambda n: NS(perform=lambda _: values[n])},
            "launch_ros.actions": {"Node": lambda **k: k}}
    for name, attrs in mods.items():
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    spec = importlib.util.spec_from_file_location("pt_launch", PKG / "launch" / "people_tracking.launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(values) == {a for a in mod.generate_launch_description() if isinstance(a, str)}

    def run(**kw):
        values.update(kw)
        return {n["name"]: n["parameters"] for n in mod.setup(None)}
    return run


def test_launch_defaults_come_from_yaml(launch_setup):
    nodes = launch_setup()
    assert set(nodes) == {"gesture_node", "trajectory_node"}
    assert all(len(p) == 1 and Path(p[0]).is_file() for p in nodes.values())


def test_launch_overrides_odom_and_camera_mount(launch_setup):
    nodes = launch_setup(odom_topic="/odometry/filtered", cam_x="0.31", cam_pitch_deg="5")
    t = nodes["trajectory_node"][1]
    assert t == {"odom_topic": "/odometry/filtered", "cam_x": 0.31, "cam_pitch_deg": 5.0}
    assert nodes["gesture_node"][1] == {"odom_topic": "/odometry/filtered"}
    assert launch_setup(odom_topic="none")["trajectory_node"][1]["odom_topic"] == ""
