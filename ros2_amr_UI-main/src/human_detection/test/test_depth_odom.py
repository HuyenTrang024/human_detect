"""Test định vị bằng depth + đổi hệ odom (không cần ROS). Chạy: cd src/human_detection && python -m pytest test -q"""

import math

import numpy as np
import pytest

from human_detection.tracking.depth_locator import (CameraIntrinsics, CameraMount, DepthLocator,
                                                    depth_msg_to_meters, pixel_depth_to_base, sample_depth)
from human_detection.tracking.odom import OdomBuffer, Pose2D, trajectory_to_base, yaw_from_quaternion
from human_detection.tracking.imm_predictor import IMMTrajectoryPredictor
from human_detection.tracking.types import Observation, TrackedPerson

INTR = CameraIntrinsics(fx=460.0, fy=460.0, cx=320.0, cy=180.0, width=640, height=360)


def project(x, y, z, mount=CameraMount()):
    """Điểm base_link -> pixel (u, v) + depth, cho camera không cúi/quay (ngược của pixel_depth_to_base)."""
    xc, yc, zc = x - mount.x, y - mount.y, z - mount.z
    return INTR.cx + INTR.fx * (-yc) / xc, INTR.cy + INTR.fy * (-zc) / xc, xc


def test_center_pixel_is_straight_ahead():
    x, y, _ = pixel_depth_to_base(320, 180, 3.0, INTR, CameraMount(z=0.5))
    assert x == pytest.approx(3.0) and y == pytest.approx(0.0)


def test_pixel_right_of_center_is_negative_y():
    x, y, _ = pixel_depth_to_base(320 + 46, 180, 2.0, INTR, CameraMount())
    assert x == pytest.approx(2.0) and y == pytest.approx(-0.2)


def test_round_trip_with_mount_offset():
    mount = CameraMount(x=0.25, y=0.1, z=0.6)
    u, v, z = project(2.5, 0.7, 1.0, mount)
    x, y, zz = pixel_depth_to_base(u, v, z, INTR, mount)
    assert (x, y, zz) == pytest.approx((2.5, 0.7, 1.0))


def test_pitch_down_shortens_forward_distance():
    x, _, z = pixel_depth_to_base(320, 180, 2.0, INTR, CameraMount(z=1.0, pitch_deg=30.0))
    assert x == pytest.approx(2.0 * math.cos(math.radians(30)))
    assert z == pytest.approx(1.0 - 2.0 * math.sin(math.radians(30)))


def test_yaw_left_rotates_point_to_left():
    x, y, _ = pixel_depth_to_base(320, 180, 2.0, INTR, CameraMount(yaw_deg=90.0))
    assert x == pytest.approx(0.0, abs=1e-9) and y == pytest.approx(2.0)


def test_sample_depth_median_ignores_holes_and_outliers():
    d = np.full((360, 640), 2.0, np.float32)
    d[175:185, 315:325] = 0.0          # lỗ
    d[170:172, 300:340] = 20.0         # ngoài max_depth
    assert sample_depth(d, 320, 180) == pytest.approx(2.0)
    assert sample_depth(np.zeros((360, 640), np.float32), 320, 180) is None


def test_depth_msg_16uc1_with_row_padding():
    arr = np.array([[1000, 2500, 0], [300, 65535, 7]], dtype="<u2")
    padded = np.zeros((2, 4), "<u2")
    padded[:, :3] = arr
    out = depth_msg_to_meters(padded.tobytes(), 3, 2, 8, "16UC1")
    assert out.shape == (2, 3)
    assert out[0, 1] == pytest.approx(2.5) and out[0, 2] == 0.0


def test_locator_on_synthetic_person():
    d = np.zeros((360, 640), np.float32)
    d[100:340, 280:360] = 3.0                         # người cao, xa 3 m, giữa ảnh
    ob = DepthLocator().locate(TrackedPerson(7, (280, 100, 360, 340), 0.9), d, INTR)
    assert ob.track_id == 7 and ob.method == "depth"
    assert ob.x == pytest.approx(3.0) and abs(ob.y) < 0.01
    assert ob.std == pytest.approx(0.05 + 0.01 * 9)


def test_locator_returns_none_without_depth():
    d = np.zeros((360, 640), np.float32)
    assert DepthLocator().locate(TrackedPerson(1, (280, 100, 360, 340), 0.9), d, INTR) is None


def test_pose_round_trip():
    pose = Pose2D(x=1.0, y=-2.0, yaw=math.radians(35))
    wx, wy = pose.base_to_world(2.0, 0.5)
    assert pose.world_to_base(wx, wy) == pytest.approx((2.0, 0.5))


def test_yaw_from_quaternion():
    a = math.radians(120)
    assert yaw_from_quaternion(0, 0, math.sin(a / 2), math.cos(a / 2)) == pytest.approx(a)


def test_odom_buffer_interpolates_and_wraps_yaw():
    buf = OdomBuffer()
    buf.add(0.0, Pose2D(x=0.0, yaw=math.radians(170)))
    buf.add(1.0, Pose2D(x=1.0, yaw=math.radians(-170)))
    p = buf.pose_at(0.5)
    assert p.x == pytest.approx(0.5)
    assert abs(abs(p.yaw) - math.pi) < 1e-9            # qua 180°, không quay ngược qua 0°


def test_odom_buffer_extrapolation_limit():
    buf = OdomBuffer(max_extrap_sec=0.2)
    buf.add(0.0, Pose2D(vx=1.0))
    assert buf.pose_at(0.1).x == pytest.approx(0.1)
    assert buf.pose_at(0.5) is None


def test_stationary_person_has_zero_velocity_while_robot_drives():
    """Robot chạy 0.5 m/s về phía người đứng yên ở (4, 0) hệ odom: trong hệ robot người 'lại gần',
    nhưng sau khi đổi sang odom thì Kalman phải thấy người đứng yên."""
    pred = IMMTrajectoryPredictor(min_hits=3)
    out = []
    for i in range(30):
        t = i / 10
        pose = Pose2D(x=0.5 * t, vx=0.5)
        rx, ry = pose.world_to_base(4.0, 0.0)           # cái camera đo được (hệ robot)
        wx, wy = pose.base_to_world(rx, ry)
        out = pred.update(t, [Observation(1, wx, wy, 0.05)])
    tr = out[0]
    assert abs(tr.vx) < 0.05 and abs(tr.vy) < 0.05
    rel = trajectory_to_base(tr, Pose2D(x=0.5 * 2.9, vx=0.5))
    assert rel.x == pytest.approx(4.0 - 1.45, abs=0.05)


def test_real_odom_sample_extrapolates_with_lateral_velocity():
    """Mẫu /odom thật (odom/odom_mau_that.txt): frame map, yaw ~ 89 độ, twist vx=0.6066, vy=-0.0153 trong base_link."""
    yaw = yaw_from_quaternion(0.0, 0.0, 0.6976, 0.7165)
    assert yaw == pytest.approx(math.radians(89), abs=math.radians(1))
    buf = OdomBuffer(max_extrap_sec=0.2)
    buf.add(0.0, Pose2D(x=-2.7046, y=3.1421, yaw=yaw, vx=0.6066, vy=-0.0153, wz=-0.0096))
    p = buf.pose_at(0.1)
    # robot quay mặt ~ +y của hệ map: tiến 0.06 m thì y tăng, vy âm (sang phải) làm x tăng nhẹ
    assert p.y == pytest.approx(3.1421 + 0.1 * (0.6066 * math.sin(yaw) - 0.0153 * math.cos(yaw)), abs=1e-6)
    assert p.x == pytest.approx(-2.7046 + 0.1 * (0.6066 * math.cos(yaw) + 0.0153 * math.sin(yaw)), abs=1e-6)
