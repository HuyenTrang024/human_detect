"""Test độ bền với dữ liệu thật: đọc depth khi bbox hẹp / lẫn nền, và cổng loại phép đo sai trong IMM.
Không cần ROS. Chạy: cd src/human_detection && python -m pytest test -q"""

import numpy as np
import pytest

from human_detection.tracking.depth_locator import (CameraIntrinsics, DepthLocator, DepthParams,
                                                    sample_depth_ex)
from human_detection.tracking.imm_predictor import IMMTrajectoryPredictor
from human_detection.tracking.types import Observation, TrackedPerson

INTR = CameraIntrinsics(fx=460.0, fy=460.0, cx=320.0, cy=180.0, width=640, height=360)


def scene(person_cols, person_z=3.0, bg_z=6.0):
    d = np.full((360, 640), bg_z, np.float32)
    d[100:340, person_cols[0]:person_cols[1]] = person_z
    return d


# ---------- đọc depth ----------

def test_narrow_person_does_not_read_background():
    """Người xa/nghiêng: bbox chỉ rộng 8 px. Ô cố định 21 px sẽ có đa số điểm là nền (trung vị = nền)."""
    d = scene((316, 324))
    narrow = TrackedPerson(1, (316, 100, 324, 340), 0.9)
    assert DepthLocator().locate(narrow, d, INTR).x == pytest.approx(3.0, abs=0.01)
    # ô cố định cũ (bán kính 10, trung vị thuần) sẽ sai: chỉ 9/21 cột là người
    old = np.median(d[186:207, 310:331])
    assert old == pytest.approx(6.0)


def test_patch_radius_scales_with_bbox_width():
    loc = DepthLocator()
    assert loc.patch_radius(8) == 3        # sàn
    assert loc.patch_radius(40) == 6
    assert loc.patch_radius(200) == 10     # trần


def test_nearest_surface_wins_when_patch_mixes_person_and_background():
    """Ô rộng (ép bán kính 10) có cả người và nền: lấy bề mặt gần (người), không lấy trung vị chung."""
    d = np.full((360, 640), 6.0, np.float32)
    d[:, 316:326] = 3.0                    # khoảng 45% số điểm lấy mẫu là người
    assert sample_depth_ex(d, 320, 180, DepthParams(), radius=10).z == pytest.approx(3.0)


def test_tiny_near_surface_is_ignored_as_noise():
    """Chỉ ~9% điểm là bề mặt gần (dây điện, ngón tay...): dưới cluster_min_frac nên không chọn."""
    d = np.full((360, 640), 6.0, np.float32)
    d[:, 319:322] = 3.0
    assert sample_depth_ex(d, 320, 180, DepthParams(), radius=10).z == pytest.approx(6.0)


def test_spread_inflates_observation_std():
    d = scene((280, 360), person_z=3.0)
    d[150:250, 300:340] += np.random.default_rng(0).normal(0, 0.15, (100, 40)).astype(np.float32)
    person = TrackedPerson(2, (280, 100, 360, 340), 0.9)
    clean = DepthLocator().locate(person, scene((280, 360)), INTR).std
    noisy = DepthLocator().locate(person, d, INTR).std
    assert noisy > clean


# ---------- cổng loại phép đo ----------

def feed_walk(pred, seconds, x_of_t, start=0.0, fps=10, noise=0.0):
    out = []
    for i in range(int(seconds * fps)):
        t = start + i / fps
        out = pred.update(t, [Observation(1, x_of_t(t), 0.0, 0.05)])
    return out


def test_single_outlier_does_not_corrupt_velocity():
    pred = IMMTrajectoryPredictor()
    feed_walk(pred, 3.0, lambda t: 5.0 - 1.0 * t)               # đi về robot 1 m/s
    out = pred.update(3.0, [Observation(1, 5.0 - 3.0 + 2.5, 0.0, 0.05)])   # một phép đo nhảy +2.5 m
    tr = out[0]
    assert abs(tr.x - 2.0) < 0.3
    assert tr.vx == pytest.approx(-1.0, abs=0.3)


def test_without_gate_same_outlier_corrupts_velocity():
    """Đối chứng: tắt cổng thì cùng phép đo sai làm vận tốc hỏng."""
    pred = IMMTrajectoryPredictor(gate_chi2=0)
    feed_walk(pred, 3.0, lambda t: 5.0 - 1.0 * t)
    tr = pred.update(3.0, [Observation(1, 4.5, 0.0, 0.05)])[0]
    assert abs(tr.vx + 1.0) > 0.5


def test_persistent_shift_is_accepted_after_max_rejects():
    pred = IMMTrajectoryPredictor()
    feed_walk(pred, 2.0, lambda t: 5.0)                          # đứng yên ở x = 5
    out = []
    for i in range(15):                                          # đột ngột đứng ở x = 8 và ở đó mãi
        out = pred.update(2.0 + i / 10, [Observation(1, 8.0, 0.0, 0.05)])
    assert out and out[0].x == pytest.approx(8.0, abs=0.3)


def test_mahalanobis_grows_with_distance():
    pred = IMMTrajectoryPredictor()
    f = pred._new_filter(Observation(1, 1.0, 0.0, 0.05))
    f.predict(0.1)
    near = f.mahalanobis2_xy(1.02, 0.0, 0.05)
    far = f.mahalanobis2_xy(3.0, 0.0, 0.05)
    assert far > near > 0
