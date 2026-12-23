"""Test nguy cơ va chạm (không cần ROS). Chạy: cd src/human_detection && python -m pytest test -q"""

from human_detection.tracking.collision_risk import (DANGER, SAFE, WARN, RiskParams, assess_all,
                                                      assess_person, worst_level)
from human_detection.tracking.imm_predictor import IMMParams, IMMTrajectoryPredictor
from human_detection.tracking.types import Observation, PersonTrajectory, PredictedPoint


def walk(x0, y0, vx, vy, seconds=3.0, fps=10, track_id=1, accel_std=1.0):
    """Quỹ đạo dự đoán sau khi quan sát một người đi thẳng đều (có sai số đo nhỏ)."""
    pred = IMMTrajectoryPredictor(params=IMMParams(cv_accel_std=accel_std, ct_accel_std=accel_std))
    out = []
    for i in range(int(seconds * fps)):
        t = i / fps
        out = pred.update(t, [Observation(track_id, x0 + vx * t, y0 + vy * t, 0.05)])
    assert out, "predictor chưa xuất quỹ đạo"
    return out[0]


def test_person_walking_into_robot_is_danger():
    assert assess_person(walk(3.5, 0.0, -1.0, 0.0)).level == DANGER


def test_far_stationary_person_is_safe():
    assert assess_person(walk(5.0, 0.0, 0.0, 0.0)).level == SAFE


def test_person_walking_away_is_safe():
    assert assess_person(walk(2.0, 0.0, 1.0, 0.0)).level == SAFE


def test_person_crossing_far_ahead_is_safe():
    assert assess_person(walk(4.0, 2.0, 0.0, -1.0)).level == SAFE


def test_robot_driving_into_stationary_person_is_danger():
    traj = walk(2.5, 0.0, 0.0, 0.0)
    assert assess_person(traj, robot_vx=0.0).level == SAFE
    assert assess_person(traj, robot_vx=1.0).level == DANGER


def test_no_false_alarm_for_standing_person_at_2_5m_with_default_params():
    """Hồi quy: sigma_k = 1.0 từng làm người đứng yên cách 2.5 m bị DANGER dù robot đứng yên."""
    assert assess_person(walk(2.5, 0.0, 0.0, 0.0)).level == SAFE
    assert assess_person(walk(2.0, 0.0, 0.0, 0.0)).level == WARN


def test_robot_driving_away_from_person_behind_is_safe():
    # người ĐỨNG PHÍA SAU robot (x < 0), robot chạy tới trước -> càng xa
    assert assess_person(walk(-3.0, 0.0, 0.0, 0.0), robot_vx=1.0).level == SAFE


def test_fast_close_pass_is_not_skipped_by_coarse_prediction_steps():
    """Điểm dự đoán cách nhau 0.25 s; người chạy nhanh lướt qua robot giữa hai điểm vẫn phải bị bắt."""
    fut = [PredictedPoint(0.25 * k, 2.0 - 8.0 * 0.25 * k, 0.0, 0.0) for k in range(1, 9)]   # -8 m/s dọc trục x
    traj = PersonTrajectory(track_id=1, stamp=0.0, hits=10, coasting=False, x=2.0, y=0.0, vx=-8.0, vy=0.0,
                            future=fut)
    assert assess_person(traj, params=RiskParams(sigma_k=0.0)).level == DANGER


def test_sigma_makes_assessment_more_cautious():
    traj = PersonTrajectory(1, 0.0, 10, False, 4.0, 0.0, 0.0, 0.0,
                            future=[PredictedPoint(2.0, 4.0, 0.0, 3.0)])
    assert assess_person(traj, params=RiskParams(sigma_k=0.0)).level == SAFE
    assert assess_person(traj, params=RiskParams(sigma_k=1.0)).level in (WARN, DANGER)


def test_no_future_points_uses_current_position():
    traj = PersonTrajectory(1, 0.0, 10, False, 0.5, 0.0, 0.0, 0.0, future=[])
    assert assess_person(traj).level == DANGER


def test_empty_is_safe_and_worst_level_wins():
    assert assess_all([]) == (SAFE, [])
    near, far = walk(3.5, 0.0, -1.0, 0.0, track_id=1), walk(5.0, 0.0, 0.0, 0.0, track_id=2)
    level, risks = assess_all([far, near])
    assert level == DANGER and risks[0].track_id == 1       # nguy hiểm nhất đứng đầu
    assert worst_level(risks) == DANGER


def test_to_dict_is_json_friendly():
    import json
    d = assess_person(walk(3.5, 0.0, -1.0, 0.0)).to_dict()
    assert set(d) == {"id", "level", "min_dist", "t_min"} and json.dumps(d)
