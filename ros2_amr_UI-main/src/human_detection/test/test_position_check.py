"""Test kiểm tra vị trí đứng (không cần ROS)."""

from human_detection.gesture.position_check import (OFF_CENTER, OK, TOO_CLOSE, TOO_FAR, PositionChecker)

H, W = 360, 640


def box(cx_ratio=0.5, h_ratio=0.7):
    h = h_ratio * H
    cx, w = cx_ratio * W, 0.25 * h
    y1 = 0.5 * (H - h)
    return (cx - w / 2, y1, cx + w / 2, y1 + h)


def test_ok_in_middle():
    assert PositionChecker().evaluate(box(), (H, W)) == OK


def test_too_far_and_too_close_by_height():
    c = PositionChecker()
    assert c.evaluate(box(h_ratio=0.2), (H, W)) == TOO_FAR
    assert c.evaluate(box(h_ratio=0.99), (H, W)) == TOO_CLOSE


def test_off_center():
    assert PositionChecker().evaluate(box(cx_ratio=0.9), (H, W)) == OFF_CENTER


def test_touching_top_edge_is_too_close():
    x1, _, x2, y2 = box()
    assert PositionChecker().evaluate((x1, 0, x2, y2), (H, W)) == TOO_CLOSE


def test_no_person_is_none():
    assert PositionChecker().evaluate(None, (H, W)) is None


def test_state_needs_to_hold_before_changing_and_announces_once():
    c = PositionChecker(hold_sec=0.7, repeat_sec=3.0)
    state, announce = c.update(OK, 0.0)                # mới vào khung và ổn: không báo
    state, announce = c.update(OK, 1.0)
    assert (state, announce) == (None, False) or state == OK
    for t in (2.0, 2.2, 2.4):                          # vừa chuyển sang TOO_FAR, chưa giữ đủ 0.7 s
        state, announce = c.update(TOO_FAR, t)
    assert state != TOO_FAR
    state, announce = c.update(TOO_FAR, 3.2)
    assert state == TOO_FAR and announce
    assert c.update(TOO_FAR, 3.5)[1] is False          # chưa tới repeat_sec -> không nhắc lại
    assert c.update(TOO_FAR, 6.5)[1] is True           # quá repeat_sec -> nhắc lại
