"""Test phần liên kết 3 luồng (không cần ROS, camera, model):
    - TargetSelector: khoá bằng Start, nhả bằng End, chuyển ứng viên sang người giơ tay, tin ID của tracker có ReID
    - hand_activity: luật giơ tay / đưa ngang
    - McByte++: bật/tắt CMC lúc chạy

    cd ros2_amr_UI-main/src/human_detection && python -m pytest test/test_commander_link.py -q
"""

from human_detection.gesture.hand_activity import HandActivity, arm_up
from human_detection.tracking.target_selector import LOCKED, LOST, NO_TARGET, SEARCHING, TargetSelector
from human_detection.tracking.types import TrackedPerson


def P(tid, x, h=200.0, conf=0.9):
    return TrackedPerson(tid, (x, 100.0, x + h / 2, 100.0 + h), conf)


# --------------------------------------------------------------------------- khung xương giả (33 khớp MediaPipe)
def skeleton(left_wrist, right_wrist):
    k = [(0.0, 0.0, 0.0)] * 33
    k[11], k[12] = (120.0, 100.0, 1.0), (80.0, 100.0, 1.0)     # vai trái/phải
    k[23], k[24] = (115.0, 200.0, 1.0), (85.0, 200.0, 1.0)     # hông (thân dài 100 px)
    k[15], k[16] = (*left_wrist, 1.0), (*right_wrist, 1.0)
    return k


HANDS_DOWN = skeleton((122.0, 210.0), (78.0, 210.0))           # tay buông ngang hông (đi bộ)
HAND_UP = skeleton((122.0, 210.0), (78.0, 60.0))               # tay phải giơ cao hơn vai
HAND_SIDE = skeleton((122.0, 210.0), (-30.0, 110.0))           # tay phải đưa ngang


def test_arm_up_rules():
    assert not arm_up(HANDS_DOWN)
    assert arm_up(HAND_UP)
    assert arm_up(HAND_SIDE)
    assert not arm_up(None)


def test_activity_needs_several_hits_and_forgets():
    act = HandActivity(window_sec=1.5, min_hits=2, forget_sec=3.0)
    act.observe(1, HAND_UP, 0.0)
    assert act.active_ids(0.0) == set()                 # một lần thấy chưa đủ (chống nhiễu)
    act.observe(1, HAND_UP, 0.25)
    act.observe(2, HANDS_DOWN, 0.25)
    assert act.active_ids(0.25) == {1}
    assert act.active_ids(0.25, alive=[2]) == set()     # người 1 đã ra khỏi khung
    assert act.active_ids(10.0) == set()                # lâu không quét -> quên


# --------------------------------------------------------------------------- TargetSelector
def test_switch_candidate_to_person_raising_hand():
    sel = TargetSelector(min_candidate_sec=1.0, candidate_dwell_sec=5.0)
    big, small = P(1, 0, h=300), P(2, 400, h=150)
    assert sel.update([big, small], 0.0, set()) == 1     # không ai giơ tay: người gần nhất
    assert sel.update([big, small], 0.5, {2}) == 1       # chưa đủ min_candidate_sec
    assert sel.update([big, small], 1.2, {2}) == 2       # người xa giơ tay -> thành ứng viên
    assert sel.update([big, small], 1.3, {1, 2}) == 2    # ứng viên đang làm động tác: không bị giành
    assert sel.update([big, small], 4.0, {2}) == 2       # vẫn giơ tay: không bị đổi lượt dù quá dwell


def test_lock_with_start_unlock_with_end():
    sel = TargetSelector(lock_gesture="Start", unlock_gesture="End")
    people = [P(1, 0), P(2, 300)]
    sel.update(people, 0.0, {2})
    assert sel.candidate_id == 2
    assert sel.observe_command("Right", 0.1) is None     # cử chỉ khác không khoá
    assert sel.observe_command("Start", 0.2) == "LOCK"
    assert sel.state == LOCKED and sel.commander_id == 2
    assert sel.update(people, 0.3, {1}) == 2             # khoá rồi: người khác giơ tay cũng không giành được
    assert sel.observe_command("Start", 0.4) is None
    assert sel.observe_command("End", 0.5) == "UNLOCK"
    assert sel.state == SEARCHING and sel.commander_id is None


def test_trust_tracker_ids_no_guessing_and_reid_return():
    """McByte++: người chủ ra khỏi khung, người lạ có ID mới đứng đúng chỗ đó -> KHÔNG được kế thừa khoá;
    người chủ quay lại với ID cũ (ReID) -> khoá lại."""
    sel = TargetSelector(trust_tracker_ids=True, lost_grace_sec=10.0, miss_tolerance_sec=0.3)
    sel.update([P(1, 100)], 0.0)
    sel.observe_command("Start", 0.0)
    assert sel.update([], 0.1) == 1                      # trượt vài frame: vẫn coi như còn
    assert sel.update([P(7, 100)], 1.0) == NO_TARGET     # người lạ đứng đúng chỗ cũ
    assert sel.state == LOST
    assert sel.update([P(7, 100), P(1, 400)], 5.0) == 1  # người chủ quay lại, McByte++ trả ID 1
    assert sel.state == LOCKED


def test_no_reid_mode_still_guesses_new_id():
    sel = TargetSelector(trust_tracker_ids=False, lost_grace_sec=1.5)
    sel.update([P(1, 100)], 0.0)
    sel.observe_command("Start", 0.0)
    sel.update([P(1, 100)], 0.1)
    assert sel.update([P(2, 105)], 0.5) == 2             # tracker đổi ID: nối lại theo vị trí như cũ


def test_lost_timeout_releases_lock():
    sel = TargetSelector(trust_tracker_ids=True, lost_grace_sec=2.0)
    sel.update([P(1, 100)], 0.0)
    sel.observe_command("Start", 0.0)
    sel.update([P(5, 300)], 1.0)                         # frame đầu mất: còn trong miss_tolerance_sec
    sel.update([P(5, 300)], 1.5)
    assert sel.state == LOST
    sel.update([P(5, 300)], 3.5)
    assert sel.state == SEARCHING and sel.locked_id is None


# --------------------------------------------------------------------------- McByte++ CMC
def test_mcbytepp_cmc_toggle_survives_reset():
    from human_detection.tracking.mcbytepp import McBytePPTracker
    t = McBytePPTracker(cmc_method="sparseOptFlow")
    assert t.cmc_active and t.gmc is not None
    t.set_cmc_enabled(False)
    assert t.gmc is None
    t.reset()
    assert not t.cmc_active and t.gmc is None            # reset không tự bật lại
    t.set_cmc_enabled(True)
    assert t.gmc is not None
    t2 = McBytePPTracker(cmc_method="none")
    t2.set_cmc_enabled(True)
    assert not t2.cmc_active and t2.gmc is None
