"""
position_check.py - Đánh giá người đang đứng đúng chỗ để nhận diện cử chỉ hay chưa.

Chỉ nhìn bbox người (YOLO) và các khớp MediaPipe, không đụng tới model:
    TOO_CLOSE   bbox chạm mép trên/trái/phải ảnh, hoặc bbox quá cao, hoặc khớp tay/đầu ra ngoài ảnh
    TOO_FAR     bbox quá thấp so với chiều cao ảnh
    OFF_CENTER  tâm bbox lệch xa giữa ảnh (chỉ xét khi khoảng cách đã ổn)
    OK
    None        không có người

    checker = PositionChecker()
    raw = checker.evaluate(person_box, (H, W), keypoints_full)   # mỗi frame
    state, announce = checker.update(raw, now)                   # làm ổn định + quyết định có nên báo
    if announce: print(MESSAGES[state])
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from . import config
from .skeleton_adapter import L_ELBOW, L_SHOULDER, L_WRIST, NOSE, R_ELBOW, R_SHOULDER, R_WRIST

OK, TOO_CLOSE, TOO_FAR, OFF_CENTER = "OK", "TOO_CLOSE", "TOO_FAR", "OFF_CENTER"

MESSAGES = {
    OK: "Vị trí tốt, có thể làm cử chỉ.",
    TOO_CLOSE: "Đứng gần quá, hãy đứng xa camera ra.",
    TOO_FAR: "Đứng xa quá, hãy lại gần camera hơn chút.",
    OFF_CENTER: "Hãy đứng vào giữa khung hình.",
}

# Khớp cần nằm trong ảnh để cử chỉ tay đọc được
_REQUIRED = (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST)


class PositionChecker:
    def __init__(self, min_h: float = config.POS_MIN_HEIGHT_RATIO,
                 max_h: float = config.POS_MAX_HEIGHT_RATIO,
                 edge_px: float = config.POS_EDGE_MARGIN_PX,
                 close_edges: Sequence[str] = config.POS_EDGES_TOO_CLOSE,
                 max_offset: float = config.POS_MAX_CENTER_OFFSET,
                 hold_sec: float = config.POS_HOLD_SEC,
                 repeat_sec: float = config.POS_REPEAT_SEC):
        self.min_h, self.max_h, self.edge_px = min_h, max_h, edge_px
        self.close_edges, self.max_offset = tuple(close_edges), max_offset
        self.hold_sec, self.repeat_sec = hold_sec, repeat_sec
        self.reset()

    def reset(self) -> None:
        self._stable: Optional[str] = None      # trạng thái đã ổn định
        self._cand: Optional[str] = None
        self._cand_since = 0.0
        self._last_announce = 0.0
        self.last_info = ""                     # số đo của frame gần nhất, để debug

    # ------------------------------------------------------------------
    def evaluate(self, person_box, frame_hw: Tuple[int, int], keypoints=None) -> Optional[str]:
        """Trạng thái THÔ của một frame. person_box = (x1,y1,x2,y2) toạ độ ảnh gốc; None = không có người."""
        if person_box is None:
            self.last_info = "no person"
            return None
        H, W = frame_hw
        x1, y1, x2, y2 = (float(v) for v in person_box)
        ratio = (y2 - y1) / H
        offset = abs(0.5 * (x1 + x2) - 0.5 * W) / W

        touched = [name for name, hit in (("top", y1 <= self.edge_px), ("bottom", y2 >= H - self.edge_px),
                                          ("left", x1 <= self.edge_px), ("right", x2 >= W - self.edge_px)) if hit]
        out_joints = 0
        if keypoints is not None and len(keypoints) >= 33:
            out_joints = sum(1 for i in _REQUIRED
                             if not (0 <= keypoints[i][0] <= W and 0 <= keypoints[i][1] <= H))

        self.last_info = (f"h={ratio:.2f} (ok {self.min_h:.2f}-{self.max_h:.2f}) off={offset:.2f} "
                          f"edges={','.join(touched) or '-'} joints_out={out_joints}")

        if ratio > self.max_h or out_joints > 0 or any(e in self.close_edges for e in touched):
            return TOO_CLOSE
        if ratio < self.min_h:
            return TOO_FAR
        if offset > self.max_offset:
            return OFF_CENTER
        return OK

    def update(self, raw: Optional[str], now: float) -> Tuple[Optional[str], bool]:
        """
        Làm ổn định trạng thái thô (phải giữ hold_sec mới đổi) và cho biết có nên báo ra terminal không.
        Báo khi trạng thái ổn định vừa đổi, hoặc khi còn sai vị trí và đã quá repeat_sec kể từ lần báo trước.
        """
        if raw != self._cand:
            self._cand, self._cand_since = raw, now
        changed = False
        if raw != self._stable and now - self._cand_since >= self.hold_sec:
            was_none = self._stable is None
            self._stable, changed = raw, True
            if raw is None or (was_none and raw == OK):     # mới vào khung và đã ổn: không cần báo
                changed = False
        announce = False
        if self._stable not in (None, OK):
            announce = changed or now - self._last_announce >= self.repeat_sec
        elif changed:
            announce = True                                  # vừa chuyển sang OK từ trạng thái sai
        if announce:
            self._last_announce = now
        return self._stable, announce
