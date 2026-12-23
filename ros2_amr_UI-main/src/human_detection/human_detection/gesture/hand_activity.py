"""
hand_activity.py - Bộ lọc RẺ "người này có đang giơ tay / làm động tác không", dùng lúc CHƯA khoá người chủ.

Vì sao cần: DD-Net cần cửa sổ 3,2 s khung xương của MỘT người. Có nhiều người trong khung mà chạy cử chỉ cho tất cả
thì nặng (mỗi người một lần MediaPipe Pose mỗi frame); lần lượt từng người thì chậm (người thứ 3 chờ > 10 s).
Cách ở đây: chạy pose THƯA (scan_hz, vài lần/giây) cho vài người gần nhất, chỉ xem tay có đưa lên/đưa ngang không.
Ai "active" thì TargetSelector chuyển ứng viên sang người đó, và DD-Net chỉ chạy cho đúng người đó.

Luật (toạ độ ảnh, y hướng xuống; thước đo = độ dài thân vai -> hông):
    giơ tay    : cổ tay cao hơn vai + raise_margin * thân   (tay buông khi đi bộ nằm ngang hông -> không tính)
    đưa ngang  : cổ tay cách vai cùng bên theo phương ngang > extend_ratio * thân
Một người "active" khi trong window_sec gần nhất có ít nhất min_hits lần quét thấy giơ tay / đưa ngang.

Python thuần, không import ROS. Thời gian do nơi gọi truyền vào (giây).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Iterable, Optional, Sequence, Tuple

# chỉ số khớp MediaPipe Pose (33 khớp)
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24

Keypoints = Sequence[Tuple[float, float, float]]     # 33 x (x, y, visibility), toạ độ ảnh gốc


def arm_up(kps: Optional[Keypoints], raise_margin: float = 0.25, extend_ratio: float = 0.9,
           min_vis: float = 0.5) -> bool:
    """True nếu ít nhất một tay đang giơ lên hoặc đưa ngang (một frame)."""
    if kps is None or len(kps) < 25:
        return False
    ls, rs, lh, rh = kps[L_SHOULDER], kps[R_SHOULDER], kps[L_HIP], kps[R_HIP]
    if min(ls[2], rs[2]) < min_vis:
        return False
    sx, sy = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2
    if min(lh[2], rh[2]) >= min_vis:
        torso = abs((lh[1] + rh[1]) / 2 - sy)
    else:                                   # không thấy hông (đứng gần): ước lượng thân ~ 1,5 lần bề rộng vai
        torso = 1.5 * abs(ls[0] - rs[0])
    if torso < 1.0:
        return False
    for wrist, shoulder in ((kps[L_WRIST], ls), (kps[R_WRIST], rs)):
        if wrist[2] < min_vis:
            continue
        if wrist[1] < shoulder[1] + raise_margin * torso:
            return True
        if abs(wrist[0] - shoulder[0]) > extend_ratio * torso and abs(wrist[0] - sx) > abs(shoulder[0] - sx):
            return True
    return False


class HandActivity:
    """Nhớ kết quả arm_up() của từng track_id theo thời gian, trả về những ai đang "active"."""

    def __init__(self, window_sec: float = 1.5, min_hits: int = 2, raise_margin: float = 0.25,
                 extend_ratio: float = 0.9, forget_sec: float = 3.0):
        self.window_sec = window_sec
        self.min_hits = min_hits
        self.raise_margin = raise_margin
        self.extend_ratio = extend_ratio
        self.forget_sec = forget_sec
        self._hist: Dict[int, Deque[Tuple[float, bool]]] = {}

    def reset(self) -> None:
        self._hist.clear()

    def observe(self, track_id: int, kps: Optional[Keypoints], now: float) -> bool:
        """Ghi một lần quét của track_id. Trả về arm_up của lần này."""
        up = arm_up(kps, self.raise_margin, self.extend_ratio)
        h = self._hist.setdefault(int(track_id), deque())
        h.append((now, up))
        while h and h[0][0] < now - self.window_sec:
            h.popleft()
        return up

    def active_ids(self, now: float, alive: Optional[Iterable[int]] = None) -> set:
        """ID đang active. alive: chỉ xét các ID này (người còn trong khung); ID lâu không quét bị quên."""
        alive_set = None if alive is None else set(alive)
        out = set()
        for tid in list(self._hist):
            h = self._hist[tid]
            if not h or now - h[-1][0] > self.forget_sec:
                del self._hist[tid]
                continue
            if alive_set is not None and tid not in alive_set:
                continue
            if sum(1 for t, up in h if up and t >= now - self.window_sec) >= self.min_hits:
                out.add(tid)
        return out
