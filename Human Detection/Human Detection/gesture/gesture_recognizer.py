"""
gesture_recognizer.py - Nhận diện cử chỉ realtime bằng DD-Net đã train.

Dùng ĐÚNG các khối như lúc trích dữ liệu: PersonCropper (YOLO) -> PoseEstimator -> SkeletonAdapter,
rồi resample theo thời gian thật về fps của checkpoint và lấy cửa sổ T frame gần nhất.

    recognizer = GestureRecognizer("checkpoints/scratch_f16/best.pt")
    result = recognizer.update(frame_bgr, time.time())   # gọi mỗi frame camera
    result.label, result.prob, result.probs
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch

from . import config
from .ddnet_model import load_checkpoint
from .position_check import PositionChecker
from .person_crop import FullFrameDetector, PersonCropper, YoloPersonDetector
from .skeleton_adapter import SkeletonAdapter


@dataclass
class GestureResult:
    label: Optional[str]          # None = chưa đủ dữ liệu / không thấy người
    prob: float                   # xác suất (đã làm mượt) của label
    probs: Optional[np.ndarray]   # (C,) xác suất đã làm mượt
    person: bool                  # có người trong khung hình không
    reason: str = ""
    position: Optional[str] = None     # OK | TOO_CLOSE | TOO_FAR | OFF_CENTER | None (không có người), đã ổn định
    position_announce: bool = False    # True = nên báo người dùng ngay frame này
    position_info: str = ""            # số đo thô của frame (debug)
    track_id: Optional[int] = None     # ID ByteTrack của người đang khoá (None nếu không bật)


class GestureRecognizer:
    def __init__(self, ckpt_path: str, yolo_weights: Optional[str] = config.YOLO_WEIGHTS,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 min_ok_ratio: float = 0.6, max_gap_sec: float = 0.6, ema: float = 0.5):
        self.device = torch.device(device)
        self.model, self.meta = load_checkpoint(ckpt_path)
        self.model.to(self.device).eval()
        self.class_names: List[str] = self.meta["class_names"]
        self.T = int(self.meta["T"])
        self.fps = float(self.meta["fps"])
        self.window_sec = (self.T - 1) / self.fps
        self.min_ok_ratio = min_ok_ratio
        self.max_gap_sec = max_gap_sec
        self.ema = ema

        detector = FullFrameDetector() if yolo_weights is None else \
            YoloPersonDetector(yolo_weights, device=None if device == "cpu" else "0")
        self.cropper = PersonCropper(detector, use_tracking=config.USE_BYTETRACK)
        from .pose_estimate import PoseEstimator
        self.pose = PoseEstimator(model_complexity=0 if "lite" in str(self.meta.get("pose_model", "lite")) else 1)
        self.adapter = SkeletonAdapter()
        self.position = PositionChecker()
        self._pos_box: Optional[np.ndarray] = None       # bbox người + khớp của frame vừa xử lý
        self._pos_kps = None

        self._buf: Deque[Tuple[float, np.ndarray]] = deque()   # (t, joints) chỉ frame ok
        self._frames: Deque[Tuple[float, bool]] = deque()      # (t, ok) mọi frame, để tính ok_ratio
        self._probs: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.cropper.reset()
        self.adapter.reset()
        self.position.reset()
        self._buf.clear()
        self._frames.clear()
        self._probs = None

    # ------------------------------------------------------------------
    def _process_frame(self, frame_bgr: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        crop = self.cropper.process(frame_bgr)
        self._pos_box, self._pos_kps = (None if crop is None else crop.person_box), None
        if crop is None or crop.crop.size == 0:
            self.adapter.reset()          # mất người -> quên vị trí/thước đo cũ (giống lúc trích dữ liệu)
            return False, None
        kps = self.pose.get_keypoints(crop.crop)
        if kps is None:
            return True, None
        full = [(x + crop.offset[0], y + crop.offset[1], v) for x, y, v in kps]
        self._pos_kps = full
        res = self.adapter.convert(full)
        return True, (None if res is None else np.asarray(res.joints, np.float32))

    def _make_window(self, now: float) -> Tuple[Optional[np.ndarray], str]:
        """Resample các frame ok trong cửa sổ gần nhất về lưới đều `fps` (giống resample_by_time)."""
        t0 = now - self.window_sec
        while self._buf and self._buf[0][0] < t0 - 1.0:
            self._buf.popleft()
        while self._frames and self._frames[0][0] < t0:
            self._frames.popleft()
        if len(self._buf) < 2 or self._buf[0][0] > t0 + self.max_gap_sec:
            return None, "đang thu thập frame"
        in_win = [ok for _, ok in self._frames]
        if not in_win or np.mean(in_win) < self.min_ok_ratio:
            return None, "quá ít frame dùng được"
        if now - self._buf[-1][0] > self.max_gap_sec:
            return None, "mất khung xương"
        t = np.array([b[0] for b in self._buf])
        j = np.stack([b[1] for b in self._buf]).reshape(len(t), -1)
        grid = t0 + np.arange(self.T) / self.fps
        out = np.stack([np.interp(grid, t, j[:, c]) for c in range(j.shape[1])], 1)
        return out.reshape(self.T, -1, 2).astype(np.float32), ""

    # ------------------------------------------------------------------
    @torch.no_grad()
    def update(self, frame_bgr: np.ndarray, t: float) -> GestureResult:
        person, joints = self._process_frame(frame_bgr)
        raw_pos = self.position.evaluate(self._pos_box, frame_bgr.shape[:2], self._pos_kps)
        pos, announce = self.position.update(raw_pos, t)
        pos_kw = dict(position=pos, position_announce=announce, position_info=self.position.last_info,
                      track_id=self.cropper.target_id)
        self._frames.append((t, joints is not None))
        if joints is not None:
            self._buf.append((t, joints))

        window, reason = self._make_window(t)
        if window is None:
            self._probs = None
            return GestureResult(None, 0.0, None, person, reason, **pos_kw)

        x = torch.from_numpy(window).unsqueeze(0).to(self.device)
        p = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        self._probs = p if self._probs is None else self.ema * p + (1 - self.ema) * self._probs
        k = int(self._probs.argmax())
        return GestureResult(self.class_names[k], float(self._probs[k]), self._probs.copy(), person, **pos_kw)
