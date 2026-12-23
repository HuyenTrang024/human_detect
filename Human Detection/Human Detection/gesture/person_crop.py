"""
person_crop.py - Tìm người trong khung hình (YOLO), làm mượt khung bao, cắt ảnh để đưa vào pose.

Dùng CHUNG cho lúc trích dữ liệu (extract_keypoints.py) và lúc chạy trên robot, để hai nơi
cho ra ảnh crop giống nhau.

Luồng cho mỗi frame:
    detector.detect(frame)            -> các bbox người (x1, y1, x2, y2, conf)
    chọn MỘT người                    -> người gần bbox của frame trước nhất (hoặc to nhất)
    làm mượt bbox theo thời gian      -> crop không rung, keypoint không rung theo
    nới lề CROP_MARGIN                -> tay duỗi ra ngoài thân vẫn nằm trong crop
    cắt ảnh                           -> CropResult

Hợp đồng với extract_keypoints.py:
    PersonCropper(detector).reset()
    PersonCropper(detector).process(frame) -> None nếu mất người, ngược lại CropResult có
        .crop    ảnh BGR đã cắt
        .box     np.float32 [x1, y1, x2, y2] của vùng crop (đã nới lề), toạ độ ẢNH GỐC
        .offset  (x0, y0) góc trên trái của crop trong ảnh gốc; keypoint trong crop + offset
                 = keypoint trong ảnh gốc

Chạy thử trên một video:
    python -m gesture.person_crop --video đường/dẫn/video.mp4 --out preview.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from . import config
Box = Tuple[float, float, float, float, float]   # x1, y1, x2, y2, conf
TrackBox = Tuple[float, float, float, float, float, int]   # x1, y1, x2, y2, conf, track_id


# ---------------------------------------------------------------------------
# Bộ phát hiện người
# ---------------------------------------------------------------------------
class YoloPersonDetector:
    """YOLO (ultralytics). Trả các bbox người, sắp xếp giảm dần theo diện tích."""

    def __init__(self, weights: str = config.YOLO_WEIGHTS, device: Optional[str] = None,
                 conf: float = config.YOLO_CONF, imgsz: int = config.YOLO_IMGSZ,
                 person_class_id: int = 0):
        from ultralytics import YOLO
        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.tracker = None                      # McByte++, chỉ tạo khi gọi track()
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.classes = [person_class_id]

    def detect(self, frame_bgr: np.ndarray) -> List[Box]:
        kw = dict(conf=self.conf, imgsz=self.imgsz, classes=self.classes, verbose=False)
        if self.device is not None:
            kw["device"] = self.device
        result = self.model(frame_bgr, **kw)[0]
        xyxy = result.boxes.xyxy.cpu().numpy()
        conf = result.boxes.conf.cpu().numpy()
        boxes = [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c))
                 for b, c in zip(xyxy, conf)]
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes

    def _make_tracker(self):
        """McByte++ của gói robot (tracking/mcbytepp). Mask EdgeTAM chỉ bật khi có CUDA; không nạp được thì bỏ mask."""
        import sys

        import torch
        pkg = str(config.MCBYTEPP_PKG)
        if pkg not in sys.path:
            sys.path.append(pkg)
        from human_detection.tracking.person_tracker import make_person_tracker

        def make(use_mask):
            return make_person_tracker(self.weights, str(config.MCBYTEPP_CONFIG), device=self.device,
                                       conf=config.TRACK_CONF, imgsz=self.imgsz, person_class_id=self.classes[0],
                                       overrides={"use_mask": use_mask})
        if torch.cuda.is_available() and str(self.device) != "cpu":
            try:
                return make(True)
            except Exception as e:  # noqa: BLE001
                print(f"Không bật được mask EdgeTAM ({e}) -> chạy McByte++ không mask")
        return make(False)

    def track(self, frame_bgr: np.ndarray) -> List[TrackBox]:
        """YOLO + McByte++. Gọi liên tục từng frame của CÙNG một luồng video. Trả bbox kèm track_id của những người
        đã chốt ID (người mới xuất hiện phải chờ ReID so với người cũ trước)."""
        if self.tracker is None:
            self.tracker = self._make_tracker()
        return [(*p.bbox, p.conf, p.track_id) for p in self.tracker.track(frame_bgr) if p.conf >= self.conf]

    def reset_tracker(self) -> None:
        """Xoá bộ nhớ người của McByte++ (chỉ khi đổi video): ID bắt đầu lại từ 1."""
        if self.tracker is not None:
            self.tracker.reset()


class FullFrameDetector:
    """Không dùng YOLO: coi cả khung hình là 'người' (chạy nhanh, nhưng khác lúc chạy thật)."""

    def detect(self, frame_bgr: np.ndarray) -> List[Box]:
        h, w = frame_bgr.shape[:2]
        return [(0.0, 0.0, float(w), float(h), 1.0)]


# ---------------------------------------------------------------------------
# Kết quả
# ---------------------------------------------------------------------------
@dataclass
class CropResult:
    crop: np.ndarray        # ảnh BGR đã cắt
    box: np.ndarray         # float32 [x1, y1, x2, y2], vùng crop (đã nới lề) trong ảnh gốc
    offset: Tuple[int, int]  # (x0, y0): góc trên trái của crop trong ảnh gốc
    person_box: np.ndarray  # float32 [x1, y1, x2, y2], bbox người đã làm mượt (chưa nới lề)
    detected: bool          # True = YOLO thấy người ở frame này, False = dùng lại bbox cũ
    track_id: Optional[int] = None   # ID McByte++ của người đang khoá (None nếu không bật tracking)


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Cắt ảnh
# ---------------------------------------------------------------------------
class PersonCropper:
    """
    Có trạng thái: nhớ bbox đã làm mượt của frame trước. Gọi reset() khi bắt đầu video mới.

    margin       : nới bbox thêm bấy nhiêu phần của chiều rộng/cao về MỖI phía
    smoothing    : EMA của bbox, 1.0 = không làm mượt, nhỏ hơn = mượt hơn
    max_missing  : YOLO trượt tối đa bấy nhiêu frame liền thì vẫn dùng bbox cũ
    new_iou      : bbox mới có IoU với bbox cũ thấp hơn mức này thì coi là một người/cảnh khác
                   -> không làm mượt, nhảy thẳng tới bbox mới
    use_tracking : True = dùng McByte++ (detector.track), khoá vào MỘT track_id đến khi mất người
                   quá max_missing frame. False = chọn theo IoU với bbox frame trước (cách cũ,
                   dùng khi trích dữ liệu train). Detector không có .track() (FullFrameDetector)
                   thì tự quay về cách cũ.
    """

    MIN_CROP_PX = 8

    def __init__(self, detector, margin: float = config.CROP_MARGIN,
                 smoothing: Optional[float] = None,
                 max_missing: int = config.MAX_MISSING_FRAMES, new_iou: float = 0.1,
                 use_tracking: bool = False):
        self.detector = detector
        self.margin = margin
        self.use_tracking = use_tracking and hasattr(detector, "track")
        if smoothing is None:   # McByte++ đã có Kalman -> làm mượt thêm ít thôi, tránh trễ
            smoothing = config.TRACK_BBOX_SMOOTHING if self.use_tracking else config.BBOX_SMOOTHING
        self.smoothing = smoothing
        self.max_missing = max_missing
        self.new_iou = new_iou
        self.reset()

    def _forget_person(self) -> None:
        self._box: Optional[np.ndarray] = None   # bbox người đã làm mượt (4,)
        self._missing = 0
        self._target_id: Optional[int] = None    # track_id đang khoá (chỉ khi use_tracking)

    def reset(self) -> None:
        self._forget_person()
        if hasattr(self.detector, "reset_tracker"):
            self.detector.reset_tracker()

    @property
    def target_id(self) -> Optional[int]:
        return self._target_id

    def _score(self, b, frame_w: int) -> float:
        """conf x độ gần giữa khung (không theo diện tích: ghế to hay bị nhận nhầm thành người)."""
        cx = 0.5 * (b[0] + b[2])
        return b[4] * (1.0 - abs(cx - 0.5 * frame_w) / (0.5 * frame_w))

    def _choose_tracked(self, boxes: List[TrackBox], frame_w: int) -> Optional[np.ndarray]:
        """Đã khoá ID thì chỉ lấy đúng ID đó (không nhảy sang người khác dù họ đứng gần hơn).
        Chưa khoá thì chọn người tốt nhất rồi khoá ID của họ."""
        if self._target_id is not None:
            for b in boxes:
                if b[5] == self._target_id:
                    return np.array(b[:4], np.float32)
            return None                       # target tạm mất -> nhánh "missing" của process()
        if not boxes:
            return None
        best = max(boxes, key=lambda b: self._score(b, frame_w))
        self._target_id = int(best[5])
        return np.array(best[:4], np.float32)

    def _choose(self, boxes: List[Box], frame_w: int) -> Optional[np.ndarray]:
        """
        Chọn người gần bbox trước nhất. Chưa có bbox trước thì chọn theo conf x độ gần giữa khung,
        KHÔNG theo diện tích: vật to (ghế) hay bị nhận nhầm thành người và thắng người đứng xa.
        """
        if not boxes:
            return None
        if self._box is not None:
            best = max(boxes, key=lambda b: iou(self._box, b[:4]))
            if iou(self._box, best[:4]) >= self.new_iou:
                return np.array(best[:4], np.float32)
        return np.array(max(boxes, key=lambda b: self._score(b, frame_w))[:4], np.float32)

    def process(self, frame_bgr: np.ndarray) -> Optional[CropResult]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        if self.use_tracking:
            det = self._choose_tracked(self.detector.track(frame_bgr), frame_bgr.shape[1])
        else:
            det = self._choose(self.detector.detect(frame_bgr), frame_bgr.shape[1])
        detected = det is not None
        if detected:
            self._missing = 0
            if self._box is None or iou(self._box, det) < self.new_iou:
                self._box = det                                           # người mới / cảnh mới
            else:
                a = self.smoothing
                self._box = (a * det + (1.0 - a) * self._box).astype(np.float32)
        else:
            self._missing += 1
            if self._box is None or self._missing > self.max_missing:
                self._forget_person()      # mất người thật sự; KHÔNG xoá tracker để ReID nhận lại đúng ID cũ
                return None

        return self._make_crop(frame_bgr, self._box, detected)

    def _make_crop(self, frame: np.ndarray, person: np.ndarray, detected: bool) -> Optional[CropResult]:
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = person
        mw, mh = self.margin * (x2 - x1), self.margin * (y2 - y1)
        x0 = int(max(0, np.floor(x1 - mw)))
        y0 = int(max(0, np.floor(y1 - mh)))
        x3 = int(min(W, np.ceil(x2 + mw)))
        y3 = int(min(H, np.ceil(y2 + mh)))
        if x3 - x0 < self.MIN_CROP_PX or y3 - y0 < self.MIN_CROP_PX:
            return None
        return CropResult(
            crop=frame[y0:y3, x0:x3],
            box=np.array([x0, y0, x3, y3], np.float32),
            offset=(x0, y0),
            person_box=person.astype(np.float32).copy(),
            detected=detected,
            track_id=self._target_id,
        )


# ---------------------------------------------------------------------------
# Chạy thử: python -m gesture.person_crop --video x.mp4 --out preview.mp4
# ---------------------------------------------------------------------------
def _demo() -> None:
    import cv2

    ap = argparse.ArgumentParser(description="Xem thử bbox và vùng crop trên một video")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="person_crop_preview.mp4")
    ap.add_argument("--yolo", default=config.YOLO_WEIGHTS)
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--track", action="store_true", help="dùng McByte++, khoá một ID")
    args = ap.parse_args()

    detector = FullFrameDetector() if args.no_yolo else YoloPersonDetector(args.yolo, device=args.device)
    cropper = PersonCropper(detector, use_tracking=args.track)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = found = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        res = cropper.process(frame)
        if res is not None:
            found += 1
            px1, py1, px2, py2 = res.person_box.astype(int)
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0) if res.detected else (0, 165, 255), 2)
            if res.track_id is not None:
                cv2.putText(frame, f"ID {res.track_id}", (px1, max(15, py1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cx1, cy1, cx2, cy2 = res.box.astype(int)
            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (255, 200, 0), 2)
        writer.write(frame)
    cap.release()
    writer.release()
    print(f"{found}/{n} frame có crop. Đã ghi {args.out} "
          f"(xanh lá = bbox người, cam = dùng lại bbox cũ, xanh dương = vùng crop)")


if __name__ == "__main__":
    _demo()
