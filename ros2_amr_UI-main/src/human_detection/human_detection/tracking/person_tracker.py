"""YOLO + McByte++: trả về những người kèm track_id ổn định giữa các frame.

    McBytePPPersonTracker : YOLO + McByte++ (mask EdgeTAM + ReID nhận lại người)
    make_person_tracker() : kiểm tra yaml đúng là của McByte++ (tracker_type: mcbytepp) rồi tạo tracker.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from .types import TrackedPerson

MCBYTEPP_TYPES = ("mcbytepp", "mcbyte++", "mcbyteplusplus")


class McBytePPPersonTracker:
    """
    YOLO (chỉ detect) + McByte++ (tracking/mcbytepp): ByteTrack + mask EdgeTAM lan truyền từng frame + GMC + ReID
    nhận lại người ra khỏi khung rồi quay lại. Tham số đọc từ yaml (config/mcbytepp_person.yaml); `overrides` ghi đè
    từng khoá (vd. {"use_mask": False} để chạy không mask, {"reid_backend": "none"} để tắt ReID).
    Mask cần GPU + gói EdgeTAM; ReID chạy được cả CPU.
    track() trả về người đang thấy. output_provisional: true thì có cả track mới đang chờ ReID quyết định, ID âm.
    timing: ms của frame gần nhất: yolo, mask, reid+track.  last_masks: {ID xuất ra: mask bool HxW} để vẽ.
    """

    def __init__(self, weights: str, tracker_cfg: str, device: Optional[str] = None,
                 conf: float = 0.1, imgsz: int = 640, person_class_id: int = 0, overrides: Optional[dict] = None):
        import yaml
        from ultralytics import YOLO

        from .mcbytepp import McBytePPTracker, ReIDEmbedder

        cfg_path = Path(tracker_cfg)
        with open(cfg_path, encoding="utf-8") as f:
            p = yaml.safe_load(f) or {}
        p.update({k: v for k, v in (overrides or {}).items() if v is not None})
        self.params = p
        pkg_dir = cfg_path.resolve().parent.parent          # tương đối theo thư mục gói (cha của config/)

        def _path(v):
            return str(pkg_dir / v) if v and not Path(v).is_absolute() else v

        self.model = YOLO(str(weights))
        self.device = device
        self.imgsz = imgsz
        self.classes = [person_class_id]
        self.conf = min(float(conf), float(p.get("low_thresh", 0.1)))

        backend = str(p.get("reid_backend", "osnet")).lower()
        embedder = None
        if backend != "none":
            embedder = ReIDEmbedder(backend, _path(p.get("reid_weights", "")), device=p.get("reid_device") or device)
        self.tracker = McBytePPTracker(
            embedder=embedder,
            **{k: type(v)(p[k]) for k, v in self.TRACK_PARAMS.items() if k in p})

        self.masker = None
        if bool(p.get("use_mask", True)):
            from .mcbytepp import StreamingMaskManager
            self.masker = StreamingMaskManager(
                _path(p.get("mask_checkpoint", "models/edgetam.pt")),
                model_cfg=str(p.get("mask_model_cfg", "configs/edgetam.yaml")),
                device=p.get("mask_device") or device or "cuda",
                with_mask_removal=bool(p.get("with_mask_removal", False)),
                with_mask_update=bool(p.get("with_mask_update", False)),
                mask_update_every_k_frames=int(p.get("mask_update_every_k_frames", 1)),
                use_bf16=bool(p.get("mask_bf16", True)))
        # false (mặc định): không xuất track mới đang chờ ReID quyết định, để
        # /people/tracks, TargetSelector, IMM không nhận ID tạm. true: xuất với ID âm (script test vẽ "ID ?").
        self.output_provisional = bool(p.get("output_provisional", False))
        self._prev = ([], [], [], [])        # tlwhs, ID nội bộ, track mới xác nhận, ID bị xoá (của frame trước)
        self.last_masks = {}
        self.timing = {}

    # tham số của McBytePPTracker đọc từ yaml; giá trị = kiểu
    TRACK_PARAMS = dict(track_thresh=0.0, track_buffer=0, frame_rate=0.0, low_thresh=0.0, new_track_margin=0.0,
                        max_cost_1=0.0, max_cost_2=0.0, max_cost_unconfirmed=0.0, min_mm1=0.0, min_mm2=0.0,
                        cmc_method="", cmc_downscale=0, cmc_interval=0, reid_sim_thresh=0.0, reid_new_max_len=0,
                        reid_min_updates=0, reid_min_frame_gap=0, reid_min_det_score=0.0, reid_min_box_area=0.0,
                        reid_min_box_w=0.0, reid_min_box_h=0.0, reid_border_margin=0, reid_border_sides="", reid_max_feats=0,
                        reid_include_lost=True, bank_size=0, bank_max_age=0)

    @property
    def keeps_identity(self) -> bool:
        """True: tracker tự nhận lại người cũ bằng ReID."""
        return self.tracker.reid_enabled

    @property
    def id_events(self) -> list:
        """(frame, loại, ID tạm, ID nhận, độ giống): 'nhan lai' = nhận lại người cũ, 'new' = chốt là người mới."""
        return self.tracker.events

    def describe(self) -> str:
        p = self.params
        reid = "tat" if not self.tracker.reid_enabled else (
            p.get("reid_backend", "osnet") + (f" {Path(p.get('reid_weights', '')).name}"
                                              if p.get("reid_backend", "osnet") == "osnet" else ""))
        mask = "EdgeTAM" if self.masker is not None else "tat"
        t = self.tracker
        return (f"McByte++ | mask: {mask} | ReID: {reid} (sim >= {t.reid_sim_thresh}, cho {t.reid_new_max_len} frame,"
                f" ca track mat dau: {t.reid_include_lost}) | CMC: {t.cmc_method} | track_thresh {t.track_thresh} "
                f"| track_buffer {t.max_time_lost}")

    def track(self, frame_bgr: np.ndarray) -> List[TrackedPerson]:
        kw = dict(conf=self.conf, imgsz=self.imgsz, classes=self.classes, verbose=False)
        if self.device is not None:
            kw["device"] = self.device
        t0 = time.perf_counter()
        result = self.model.predict(frame_bgr, **kw)[0]
        t1 = time.perf_counter()
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            dets = np.empty((0, 5))
        else:
            dets = np.concatenate([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()[:, None]], axis=1)

        masks = None
        if self.masker is not None:
            fid = self.tracker.frame_id + 1
            self.masker.push_frame(fid, frame_bgr)
            tlwhs, ids, new, removed = self._prev
            masks = self.masker.get_updated_masks(fid, tlwhs, ids, new, removed)
        t2 = time.perf_counter()

        out, removed_ids, new_confirmed = self.tracker.update(dets, frame_bgr, masks)
        self._prev = ([t.last_det_tlwh for t in out], [t.track_id for t in out],
                      [(t.track_id, t.last_det_tlwh) for t in new_confirmed], removed_ids)
        t3 = time.perf_counter()
        self.timing = {"yolo": 1000 * (t1 - t0), "mask": 1000 * (t2 - t1), "reid+track": 1000 * (t3 - t2)}
        people, self.last_masks = [], {}
        for t in out:
            if t.output_id < 0 and not self.output_provisional:
                continue
            x, y, w, h = t.last_det_tlwh
            people.append(TrackedPerson(t.output_id, (float(x), float(y), float(x + w), float(y + h)), float(t.score)))
            if masks and t.track_id in masks:
                self.last_masks[t.output_id] = masks[t.track_id]
        return people

    @property
    def cmc_active(self) -> bool:
        return self.tracker.cmc_active

    def set_cmc_enabled(self, enabled: bool) -> None:
        """Bật/tắt CMC lúc chạy (xem McBytePPTracker.set_cmc_enabled)."""
        if bool(enabled) != self.tracker.cmc_active:
            self.tracker.set_cmc_enabled(enabled)

    def reset(self) -> None:
        """Xoá bộ nhớ ID và mask. ID bắt đầu lại từ 1."""
        self.tracker.reset()
        if self.masker is not None:
            self.masker.reset()
        self._prev = ([], [], [], [])
        self.last_masks = {}


def tracker_type_of(tracker_cfg: str) -> str:
    import yaml
    with open(tracker_cfg, encoding="utf-8") as f:
        return str((yaml.safe_load(f) or {}).get("tracker_type", "")).lower()


def make_person_tracker(weights: str, tracker_cfg: str, device: Optional[str] = None, conf: float = 0.1,
                        imgsz: int = 640, person_class_id: int = 0, overrides: Optional[dict] = None):
    """Tạo tracker McByte++ từ yaml (tracker_type: mcbytepp). yaml của tracker khác thì báo lỗi."""
    ttype = tracker_type_of(str(tracker_cfg))
    if ttype not in MCBYTEPP_TYPES:
        raise ValueError(f"{tracker_cfg}: tracker_type '{ttype}' khong ho tro, chi dung mcbytepp")
    return McBytePPPersonTracker(weights, tracker_cfg, device=device, conf=conf, imgsz=imgsz,
                                 person_class_id=person_class_id, overrides=overrides)
