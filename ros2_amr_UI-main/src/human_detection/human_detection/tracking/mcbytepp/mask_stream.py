"""
Mask lan truyền theo thời gian (EdgeTAM) cho McByte++, chạy ONLINE từng frame một (camera trực tiếp).

McByte++ gốc (mask_propagation/mask_manager__edgetam.py, https://github.com/tstanczyk95/McBytePlusPlus, Apache-2.0)
gọi `predictor.init_state(video_path=thư_mục_ảnh)`: nạp TOÀN BỘ video lên GPU trước khi chạy, nên không dùng được với
camera. README của McByte++ cũng ghi rõ điều này. Bản này giữ nguyên thuật toán quản lý mask của McByte++:
  - mask đầu tiên tạo từ khung của các track ở frame trước (prompt hộp cho EdgeTAM);
  - track mới / track đang chờ mask: chỉ tạo mask khi khung không bị khung có đáy thấp hơn (người đứng trước) che
    >= MASK_CREATION_BBOX_OVERLAP_THRESHOLD, nếu không thì đưa vào hàng chờ;
  - mỗi lần thêm mask: "reseed" EdgeTAM ở frame trước (giữ mask hiện có của mọi đối tượng + hộp của đối tượng mới)
    rồi lan truyền tiếp;
  - tuỳ chọn xoá mask của track đã bị xoá (with_mask_removal) và làm mới mask lệch khỏi khung (with_mask_update);
chỉ thay phần nạp ảnh và vòng đời trạng thái EdgeTAM:
  - `_FrameStore` thay cho tensor chứa cả video: ảnh được thêm vào khi camera gửi tới, chỉ giữ vài frame gần nhất;
  - num_frames đặt rất lớn để generator `propagate_in_video` không bao giờ hết: mỗi frame gọi `next()` một lần,
    đúng như McByte++ gốc gọi `next(self.current_iter)`;
  - xoá kết quả cũ trong inference_state (bộ nhớ EdgeTAM chỉ cần num_maskmem = 7 frame và 16 con trỏ đối tượng gần
    nhất), nếu không bộ nhớ GPU tăng mãi theo thời gian chạy;
  - không có đối tượng nào thì dừng lan truyền (bản gốc gặp RuntimeError "No points are provided") và khởi tạo lại
    khi có người mới.

Đầu ra mỗi frame: {track_id: mask bool HxW (numpy)} ở độ phân giải ảnh gốc. ID mask = ID nội bộ của track
(McByte++ với EdgeTAM cũng dùng mask_id == track_id).

Cần: torch có CUDA, gói EdgeTAM (`sam2`) và trọng số edgetam.pt (xem README của gói human_detection).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

OVERLAP_MEASURE_VARIANT = 1
OVERLAP_VARIANT_2_GRID_STEP = 10
MASK_CREATION_BBOX_OVERLAP_THRESHOLD = 0.1
MM1_MASK_UPDATE_THRESHOLD = 0.5

_NUM_FRAMES_STREAM = 1 << 40     # "video" vô hạn: propagate_in_video không bao giờ tự dừng


class _FrameStore:
    """Thay cho tensor ảnh của cả video trong inference_state["images"]: chỉ giữ `keep` frame gần nhất."""

    def __init__(self, keep: int = 3):
        self.keep = max(2, int(keep))        # cần frame trước (reseed) + frame hiện tại
        self._frames: Dict[int, "object"] = {}

    def add(self, idx: int, tensor) -> None:
        self._frames[idx] = tensor
        for k in [k for k in self._frames if k <= idx - self.keep]:
            del self._frames[k]

    def clear(self) -> None:
        self._frames.clear()

    def __getitem__(self, idx: int):
        try:
            return self._frames[idx]
        except KeyError:
            raise IndexError(f"EdgeTAM can frame {idx} nhung frame nay da bi xoa / chua co "
                             f"(dang giu {sorted(self._frames)})") from None

    def __len__(self) -> int:
        return _NUM_FRAMES_STREAM


class StreamingMaskManager:
    """
    Dùng mỗi frame (frame_id đếm từ 1 như McByte++):
        mm.push_frame(frame_id, frame_bgr)                     # TRƯỚC tracker.update của frame này
        masks = mm.get_updated_masks(frame_id, online_tlwhs, online_ids, new_tracks, removed_ids)
        ...tracker.update(..., masks=masks)
    trong đó online_tlwhs / online_ids / new_tracks / removed_ids là kết quả tracker của FRAME TRƯỚC
    (new_tracks: [(track_id, tlwh)] các track vừa được xác nhận).
    """

    def __init__(self, checkpoint: str, model_cfg: str = "configs/edgetam.yaml", device: str = "cuda",
                 with_mask_removal: bool = False, with_mask_update: bool = False, mask_update_every_k_frames: int = 1,
                 keep_frames: int = 3, use_bf16: bool = True):
        import torch
        import sam2.sam2_video_predictor as svp
        from sam2.build_sam import build_sam2_video_predictor

        svp.tqdm = lambda it, *a, **k: it          # tắt thanh tiến trình (vòng lặp vô hạn)
        self.torch = torch
        if device in (None, "", "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = f"cuda:{device}" if str(device).isdigit() else str(device)
        self.device = torch.device(device)
        self.predictor = build_sam2_video_predictor(model_cfg, checkpoint, device=self.device)
        self.use_bf16 = bool(use_bf16) and self.device.type == "cuda"
        self.img_size = int(self.predictor.image_size)
        self._mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(3, 1, 1)
        self._std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(3, 1, 1)
        # giữ kết quả không-điều-kiện của ít nhất chừng này frame gần nhất (bộ nhớ mask + con trỏ đối tượng)
        self._keep_outputs = max(int(self.predictor.num_maskmem),
                                 int(self.predictor.max_obj_ptrs_in_encoder)) * \
            max(1, int(getattr(self.predictor, "memory_temporal_stride_for_eval", 1))) + 2

        self.with_mask_removal = bool(with_mask_removal)
        self.with_mask_update = bool(with_mask_update)
        self.mask_update_every_k_frames = max(1, int(mask_update_every_k_frames))
        self.frames = _FrameStore(keep_frames)
        self.state = None
        self.reset()

    # ------------------------------------------------------------------------------------------------ vòng đời
    def reset(self) -> None:
        self.frames.clear()
        self.state = None
        self.current_iter = None
        self.active = False                       # đang lan truyền (có ít nhất một đối tượng)
        self.awaiting_mask_tracklet_ids: List[int] = []
        self.last_ids: List[int] = []             # ID đối tượng của kết quả frame gần nhất
        self.last_masks: Optional[np.ndarray] = None   # (N, H, W) bool
        self.timing_ms = 0.0

    def _ctx(self):
        torch = self.torch
        if self.use_bf16:
            return _Both(torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16))
        return _Both(torch.inference_mode(), _Null())

    def _new_state(self, h: int, w: int) -> dict:
        """Như SAM2VideoPredictor.init_state nhưng ảnh lấy từ _FrameStore (không nạp video)."""
        from collections import OrderedDict
        dev = self.device
        return {
            "images": self.frames, "num_frames": _NUM_FRAMES_STREAM,
            "offload_video_to_cpu": False, "offload_state_to_cpu": False,
            "video_height": h, "video_width": w, "device": dev, "storage_device": dev,
            "point_inputs_per_obj": {}, "mask_inputs_per_obj": {}, "cached_features": {}, "constants": {},
            "obj_id_to_idx": OrderedDict(), "obj_idx_to_id": OrderedDict(), "obj_ids": [],
            "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
            "output_dict_per_obj": {}, "temp_output_dict_per_obj": {},
            "consolidated_frame_inds": {"cond_frame_outputs": set(), "non_cond_frame_outputs": set()},
            "tracking_has_started": False, "frames_already_tracked": {},
        }

    def push_frame(self, frame_id: int, frame_bgr: np.ndarray) -> None:
        """Thêm ảnh của frame frame_id (đếm từ 1) vào kho; EdgeTAM đánh số từ 0."""
        torch = self.torch
        h, w = frame_bgr.shape[:2]
        if self.state is None or (self.state["video_height"], self.state["video_width"]) != (h, w):
            self.reset()
            self.state = self._new_state(h, w)
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).to(self.device, non_blocking=True).permute(2, 0, 1).float().div_(255.0)
        self.frames.add(frame_id - 1, (t - self._mean) / self._std)

    def _prune(self, cur_idx: int) -> None:
        st = self.state
        old = cur_idx - self._keep_outputs
        dicts = [st["output_dict"]["non_cond_frame_outputs"]]
        dicts += [v["non_cond_frame_outputs"] for v in st["output_dict_per_obj"].values()]
        for d in dicts:
            for k in [k for k in d if k < old]:
                del d[k]
        for k in [k for k in st["frames_already_tracked"] if k < old]:
            del st["frames_already_tracked"][k]
        st["consolidated_frame_inds"]["non_cond_frame_outputs"] = {
            k for k in st["consolidated_frame_inds"]["non_cond_frame_outputs"] if k >= old}

    def _take(self, out) -> None:
        """Lưu kết quả một bước lan truyền: (frame_idx, obj_ids, mask_logits (N,1,H,W))."""
        frame_idx, obj_ids, logits = out
        self.last_ids = [int(i) for i in obj_ids]
        self.last_masks = (logits[:, 0] > 0.0).cpu().numpy() if len(obj_ids) else None
        self._prune(frame_idx)

    def _stop(self) -> None:
        self.active = False
        self.current_iter = None
        self.last_ids, self.last_masks = [], None
        self.predictor.reset_state(self.state)

    # ------------------------------------------------------------------------------------------------ API chính
    def get_updated_masks(self, frame_id: int, online_tlwhs: Sequence, online_ids: Sequence[int],
                          new_tracks: Sequence[Tuple[int, Sequence[float]]], removed_tracks_ids: Sequence[int]
                          ) -> Dict[int, np.ndarray]:
        import time
        t0 = time.perf_counter()
        online_tlwhs = [np.asarray(t, dtype=float) for t in online_tlwhs]
        online_ids = [int(i) for i in online_ids]
        if frame_id < 2 or self.state is None:
            return {}
        with self._ctx():
            if not self.active:
                self._initialize_masks(frame_id, online_tlwhs, online_ids)
            else:
                self._update_masks(frame_id, online_tlwhs, online_ids, new_tracks, list(removed_tracks_ids))
                if self.active:
                    self._take(next(self.current_iter))
        self.timing_ms = 1000 * (time.perf_counter() - t0)
        return self.masks()

    def masks(self) -> Dict[int, np.ndarray]:
        if self.last_masks is None:
            return {}
        return {tid: self.last_masks[i] for i, tid in enumerate(self.last_ids)}

    def _initialize_masks(self, frame_id, online_tlwhs, online_ids) -> None:
        """initialize_first_masks của McByte++ (cũng dùng lại khi đã dừng vì hết đối tượng)."""
        boxes, ids = [], []
        self.awaiting_mask_tracklet_ids = []
        for i, ot in enumerate(online_tlwhs):
            lower = get_tracklets_with_lower_bottom(ot, online_tlwhs)
            if get_overlap_with_lower_bottom_tracklets(ot, lower) >= MASK_CREATION_BBOX_OVERLAP_THRESHOLD:
                self.awaiting_mask_tracklet_ids.append(online_ids[i])
                continue
            boxes.append(_tlwh_to_xyxy(ot))
            ids.append(online_ids[i])
        if not boxes:
            return                                  # chờ frame sau (bản gốc: init_delay_counter += 1)
        self.predictor.reset_state(self.state)
        for tr_id, box in zip(ids, boxes):
            # frame_id-2: frame trước (đánh số EdgeTAM từ 0), khung lấy từ kết quả tracker của frame trước
            self.predictor.add_new_points_or_box(inference_state=self.state, frame_idx=frame_id - 2,
                                                 obj_id=tr_id, box=box)
        self.current_iter = self.predictor.propagate_in_video(self.state)
        self.active = True
        self._take(next(self.current_iter))        # frame trước (frame có prompt)
        self._take(next(self.current_iter))        # frame hiện tại

    def _update_masks(self, frame_id, online_tlwhs, online_ids, new_tracks, removed_tracks_ids) -> None:
        """update_masks của McByte++."""
        renew_ids: List[int] = []
        gone = set(removed_tracks_ids)                # track đã bị xoá thì thôi chờ tạo mask (bản gốc giữ mãi)
        self.awaiting_mask_tracklet_ids = [i for i in self.awaiting_mask_tracklet_ids if i not in gone]
        if not self.with_mask_removal:
            removed_tracks_ids = []
        h, w = self.state["video_height"], self.state["video_width"]

        if self.with_mask_update and frame_id % self.mask_update_every_k_frames == 0 and self.last_masks is not None:
            for i, track_id in enumerate(self.last_ids):
                if track_id not in online_ids:
                    continue
                m = self.last_masks[i]
                n_all = int(m.sum())
                if n_all == 0:
                    renew_ids.append(track_id)
                    self.awaiting_mask_tracklet_ids.append(track_id)
                    continue
                x1, y1, x2, y2 = _clip_tlwh(online_tlwhs[online_ids.index(track_id)], w, h)
                mm1 = m[y1:y2, x1:x2].sum() / n_all
                if mm1 < MM1_MASK_UPDATE_THRESHOLD:
                    renew_ids.append(track_id)
                    self.awaiting_mask_tracklet_ids.append(track_id)

        boxes, ids = [], []
        if new_tracks or self.awaiting_mask_tracklet_ids:
            for amti in list(self.awaiting_mask_tracklet_ids):
                if amti not in online_ids:
                    continue
                tlwh = online_tlwhs[online_ids.index(amti)]
                lower = get_tracklets_with_lower_bottom(tlwh, online_tlwhs)
                if get_overlap_with_lower_bottom_tracklets(tlwh, lower) < MASK_CREATION_BBOX_OVERLAP_THRESHOLD:
                    boxes.append(_tlwh_to_xyxy(tlwh))
                    ids.append(amti)
            for nti in ids:
                while nti in self.awaiting_mask_tracklet_ids:
                    self.awaiting_mask_tracklet_ids.remove(nti)
            for tid, tlwh in new_tracks:
                tlwh = np.asarray(tlwh, dtype=float)
                lower = get_tracklets_with_lower_bottom(tlwh, online_tlwhs)
                if get_overlap_with_lower_bottom_tracklets(tlwh, lower) >= MASK_CREATION_BBOX_OVERLAP_THRESHOLD:
                    self.awaiting_mask_tracklet_ids.append(int(tid))
                    continue
                if int(tid) in ids:
                    continue
                boxes.append(_tlwh_to_xyxy(tlwh))
                ids.append(int(tid))

        if not (boxes or removed_tracks_ids or renew_ids):
            return
        existing = {}
        if self.last_masks is not None:
            for i, oid in enumerate(self.last_ids):
                if oid in removed_tracks_ids or oid in renew_ids or oid in ids:
                    continue
                existing[oid] = self.last_masks[i]
        if not existing and not boxes:
            self._stop()                            # không còn đối tượng nào để lan truyền
            return
        self.predictor.reset_state(self.state)
        for oid, m in existing.items():
            self.predictor.add_new_mask(inference_state=self.state, frame_idx=frame_id - 2, obj_id=oid,
                                        mask=m.astype(np.float32))
        for tr_id, box in zip(ids, boxes):
            self.predictor.add_new_points_or_box(inference_state=self.state, frame_idx=frame_id - 2,
                                                 obj_id=tr_id, box=box)
        self.current_iter = self.predictor.propagate_in_video(self.state)
        next(self.current_iter)                     # frame trước (frame reseed); kết quả không dùng, như bản gốc


# ==================================================================================== hàm phụ (chép từ McByte++)
class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Both:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def __enter__(self):
        self.a.__enter__()
        self.b.__enter__()
        return self

    def __exit__(self, *exc):
        self.b.__exit__(*exc)
        return self.a.__exit__(*exc)


def _tlwh_to_xyxy(t) -> np.ndarray:
    return np.array([t[0], t[1], t[0] + t[2], t[1] + t[3]], dtype=np.float32)


def _clip_tlwh(tlwh, img_w: int, img_h: int):
    x, y, w, h = tlwh
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(img_w, x1 + int(w)), min(img_h, y1 + int(h))
    return x1, y1, x2, y2


def get_tracklets_with_lower_bottom(new_tracklet_tlwh, online_tlwhs):
    """Các khung có đáy thấp hơn khung đang xét (người đứng gần camera hơn, có thể đang che nó)."""
    nt_bottom = new_tracklet_tlwh[1] + new_tracklet_tlwh[3]
    return [ot for ot in online_tlwhs if ot[1] + ot[3] > nt_bottom]


def get_overlap_with_lower_bottom_tracklets(new_tracklet_tlwh, track_bbs_with_lower_bottom) -> float:
    if OVERLAP_MEASURE_VARIANT == 1:
        return get_overlap_variant_1(new_tracklet_tlwh, track_bbs_with_lower_bottom)
    return get_overlap_variant_2(new_tracklet_tlwh, track_bbs_with_lower_bottom)


def get_overlap_variant_1(nt, lower) -> float:
    """Phần lớn nhất của khung đang xét bị một khung phía trước chồng lên (0..1)."""
    nt_x, nt_y, nt_w, nt_h = nt
    best = 0.0
    for lb in lower:
        xd = min(nt_x + nt_w, lb[0] + lb[2]) - max(nt_x, lb[0])
        yd = min(nt_y + nt_h, lb[1] + lb[3]) - max(nt_y, lb[1])
        area = 0.0 if (xd < 0 or yd < 0) else xd * yd
        best = max(best, area / max(nt_w * nt_h, 1e-9))
        if best >= 1.0:
            break
    return best


def get_overlap_variant_2(nt, lower) -> float:
    nt_x, nt_y, nt_w, nt_h = (int(v) for v in nt)
    rows = range(nt_y, nt_y + nt_h, OVERLAP_VARIANT_2_GRID_STEP)
    cols = range(nt_x, nt_x + nt_w, OVERLAP_VARIANT_2_GRID_STEP)
    hit = 0
    for r in rows:
        for c in cols:
            if any(lb[0] <= c <= lb[0] + lb[2] and lb[1] <= r <= lb[1] + lb[3] for lb in lower):
                hit += 1
    return hit / max(len(rows) * len(cols), 1)
