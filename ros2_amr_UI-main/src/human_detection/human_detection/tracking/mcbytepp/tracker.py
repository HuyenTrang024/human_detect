"""
McByte++ (Stanczyk, Yoon, Bremond — "Training-Free Long-Term Multi-Object Tracking for Sports Video Analytics",
arXiv 2608.15688; https://github.com/tstanczyk95/McBytePlusPlus, Apache-2.0), bản có ReID, chạy online cho robot.

Chuyển từ yolox/tracker/mcbyteplusplus_tracker__with_reid.py. Thuật toán ghép giữ nguyên:
  1. Kalman 8 chiều (cx, cy, w, h + vận tốc) dự đoán khung mọi track; bù chuyển động camera (GMC, mặc định ORB).
  2. Vòng 1: det điểm cao (> track_thresh) với track đang theo + track mất dấu, chi phí = 1 - IoU*score.
  3. Vòng 2: det điểm thấp (low_thresh..track_thresh) với track đang theo còn lại, chi phí = 1 - IoU.
  4. Vòng 3: det cao còn lại với track chưa xác nhận (mới thấy 1 frame).
     Ở cả 3 vòng ("conditioned assignment"): cặp nào RÕ RÀNG (một mình dưới ngưỡng trên cả hàng và cột) thì giữ;
     cặp MƠ HỒ thì dùng mask EdgeTAM của track: mask phủ khung det đủ (mm2 >= MIN_MM2) và gần như nằm gọn trong
     khung (mm1 >= MIN_MM1) thì giảm chi phí đi mm2. Sau đó Hungarian.
  5. Det cao còn lại (> track_thresh + 0.1) tạo track mới. Track mất > track_buffer frame bị xoá.
  6. ReID (OSNet): mỗi reid_min_frame_gap frame lấy một đặc trưng cho track (khung đủ lớn, điểm đủ cao, không chạm
     mép ảnh). Track bị xoá có đủ đặc trưng thì cất vào BỘ NHỚ (identity bank) theo ID xuất ra (export_id).
     Track MỚI (tuổi <= reid_new_max_len frame, ID chưa chốt) có đủ đặc trưng thì so cosine với bộ nhớ:
     >= reid_sim_thresh và hai bên là lựa chọn tốt nhất của nhau -> nhận lại ID cũ. Quá reid_new_max_len frame
     mà không khớp ai thì chốt là người mới. Trong lúc chờ, ID xuất ra là SỐ ÂM (-track_id) = chưa xác nhận.

Khác bản gốc (đánh dấu [robot] trong code):
  - Nhận det dạng (x1, y1, x2, y2, score) theo pixel của bất kỳ detector nào (YOLO của dự án), không cần YOLOX.
  - Mask truyền vào là {track_id: mask bool HxW} (numpy) thay cho tensor logit trên GPU (tính nhanh hơn, ít đồng bộ).
  - ReID dùng ReIDEmbedder của dự án (OSNet / OSNet-AIN MSMT17, hoặc trọng số "sports" của GTA-link nếu muốn),
    không cần cài torchreid. Đặc trưng của các track trong cùng frame được tính một lần theo lô.
  - [robot] reid_include_lost: bản gốc chỉ cất người vào bộ nhớ khi track bị XOÁ (sau track_buffer frame ~1 s), nên
    người ra khỏi khung < 1 s rồi vào ở chỗ khác (Kalman không ghép được) luôn nhận ID mới. Bật tuỳ chọn này thì
    track đang MẤT DẤU cũng là ứng viên; khớp thì track mới nhận ID đó và track mất dấu bị xoá luôn.
  - [robot] reid_num_updates chỉ đếm một lần cho mỗi đặc trưng (bản gốc đếm hai lần: trong add_reid_feature và sau
    khi gọi nó, nên reid_min_updates = 2 thực chất là 1 mẫu).
  - Bộ đếm ID riêng cho từng tracker (bản gốc dùng biến toàn cục của BaseTrack); reset() đưa ID về 1.
  - Bộ nhớ người có thể giới hạn số người (bank_size) và tuổi (bank_max_age, frame); 0 = không giới hạn như gốc.
  - [robot] reid_border_sides: bản gốc bỏ mọi khung chạm BẤT KỲ mép ảnh nào khi lấy đặc trưng ReID (hợp video thể
    thao quay từ xa). Camera robot đặt thấp: người đứng gần luôn bị cắt đầu ở mép trên, người đi vào luôn chạm mép
    trái/phải -> track mới không có đặc trưng nào, bị chốt là người mới. "all" = như gốc, "lr" = chỉ mép trái/phải,
    "none" = không xét mép.
  - Danh sách track đã xoá chỉ giữ một phần gần nhất (bản gốc giữ mãi, tốn bộ nhớ khi chạy lâu).
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence

import numpy as np

from .gmc import GMC
from .kalman_filter import KalmanFilter


class TrackState:
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


def _warp_looks_safe(H) -> bool:
    if H is None:
        return False
    H = np.asarray(H, dtype=np.float32)
    if H.shape != (2, 3) or not np.isfinite(H).all():
        return False
    R = H[:2, :2]
    sx, sy = float(np.linalg.norm(R[:, 0])), float(np.linalg.norm(R[:, 1]))
    return 0.3 <= sx <= 3.0 and 0.3 <= sy <= 3.0


# ============================================================================================ track
class STrack:
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score: float, max_feats: int = 50):
        self._tlwh = np.asarray(tlwh, dtype=float)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.state = TrackState.New
        self.track_id = 0
        self.score = float(score)
        self.tracklet_len = 0
        self.start_frame = 0
        self.frame_id = 0
        self.last_det_tlwh = self._tlwh.copy()
        # ReID
        self.reid_feats = deque(maxlen=max_feats)
        self.reid_feat_avg: Optional[np.ndarray] = None
        self.reid_last_frame = -1
        self.reid_num_updates = 0
        # lớp ID xuất ra
        self.export_id: Optional[int] = None
        self.export_id_final = False

    @property
    def end_frame(self) -> int:
        return self.frame_id

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    def add_reid_feature(self, feat: np.ndarray, frame_id: int) -> None:
        if feat is None:
            return
        self.reid_feats.append(feat)
        f = np.stack(self.reid_feats, axis=0)
        f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        avg = f.mean(axis=0)
        n = np.linalg.norm(avg)
        self.reid_feat_avg = avg / n if n > 0 else avg
        self.reid_last_frame = frame_id
        self.reid_num_updates += 1          # [robot] chỉ đếm một lần

    @staticmethod
    def multi_predict(stracks):
        if not stracks:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_cov = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][6] = 0
                multi_mean[i][7] = 0
        multi_mean, multi_cov = STrack.shared_kalman.multi_predict(multi_mean, multi_cov)
        for st, m, c in zip(stracks, multi_mean, multi_cov):
            st.mean, st.covariance = m, c

    @staticmethod
    def multi_gmc(stracks, H=np.eye(2, 3)):
        if not stracks:
            return
        R = H[:2, :2]
        R8 = np.kron(np.eye(4, dtype=float), R)
        t = H[:2, 2]
        for st in stracks:
            mean = R8.dot(st.mean)
            mean[:2] += t
            st.mean = mean
            st.covariance = R8.dot(st.covariance).dot(R8.T)

    def activate(self, kalman_filter, frame_id: int, track_id: int):
        self.kalman_filter = kalman_filter
        self.track_id = track_id
        self.export_id = track_id
        self.export_id_final = (frame_id == 1)      # track ở frame đầu không thể là người quay lại
        self.reid_num_updates = 0
        self.mean, self.covariance = kalman_filter.initiate(self.tlwh_to_xywh(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: "STrack", frame_id: int):
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance,
                                                               self.tlwh_to_xywh(new_track.tlwh))
        if self.export_id is None:
            self.export_id = self.track_id
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score
        self.last_det_tlwh = new_track.tlwh

    def update(self, new_track: "STrack", frame_id: int):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance,
                                                               self.tlwh_to_xywh(new_track.tlwh))
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.last_det_tlwh = new_track.tlwh

    @property
    def tlwh(self) -> np.ndarray:
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self) -> np.ndarray:
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlwh_to_xywh(tlwh):
        ret = np.asarray(tlwh, dtype=float).copy()
        ret[:2] += ret[2:] / 2
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr, dtype=float).copy()
        ret[2:] -= ret[:2]
        return ret

    @property
    def output_id(self) -> int:
        """ID xuất ra: ID đã chốt (dương) hoặc -track_id khi còn chờ ReID quyết định."""
        return int(self.export_id) if self.export_id_final else -int(self.track_id)


# ============================================================================================ ghép
def _ious(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    a = np.asarray(a, dtype=float)[:, None, :]
    b = np.asarray(b, dtype=float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]) + 1, 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]) + 1, 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0] + 1) * (a[..., 3] - a[..., 1] + 1)
    area_b = (b[..., 2] - b[..., 0] + 1) * (b[..., 3] - b[..., 1] + 1)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)    # như cython_bbox (cộng 1 pixel)


def iou_distance(atracks, btracks) -> np.ndarray:
    return 1.0 - _ious([t.tlbr for t in atracks], [t.tlbr for t in btracks])


def fuse_score(cost: np.ndarray, detections) -> np.ndarray:
    if cost.size == 0:
        return cost
    scores = np.array([d.score for d in detections])[None, :]
    return 1.0 - (1.0 - cost) * scores


def linear_assignment(cost: np.ndarray, thresh: float):
    if cost.size == 0:
        return np.empty((0, 2), dtype=int), np.arange(cost.shape[0]), np.arange(cost.shape[1])
    try:
        import lap
        _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
        matches = np.array([[i, x[i]] for i in range(len(x)) if x[i] >= 0], dtype=int).reshape(-1, 2)
        return matches, np.where(x < 0)[0], np.where(y < 0)[0]
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        keep = cost[r, c] <= thresh
        matches = np.stack([r[keep], c[keep]], axis=1).astype(int).reshape(-1, 2)
        return (matches, np.setdiff1d(np.arange(cost.shape[0]), matches[:, 0]),
                np.setdiff1d(np.arange(cost.shape[1]), matches[:, 1]))


def joint_stracks(a, b):
    seen = {t.track_id for t in a}
    return list(a) + [t for t in b if t.track_id not in seen]


def sub_stracks(a, b):
    drop = {t.track_id for t in b}
    return [t for t in a if t.track_id not in drop]


# ============================================================================================ tracker
class McBytePPTracker:
    def __init__(self, track_thresh: float = 0.6, track_buffer: int = 30, frame_rate: float = 30.0,
                 low_thresh: float = 0.1, new_track_margin: float = 0.1,
                 max_cost_1: float = 0.9, max_cost_2: float = 0.5, max_cost_unconfirmed: float = 0.7,
                 min_mm1: float = 0.9, min_mm2: float = 0.05,
                 cmc_method: str = "orb", cmc_downscale: int = 4, cmc_interval: int = 1,
                 embedder=None, reid_sim_thresh: float = 0.8, reid_new_max_len: int = 10, reid_min_updates: int = 2,
                 reid_min_frame_gap: int = 5, reid_min_det_score: float = 0.6, reid_min_box_area: float = 32 * 32,
                 reid_min_box_w: float = 25, reid_min_box_h: float = 50, reid_border_margin: int = 4, reid_border_sides: str = "all",
                 reid_max_feats: int = 50, reid_include_lost: bool = True, bank_size: int = 0, bank_max_age: int = 0,
                 keep_removed: int = 300):
        self.track_thresh = float(track_thresh)
        self.det_thresh = self.track_thresh + float(new_track_margin)
        self.low_thresh = float(low_thresh)
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        self.max_cost_1, self.max_cost_2 = float(max_cost_1), float(max_cost_2)
        self.max_cost_unconfirmed = float(max_cost_unconfirmed)
        self.min_mm1, self.min_mm2 = float(min_mm1), float(min_mm2)
        self.kalman_filter = KalmanFilter()
        self.cmc_method = str(cmc_method)
        self.cmc_downscale = int(cmc_downscale)
        self.gmc_interval = max(1, int(cmc_interval))

        self.embedder = embedder if (embedder is not None and getattr(embedder, "enabled", True)) else None
        self.reid_sim_thresh = float(reid_sim_thresh)
        self.reid_new_max_len = int(reid_new_max_len)
        self.reid_min_updates = int(reid_min_updates)
        self.reid_min_frame_gap = int(reid_min_frame_gap)
        self.reid_min_det_score = float(reid_min_det_score)
        self.reid_min_box_area = float(reid_min_box_area)
        self.reid_min_box_w, self.reid_min_box_h = float(reid_min_box_w), float(reid_min_box_h)
        self.reid_border_margin = int(reid_border_margin)
        self.reid_border_sides = str(reid_border_sides).lower()      # [robot] all | lr | none
        self.reid_max_feats = int(reid_max_feats)
        self.reid_include_lost = bool(reid_include_lost)
        self.bank_size, self.bank_max_age = int(bank_size), int(bank_max_age)
        self.keep_removed = int(keep_removed)
        self.reset()

    @property
    def reid_enabled(self) -> bool:
        return self.embedder is not None

    def reset(self) -> None:
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []
        self.frame_id = 0
        self._next_id = 0
        self.reid_identity_bank: Dict[int, dict] = {}
        self.events: List[tuple] = []      # (frame, "nhan lai", ID cũ của track, ID nhận, độ giống) — cho script test
        self.gmc = None
        self.set_cmc_enabled(getattr(self, "cmc_active", True))

    def set_cmc_enabled(self, enabled: bool) -> None:
        """Bật/tắt bù chuyển động camera lúc đang chạy (node bật khi robot di chuyển, tắt khi đứng yên cho nhẹ).
        cmc_method = none thì luôn tắt. Mỗi lần bật tạo GMC mới: frame đầu sau khi bật coi như không chuyển động."""
        self.cmc_active = bool(enabled) and self.cmc_method != "none"
        if self.cmc_active and self.gmc is None:
            self.gmc = GMC(method=self.cmc_method, downscale=self.cmc_downscale)
        elif not self.cmc_active:
            self.gmc = None
        self.last_warp = np.eye(2, 3, dtype=np.float32)

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    # ------------------------------------------------------------------------------------ ghép có điều kiện (mask)
    def conditioned_assignment(self, dists, max_cost, strack_pool, detections, masks, img_hw):
        dists_cp = np.copy(dists)
        img_h, img_w = img_hw
        for i in range(dists_cp.shape[0]):
            row_ok = dists[i, :] <= max_cost
            for j in range(dists_cp.shape[1]):
                if dists[i, j] > max_cost:
                    continue
                if not (row_ok.sum() > 1 or (dists[:, j] <= max_cost).sum() > 1):
                    # ghép rõ ràng: chặn mọi lựa chọn khác trên hàng và cột
                    dists_cp[i, :] += 10
                    dists_cp[:, j] += 10
                    dists_cp[i, j] = dists[i, j]
                    continue
                if not masks:
                    continue
                m = masks.get(strack_pool[i].track_id)
                if m is None:
                    continue
                n_all = int(m.sum())
                if n_all == 0:
                    continue
                x, y, w, h = detections[j].tlwh
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(img_w, x1 + int(w)), min(img_h, y1 + int(h))
                if x2 <= x1 or y2 <= y1:
                    continue
                in_bb = int(m[y1:y2, x1:x2].sum())
                mm1 = in_bb / n_all                              # "mc": phần mask nằm trong khung
                mm2 = in_bb / ((y2 - y1) * (x2 - x1))            # "mf": phần khung được mask lấp
                if mm2 >= self.min_mm2:
                    if mm1 < self.min_mm1:
                        continue
                    dists_cp[i, j] -= mm2
        matches, u_track, u_det = linear_assignment(dists_cp, thresh=max_cost)
        return matches, u_track, u_det

    # ------------------------------------------------------------------------------------ một frame
    def update(self, dets: np.ndarray, frame_bgr: Optional[np.ndarray], masks: Optional[Dict[int, np.ndarray]] = None):
        """
        dets: (N, 5) x1, y1, x2, y2, score (pixel). masks: {track_id: mask bool HxW} của frame này (hoặc None).
        Trả về (output_stracks, removed_ids, new_confirmed): track đang hiển thị (dùng .output_id, .last_det_tlwh),
        ID nội bộ của track vừa bị xoá, track vừa được xác nhận (để tạo mask).
        """
        self.frame_id += 1
        activated, refind, lost, removed = [], [], [], []
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        scores, bboxes = dets[:, 4], dets[:, :4]
        img_hw = frame_bgr.shape[:2] if frame_bgr is not None else (10 ** 6, 10 ** 6)

        remain = scores > self.track_thresh
        second = np.logical_and(scores > self.low_thresh, scores < self.track_thresh)
        detections = [STrack(STrack.tlbr_to_tlwh(b), s, self.reid_max_feats)
                      for b, s in zip(bboxes[remain], scores[remain])]

        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked = [t for t in self.tracked_stracks if t.is_activated]

        # ---- vòng 1: det điểm cao
        strack_pool = joint_stracks(tracked, self.lost_stracks)
        STrack.multi_predict(strack_pool)
        if self.gmc is not None and frame_bgr is not None:
            try:
                if self.frame_id % self.gmc_interval == 0:
                    warp = self.gmc.apply(frame_bgr, bboxes[remain])
                    if _warp_looks_safe(warp):
                        self.last_warp = warp
                    else:
                        warp = None
                else:
                    warp = self.last_warp
                if warp is not None:
                    STrack.multi_gmc(strack_pool, warp)
                    STrack.multi_gmc(unconfirmed, warp)
            except Exception:
                self.last_warp = None

        dists = fuse_score(iou_distance(strack_pool, detections), detections)
        matches, u_track, u_det = self.conditioned_assignment(dists, self.max_cost_1, strack_pool, detections,
                                                              masks, img_hw)
        for it, idet in matches:
            track, det = strack_pool[it], detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind.append(track)

        # ---- vòng 2: det điểm thấp với track đang theo còn lại
        detections_second = [STrack(STrack.tlbr_to_tlwh(b), s, self.reid_max_feats)
                             for b, s in zip(bboxes[second], scores[second])]
        r_tracked = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]
        dists = iou_distance(r_tracked, detections_second)
        matches, u_track2, _ = self.conditioned_assignment(dists, self.max_cost_2, r_tracked, detections_second,
                                                           masks, img_hw)
        for it, idet in matches:
            track, det = r_tracked[it], detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind.append(track)
        for it in u_track2:
            track = r_tracked[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost.append(track)

        # ---- vòng 3: track chưa xác nhận
        detections = [detections[i] for i in u_det]
        dists = fuse_score(iou_distance(unconfirmed, detections), detections)
        matches, u_unconf, u_det = self.conditioned_assignment(dists, self.max_cost_unconfirmed, unconfirmed,
                                                               detections, masks, img_hw)
        new_confirmed = []
        for it, idet in matches:
            unconfirmed[it].update(detections[idet], self.frame_id)
            new_confirmed.append(unconfirmed[it])
            activated.append(unconfirmed[it])
        for it in u_unconf:
            unconfirmed[it].mark_removed()
            removed.append(unconfirmed[it])

        # ---- tạo track mới
        for inew in u_det:
            track = detections[inew]
            if track.score < self.det_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id, self._new_id())
            activated.append(track)

        # ---- cập nhật trạng thái
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed.append(track)
                self._stash_identity_if_ready(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.lost_stracks = sub_stracks(self.lost_stracks, removed)
        self.removed_stracks.extend(removed)

        # ---- ReID
        self._update_reid_features_for_tracks(frame_bgr)
        removed_by_reid = self.try_reconnect_new_tracks()
        self._ensure_unique_export_ids()
        self._finalize_old_provisional_export_ids()
        self._trim_bank()
        if len(self.removed_stracks) > self.keep_removed:
            self.removed_stracks = self.removed_stracks[-self.keep_removed:]

        output = [t for t in self.tracked_stracks if t.is_activated]
        removed_ids = [t.track_id for t in removed] + removed_by_reid
        return output, removed_ids, new_confirmed

    # ------------------------------------------------------------------------------------ ReID
    def _stash_identity_if_ready(self, track: STrack) -> None:
        if track.export_id is None or track.reid_feat_avg is None:
            return
        if track.reid_num_updates < self.reid_min_updates:
            return
        self.reid_identity_bank[int(track.export_id)] = {
            "feat": track.reid_feat_avg.copy(), "end_frame": track.end_frame,
            "last_tlwh": np.asarray(track.last_det_tlwh, dtype=float).copy(), "track": None}

    def _trim_bank(self) -> None:
        bank = self.reid_identity_bank
        if self.bank_max_age > 0:
            for eid in [e for e, v in bank.items() if self.frame_id - v["end_frame"] > self.bank_max_age]:
                del bank[eid]
        if self.bank_size > 0 and len(bank) > self.bank_size:
            for eid in sorted(bank, key=lambda e: bank[e]["end_frame"])[:len(bank) - self.bank_size]:
                del bank[eid]

    def _update_reid_features_for_tracks(self, frame_bgr) -> None:
        if self.embedder is None or frame_bgr is None:
            return
        img_h, img_w = frame_bgr.shape[:2]
        m = self.reid_border_margin
        todo = []
        for t in self.tracked_stracks:
            if not t.is_activated or t.state != TrackState.Tracked:
                continue
            if t.reid_last_frame >= 0 and self.frame_id - t.reid_last_frame < self.reid_min_frame_gap:
                continue
            x, y, w, h = t.last_det_tlwh
            if w * h < self.reid_min_box_area or w < self.reid_min_box_w or h < self.reid_min_box_h:
                continue
            if t.score < self.reid_min_det_score:
                continue
            # chạm mép: người có thể bị cắt. [robot] McByte++ gốc = "all" (mọi mép)
            lr = x <= m or x + w >= img_w - m
            tb = y <= m or y + h >= img_h - m
            if (self.reid_border_sides == "all" and (lr or tb)) or (self.reid_border_sides == "lr" and lr):
                continue
            todo.append(t)
        if not todo:
            return
        boxes = np.array([[t.last_det_tlwh[0], t.last_det_tlwh[1], t.last_det_tlwh[0] + t.last_det_tlwh[2],
                           t.last_det_tlwh[1] + t.last_det_tlwh[3]] for t in todo], dtype=float)
        feats = self.embedder.compute(frame_bgr, boxes)          # đã chuẩn hoá L2, tính theo lô
        for t, f in zip(todo, feats):
            t.add_reid_feature(np.asarray(f, dtype=np.float32), self.frame_id)

    def _get_new_reid_tracks(self) -> List[STrack]:
        res = []
        for t in self.tracked_stracks:
            if not t.is_activated or t.state != TrackState.Tracked or t.export_id_final:
                continue
            if t.reid_feat_avg is None or t.reid_num_updates < self.reid_min_updates:
                continue
            if self.frame_id - t.start_frame > self.reid_new_max_len:
                continue
            if t.export_id != t.track_id:
                continue
            res.append(t)
        return res

    def _reserved_export_ids(self) -> set:
        return {t.export_id for t in self.tracked_stracks + self.lost_stracks if t.export_id is not None}

    def try_reconnect_new_tracks(self) -> List[int]:
        """Nhận lại ID cũ cho track mới. Trả về ID nội bộ của các track mất dấu bị thay thế (để xoá mask)."""
        if self.embedder is None:
            return []
        new_tracks = self._get_new_reid_tracks()
        if not new_tracks:
            return []
        reserved = self._reserved_export_ids()
        identities = [(eid, info) for eid, info in self.reid_identity_bank.items() if eid not in reserved]
        if self.reid_include_lost:                                     # [robot]
            active = {t.export_id for t in self.tracked_stracks}
            for t in self.lost_stracks:
                if (t.export_id is not None and t.export_id_final and t.export_id not in active
                        and t.reid_feat_avg is not None and t.reid_num_updates >= self.reid_min_updates):
                    identities.append((t.export_id, {"feat": t.reid_feat_avg, "track": t}))
        if not identities:
            return []

        S = np.full((len(new_tracks), len(identities)), -1.0)
        for i, nt in enumerate(new_tracks):
            for j, (_, info) in enumerate(identities):
                sim = float(np.dot(nt.reid_feat_avg, info["feat"]))
                if sim >= self.reid_sim_thresh:
                    S[i, j] = sim
        if np.all(S < 0):
            return []
        best_j = np.argmax(S, axis=1)
        best_i = np.argmax(S, axis=0)
        replaced = []
        taken = set()
        for i, nt in enumerate(new_tracks):
            j = int(best_j[i])
            sim = float(S[i, j])
            if sim < self.reid_sim_thresh or best_i[j] != i:      # phải là lựa chọn tốt nhất của nhau
                continue
            eid, info = identities[j]
            if eid in taken:
                continue
            old = nt.output_id
            nt.export_id = int(eid)
            nt.export_id_final = True
            taken.add(eid)
            self.events.append((self.frame_id, "nhan lai", old, int(eid), sim))
            self.reid_identity_bank.pop(eid, None)
            lost_track = info.get("track")
            if lost_track is not None:                             # [robot] thay track mất dấu
                lost_track.mark_removed()
                self.lost_stracks = [t for t in self.lost_stracks if t is not lost_track]
                self.removed_stracks.append(lost_track)
                replaced.append(lost_track.track_id)
        return replaced

    def _ensure_unique_export_ids(self) -> None:
        def key(t):
            return (1 if t.export_id_final else 0, int(t.tracklet_len), float(t.score))
        owner: Dict[int, STrack] = {}
        for t in self.tracked_stracks:
            if not t.is_activated or t.state != TrackState.Tracked:
                continue
            if t.export_id is None:
                t.export_id, t.export_id_final = t.track_id, False
            cur = owner.get(t.export_id)
            if cur is None:
                owner[t.export_id] = t
            elif key(t) > key(cur):
                cur.export_id, cur.export_id_final = cur.track_id, False
                owner[t.export_id] = t
            else:
                t.export_id, t.export_id_final = t.track_id, False

    def _finalize_old_provisional_export_ids(self) -> None:
        for t in self.tracked_stracks:
            if not t.is_activated or t.state != TrackState.Tracked or t.export_id_final:
                continue
            if t.export_id != t.track_id:
                t.export_id_final = True
            elif self.frame_id - t.start_frame > self.reid_new_max_len or self.embedder is None:
                t.export_id_final = True
                if self.embedder is not None:
                    self.events.append((self.frame_id, "new", -t.track_id, int(t.export_id), 0.0))
