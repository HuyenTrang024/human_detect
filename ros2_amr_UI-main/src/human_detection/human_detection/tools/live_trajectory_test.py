"""
live_trajectory_test.py - Test DỰ ĐOÁN QUỸ ĐẠO người với camera RealSense D435i cắm trực tiếp vào máy tính.
Không cần ROS. Chạy đúng chuỗi của trajectory_node: YOLO + McByte++ -> đọc depth giữa thân (DepthLocator)
-> vị trí (m) -> IMM CV/CA/CT + EKF (tracking/imm_predictor.py).
Dùng camera D435i cắm vào máy (camera test, không phải front camera robot). fx, fy, cx, cy đọc từ chính camera đang
cắm; intr_* trong config/trajectory_params.yaml là của camera robot nên không dùng ở đây (chỉ in ra). Toạ độ tính từ camera (x = phía trước,
y = sang trái, m), đo thước dây từ mặt camera là so được ngay; KHÔNG dùng vị trí lắp so với robot (cam_x, cam_y, cam_z).
Camera đặt cố định, không có odom.

    cd src/human_detection
    python -m human_detection.tools.live_trajectory_test
    python -m human_detection.tools.live_trajectory_test --log-csv di_thang.csv --report quy_dao.txt --save-video quy_dao.mp4
    python -m human_detection.tools.live_trajectory_test --accel-std 0.5             # thử tham số khác

    #   --imm-meas range_bearing : phép đo khoảng cách + góc như bản gốc (camera ở gốc toạ độ)
    #   --imm-modes CV CT        : chọn bộ mô hình
    #   --no-mask                : McByte++ không mask EdgeTAM (tự tắt khi máy không có CUDA)

Màn hình:
  - Trái: ảnh camera, khung màu riêng cho từng ID, điểm vàng = chỗ đọc depth, nhãn "ID n  khoảng cách  tốc độ".
    Nhãn có thêm mô hình đang trội và xác suất (vd. "CT 72%"); bản đồ ghi xác suất CV/CA/CT cạnh mỗi người.
  - Phải: bản đồ nhìn từ trên xuống (camera ở đáy giữa, vòng tròn 1 m). Chấm nhạt = vị trí đã đo 3 s gần nhất,
    đường liền = quỹ đạo dự đoán 2 s tới, vòng mảnh = độ bất định 1 sigma tại các mốc 0,5 / 1 / 1,5 / 2 s.
    Dấu X trắng = vị trí mà 1 s TRƯỚC mô hình đã dự đoán cho lúc này: X càng sát chấm đặc thì dự đoán càng đúng.
Phím: q/Esc thoát | + / - / 0 zoom cửa sổ | c đo vị trí người gần nhất trong 2 s (so với thước dây) | p in báo cáo | r xoá thống kê

Báo cáo (khi thoát / bấm p): với mỗi mốc h = 0,5 / 1 / 1,5 / 2 s, so điểm dự đoán tại t+h với vị trí ĐO ĐƯỢC tại t+h:
  sai số trung bình, trung vị, p90 (m); mốc "đứng yên" (giả sử người không di chuyển); độ phủ 95% (tỉ lệ vị trí
  thật nằm trong 2,448 sigma, tốt khoảng 90–97%); tính riêng lúc người đang đi (> 0,3 m/s).
  Dự đoán đúng: khi người đang đi, sai số phải nhỏ hơn rõ so với mốc "đứng yên".

Quy trình test gợi ý (camera đặt cao 0,15–1 m, nhìn thẳng, chừa khoảng trống 1–5 m phía trước):
  1. Đứng yên ở 1,5 / 2 / 3 m thẳng trước camera và lệch trái/phải 0,5 m: bấm c, so x, y với thước dây.
  2. Đi thẳng lại gần rồi ra xa camera, tốc độ đều (~0,5–1 m/s), mỗi lượt 3–4 m.
  3. Đi ngang qua trước camera (trái -> phải) ở 2 m và 3 m.
  4. Đang đi thì dừng đột ngột; đi rồi rẽ 90 độ; đi chéo.
  5. Hai người đi ngược chiều nhau.
Ghi --log-csv cho từng kịch bản rồi chọn accel_std:
  python -m human_detection.tools.eval_trajectory --data di_thang.csv di_ngang.csv --sweep 0.3 0.5 0.7 1
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from ..tracking.depth_locator import body_point
from ..tracking.person_tracker import make_person_tracker
from .d435i_common import (ZoomWindow, DEFAULT_PARAMS, DEFAULT_TRACKER, DEFAULT_YOLO, D435iSource, FpsMeter, build_locator,
                           build_predictor, choose_intrinsics, color_of, draw_person_box, load_params, make_mount)

HORIZONS = (0.5, 1.0, 1.5, 2.0)
R95_2D = 2.448


class PredictionStats:
    def __init__(self, moving_speed: float = 0.3):
        self.moving_speed = moving_speed
        self.reset()

    def reset(self):
        self.frames = self.detected = self.located = 0
        self.wall0 = time.perf_counter()
        self.obs: Dict[int, tuple] = defaultdict(lambda: ([], []))
        self.preds: List[tuple] = []          # (id, t0, h, px, py, sigma, x0, y0, speed)

    def add(self, t, n_det, observations, trajs):
        self.frames += 1
        self.detected += n_det
        self.located += len(observations)
        for o in observations:
            ts, ps = self.obs[o.track_id]
            ts.append(t)
            ps.append((o.x, o.y))
        for tr in trajs:
            if tr.coasting:
                continue
            for f in tr.future:
                if any(abs(f.t - h) < 1e-6 for h in HORIZONS):
                    self.preds.append((tr.track_id, t, f.t, f.x, f.y, f.sigma, tr.x, tr.y, tr.speed))

    def _actual(self, tid, t0, target, tol=0.08, max_gap=0.5):
        ts, ps = self.obs.get(tid, ([], []))
        j = bisect.bisect_left(ts, target)
        cands = [k for k in (j - 1, j) if 0 <= k < len(ts) and abs(ts[k] - target) <= tol]
        if not cands:
            return None
        k = min(cands, key=lambda c: abs(ts[c] - target))
        i0 = bisect.bisect_left(ts, t0)
        if any(ts[m + 1] - ts[m] > max_gap for m in range(i0, k)):
            return None
        return ps[k]

    def report(self, title: str = "") -> str:
        L = ["=" * 76, "BAO CAO TEST DU DOAN QUY DAO (don vi: m)" + (f" - {title}" if title else ""), "=" * 76]
        if not self.frames:
            return "\n".join(L + ["Chua co frame nao."])
        wall = time.perf_counter() - self.wall0
        L.append(f"Frame: {self.frames}, toc do ca vong: {self.frames / wall:.1f} FPS")
        if self.detected:
            L.append(f"Doc duoc depth: {self.located}/{self.detected} luot nguoi ({100 * self.located / self.detected:.1f}%)"
                     "  (thap = depth thung, nguoi qua xa/gan, anh nguoc sang)")
        L.append("So diem du doan tai t+h voi vi tri DO DUOC tai t+h. 'dung yen' = gia su nguoi khong di chuyen.")
        L.append("Do phu 95% tot khoang 90-97%; thap hon nhieu = sigma bi danh gia thap (tang accel_std).")
        for label, cond in (("TAT CA", lambda s: True),
                            (f"KHI DANG DI (> {self.moving_speed} m/s)", lambda s: s > self.moving_speed)):
            L.append(f"[{label}]")
            L.append(f"  {'h(s)':>5} {'mau':>6} {'sai so TB':>10} {'trung vi':>9} {'p90':>8} {'dung yen TB':>12} "
                     f"{'do phu 95%':>11}")
            for h in HORIZONS:
                err, base, cov = [], [], []
                for tid, t0, hh, px, py, sg, x0, y0, spd in self.preds:
                    if abs(hh - h) > 1e-6 or not cond(spd):
                        continue
                    act = self._actual(tid, t0, t0 + hh)
                    if act is None:
                        continue
                    e = math.dist((px, py), act)
                    err.append(e)
                    base.append(math.dist((x0, y0), act))
                    cov.append(e <= R95_2D * sg)
                if err:
                    L.append(f"  {h:>5} {len(err):>6} {np.mean(err):>10.3f} {np.median(err):>9.3f} "
                             f"{np.percentile(err, 90):>8.3f} {np.mean(base):>12.3f} {100 * np.mean(cov):>10.1f}%")
                else:
                    L.append(f"  {h:>5} {0:>6}   (chua du du lieu)")
        L.append("Ket luan: du doan dung khi luc nguoi dang di 'sai so TB' nho hon ro 'dung yen TB'.")
        return "\n".join(L)


class BirdView:
    """Nhìn từ trên xuống: x (trước) hướng lên, y (trái) hướng sang trái, gốc toạ độ ở đáy giữa."""

    def __init__(self, h: int, w: int = 420, max_range: float = 6.0, origin_x: float = 0.0):
        self.h, self.w, self.max_range, self.ox = h, w, max_range, origin_x
        self.s = (h - 30) / max_range

    def px(self, x, y):
        return int(self.w / 2 - y * self.s), int(self.h - 15 - x * self.s)

    def draw(self, history, trajs, checks, frame_name: str) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 25, np.uint8)
        for k in range(1, int(self.max_range) + 1):
            cv2.circle(img, self.px(0, 0), int(k * self.s), (60, 60, 60), 1)
            cv2.putText(img, f"{k}m", self.px(k, 0.05), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (130, 130, 130), 1)
        cv2.line(img, self.px(0, 0), self.px(self.max_range, 0), (60, 60, 60), 1)
        cv2.drawMarker(img, self.px(self.ox, 0), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
        for tid, pts in history.items():
            col = tuple(c // 2 for c in color_of(tid))
            for _, (x, y) in pts:
                cv2.circle(img, self.px(x, y), 2, col, -1)
        for tr in trajs:
            col = color_of(tr.track_id)
            pts = [(tr.x, tr.y)] + [(f.x, f.y) for f in tr.future]
            cv2.polylines(img, [np.array([self.px(*p) for p in pts], np.int32)], False, col, 2)
            for f in tr.future:
                if abs(f.t * 2 - round(f.t * 2)) < 1e-6:
                    cv2.circle(img, self.px(f.x, f.y), max(1, int(f.sigma * self.s)), col, 1)
            cx, cy = self.px(tr.x, tr.y)
            cv2.circle(img, (cx, cy), 6, col, -1)
            cv2.putText(img, f"ID{tr.track_id}", (cx + 8, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            if tr.mode_probs:
                txt = " ".join(f"{k}{100 * v:.0f}" for k, v in tr.mode_probs.items())
                cv2.putText(img, txt, (cx + 8, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        for x, y in checks:
            cv2.drawMarker(img, self.px(x, y), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 11, 2)
        cv2.putText(img, f"nhin tu tren, goc = {frame_name} | X = du doan tu 1s truoc", (6, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1)
        return img


def _has_cuda(device) -> bool:
    import torch
    return torch.cuda.is_available() and str(device or "").lower() != "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", default="", help="số serial khi cắm nhiều camera")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--cam-pitch", type=float, default=0.0,
                    help="góc cúi của camera lúc test (độ, cúi xuống là dương). Đặt camera nhìn thẳng thì để 0")
    ap.add_argument("--accel-std", type=float, default=None, help="ghi đè accel_std trong yaml (m/s^1.5)")
    ap.add_argument("--imm-meas", choices=("xy", "range_bearing"), default=None, help="IMM: kiểu phép đo")
    ap.add_argument("--imm-modes", nargs="+", default=None, help="IMM: các mô hình, vd. CV CA CT")
    ap.add_argument("--yolo", default=str(DEFAULT_YOLO))
    ap.add_argument("--tracker", default=str(DEFAULT_TRACKER))
    ap.add_argument("--device", default=None)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--moving-speed", type=float, default=0.3)
    ap.add_argument("--log-csv", default="", help="ghi quan sát (t, track_id, x, y, std) cho eval_trajectory")
    ap.add_argument("--no-mask", action="store_true", help="tắt mask EdgeTAM của McByte++")
    ap.add_argument("--save-video", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--scale", type=float, default=2.0,
                    help="cửa sổ to gấp bao nhiêu lần ảnh (mặc định 2). Kéo góc cửa sổ hoặc phím + / - / 0 để zoom")
    args = ap.parse_args()

    p = load_params(args.params)
    src = D435iSource(args.width, args.height, args.fps, args.serial, with_depth=True)
    intr = choose_intrinsics(p, src.intr)             # fx, fy, cx, cy của camera đang cắm (không dùng intr_* yaml)
    mount = make_mount(p, "camera", 0.0, args.cam_pitch)
    print(f"  toa do tinh tu camera dang cam (x truoc, y trai), cui {mount.pitch_deg} do")
    locator = build_locator(p, mount)
    imm_kw = dict(measurement=args.imm_meas, modes=tuple(args.imm_modes) if args.imm_modes else None)
    predictor = build_predictor(p, args.accel_std, **imm_kw)
    print(f"  du doan: horizon={predictor.horizon_sec}s step={predictor.step_sec}s min_hits={predictor.min_hits} "
          f"accel_std={predictor.accel_std} gate_chi2={predictor.gate_chi2}")
    print(f"  bo du doan (ve len man hinh): {predictor.describe()}")
    pred_ms = 0.0
    tracker = make_person_tracker(args.yolo, args.tracker, device=args.device, conf=args.conf,
                                  overrides={"use_mask": not args.no_mask and _has_cuda(args.device)})
    print(f"  tracker: {tracker.describe()}")
    stats = PredictionStats(args.moving_speed)
    bird = BirdView(max(args.height, 360))
    fpsm = FpsMeter()

    log_f = log_w = None
    if args.log_csv:
        log_f = open(args.log_csv, "w", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        log_w.writerow(["t", "track_id", "x", "y", "std"])
    history: Dict[int, deque] = defaultdict(deque)
    pending: List[tuple] = []                     # (t_đích, id, x, y): dự đoán 1 s để vẽ dấu X
    capture: Optional[dict] = None
    writer = None
    win = "Test du doan quy dao D435i (q thoat, c do vi tri, p bao cao, r xoa)"
    zoom = None

    try:
        while True:
            if args.max_frames and stats.frames >= args.max_frames:
                break
            fr = src.read()
            if fr is None:
                break
            t, color, depth = fr
            people = tracker.track(color)
            observations, located = [], {}
            for person in people:
                ob = locator.locate(person, depth, intr)
                if ob is not None:
                    observations.append(ob)
                    located[person.track_id] = ob
            t0p = time.perf_counter()
            trajs = predictor.update(t, observations)
            pred_ms += 1000 * (time.perf_counter() - t0p)
            stats.add(t, len(people), observations, trajs)
            by_id = {tr.track_id: tr for tr in trajs}

            for o in observations:
                history[o.track_id].append((t, (o.x, o.y)))
                if log_w is not None:
                    log_w.writerow([f"{t:.4f}", o.track_id, f"{o.x:.4f}", f"{o.y:.4f}", f"{o.std:.4f}"])
            for tid in list(history):
                while history[tid] and t - history[tid][0][0] > 3.0:
                    history[tid].popleft()
                if not history[tid]:
                    del history[tid]
            for tr in trajs:
                if not tr.coasting:
                    for f in tr.future:
                        if abs(f.t - 1.0) < 1e-6:
                            pending.append((t + 1.0, tr.track_id, f.x, f.y))
            pending = [c for c in pending if c[0] > t - 0.3]
            latest = {}
            for c in pending:
                if c[0] <= t:
                    latest[c[1]] = c
            checks = [(c[2], c[3]) for c in latest.values()]

            if capture is not None:
                if observations:
                    near = min(observations, key=lambda o: math.hypot(o.x - mount.x, o.y - mount.y))
                    capture["pts"].append((near.x, near.y))
                if t - capture["t0"] >= 2.0:
                    pts = np.array(capture["pts"]) if capture["pts"] else np.zeros((0, 2))
                    if len(pts):
                        rng = np.hypot(pts[:, 0] - mount.x, pts[:, 1] - mount.y)
                        print(f"[DO VI TRI] {len(pts)} mau | x (truoc) = {np.median(pts[:, 0]):.3f} m, "
                              f"y (trai) = {np.median(pts[:, 1]):.3f} m, khoang cach toi camera = {np.median(rng):.3f} m "
                              f"(dao dong {np.std(rng):.3f} m)")
                    else:
                        print("[DO VI TRI] khong doc duoc vi tri nguoi nao trong 2 s")
                    capture = None

            view = color.copy()
            for person in people:
                ob = located.get(person.track_id)
                u, v = body_point(person.bbox, locator.params.body_ratio)
                cv2.circle(view, (int(u), int(v)), 4, (0, 255, 255) if ob else (0, 0, 255), -1)
                if ob is None:
                    txt = "khong doc duoc depth"
                else:
                    txt = f"{math.hypot(ob.x - mount.x, ob.y - mount.y):.2f}m"
                    tr = by_id.get(person.track_id)
                    if tr is not None:
                        txt += f" {tr.speed:.2f}m/s"
                        if tr.mode_probs:
                            best = max(tr.mode_probs, key=tr.mode_probs.get)
                            txt += f" {best} {100 * tr.mode_probs[best]:.0f}%"
                draw_person_box(view, person.bbox, person.track_id, txt)
            fps = fpsm.tick()
            h_img = view.shape[0]
            cv2.rectangle(view, (0, h_img - 24), (view.shape[1], h_img), (0, 0, 0), -1)
            cv2.putText(view, f"{fps:.1f} FPS | nguoi {len(people)} | doc duoc depth {len(observations)} | "
                        f"quy dao {len(trajs)}" + ("  [DANG DO 2s - dung yen]" if capture else ""),
                        (6, h_img - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            bv = bird.draw(history, trajs, checks, "camera")
            if bv.shape[0] != view.shape[0]:
                bv = cv2.resize(bv, (int(bv.shape[1] * view.shape[0] / bv.shape[0]), view.shape[0]))
            out = np.hstack([view, bv])

            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if not args.no_show:
                if zoom is None:
                    zoom = ZoomWindow(win, args.scale)
                zoom.show(out)
                key = cv2.waitKey(1) & 0xFF
                zoom.key(key)
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    capture = {"t0": t, "pts": []}
                    print("[DO VI TRI] dung yen 2 s ...")
                elif key == ord("p"):
                    print(stats.report(predictor.describe()))
                elif key == ord("r"):
                    stats.reset()
                    pred_ms = 0.0
                    print("Da xoa thong ke.")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if writer is not None:
            writer.release()
        if log_f is not None:
            log_f.close()
        cv2.destroyAllWindows()

    rep = stats.report(predictor.describe())
    if stats.frames:
        rep += f"\nThoi gian du doan TB moi frame: {pred_ms / stats.frames:.2f} ms"
    print("\n" + rep)
    if args.report:
        Path(args.report).write_text(rep + "\n", encoding="utf-8")
        print(f"Da ghi bao cao: {args.report}")
    if args.log_csv:
        print(f"Da ghi quan sat: {args.log_csv} -> python -m human_detection.tools.eval_trajectory "
              f"--data {args.log_csv} --sweep 0.3 0.5 0.7 1")


if __name__ == "__main__":
    main()
