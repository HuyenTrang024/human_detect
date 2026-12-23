"""
live_mcbytepp_test.py - Test McByte++ (YOLO + ByteTrack + mask EdgeTAM + ReID nhận lại người) với camera thật.
Không cần ROS. Tập trung vào việc GIỮ ĐÚNG ID KHI NGƯỜI RA KHỎI KHUNG RỒI QUAY LẠI.

Chạy trong conda env có torch CUDA + EdgeTAM (env human_detect):
    conda activate human_detect
    cd ros2_amr_UI-main/src/human_detection
    python -m human_detection.tools.live_mcbytepp_test                       # RealSense D435i 640x360 @ 30 FPS
    python -m human_detection.tools.live_mcbytepp_test --source 0            # webcam số 0
    python -m human_detection.tools.live_mcbytepp_test --source raw.mp4      # video đã quay
    python -m human_detection.tools.live_mcbytepp_test --expected-people 2 --save-raw raw_mc.mp4 \
        --save-video mcbytepp.mp4 --report mcbytepp.txt
    #   --no-mask      : McByte++ không mask (nhẹ, như chạy trên robot không GPU)
    #   --reid none    : tắt ReID (chỉ ByteTrack + mask) để thấy ReID giúp được bao nhiêu
    #   --cmc none     : tắt bù chuyển động camera (camera đứng yên)

Màn hình: khung + mask tô màu theo ID (ID 1 đỏ, 2 xanh dương, ...). Khung xám "ID ?" = track mới đang chờ ReID quyết
định là người cũ hay người mới. Khi ReID nhận lại người cũ, dòng trên cùng báo "NHAN LAI ID n" trong 2 s.
Phím: q/Esc thoát | + / - / 0 zoom cửa sổ | m bật/tắt tô mask | p in báo cáo | r xoá thống kê | s lưu ảnh màn hình

Kịch bản nên thử (mỗi kịch bản vài lần):
  1. Một người đi ra khỏi khung 3-5 s rồi quay lại (cùng phía, rồi phía bên kia).  -> phải giữ ID cũ
  2. Hai người, một người ra khỏi khung rồi quay lại.                              -> không được lấy ID người kia
  3. Người A ra khỏi khung, người B (mới, chưa từng thấy) đi vào.                   -> B phải nhận ID MỚI
  4. Hai người đi cắt nhau trước camera.                                          -> không đổi ID cho nhau
  5. Ra khỏi khung < 1 s rồi vào lại ở chỗ khác.

Báo cáo khi thoát (thêm --report để ghi file):
  - số ID đã dùng (với --expected-people: số ID thừa), thời gian sống, đoạn mất lâu nhất của từng ID;
  - "QUAY LAI DUNG ID": mỗi lần một ID biến mất > --exit-sec giây rồi xuất hiện lại với ĐÚNG ID đó;
  - "ID MOI TRONG LUC CO NGUOI VANG MAT": ID mới được cấp khi đang có người vắng mặt -> nếu thực tế đó là người cũ
    quay lại thì là ReID BỎ SÓT (kịch bản 1, 2); nếu là người mới thật thì đúng (kịch bản 3);
  - các lần ReID nhận lại người (độ giống), "nghi đổi ID" (ID mới gần chỗ một ID vừa mất), thời gian từng bước (YOLO, mask,
    ReID + tracking).
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from ..tracking.depth_locator import body_point, sample_depth
from ..tracking.person_tracker import make_person_tracker
from .d435i_common import ZoomWindow, DEFAULT_TRACKER, DEFAULT_YOLO, D435iSource, FpsMeter, VideoSource, color_of, draw_person_box


@dataclass
class Life:
    first: float
    last: float
    frames: int = 1
    longest_gap: float = 0.0
    last_center: tuple = (0.0, 0.0)
    conf_sum: float = 0.0


class TrackingStats:
    def __init__(self, switch_sec: float, switch_px: float):
        self.switch_sec, self.switch_px = switch_sec, switch_px
        self.reset()

    def reset(self):
        self.t0 = None
        self.frames = self.frames_with_people = self.people_total = 0
        self.wall0 = time.perf_counter()
        self.life: Dict[int, Life] = {}
        self.switches: List[tuple] = []

    def add(self, t: float, people) -> None:
        self.t0 = t if self.t0 is None else self.t0
        self.frames += 1
        self.people_total += len(people)
        if people:
            self.frames_with_people += 1
        current = {p.track_id for p in people}
        for p in people:
            c = p.center
            lf = self.life.get(p.track_id)
            if lf is None:
                for tid, old in self.life.items():     # ID mới gần chỗ một ID vừa biến mất
                    if tid not in current and 0 < t - old.last <= self.switch_sec \
                            and math.dist(old.last_center, c) <= self.switch_px:
                        self.switches.append((tid, p.track_id, t))
                        break
                self.life[p.track_id] = Life(t, t, 1, 0.0, c, p.conf)
            else:
                lf.longest_gap = max(lf.longest_gap, t - lf.last)
                lf.last, lf.last_center = t, c
                lf.frames += 1
                lf.conf_sum += p.conf

    def report(self, expected: int = 0) -> str:
        L = ["=" * 70, "BAO CAO TEST TRACKING (McByte++)", "=" * 70]
        if not self.frames:
            return "\n".join(L + ["Chua co frame nao."])
        wall = time.perf_counter() - self.wall0
        L.append(f"Frame: {self.frames}, toc do ca vong (doc anh + YOLO + ve): {self.frames / wall:.1f} FPS")
        L.append(f"Frame co nguoi: {self.frames_with_people} ({100 * self.frames_with_people / self.frames:.1f}%), "
                 f"so nguoi TB moi frame: {self.people_total / self.frames:.2f}")
        L.append(f"So ID da dung: {len(self.life)}"
                 + (f"   so nguoi thuc te: {expected}, ID thua: {max(0, len(self.life) - expected)}" if expected else ""))
        L.append(f"  {'ID':>4} {'frame':>7} {'bat dau(s)':>11} {'song(s)':>8} {'mat lau nhat(s)':>16} {'conf TB':>8}")
        for tid, lf in sorted(self.life.items()):
            L.append(f"  {tid:>4} {lf.frames:>7} {lf.first - self.t0:>11.1f} {lf.last - lf.first:>8.1f} "
                     f"{lf.longest_gap:>16.2f} {lf.conf_sum / lf.frames:>8.2f}")
        L.append(f"Nghi doi ID (ID moi gan cho ID vua mat < {self.switch_sec}s, < {self.switch_px:.0f}px): "
                 f"{len(self.switches)}")
        for a, b, t in self.switches[:30]:
            L.append(f"  t={t - self.t0:.1f}s: ID {a} -> ID {b}")
        live = sum(lf.last - lf.first for lf in self.life.values())
        if live > 0:
            L.append(f"Nghi doi ID / phut co nguoi: {60 * len(self.switches) / live:.2f}  (tot: gan 0)")
        L.append("Tracking tot: moi nguoi giu 1 ID suot lan test, 'mat lau nhat' nho, khong co ID thua.")
        return "\n".join(L)


class WebcamSource:
    """Webcam thường (cv2.VideoCapture(số)). Không có depth. Thời gian = đồng hồ máy."""

    def __init__(self, index: int, width: int, height: int, fps: int):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"Khong mo duoc webcam {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.intr = None

    def read(self):
        ok, frame = self.cap.read()
        return (time.time(), frame, None) if ok else None

    def close(self):
        self.cap.release()


class ReentryStats:
    """Theo dõi người ra khỏi khung rồi quay lại (chỉ xét ID đã xác nhận, dương)."""

    def __init__(self, exit_sec: float):
        self.exit_sec = exit_sec
        self.reset()

    def reset(self):
        self.t0 = None
        self.last_seen: Dict[int, float] = {}
        self.returns: List[tuple] = []          # (t, ID, vắng bao lâu)
        self.new_while_absent: List[tuple] = []  # (t, ID mới, [(ID vắng, vắng bao lâu)])

    def add(self, t: float, ids) -> None:
        self.t0 = t if self.t0 is None else self.t0
        for tid in ids:
            last = self.last_seen.get(tid)
            if last is None:
                absent = [(o, t - lt) for o, lt in self.last_seen.items() if o not in ids and t - lt >= self.exit_sec]
                if absent:
                    self.new_while_absent.append((t, tid, sorted(absent, key=lambda a: a[1])))
            elif t - last >= self.exit_sec:
                self.returns.append((t, tid, t - last))
            self.last_seen[tid] = t

    def report(self) -> str:
        t0 = self.t0 or 0.0
        L = [f"QUAY LAI DUNG ID (vang >= {self.exit_sec:.1f}s roi hien lai voi cung ID): {len(self.returns)}"]
        L += [f"  t={t - t0:.1f}s: ID {tid} quay lai sau {gap:.1f}s" for t, tid, gap in self.returns[:50]]
        L.append(f"ID MOI TRONG LUC CO NGUOI VANG MAT: {len(self.new_while_absent)}  (neu do la nguoi cu quay lai "
                 f"thi ReID da BO SOT; neu la nguoi moi that thi dung)")
        for t, tid, absent in self.new_while_absent[:50]:
            ab = ", ".join(f"ID {o} vang {g:.1f}s" for o, g in absent[:5])
            L.append(f"  t={t - t0:.1f}s: cap ID {tid} khi dang vang: {ab}")
        return "\n".join(L)


def overlay_masks(view: np.ndarray, masks: Dict[int, np.ndarray], alpha: float = 0.45) -> None:
    for tid, m in masks.items():
        if m is None or m.shape[:2] != view.shape[:2] or not m.any():
            continue
        col = np.array((160, 160, 160) if tid < 0 else color_of(tid), dtype=np.float32)
        view[m] = (view[m].astype(np.float32) * (1 - alpha) + col * alpha).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="d435i", help="d435i (mặc định) | số webcam (0, 1...) | đường dẫn video")
    ap.add_argument("--serial", default="", help="số serial khi cắm nhiều RealSense")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-depth", action="store_true", help="D435i: không mở depth (không hiện khoảng cách)")
    ap.add_argument("--yolo", default=str(DEFAULT_YOLO))
    ap.add_argument("--tracker", default=str(DEFAULT_TRACKER), help="yaml McByte++")
    ap.add_argument("--device", default=None, help="'cpu' / 'cuda' / để trống = tự chọn (YOLO, ReID, mask)")
    ap.add_argument("--conf", type=float, default=0.1, help="ngưỡng conf khi gọi YOLO")
    ap.add_argument("--no-mask", action="store_true", help="tắt mask EdgeTAM (McByte++ không mask)")
    ap.add_argument("--reid", choices=("osnet", "hist", "none"), default=None, help="ghi đè reid_backend")
    ap.add_argument("--reid-weights", default=None, help="ghi đè reid_weights")
    ap.add_argument("--reid-thresh", type=float, default=None, help="ghi đè reid_sim_thresh")
    ap.add_argument("--cmc", choices=("orb", "sparseOptFlow", "ecc", "none"), default=None, help="ghi đè cmc_method")
    ap.add_argument("--expected-people", type=int, default=0)
    ap.add_argument("--exit-sec", type=float, default=1.0, help="vắng ít nhất chừng này giây = đã ra khỏi khung")
    ap.add_argument("--switch-sec", type=float, default=1.0)
    ap.add_argument("--switch-px", type=float, default=120.0)
    ap.add_argument("--trail-sec", type=float, default=2.0)
    ap.add_argument("--save-raw", default="", help="ghi video GỐC (không vẽ) để chạy lại")
    ap.add_argument("--save-video", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--scale", type=float, default=2.0,
                    help="cửa sổ to gấp bao nhiêu lần ảnh (mặc định 2). Kéo góc cửa sổ hoặc phím + / - / 0 để zoom")
    args = ap.parse_args()

    s = args.source.lower()
    if s in ("d435i", "realsense", "rs"):
        src = D435iSource(args.width, args.height, args.fps, args.serial, with_depth=not args.no_depth)
    elif s.isdigit():
        src = WebcamSource(int(s), args.width, args.height, args.fps)
    else:
        src = VideoSource(args.source)

    overrides = {"reid_backend": args.reid, "reid_weights": args.reid_weights, "reid_sim_thresh": args.reid_thresh,
                 "cmc_method": args.cmc, "output_provisional": True}
    if args.no_mask:
        overrides["use_mask"] = False
    print("Dang nap YOLO, ReID" + ("" if args.no_mask else ", EdgeTAM") + " ...")
    tracker = make_person_tracker(args.yolo, args.tracker, device=args.device, conf=args.conf, overrides=overrides)
    name = tracker.describe() if hasattr(tracker, "describe") else Path(args.tracker).name
    print(f"Tracker: {args.tracker}\n  {name}")

    stats = TrackingStats(args.switch_sec, args.switch_px)
    reentry = ReentryStats(args.exit_sec)
    stage_ms = defaultdict(float)
    trails: Dict[int, deque] = defaultdict(deque)
    fpsm = FpsMeter()
    writer = raw_writer = None
    show_mask = True
    n_events = 0
    banner, banner_until = "", 0.0
    win = "Test McByte++ (q thoat, m mask, p bao cao, r xoa, s chup)"
    zoom = None

    try:
        while True:
            if args.max_frames and stats.frames >= args.max_frames:
                break
            fr = src.read()
            if fr is None:
                break
            t, color, depth = fr
            if args.save_raw:
                if raw_writer is None:
                    raw_writer = cv2.VideoWriter(args.save_raw, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                                 (color.shape[1], color.shape[0]))
                raw_writer.write(color)

            people = tracker.track(color)
            for k, v in tracker.timing.items():
                stage_ms[k] += v
            waiting = [p for p in people if p.track_id < 0]
            people = [p for p in people if p.track_id > 0]
            stats.add(t, people)
            reentry.add(t, {p.track_id for p in people})

            events = getattr(tracker, "id_events", [])
            for f, kind, old, new, sim in events[n_events:]:
                if kind == "nhan lai":
                    banner, banner_until = f"NHAN LAI ID {new} (do giong {sim:.2f})", time.perf_counter() + 2.0
                    print(f"[ReID] frame {f}: track tam {old} -> nhan lai ID {new} (do giong {sim:.2f})")
                elif kind == "new":
                    print(f"[ReID] frame {f}: khong khop ai -> nguoi moi ID {new}")
            n_events = len(events)

            view = color.copy()
            if show_mask:
                overlay_masks(view, getattr(tracker, "last_masks", {}))
            for p in people:
                trails[p.track_id].append((t, p.center))
            for tid in list(trails):
                tr = trails[tid]
                while tr and t - tr[0][0] > args.trail_sec:
                    tr.popleft()
                if not tr:
                    del trails[tid]
                    continue
                for _, (cx, cy) in tr:
                    cv2.circle(view, (int(cx), int(cy)), 3, color_of(tid), -1)
            for p in waiting:
                draw_person_box(view, p.bbox, p.track_id, "cho ReID")
            for p in people:
                txt = f"{p.conf:.2f}"
                if depth is not None:
                    u, v = body_point(p.bbox, 0.4)
                    z = sample_depth(depth, u, v)
                    txt += f" {z:.2f}m" if z else " ?m"
                draw_person_box(view, p.bbox, p.track_id, txt)

            fps = fpsm.tick()
            h_img, w_img = view.shape[:2]
            if banner and time.perf_counter() < banner_until:
                cv2.rectangle(view, (0, 0), (w_img, 26), (0, 140, 0), -1)
                cv2.putText(view, banner, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            ids = ", ".join(str(p.track_id) for p in sorted(people, key=lambda q: q.track_id)) or "-"
            cv2.rectangle(view, (0, h_img - 46), (w_img, h_img), (0, 0, 0), -1)
            ms = " | ".join(f"{k} {v:.0f}ms" for k, v in tracker.timing.items())
            cv2.putText(view, f"McByte++ | {ms}", (6, h_img - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(view, f"{fps:.1f} FPS | dang thay ID: {ids} | da dung {len(stats.life)} ID | quay lai dung "
                        f"{len(reentry.returns)} | ID moi khi co nguoi vang {len(reentry.new_while_absent)}",
                        (6, h_img - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            if args.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                             (w_img, h_img))
                writer.write(view)
            if not args.no_show:
                if zoom is None:
                    zoom = ZoomWindow(win, args.scale)
                zoom.show(view)
                key = cv2.waitKey(1) & 0xFF
                zoom.key(key)
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    show_mask = not show_mask
                elif key == ord("p"):
                    print(stats.report(args.expected_people) + "\n" + reentry.report())
                elif key == ord("r"):
                    stats.reset()
                    reentry.reset()
                    stage_ms.clear()
                    print("Da xoa thong ke (bo nho ID cua tracker van giu).")
                elif key == ord("s"):
                    fn = f"mcbytepp_{time.strftime('%H%M%S')}.jpg"
                    cv2.imwrite(fn, view)
                    print(f"Da luu {fn}")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if writer is not None:
            writer.release()
        if raw_writer is not None:
            raw_writer.release()
        cv2.destroyAllWindows()

    rep = f"Tracker: {args.tracker}\n  {name}\n"
    rep += stats.report(args.expected_people)
    rep += "\n" + reentry.report()
    ev = getattr(tracker, "id_events", [])
    got = [e for e in ev if e[1] == "nhan lai"]
    rep += f"\nReID cua McByte++: {len(got)} lan nhan lai nguoi cu, {len(ev) - len(got)} lan chot la nguoi moi"
    rep += "".join(f"\n  frame {f}: track tam {old} -> ID {new} (do giong {sim:.2f})" for f, _, old, new, sim in got[:50])
    if stats.frames:
        rep += "\nThoi gian TB moi frame: " + ", ".join(f"{k} {v / stats.frames:.1f} ms" for k, v in stage_ms.items())
    print("\n" + rep)
    if args.report:
        Path(args.report).write_text(rep + "\n", encoding="utf-8")
        print(f"Da ghi bao cao: {args.report}")


if __name__ == "__main__":
    main()
