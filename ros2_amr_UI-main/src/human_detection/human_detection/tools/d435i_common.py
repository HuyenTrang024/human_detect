"""
Phần dùng chung cho hai script test với camera Intel RealSense D435i cắm trực tiếp vào máy tính:
    tools/live_mcbytepp_test.py    (test tracking McByte++)
    tools/live_trajectory_test.py  (test dự đoán quỹ đạo IMM)

Chỉ dùng camera đang cắm vào máy tính: thông số nội đọc từ chính camera đó, toạ độ tính từ camera. Cách mở camera
giống node camera trên robot (src/camera): ảnh màu BGR8 640x360 @ 30 FPS, depth Z16 cùng độ phân giải, căn theo
ảnh màu bằng rs2::align (mỗi pixel depth nằm đúng chỗ pixel màu), depth đổi ra mét. Không cần ROS.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from ..tracking.depth_locator import CameraIntrinsics, CameraMount, DepthLocator, DepthParams
from ..tracking.imm_predictor import make_trajectory_predictor

PKG_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = PKG_DIR / "config" / "trajectory_params.yaml"
DEFAULT_YOLO = PKG_DIR / "models" / "best.pt"
DEFAULT_TRACKER = PKG_DIR / "config" / "mcbytepp_person.yaml"

_GOLDEN = 0.618033988749895


def color_of(track_id: int):
    """Màu BGR riêng cho từng ID, không lặp lại: sắc độ (hue) bước theo tỉ lệ vàng trên vòng màu nên hai ID liền
    nhau luôn khác màu rõ (ID 1 đỏ). Độ đậm/sáng xen kẽ theo ID để các ID có sắc độ gần nhau vẫn phân biệt được."""
    i = int(track_id) - 1
    hue = int(180 * ((i * _GOLDEN) % 1.0))              # OpenCV: hue 0..179
    sat, val = (255, 255) if i % 2 == 0 else (200, 210)
    bgr = cv2.cvtColor(np.uint8([[[hue, sat, val]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(c) for c in bgr)


def draw_person_box(img, bbox, track_id: int, text: str = "") -> None:
    """Khung + nhãn có nền cùng màu với ID, chữ đen/trắng tuỳ độ sáng của màu.
    track_id âm = người đang chờ ReID xác nhận là ai: khung xám, nhãn "?"."""
    pending = int(track_id) < 0
    col = (160, 160, 160) if pending else color_of(track_id)
    thick = 1 if pending else 2
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
    label = ("ID ?" if pending else f"ID {track_id}") + (f" {text}" if text else "")
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y0 = max(th + 6, y1)
    cv2.rectangle(img, (x1, y0 - th - 6), (x1 + tw + 6, y0), col, -1)
    fg = (0, 0, 0) if sum(col) > 380 else (255, 255, 255)
    cv2.putText(img, label, (x1 + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg, 2)


# ---------------------------------------------------------------------------
# Tham số đọc từ trajectory_params.yaml (giống trajectory_node)
# ---------------------------------------------------------------------------
def load_params(path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("trajectory_node", {}).get("ros__parameters", {})


def make_mount(p: dict, frame: str = "camera", height: float = 0.0, pitch: float = 0.0) -> CameraMount:
    """Bản test dùng camera cắm vào máy: gốc toạ độ ở chính camera (x trước, y trái), không dùng cam_* của robot."""
    return CameraMount(0.0, 0.0, float(height or 0.0), 0.0, float(pitch or 0.0))


def build_locator(p: dict, mount: CameraMount) -> DepthLocator:
    params = DepthParams(body_ratio=float(p.get("body_ratio", 0.4)), radius_px=int(p.get("depth_radius_px", 10)),
                         radius_ratio=float(p.get("depth_radius_ratio", 0.15)),
                         radius_min_px=int(p.get("depth_radius_min_px", 3)),
                         min_depth=float(p.get("depth_min_m", 0.3)), max_depth=float(p.get("depth_max_m", 8.0)),
                         cluster_gap=float(p.get("depth_cluster_gap_m", 0.35)),
                         cluster_min_frac=float(p.get("depth_cluster_min_frac", 0.2)),
                         std_base=float(p.get("depth_std_base", 0.05)), std_k=float(p.get("depth_std_k", 0.01)))
    return DepthLocator(mount, params)


def build_predictor(p: dict, accel_std: Optional[float] = None, **imm_overrides):
    """Bộ dự đoán IMM theo tham số trong yaml. Camera test đặt ở gốc toạ độ."""
    return make_trajectory_predictor(p, accel_std, sensor_xy=(0.0, 0.0), **imm_overrides)


def intrinsics_from_params(p: dict):
    """fx, fy, cx, cy của camera trong yaml (intr_*, lấy từ camera_intrinsics.log). None nếu không có."""
    if float(p.get("intr_fx", 0.0)) <= 0:
        return None
    return CameraIntrinsics(float(p["intr_fx"]), float(p["intr_fy"]), float(p["intr_cx"]), float(p["intr_cy"]),
                            int(p.get("intr_width", 640)), int(p.get("intr_height", 360)))


def choose_intrinsics(p: dict, device_intr: CameraIntrinsics) -> CameraIntrinsics:
    """Bản test: luôn dùng fx, fy, cx, cy đọc từ chính camera đang cắm vào máy. intr_* trong yaml là của front
    camera trên robot (serial 140122075302, dùng cho trajectory_node), không đổi; chỉ in ra để tham khảo."""
    d = device_intr
    print(f"  fx, fy, cx, cy doc tu camera dang cam: {d.fx:.2f} {d.fy:.2f} {d.cx:.2f} {d.cy:.2f} ({d.width}x{d.height})")
    y = intrinsics_from_params(p)
    if y is not None:
        print(f"  (yaml intr_* cua camera robot, khong dung o day: {y.fx:.2f} {y.fy:.2f} {y.cx:.2f} {y.cy:.2f} "
              f"({y.width}x{y.height}))")
    print("  -> dung fx, fy, cx, cy cua camera dang cam")
    return d


# ---------------------------------------------------------------------------
# Camera D435i
# ---------------------------------------------------------------------------
class D435iSource:
    """
    Ảnh màu + depth (mét, đã căn theo ảnh màu) từ RealSense D435i. Thời gian mỗi khung = nhãn thời gian
    của camera (giây). Bỏ `warmup` khung đầu để camera ổn định phơi sáng.
    """

    def __init__(self, width: int = 640, height: int = 360, fps: int = 30, serial: str = "",
                 with_depth: bool = True, warmup: int = 30):
        import pyrealsense2 as rs
        self.rs = rs
        devices = rs.context().query_devices()
        if len(devices) == 0:
            raise SystemExit("Khong thay camera RealSense. Kiem tra cap USB 3 (cong xanh) va quyen udev.")
        names = [(d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number)) for d in devices]
        print("Camera RealSense tim thay: " + ", ".join(f"{n} (serial {s})" for n, s in names))
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if with_depth:
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.pipe = rs.pipeline()
        try:
            profile = self.pipe.start(cfg)
        except RuntimeError as e:
            raise SystemExit(f"Khong mo duoc camera voi {width}x{height}@{fps}: {e}") from e
        dev = profile.get_device()
        self.name = dev.get_info(rs.camera_info.name)
        self.serial = dev.get_info(rs.camera_info.serial_number)
        usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
        if "D435" not in self.name:
            print(f"CANH BAO: camera dang dung la {self.name}, khong phai D435i")
        if not str(usb).startswith("3"):
            print(f"CANH BAO: camera dang cam cong USB {usb}; nen dung USB 3 de du bang thong mau + depth")
        self.with_depth = with_depth
        self.depth_scale = dev.first_depth_sensor().get_depth_scale() if with_depth else 0.0
        self.align = rs.align(rs.stream.color) if with_depth else None
        ci = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intr = CameraIntrinsics(ci.fx, ci.fy, ci.ppx, ci.ppy, ci.width, ci.height)
        print(f"Dang dung {self.name} serial {self.serial}, USB {usb}, mau {width}x{height}@{fps}"
              + (" + depth can theo mau" if with_depth else ""))
        print(f"  thong so noi doc tu camera: fx={ci.fx:.2f} fy={ci.fy:.2f} cx={ci.ppx:.2f} cy={ci.ppy:.2f}")
        for _ in range(max(0, warmup)):
            try:
                self.pipe.wait_for_frames(5000)
            except RuntimeError:
                break

    def read(self):
        """(thời gian giây, ảnh màu BGR, depth mét hoặc None). None khi lỗi camera."""
        try:
            frames = self.pipe.wait_for_frames(5000)
        except RuntimeError as e:
            print(f"Loi doc camera: {e}")
            return None
        if self.align is not None:
            frames = self.align.process(frames)
        c = frames.get_color_frame()
        if not c:
            return self.read()
        color = np.asanyarray(c.get_data()).copy()
        depth = None
        if self.with_depth:
            d = frames.get_depth_frame()
            if not d:
                return self.read()
            depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        return c.get_timestamp() * 1e-3, color, depth

    def close(self):
        try:
            self.pipe.stop()
        except Exception:  # noqa: BLE001
            pass


class VideoSource:
    """File video (chạy lại một lần đã quay). Không có depth."""

    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Khong mo duoc video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = 0
        self.intr = None

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.n += 1
        return (self.n - 1) / self.fps, frame, None

    def close(self):
        self.cap.release()


class ZoomWindow:
    """Cửa sổ hiển thị phóng to được: mặc định to gấp `scale` lần ảnh gốc, kéo góc / phóng toàn màn hình được
    (giữ tỉ lệ khung hình). Phím + / - phóng to / thu nhỏ, 0 về `scale` ban đầu. Chỉ đổi cách hiển thị: ảnh xử lý và
    video ghi ra vẫn giữ kích thước gốc."""

    def __init__(self, name: str, scale: float = 2.0):
        self.name = name
        self.scale0 = self.scale = max(0.25, float(scale))
        self._size = None
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    def show(self, img) -> None:
        h, w = img.shape[:2]
        size = (int(round(w * self.scale)), int(round(h * self.scale)))
        if size != self._size:
            cv2.resizeWindow(self.name, *size)
            self._size = size
        cv2.imshow(self.name, img)

    def key(self, key: int) -> bool:
        """Xử lý phím zoom. True nếu là phím zoom."""
        if key in (ord("+"), ord("=")):
            self.scale = min(6.0, self.scale * 1.25)
        elif key in (ord("-"), ord("_")):
            self.scale = max(0.25, self.scale / 1.25)
        elif key == ord("0"):
            self.scale = self.scale0
        else:
            return False
        return True


class FpsMeter:
    def __init__(self):
        self.t = time.perf_counter()
        self.fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        dt, self.t = now - self.t, now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt
        return self.fps
