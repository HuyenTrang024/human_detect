"""
Định vị người bằng camera depth (RealSense): bbox + ảnh depth đã căn theo ảnh màu -> (x, y) mét
trong hệ robot base_link. Python thuần + numpy, không import ROS.

Các bước cho mỗi người:
  1. Lấy điểm giữa thân: giữa bbox theo chiều ngang, cách đỉnh bbox body_ratio (40%) chiều cao.
     Tránh chân (hay lẫn sàn) và đầu (hay lẫn nền phía sau).
  2. Đọc depth trong một ô vuông quanh điểm đó. Bán kính ô tỉ lệ với BỀ RỘNG bbox (người ở xa hoặc
     đứng nghiêng thì bbox hẹp, ô cố định 21 px sẽ tràn ra nền). Bỏ điểm 0 (không đo được) và ngoài
     [min_depth, max_depth]. Nếu các điểm tách thành nhiều bề mặt (người + nền), lấy bề mặt GẦN NHẤT
     có đủ điểm; trung vị của bề mặt đó là Z (mét).
  3. Chiếu ngược pinhole (hệ quang học camera: X phải, Y xuống, Z ra trước):
         X = (u - cx) * Z / fx ,  Y = (v - cy) * Z / fy
  4. Đổi sang hệ thân camera (x trước, y trái, z lên): (Z, -X, -Y)
  5. Xoay theo góc lắp camera (cúi pitch, quay yaw) rồi tịnh tiến theo vị trí lắp camera trên robot
     -> hệ base_link (x trước, y trái, z lên, gốc ở tâm robot). Bỏ z: vị trí người trên mặt đất là (x, y).

Độ bất định: std = sqrt((std_base + std_k * Z^2)^2 + spread^2), trong đó spread là độ lệch chuẩn của bề
mặt đã chọn (ô lẫn mép người/nền thì lớn hơn). std_k phản ánh sai số depth stereo tăng theo Z^2.
Các hằng số mặc định là GIÁ TRỊ KHỞI ĐIỂM, CHƯA ĐO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .types import Observation, TrackedPerson


@dataclass(frozen=True)
class CameraIntrinsics:
    """Thông số nội của ảnh MÀU (depth đã căn theo ảnh màu nên dùng chung). Lấy từ CameraInfo.K."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_k(cls, k, width: int, height: int) -> "CameraIntrinsics":
        """k: 9 phần tử của ma trận K (theo hàng) như sensor_msgs/CameraInfo.k."""
        return cls(float(k[0]), float(k[4]), float(k[2]), float(k[5]), int(width), int(height))


@dataclass(frozen=True)
class CameraMount:
    """Vị trí/góc lắp camera so với base_link. ĐO trên robot thật."""
    x: float = 0.0             # m, camera ở trước tâm robot bao nhiêu
    y: float = 0.0             # m, lệch sang trái
    z: float = 0.5             # m, cao hơn gốc base_link (chỉ ảnh hưởng toạ độ z, không ảnh hưởng x, y trên mặt đất)
    yaw_deg: float = 0.0       # quay trái (dương) quanh trục thẳng đứng
    pitch_deg: float = 0.0     # cúi xuống (dương)

    def to_base(self, xc: float, yc: float, zc: float) -> Tuple[float, float, float]:
        """Điểm trong hệ thân camera (x trước, y trái, z lên) -> base_link."""
        p, w = math.radians(self.pitch_deg), math.radians(self.yaw_deg)
        # cúi xuống = quay dương quanh trục y (trái): trục x của camera chúi xuống đất
        x1 = xc * math.cos(p) + zc * math.sin(p)
        z1 = -xc * math.sin(p) + zc * math.cos(p)
        x2 = x1 * math.cos(w) - yc * math.sin(w)
        y2 = x1 * math.sin(w) + yc * math.cos(w)
        return self.x + x2, self.y + y2, self.z + z1


@dataclass(frozen=True)
class DepthParams:
    body_ratio: float = 0.4        # điểm lấy depth: cách đỉnh bbox bao nhiêu phần chiều cao
    radius_px: int = 10            # bán kính TỐI ĐA của ô lấy mẫu (pixel)
    radius_ratio: float = 0.15     # bán kính = radius_ratio * bề rộng bbox, kẹp trong [radius_min_px, radius_px]
    radius_min_px: int = 3
    step_px: int = 2               # bước lấy mẫu khi ô lớn (ô nhỏ lấy hết từng pixel)
    min_valid: int = 5             # số điểm depth hợp lệ tối thiểu
    min_depth: float = 0.3         # m, gần hơn = không tin (dưới tầm đo của D4xx)
    max_depth: float = 8.0         # m, xa hơn = sai số quá lớn
    cluster_gap: float = 0.35      # m: hai điểm depth cách nhau hơn mức này là hai bề mặt khác nhau
    cluster_min_frac: float = 0.2  # bề mặt gần nhất phải chiếm ít nhất tỉ lệ này số điểm hợp lệ
    std_base: float = 0.05         # m
    std_k: float = 0.01            # m / m^2


@dataclass(frozen=True)
class DepthSample:
    z: float          # m, trung vị của bề mặt đã chọn
    spread: float     # m, độ lệch chuẩn của bề mặt đã chọn
    n: int            # số điểm thuộc bề mặt đã chọn
    frac: float       # tỉ lệ điểm hợp lệ trên cả ô (thấp = ô nhiều lỗ)


def body_point(bbox, body_ratio: float = 0.4) -> Tuple[float, float]:
    x1, y1, x2, y2 = (float(b) for b in bbox)
    return 0.5 * (x1 + x2), y1 + body_ratio * (y2 - y1)


def depth_msg_to_meters(data: bytes, width: int, height: int, step: int, encoding: str,
                        is_bigendian: bool = False) -> np.ndarray:
    """Dữ liệu sensor_msgs/Image depth -> mảng float32 (H, W) mét. 16UC1 = milimet, 32FC1 = mét."""
    enc = encoding.upper()
    if enc in ("16UC1", "MONO16"):
        dt = np.dtype(">u2" if is_bigendian else "<u2")
        scale = 0.001
    elif enc == "32FC1":
        dt = np.dtype(">f4" if is_bigendian else "<f4")
        scale = 1.0
    else:
        raise ValueError(f"Encoding depth khong ho tro: {encoding}")
    row = step // dt.itemsize
    arr = np.frombuffer(data, dtype=dt).reshape(height, row)[:, :width]
    out = arr.astype(np.float32) * scale
    out[~np.isfinite(out)] = 0.0
    return out


def _nearest_cluster(vals: np.ndarray, params: DepthParams) -> np.ndarray:
    """Tách các giá trị depth thành các bề mặt (khe > cluster_gap), trả về bề mặt GẦN nhất đủ điểm."""
    v = np.sort(vals)
    groups = np.split(v, np.nonzero(np.diff(v) > params.cluster_gap)[0] + 1)
    need = max(params.min_valid, int(math.ceil(params.cluster_min_frac * v.size)))
    for g in groups:                       # đã sắp theo khoảng cách tăng dần
        if g.size >= need:
            return g
    return max(groups, key=lambda g: g.size)


def sample_depth_ex(depth_m: np.ndarray, u: float, v: float, params: DepthParams = DepthParams(),
                    radius: Optional[int] = None) -> Optional[DepthSample]:
    """Đọc depth quanh (u, v) trong ô (2r+1)^2: bỏ điểm không hợp lệ, chọn bề mặt gần nhất, lấy trung vị.
    None nếu quá ít điểm hợp lệ."""
    h, w = depth_m.shape[:2]
    r = params.radius_px if radius is None else int(radius)
    ui, vi = int(round(u)), int(round(v))
    x0, x1 = max(0, ui - r), min(w, ui + r + 1)
    y0, y1 = max(0, vi - r), min(h, vi + r + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    s = 1 if r <= 6 else max(1, params.step_px)
    patch = depth_m[y0:y1:s, x0:x1:s].ravel()
    vals = patch[(patch >= params.min_depth) & (patch <= params.max_depth)]
    if vals.size < params.min_valid:
        return None
    grp = _nearest_cluster(vals, params)
    return DepthSample(z=float(np.median(grp)), spread=float(np.std(grp)),
                       n=int(grp.size), frac=float(vals.size) / float(patch.size))


def sample_depth(depth_m: np.ndarray, u: float, v: float, params: DepthParams = DepthParams()) -> Optional[float]:
    """Như sample_depth_ex nhưng chỉ trả Z (mét)."""
    s = sample_depth_ex(depth_m, u, v, params)
    return None if s is None else s.z


def pixel_depth_to_base(u: float, v: float, z: float, intr: CameraIntrinsics,
                        mount: CameraMount) -> Tuple[float, float, float]:
    """Pixel (u, v) + depth Z (m) -> điểm 3D trong base_link (x trước, y trái, z lên)."""
    X = (u - intr.cx) * z / intr.fx
    Y = (v - intr.cy) * z / intr.fy
    return mount.to_base(z, -X, -Y)


class DepthLocator:
    def __init__(self, mount: CameraMount = CameraMount(), params: DepthParams = DepthParams()):
        self.mount = mount
        self.params = params

    def patch_radius(self, bbox_width: float) -> int:
        """Bán kính ô lấy mẫu (pixel ảnh màu) theo bề rộng bbox, kẹp trong [radius_min_px, radius_px]."""
        r = int(round(self.params.radius_ratio * bbox_width))
        return max(self.params.radius_min_px, min(self.params.radius_px, r))

    def locate(self, person: TrackedPerson, depth_m: np.ndarray,
               intr: CameraIntrinsics) -> Optional[Observation]:
        """Observation (x, y) mét trong base_link; None nếu không đọc được depth.

        bbox tính theo pixel của ảnh màu kích thước intr.width x intr.height; nếu ảnh depth khác kích thước
        thì toạ độ được co giãn theo (chỉ đúng khi depth đã căn theo ảnh màu)."""
        u, v = body_point(person.bbox, self.params.body_ratio)
        h, w = depth_m.shape[:2]
        su, sv = w / float(intr.width), h / float(intr.height)
        r = max(1, int(round(self.patch_radius(person.width) * su)))
        s = sample_depth_ex(depth_m, u * su, v * sv, self.params, radius=r)
        if s is None:
            return None
        x, y, _ = pixel_depth_to_base(u, v, s.z, intr, self.mount)
        std = math.hypot(self.params.std_base + self.params.std_k * s.z * s.z, s.spread)
        return Observation(person.track_id, x, y, std, True, "depth")
