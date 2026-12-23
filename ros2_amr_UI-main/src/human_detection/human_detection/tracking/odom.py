"""
Odometry của robot: đổi vị trí người từ hệ robot (base_link) sang hệ thế giới cố định (odom) và ngược lại.
Python thuần, không import ROS.

Vì sao cần: camera gắn trên robot, nên vị trí người đo được là TƯƠNG ĐỐI với robot. Robot chạy/quay thì
người đứng yên cũng "trôi" trong hệ robot và Kalman sẽ tưởng người đang đi. Đổi sang hệ odom (cố định
với mặt đất) trước khi lọc thì vận tốc ước lượng là vận tốc THẬT của người.

    p_odom = (ox, oy) + R(yaw) * p_base           (R: ma trận xoay 2D)
    p_base = R(-yaw) * (p_odom - (ox, oy))

Pose robot được lấy ĐÚNG thời điểm chụp ảnh (stamp của frame) bằng nội suy trong bộ đệm OdomBuffer,
vì robot quay 30 độ/s thì lệch 0.1 s đã làm người ở 3 m lệch ~0.16 m.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from .types import PersonTrajectory, PredictedPoint


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


@dataclass(frozen=True)
class Pose2D:
    """Pose robot (base_link) trong hệ thế giới (header.frame_id của /odom, thực tế là 'map').
    vx, vy, wz: vận tốc tiến, ngang (m/s) và quay (rad/s) trong hệ robot = twist của nav_msgs/Odometry
    (twist nằm trong child_frame_id = base_link)."""
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    vx: float = 0.0
    wz: float = 0.0
    vy: float = 0.0

    def base_to_world(self, x: float, y: float) -> Tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * x - s * y, self.y + s * x + c * y

    def world_to_base(self, x: float, y: float) -> Tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.x, y - self.y
        return c * dx + s * dy, -s * dx + c * dy

    def rotate_to_base(self, vx: float, vy: float) -> Tuple[float, float]:
        """Vector (vận tốc) hệ thế giới -> hệ robot (chỉ xoay, không tịnh tiến)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * vx + s * vy, -s * vx + c * vy


class OdomBuffer:
    """
    Lưu các pose odom gần đây và trả pose tại thời điểm bất kỳ.
    keep_sec      : giữ lịch sử bao lâu
    max_extrap_sec: cho phép lấy pose sau mẫu cuối (ngoại suy theo vận tốc) tối đa bấy nhiêu giây;
                    quá thì coi như odom bị trễ/mất -> None
    """

    def __init__(self, keep_sec: float = 2.0, max_extrap_sec: float = 0.2):
        self.keep_sec = keep_sec
        self.max_extrap_sec = max_extrap_sec
        self._t: List[float] = []
        self._p: List[Pose2D] = []

    def __len__(self) -> int:
        return len(self._t)

    def clear(self) -> None:
        self._t.clear()
        self._p.clear()

    def add(self, t: float, pose: Pose2D) -> None:
        if self._t and t < self._t[-1]:          # odom nhảy lùi (bag lặp lại, đổi nguồn): làm lại từ đầu
            self.clear()
        self._t.append(t)
        self._p.append(pose)
        cut = bisect.bisect_left(self._t, t - self.keep_sec)
        if cut > 0:
            del self._t[:cut]
            del self._p[:cut]

    def latest(self) -> Optional[Tuple[float, Pose2D]]:
        return (self._t[-1], self._p[-1]) if self._t else None

    def pose_at(self, t: float) -> Optional[Pose2D]:
        if not self._t:
            return None
        if t >= self._t[-1]:
            dt = t - self._t[-1]
            if dt > self.max_extrap_sec:
                return None
            p = self._p[-1]
            yaw = p.yaw + p.wz * dt
            c, sn = math.cos(p.yaw), math.sin(p.yaw)       # twist ở hệ robot -> xoay sang hệ thế giới
            return replace(p, x=p.x + (p.vx * c - p.vy * sn) * dt, y=p.y + (p.vx * sn + p.vy * c) * dt,
                           yaw=_wrap(yaw))
        if t <= self._t[0]:
            return self._p[0] if self._t[0] - t <= self.max_extrap_sec else None
        i = bisect.bisect_right(self._t, t)
        t0, t1 = self._t[i - 1], self._t[i]
        p0, p1 = self._p[i - 1], self._p[i]
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return Pose2D(x=p0.x + a * (p1.x - p0.x), y=p0.y + a * (p1.y - p0.y),
                      yaw=_wrap(p0.yaw + a * _wrap(p1.yaw - p0.yaw)),
                      vx=p0.vx + a * (p1.vx - p0.vx), wz=p0.wz + a * (p1.wz - p0.wz),
                      vy=p0.vy + a * (p1.vy - p0.vy))


def trajectory_to_base(traj: PersonTrajectory, pose: Pose2D) -> PersonTrajectory:
    """Quỹ đạo tính trong hệ thế giới -> hệ robot tại pose hiện tại (dùng cho nguy cơ va chạm)."""
    x, y = pose.world_to_base(traj.x, traj.y)
    vx, vy = pose.rotate_to_base(traj.vx, traj.vy)
    fut = []
    for p in traj.future:
        fx, fy = pose.world_to_base(p.x, p.y)
        fut.append(PredictedPoint(t=p.t, x=fx, y=fy, sigma=p.sigma))
    return replace(traj, x=x, y=y, vx=vx, vy=vy, future=fut)
