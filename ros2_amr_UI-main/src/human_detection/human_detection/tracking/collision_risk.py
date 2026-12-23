"""
Đánh giá nguy cơ va chạm giữa robot và những người đã có quỹ đạo dự đoán (PersonTrajectory).

Python thuần, không import ROS.

CHỈ CÓ NGHĨA khi quỹ đạo tính bằng MÉT, trong HỆ ROBOT tại thời điểm hiện tại. trajectory_node chạy Kalman
trong hệ odom rồi đổi quỹ đạo về hệ robot (tracking/odom.py: trajectory_to_base) trước khi gọi mô-đun này.

Hệ toạ độ robot: x = phía trước, y = bên TRÁI, gốc ở base_link.

Mô hình:
  - Robot là hình tròn bán kính robot_radius, đang chạy THẲNG về phía trước (+x) với vận tốc robot_vx
    (m/s; 0 = đứng yên, âm = lùi). Robot rẽ thì chưa tính.
  - Người đi theo quỹ đạo dự đoán (Kalman vận tốc không đổi): vị trí hiện tại, rồi các điểm tương lai
    kèm sigma (độ bất định, tăng theo thời gian). Giữa các điểm được nội suy tuyến tính.
  - Với mỗi thời điểm t trong thời gian dự đoán:
        d_eff(t) = khoảng cách(robot(t), người(t)) - sigma_k * sigma(t)
    Trừ bớt bất định để thận trọng: dự báo càng xa càng kém chắc thì càng coi người "gần hơn".
  - Mức nguy cơ theo giá trị nhỏ nhất của d_eff:
        DANGER : d_eff < robot_radius + person_radius
        WARN   : d_eff < robot_radius + person_radius + warn_margin
        SAFE   : còn lại

Mọi hằng số mặc định là GIÁ TRỊ KHỞI ĐIỂM, CHƯA ĐO. robot_radius phải đặt theo robot thật.

Về sigma_k: sigma của Kalman tăng theo ~t^2 (gia tốc ngẫu nhiên). Với accel_std = 1.0 và horizon 2 s, sigma ở
mốc 2 s là ~2 m. Nếu trừ cả sigma_k = 1.0 thì người ĐỨNG YÊN cách 2.5 m cũng bị DANGER ngay cả khi robot
đứng yên (đã thử). Mặc định 0.5 cho: đứng yên 2.0 m = WARN, >= 2.5 m = SAFE; người đi thẳng vào robot từ
3.5 m vẫn DANGER. Giá trị đúng phải chọn bằng dữ liệu thật: xem tools/eval_trajectory.py (độ phủ 95%).
Gốc toạ độ là base_link (vị trí lắp camera đã được trừ qua tham số cam_x, cam_y của trajectory_node).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .types import PersonTrajectory

SAFE, WARN, DANGER = "SAFE", "WARN", "DANGER"
UNKNOWN = "UNKNOWN"     # chỉ do trajectory_node gán khi không đủ dữ liệu để đánh giá (không phải "an toàn")
_ORDER = {SAFE: 0, WARN: 1, DANGER: 2}


@dataclass(frozen=True)
class RiskParams:
    robot_radius: float = 0.40      # m, bán kính hình tròn bao robot
    person_radius: float = 0.30     # m, bán kính coi như của một người
    sigma_k: float = 0.5            # trừ bớt sigma_k * sigma khỏi khoảng cách (0 = bỏ qua bất định)
    warn_margin: float = 0.60       # m, cách vùng DANGER thêm bấy nhiêu thì WARN
    step_sec: float = 0.05          # bước nội suy khi tìm khoảng cách nhỏ nhất

    @property
    def danger_dist(self) -> float:
        return self.robot_radius + self.person_radius

    @property
    def warn_dist(self) -> float:
        return self.danger_dist + self.warn_margin


@dataclass(frozen=True)
class PersonRisk:
    track_id: int
    level: str
    min_dist: float     # m, khoảng cách hiệu dụng nhỏ nhất (đã trừ bất định); có thể âm
    t_min: float        # s, thời điểm đạt giá trị đó (0 = ngay bây giờ)

    def to_dict(self, ndigits: int = 3) -> dict:
        return {"id": self.track_id, "level": self.level,
                "min_dist": round(self.min_dist, ndigits), "t_min": round(self.t_min, ndigits)}


def _path(traj: PersonTrajectory) -> Tuple[List[float], List[float], List[float], List[float]]:
    """(t, x, y, sigma) gồm điểm hiện tại (sigma = 0) và các điểm dự đoán, sắp theo t tăng dần."""
    pts = sorted(traj.future, key=lambda p: p.t)
    ts = [0.0] + [p.t for p in pts]
    xs = [traj.x] + [p.x for p in pts]
    ys = [traj.y] + [p.y for p in pts]
    ss = [0.0] + [p.sigma for p in pts]
    return ts, xs, ys, ss


def _lerp(t: float, ts: Sequence[float], vs: Sequence[float]) -> float:
    if t <= ts[0]:
        return vs[0]
    for i in range(1, len(ts)):
        if t <= ts[i]:
            span = ts[i] - ts[i - 1]
            a = 0.0 if span <= 0 else (t - ts[i - 1]) / span
            return vs[i - 1] + a * (vs[i] - vs[i - 1])
    return vs[-1]


def assess_person(traj: PersonTrajectory, robot_vx: float = 0.0,
                  params: RiskParams = RiskParams()) -> PersonRisk:
    ts, xs, ys, ss = _path(traj)
    horizon = ts[-1]
    n = max(1, int(round(horizon / params.step_sec)))
    best_d, best_t = math.inf, 0.0
    for k in range(n + 1):
        t = min(horizon, k * params.step_sec)
        px, py, sg = _lerp(t, ts, xs), _lerp(t, ts, ys), _lerp(t, ts, ss)
        d = math.hypot(px - robot_vx * t, py) - params.sigma_k * sg
        if d < best_d:
            best_d, best_t = d, t
    if best_d < params.danger_dist:
        level = DANGER
    elif best_d < params.warn_dist:
        level = WARN
    else:
        level = SAFE
    return PersonRisk(traj.track_id, level, best_d, best_t)


def worst_level(risks: Sequence[PersonRisk]) -> str:
    return max((r.level for r in risks), key=_ORDER.__getitem__, default=SAFE)


def assess_all(trajectories: Sequence[PersonTrajectory], robot_vx: float = 0.0,
               params: RiskParams = RiskParams()) -> Tuple[str, List[PersonRisk]]:
    """Mức tệ nhất và danh sách nguy cơ từng người, sắp theo d_eff tăng dần (nguy hiểm nhất đứng đầu)."""
    risks = sorted((assess_person(t, robot_vx, params) for t in trajectories), key=lambda r: r.min_dist)
    return worst_level(risks), risks
