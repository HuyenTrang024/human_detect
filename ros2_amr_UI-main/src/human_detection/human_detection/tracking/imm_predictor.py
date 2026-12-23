"""
Dự đoán quỹ đạo người bằng IMM (Interacting Multiple Model) + EKF, theo thiết kế của
"Pedestrian Motion Tracking with IMM" (Eliassen, Dobkowski, Collicott — https://github.com/gravlaks/IMM-Pedestrian-Tracking).
Repo đó không kèm giấy phép nên đây là bản VIẾT LẠI thuật toán (không chép code), giữ nguyên:
  - trạng thái 7 chiều  x = [px, py, vx, vy, ax, ay, w]   (m, m/s, m/s^2, rad/s)
  - 3 mô hình chuyển động chạy song song, mỗi cái một EKF:
        CV  vận tốc không đổi        (đi thẳng đều)
        CA  gia tốc không đổi        (bắt đầu đi, dừng lại, tăng/giảm tốc)
        CT  tốc độ quay không đổi    (rẽ, đi vòng)
  - xác suất chuyển mô hình Markov PI (ở lại mô hình cũ với xác suất cao)
  - khi trộn trạng thái, phần (ax, ay, w) chỉ lấy trung bình trên CA và CT (CV không có các thành phần này)
  - phép đo khoảng cách + góc (range-bearing) từ một cảm biến đứng yên — đúng kiểu camera depth đo: sai số chủ
    yếu theo phương khoảng cách (depth), góc thì rất chính xác. Có thêm kiểu đo "xy" (toạ độ Descartes) cho khi
    toạ độ ở hệ thế giới và robot di chuyển (cảm biến không đứng yên ở gốc).

Khác bản gốc (sửa lỗi / cho chạy ổn định thời gian thực):
  - xác suất trộn mu_{i|j} = PI_ij p_i / c_j tính đúng theo cột j (bản gốc chia theo hàng);
  - cập nhật xác suất mô hình trong miền log (logsumexp), không cần chặn likelihood ở -500 hay đặt chuẩn hoá 1e-200;
  - w của CA tính từ gia tốc chỉ khi đang đi (> min_speed_for_turn), luôn giới hạn |w| <= max_turn_rate: khi người
    đứng yên, vận tốc ~ 0 nên w = (v x a)/|v|^2 nổ tung và làm hỏng dự đoán của CT;
  - PI tính theo dt thật (camera/YOLO không đều 30 FPS): xác suất ở lại = mode_stay_prob ^ (dt / mode_ref_dt).

Dự đoán tương lai: chạy bước dự đoán của IMM (trộn + dự đoán từng mô hình) liên tiếp, mỗi bước step_sec, không
cập nhật; vị trí/sigma lấy từ trạng thái gộp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .types import Observation, PersonTrajectory, PredictedPoint

N = 7
MODES = ("CV", "CA", "CT")


# ===================================================================== mô hình chuyển động
_Q_CACHE: Dict[tuple, np.ndarray] = {}


def _q_pv(T: float, q: float) -> np.ndarray:
    """Q 7x7 của nhiễu gia tốc trắng liên tục (mật độ q = sigma^2) trên (px, vx), (py, vy). Lưu sẵn theo (T, q)."""
    key = ("pv", round(T, 6), q)
    Q = _Q_CACHE.get(key)
    if Q is None:
        Q = np.zeros((N, N))
        a, b, c = q * T ** 3 / 3, q * T ** 2 / 2, q * T
        Q[0, 0] = Q[1, 1] = a
        Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = b
        Q[2, 2] = Q[3, 3] = c
        if len(_Q_CACHE) < 4096:
            _Q_CACHE[key] = Q
    return Q


@dataclass
class CVModel:
    sigma_a: float                      # m/s^1.5

    def f_F(self, x: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray]:
        F = np.zeros((N, N))
        F[:4, :4] = np.eye(4)
        F[0, 2] = F[1, 3] = T
        return F @ x, F                 # (ax, ay, w) = 0 như bản gốc

    def Q(self, x: np.ndarray, T: float) -> np.ndarray:
        return _q_pv(T, self.sigma_a ** 2).copy()


@dataclass
class CAModel:
    sigma_j: float                      # độ giật (jerk) ngẫu nhiên, m/s^2.5
    min_speed_for_turn: float = 0.2
    max_turn_rate: float = 3.0

    def f_F(self, x: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray]:
        F = np.eye(N)
        F[0, 2] = F[1, 3] = T
        F[0, 4] = F[1, 5] = T ** 2 / 2
        F[2, 4] = F[3, 5] = T
        xn = F[:6, :6] @ x[:6]
        out = np.concatenate([xn, x[6:7]])
        vx, vy, ax, ay = x[2], x[3], x[4], x[5]
        d = vx * vx + vy * vy
        if d > self.min_speed_for_turn ** 2:
            # tốc độ quay suy từ gia tốc: w = (v x a) / |v|^2 (bản gốc); Jacobian tương ứng
            w = (vx * ay - vy * ax) / d
            if abs(w) < self.max_turn_rate:
                out[6] = w
                F[6, :] = 0.0
                F[6, 2] = ay / d - (vx * ay - vy * ax) * 2 * vx / d ** 2
                F[6, 3] = -ax / d - (vx * ay - vy * ax) * 2 * vy / d ** 2
                F[6, 4] = -vy / d
                F[6, 5] = vx / d
            else:
                out[6] = math.copysign(self.max_turn_rate, w)
                F[6, :] = 0.0
        return out, F

    def Q(self, x: np.ndarray, T: float) -> np.ndarray:
        key = ("ca", round(T, 6), self.sigma_j)
        Q = _Q_CACHE.get(key)
        if Q is None:
            q = self.sigma_j ** 2
            T2, T3, T4, T5 = T ** 2, T ** 3, T ** 4, T ** 5
            blk = q * np.array([[T5 / 20, T4 / 8, T3 / 6],
                                [T4 / 8, T3 / 3, T2 / 2],
                                [T3 / 6, T2 / 2, T]])
            Q = np.zeros((N, N))
            for i in (0, 1):
                idx = [i, i + 2, i + 4]
                Q[np.ix_(idx, idx)] = blk
            Q[6, 6] = 1e-6
            if len(_Q_CACHE) < 4096:
                _Q_CACHE[key] = Q
        return Q


@dataclass
class CTModel:
    sigma_a: float                      # m/s^1.5
    sigma_w: float                      # rad/s^1.5
    max_turn_rate: float = 3.0

    def f_F(self, x: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray]:
        px, py, vx, vy = x[:4]
        w = float(np.clip(x[6], -self.max_turn_rate, self.max_turn_rate))
        F = np.zeros((N, N))
        F[6, 6] = 1.0
        out = np.zeros(N)
        if abs(w) < 1e-4:               # gần như đi thẳng: giới hạn khi w -> 0
            out[:4] = [px + T * vx, py + T * vy, vx, vy]
            F[:4, :4] = np.eye(4)
            F[0, 2] = F[1, 3] = T
            F[:4, 6] = [-T ** 2 * vy / 2, T ** 2 * vx / 2, -T * vy, T * vx]
        else:
            s, c = math.sin(w * T), math.cos(w * T)
            A = np.array([[s / w, (c - 1) / w], [(1 - c) / w, s / w], [c, -s], [s, c]])
            out[:4] = np.array([px, py, 0.0, 0.0]) + A @ np.array([vx, vy])
            F[:4, :4] = np.eye(4)
            F[0:2, 2:4] = A[0:2]
            F[2:4, 2:4] = A[2:4]
            wT = w * T
            F[:4, 6] = [
                (vy - (wT * vy + vx) * s + (wT * vx - vy) * c) / w ** 2,
                (-vx + (wT * vx - vy) * s + (wT * vy + vx) * c) / w ** 2,
                -T * (vx * s + vy * c),
                T * (vx * c - vy * s),
            ]
        # gia tốc hướng tâm của chuyển động quay (bản gốc): a = w x v
        out[4], out[5], out[6] = -w * vy, w * vx, w
        F[4, 3], F[4, 6] = -w, -vy
        F[5, 2], F[5, 6] = w, vx
        return out, F

    def Q(self, x: np.ndarray, T: float) -> np.ndarray:
        key = ("ct", round(T, 6), self.sigma_a, self.sigma_w)
        Q = _Q_CACHE.get(key)
        if Q is None:
            Q = _q_pv(T, self.sigma_a ** 2).copy()
            Q[6, 6] = T * self.sigma_w ** 2
            Q[4, 4] = Q[5, 5] = 1e-6
            if len(_Q_CACHE) < 4096:
                _Q_CACHE[key] = Q
        return Q


# ===================================================================== phép đo
def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Measurement:
    kind: str = "range_bearing"         # range_bearing | xy
    sensor_x: float = 0.0               # vị trí cảm biến (cùng hệ toạ độ với quan sát), cho range_bearing
    sensor_y: float = 0.0
    bearing_std: float = 0.01           # rad

    def z_R(self, ob_x: float, ob_y: float, std: float):
        if self.kind == "xy":
            return np.array([ob_x, ob_y]), np.diag([std ** 2, std ** 2])
        dx, dy = ob_x - self.sensor_x, ob_y - self.sensor_y
        return (np.array([math.hypot(dx, dy), math.atan2(dy, dx)]),
                np.diag([std ** 2, self.bearing_std ** 2]))

    def h_H(self, x: np.ndarray):
        H = np.zeros((2, N))
        if self.kind == "xy":
            H[0, 0] = H[1, 1] = 1.0
            return x[:2].copy(), H
        dx, dy = x[0] - self.sensor_x, x[1] - self.sensor_y
        r = max(math.hypot(dx, dy), 1e-3)
        H[0, 0], H[0, 1] = dx / r, dy / r
        H[1, 0], H[1, 1] = -dy / r ** 2, dx / r ** 2
        return np.array([r, math.atan2(dy, dx)]), H

    def innovation(self, z: np.ndarray, zhat: np.ndarray) -> np.ndarray:
        y = z - zhat
        if self.kind != "xy":
            y[1] = _wrap(y[1])
        return y


# ===================================================================== IMM cho một người
class IMMFilter:
    def __init__(self, models, meas: Measurement, x0: np.ndarray, P0: np.ndarray, mode_stay_prob: float,
                 mode_ref_dt: float, init_probs=None):
        self.models = models
        self.meas = meas
        M = len(models)
        self.x = [x0.copy() for _ in range(M)]
        self.P = [P0.copy() for _ in range(M)]
        self.p = np.full(M, 1.0 / M) if init_probs is None else np.asarray(init_probs, float) / np.sum(init_probs)
        self.stay = mode_stay_prob
        self.ref_dt = mode_ref_dt
        self.acc_idx = [i for i, m in enumerate(models) if not isinstance(m, CVModel)]
        self.cv_idx = [i for i, m in enumerate(models) if isinstance(m, CVModel)]

    def PI(self, dt: float) -> np.ndarray:
        M = len(self.models)
        if M == 1:
            return np.ones((1, 1))
        stay = self.stay ** max(dt / self.ref_dt, 1e-3)
        pi = np.full((M, M), (1 - stay) / (M - 1))
        np.fill_diagonal(pi, stay)
        return pi

    def _moments(self, w: np.ndarray, xs, Ps) -> Tuple[np.ndarray, np.ndarray]:
        """Trung bình và hiệp phương sai của hỗn hợp Gauss. (ax, ay, w) chỉ trộn trên CA/CT như bản gốc."""
        w = np.asarray(w, float)
        xs = xs if isinstance(xs, np.ndarray) else np.stack(xs)
        Ps = Ps if isinstance(Ps, np.ndarray) else np.stack(Ps)
        mean = w @ xs
        cov = np.tensordot(w, Ps, axes=1)
        d = xs - mean
        if self.acc_idx and len(self.acc_idx) < len(w):
            ai = self.acc_idx
            wa = w[ai]
            wa = wa / wa.sum() if wa.sum() > 1e-12 else np.full(len(wa), 1.0 / len(wa))
            mean[4:] = wa @ xs[ai, 4:]
            cov[4:, :] = 0.0
            cov[:, 4:] = 0.0
            cov[4:, 4:] = np.tensordot(wa, Ps[ai][:, 4:, 4:], axes=1)
            d = xs - mean
            d[self.cv_idx, 4:] = 0.0                     # CV không có (ax, ay, w)
        cov += (d * w[:, None]).T @ d
        return mean, (cov + cov.T) / 2

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        pi = self.PI(dt)
        c = pi.T @ self.p                                   # c_j = sum_i PI_ij p_i
        c = np.maximum(c, 1e-300)
        mix = (pi * self.p[:, None]) / c[None, :]           # mu_{i|j}, cột j
        xs, Ps = np.stack(self.x), np.stack(self.P)
        new_x, new_P = [], []
        for j, model in enumerate(self.models):
            x0, P0 = self._moments(mix[:, j], xs, Ps)
            xn, F = model.f_F(x0, dt)
            Pn = F @ P0 @ F.T + model.Q(x0, dt)
            new_x.append(xn)
            new_P.append((Pn + Pn.T) / 2)
        self.x, self.P, self.p = new_x, new_P, c / c.sum()

    def update(self, ob_x: float, ob_y: float, std: float) -> None:
        z, R = self.meas.z_R(ob_x, ob_y, std)
        loglik = np.zeros(len(self.models))
        for j in range(len(self.models)):
            zhat, H = self.meas.h_H(self.x[j])
            y = self.meas.innovation(z, zhat)
            S = H @ self.P[j] @ H.T + R
            Sinv_y = np.linalg.solve(S, y)
            K = self.P[j] @ H.T @ np.linalg.inv(S)
            self.x[j] = self.x[j] + K @ y
            I_KH = np.eye(N) - K @ H
            P = I_KH @ self.P[j] @ I_KH.T + K @ R @ K.T          # dạng Joseph như bản gốc
            self.P[j] = (P + P.T) / 2
            sign, logdet = np.linalg.slogdet(S)
            loglik[j] = -0.5 * (float(y @ Sinv_y) + logdet + 2 * math.log(2 * math.pi))
        lw = np.log(np.maximum(self.p, 1e-300)) + loglik
        lw -= lw.max()
        p = np.exp(lw)
        self.p = np.maximum(p / p.sum(), 1e-6)
        self.p /= self.p.sum()

    def forecast(self, step: float, n: int, interacting: bool = False):
        """Vị trí/hiệp phương sai gộp sau step, 2*step, ..., n*step giây, không đổi bộ lọc.
        interacting=False (mặc định): mỗi mô hình tự ngoại suy, xác suất mô hình lan theo PI (chuỗi Markov),
        chỉ gộp ở từng mốc — nhẹ hơn ~3 lần so với chạy lại bước trộn của IMM mỗi mốc, sai số như nhau trên
        quy_dao.csv. interacting=True: chạy đúng bước dự đoán IMM (trộn + dự đoán) liên tiếp."""
        if interacting:
            g = self.copy()
            out = []
            for _ in range(n):
                g.predict(step)
                out.append(g.estimate())
            return out
        xs = [x.copy() for x in self.x]
        Ps = [P.copy() for P in self.P]
        p = self.p.copy()
        pi = self.PI(step)
        out = []
        for _ in range(n):
            for j, model in enumerate(self.models):
                xs[j], F = model.f_F(xs[j], step)
                Ps[j] = F @ Ps[j] @ F.T + model.Q(xs[j], step)
            p = pi.T @ p
            out.append(self._moments(p, np.stack(xs), np.stack(Ps)))
        return out

    def estimate(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._moments(self.p, self.x, self.P)

    def mahalanobis2_xy(self, ob_x: float, ob_y: float, std: float) -> float:
        mean, cov = self.estimate()
        S = cov[:2, :2] + np.eye(2) * std ** 2
        d = np.array([ob_x, ob_y]) - mean[:2]
        return float(d @ np.linalg.solve(S, d))

    def copy(self) -> "IMMFilter":
        c = IMMFilter.__new__(IMMFilter)
        c.__dict__.update(self.__dict__)
        c.x = [v.copy() for v in self.x]
        c.P = [v.copy() for v in self.P]
        c.p = self.p.copy()
        return c


# ===================================================================== tạo từ tham số
IMM_PARAM_KEYS = {          # khoá yaml / tham số ROS -> trường IMMParams
    "imm_cv_accel_std": "cv_accel_std", "imm_ca_jerk_std": "ca_jerk_std", "imm_ct_accel_std": "ct_accel_std",
    "imm_ct_turn_std": "ct_turn_std", "imm_max_turn_rate": "max_turn_rate", "imm_mode_stay_prob": "mode_stay_prob",
    "imm_measurement": "measurement", "imm_bearing_std": "bearing_std",
}


def make_trajectory_predictor(p: dict, accel_std: Optional[float] = None,
                              sensor_xy: Tuple[float, float] = (0.0, 0.0), **overrides) -> "IMMTrajectoryPredictor":
    """
    Tạo IMMTrajectoryPredictor từ dict tham số (trajectory_params.yaml / tham số ROS).
    overrides: ghi đè trường của IMMParams (vd. measurement="range_bearing", modes=("CV","CT")).
    """
    common = dict(horizon_sec=float(p.get("horizon_sec", 2.0)), step_sec=float(p.get("step_sec", 0.25)),
                  min_hits=int(p.get("min_hits", 5)), lost_sec=float(p.get("lost_sec", 1.0)), init_vel_std=2.0,
                  gate_chi2=float(p.get("gate_chi2", 13.8)), max_rejects=int(p.get("max_rejects", 3)))
    a = float(accel_std if accel_std is not None else p.get("accel_std", 0.3))
    ip = IMMParams(cv_accel_std=a, ct_accel_std=a, sensor_x=sensor_xy[0], sensor_y=sensor_xy[1])
    for key, fld in IMM_PARAM_KEYS.items():
        if key in p and p[key] is not None and p[key] != "":
            setattr(ip, fld, type(getattr(ip, fld))(p[key]))
    if p.get("imm_modes"):
        m = p["imm_modes"]
        ip.modes = tuple(m.replace(",", " ").split()) if isinstance(m, str) else tuple(m)
    for k, v in overrides.items():
        if v is not None:
            setattr(ip, k, v)
    return IMMTrajectoryPredictor(params=ip, **common)


# ===================================================================== nhiều người
@dataclass
class _Track:
    f: IMMFilter
    last_stamp: float
    last_seen: float
    hits: int = 1
    rejects: int = 0
    feet_visible: bool = True
    method: str = "image"


@dataclass
class IMMParams:
    # Mặc định = cấu hình tốt nhất khi đo trên quy_dao.csv (03/12/2026, 5355 quan sát D435i, eval_trajectory):
    # CV/CA/CT, đo xy, jerk 0.1, turn 0.2, ở lại 0.99  ->  FDE 2 s 0.229 m (Kalman CV: 0.235 m).
    # Bản gốc (range_bearing, sigma 0.1/0.01, ở lại 0.95) trên cùng dữ liệu: FDE 0.280 m — xem README.
    cv_accel_std: float = 0.3           # CV: gia tốc ngẫu nhiên (m/s^1.5) = accel_std trong yaml
    ca_jerk_std: float = 0.1            # CA: độ giật ngẫu nhiên (m/s^2.5)
    ct_accel_std: float = 0.3           # CT: gia tốc ngẫu nhiên (m/s^1.5)
    ct_turn_std: float = 0.2            # CT: thay đổi tốc độ quay (rad/s^1.5)
    max_turn_rate: float = 2.0          # rad/s, giới hạn |w|
    mode_stay_prob: float = 0.99        # xác suất ở lại mô hình cũ sau mode_ref_dt (bản gốc: 0.95 mỗi frame 30 Hz)
    mode_ref_dt: float = 1 / 30
    measurement: str = "xy"             # xy | range_bearing (bản gốc). range_bearing chỉ đúng khi toạ độ ở hệ camera
    bearing_std: float = 0.03           # rad, sai số góc cho range_bearing: tâm khung YOLO rung ngang ~0.03 rad
    sensor_x: float = 0.0
    sensor_y: float = 0.0
    init_acc_std: float = 0.5
    interacting_forecast: bool = False  # True = dự đoán tương lai bằng bước trộn IMM đầy đủ (chậm hơn ~3 lần)
    init_turn_std: float = 0.5
    modes: Tuple[str, ...] = field(default_factory=lambda: MODES)


class IMMTrajectoryPredictor:
    """Mỗi track_id một bộ lọc IMM. PersonTrajectory trả về kèm mode_probs {"CV":.., "CA":.., "CT":..}."""

    def __init__(self, horizon_sec: float = 2.0, step_sec: float = 0.25, min_hits: int = 5, lost_sec: float = 1.0,
                 init_vel_std: float = 2.0, max_dt: float = 2.0, gate_chi2: float = 13.8, max_rejects: int = 3,
                 params: Optional[IMMParams] = None):
        self.horizon_sec = horizon_sec
        self.step_sec = step_sec
        self.min_hits = min_hits
        self.lost_sec = lost_sec
        self.init_vel_std = init_vel_std
        self.max_dt = max_dt
        self.gate_chi2 = gate_chi2
        self.max_rejects = max_rejects
        self.p = params or IMMParams()
        self.accel_std = self.p.cv_accel_std
        pp = self.p
        all_models = {"CV": CVModel(pp.cv_accel_std),
                      "CA": CAModel(pp.ca_jerk_std, max_turn_rate=pp.max_turn_rate),
                      "CT": CTModel(pp.ct_accel_std, pp.ct_turn_std, max_turn_rate=pp.max_turn_rate)}
        self.mode_names = tuple(m for m in pp.modes if m in all_models)
        self.models = [all_models[m] for m in self.mode_names]
        self.meas = Measurement(pp.measurement, pp.sensor_x, pp.sensor_y, pp.bearing_std)
        self._tracks: Dict[int, _Track] = {}
        self._now = None

    def describe(self) -> str:
        pp = self.p
        return (f"IMM-EKF {'/'.join(self.mode_names)} | do: {pp.measurement} | CV a={pp.cv_accel_std} "
                f"CA j={pp.ca_jerk_std} CT a={pp.ct_accel_std} w={pp.ct_turn_std} | o lai {pp.mode_stay_prob}"
                f"/{pp.mode_ref_dt:.3f}s")

    def reset(self) -> None:
        self._tracks.clear()
        self._now = None

    def _new_filter(self, ob: Observation) -> IMMFilter:
        pp = self.p
        x0 = np.array([ob.x, ob.y, 0, 0, 0, 0, 0], float)
        P0 = np.diag([ob.std ** 2, ob.std ** 2, self.init_vel_std ** 2, self.init_vel_std ** 2,
                      pp.init_acc_std ** 2, pp.init_acc_std ** 2, pp.init_turn_std ** 2])
        return IMMFilter(self.models, self.meas, x0, P0, pp.mode_stay_prob, pp.mode_ref_dt)

    def update(self, stamp: float, observations: List[Observation]) -> List[PersonTrajectory]:
        """Gọi mỗi frame với MỌI người đang thấy (danh sách rỗng cũng phải gọi để track tự hết hạn)."""
        if self._now is not None and stamp - self._now > self.max_dt:
            self._tracks.clear()
        self._now = stamp
        seen = set()
        for ob in observations:
            seen.add(ob.track_id)
            tr = self._tracks.get(ob.track_id)
            if tr is None:
                self._tracks[ob.track_id] = _Track(self._new_filter(ob), stamp, stamp, 1, 0, ob.feet_visible,
                                                   ob.method)
                continue
            tr.f.predict(stamp - tr.last_stamp)
            tr.last_stamp = stamp
            tr.last_seen = stamp
            if (self.gate_chi2 > 0 and tr.rejects < self.max_rejects
                    and tr.f.mahalanobis2_xy(ob.x, ob.y, ob.std) > self.gate_chi2):
                tr.rejects += 1
                continue
            tr.rejects = 0
            tr.f.update(ob.x, ob.y, ob.std)
            tr.hits += 1
            tr.feet_visible = ob.feet_visible
            tr.method = ob.method

        out: List[PersonTrajectory] = []
        for tid in list(self._tracks):
            tr = self._tracks[tid]
            if stamp - tr.last_seen > self.lost_sec:
                del self._tracks[tid]
                continue
            if tid not in seen:
                tr.f.predict(stamp - tr.last_stamp)
                tr.last_stamp = stamp
            if tr.hits < self.min_hits:
                continue
            out.append(self._snapshot(tid, tr, stamp, coasting=tid not in seen))
        return out

    def _snapshot(self, tid: int, tr: _Track, stamp: float, coasting: bool) -> PersonTrajectory:
        mean, _ = tr.f.estimate()
        future: List[PredictedPoint] = []
        n = int(round(self.horizon_sec / self.step_sec))
        for k, (m, P) in enumerate(tr.f.forecast(self.step_sec, n, self.p.interacting_forecast), start=1):
            future.append(PredictedPoint(t=k * self.step_sec, x=float(m[0]), y=float(m[1]),
                                         sigma=float(math.sqrt(max((P[0, 0] + P[1, 1]) / 2, 0.0)))))
        return PersonTrajectory(track_id=tid, stamp=stamp, hits=tr.hits, coasting=coasting,
                                x=float(mean[0]), y=float(mean[1]), vx=float(mean[2]), vy=float(mean[3]),
                                feet_visible=tr.feet_visible, method=tr.method, future=future,
                                mode_probs={n_: float(v) for n_, v in zip(self.mode_names, tr.f.p)})
