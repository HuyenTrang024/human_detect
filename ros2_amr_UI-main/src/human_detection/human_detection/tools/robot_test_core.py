"""
Phần quỹ đạo + thống kê của giao diện test trên robot (tools/test_cam_gui.py): tracking + cử chỉ + quỹ đạo cùng lúc.
Python thuần, không import ROS, nên test được trên máy không cài ROS (test/test_robot_test.py).

RobotTestSession nhận JSON của /people/trajectories, khung người của /people/tracks và trạng thái cử chỉ, rồi:
    update()  : cập nhật thống kê, trả các dòng CSV của frame
    draw_map(): bản đồ nhìn từ trên, gốc ở tâm robot; label(): khoảng cách + tốc độ để ghi cạnh ID
    report()  : báo cáo cả 3 phần
Quỹ đạo và lịch sử được giữ ở hệ cố định của odom, chỉ đổi về hệ robot lúc vẽ: robot chạy mà người đứng yên thì
vệt lịch sử của người phải chụm lại một chỗ (vệt kéo dài = odom hoặc cam_* sai).
"""

from __future__ import annotations

import bisect
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..tracking.odom import Pose2D, trajectory_to_base
from ..tracking.types import Observation, PersonTrajectory, PredictedPoint, TrackedPerson
from .live_trajectory_test import BirdView, PredictionStats

CSV_HEADER = ["t", "status", "robot_x", "robot_y", "robot_yaw_deg", "robot_vx", "track_id", "is_commander",
              "x", "y", "vx", "vy", "speed", "rel_x", "rel_y", "coasting",
              "pred1_x", "pred1_y", "pred1_sigma", "pred2_x", "pred2_y", "pred2_sigma",
              "risk", "gesture", "raw_label", "raw_prob", "target_state"]
MOVING_ROBOT = 0.05      # m/s, trên mức này coi là robot đang chạy


class SlowPredictionStats(PredictionStats):
    """Robot chỉ chạy ~2,5 Hz: hiếm khi có phép đo đúng thời điểm t+h, nên nội suy giữa hai phép đo kề nhau
    (cách nhau tối đa MAX_GAP) thay vì đòi lệch < 0,08 s như bản 30 FPS."""
    MAX_GAP = 1.0

    def _actual(self, tid, t0, target, tol=0.0, max_gap=MAX_GAP):
        ts, ps = self.obs.get(tid, ([], []))
        j = bisect.bisect_left(ts, target)
        if j >= len(ts):
            return None
        i0 = bisect.bisect_left(ts, t0)
        if any(ts[m + 1] - ts[m] > max_gap for m in range(i0, j)):
            return None
        if j == 0 or ts[j] == target:
            return ps[j] if ts[j] == target else None
        a = (target - ts[j - 1]) / (ts[j] - ts[j - 1])
        return tuple(p + a * (q - p) for p, q in zip(ps[j - 1], ps[j]))


@dataclass
class GestureState:
    """Giá trị mới nhất của các topic cử chỉ."""
    command: str = "None"           # /gesture/name
    raw_label: Optional[str] = None  # /gesture/raw
    raw_prob: float = 0.0
    target_id: int = -1             # /people/target_id
    target_state: str = "?"         # /people/target_state
    risk_level: str = "UNKNOWN"     # /people/collision_risk
    risk_by_id: Dict[int, str] = field(default_factory=dict)


def trajectory_from_dict(d: dict) -> PersonTrajectory:
    return PersonTrajectory(
        track_id=int(d["id"]), stamp=0.0, hits=int(d["hits"]), coasting=bool(d["coasting"]),
        x=d["x"], y=d["y"], vx=d["vx"], vy=d["vy"], mode_probs=d.get("modes"),
        future=[PredictedPoint(p["t"], p["x"], p["y"], p["sigma"]) for p in d["future"]])


def _at(traj: PersonTrajectory, h: float) -> Tuple:
    for p in traj.future:
        if abs(p.t - h) < 1e-6:
            return p.x, p.y, p.sigma
    return "", "", ""


class RobotTestSession:
    def __init__(self, robot_radius: float = 0.4, map_range: float = 6.0):
        self.robot_radius = robot_radius
        self.map_range = map_range
        self.stats = SlowPredictionStats()
        self.status: Counter = Counter()
        self.frames = 0
        self.t_first = self.t_last = None
        self.world_frame = ""
        self.last_status = "CHUA CO DU LIEU"
        # tracking
        self.id_frames: Counter = Counter()
        self.max_people = 0
        # cử chỉ
        self.command_changes: Counter = Counter()
        self._last_command = "None"
        self.state_frames: Counter = Counter()
        self.commanders: List[int] = []
        # odom
        self.robot_path = 0.0
        self.robot_moving_frames = 0
        self.robot_vmax = 0.0
        self._prev_pose: Optional[Pose2D] = None
        self.obs_rows: List[list] = []       # t, track_id, x, y, std của frame gần nhất (định dạng eval_trajectory)
        self.speed_when: Dict[bool, List[float]] = {False: [], True: []}   # tốc độ người, theo robot đứng/chạy
        self.risk: Counter = Counter()
        self.delays: List[float] = []
        # để vẽ
        self.pose = Pose2D()
        self.trajs: List[PersonTrajectory] = []
        self.history: Dict[int, deque] = defaultdict(deque)
        self._pending: List[tuple] = []

    # ------------------------------------------------------------------ cập nhật
    def on_command(self, name: str) -> None:
        """Gọi cho MỌI message /gesture/name (End chỉ gửi một lần nên không được lấy mẫu theo frame)."""
        if name != self._last_command:
            self._last_command = name
            if name != "None":
                self.command_changes[name] += 1

    def on_target(self, target_id: int) -> None:
        if target_id >= 0 and (not self.commanders or self.commanders[-1] != target_id):
            self.commanders.append(target_id)

    def update(self, msg: dict, g: GestureState, delay: Optional[float] = None) -> List[list]:
        """msg: JSON của /people/trajectories. Trả các dòng CSV (một dòng mỗi người, hoặc một dòng nếu không có ai)."""
        t = float(msg["stamp"])
        self.last_status = msg["status"]
        self.obs_rows = []
        self.status[msg["status"]] += 1
        self.t_first = t if self.t_first is None else self.t_first
        self.t_last = t
        self.world_frame = msg.get("frame", "")
        self.state_frames[g.target_state] += 1
        if msg["status"] != "OK":           # /people/collision_risk đến SAU quỹ đạo: không giữ mức SAFE của frame trước
            g.risk_level, g.risk_by_id = "UNKNOWN", {}
        self.risk[g.risk_level] += 1
        if msg["status"] != "OK":           # node quỹ đạo đang mù: không vẽ quỹ đạo cũ như thể còn đúng
            self.trajs = []
            self._prev_pose = None
            return [[f"{t:.4f}", msg["status"]] + [""] * 20 + [g.risk_level] + self._gesture_cols(g)]
        self.frames += 1
        if delay is not None:
            self.delays.append(delay)

        r = msg["robot"]
        self.pose = Pose2D(r["x"], r["y"], math.radians(r["yaw_deg"]), vx=r["vx"])
        if self._prev_pose is not None:
            self.robot_path += math.hypot(self.pose.x - self._prev_pose.x, self.pose.y - self._prev_pose.y)
        self._prev_pose = self.pose
        moving = abs(self.pose.vx) > MOVING_ROBOT
        self.robot_moving_frames += moving
        self.robot_vmax = max(self.robot_vmax, abs(self.pose.vx))

        people = msg["people"]
        self.trajs = [trajectory_from_dict(d) for d in people]
        # So dự đoán với vị trí ĐO ĐƯỢC (meas), không so với vị trí đã lọc
        obs = [Observation(int(d["id"]), d["meas"]["x"], d["meas"]["y"], 0.0) for d in people if d.get("meas")]
        self.obs_rows = [[f"{t:.4f}", d["id"], d["meas"]["x"], d["meas"]["y"], d["meas"]["std"]]
                         for d in people if d.get("meas")]
        self.stats.add(t, msg["detected"], obs, self.trajs)
        self.stats.located += msg["located"] - len(obs)      # người chưa đủ min_hits vẫn là đã đọc được depth
        for o in obs:
            self.history[o.track_id].append((t, (o.x, o.y)))
        for tid in list(self.history):
            q = self.history[tid]
            while q and not 0 <= t - q[0][0] <= 3.0:
                q.popleft()
            if not q:
                del self.history[tid]
        for tr in self.trajs:
            if not tr.coasting:
                self.speed_when[moving].append(tr.speed)
                x, y, _ = _at(tr, 1.0)
                if x != "":
                    self._pending.append((t + 1.0, tr.track_id, x, y))
        self._pending = [c for c in self._pending if t - 0.6 < c[0] <= t + 1.0]

        rows = []
        for tr in self.trajs:
            bx, by = self.pose.world_to_base(tr.x, tr.y)
            rows.append([f"{t:.4f}", "OK", r["x"], r["y"], r["yaw_deg"], r["vx"], tr.track_id,
                         int(tr.track_id == g.target_id), tr.x, tr.y, tr.vx, tr.vy, round(tr.speed, 3),
                         round(bx, 3), round(by, 3), int(tr.coasting), *_at(tr, 1.0), *_at(tr, 2.0),
                         g.risk_by_id.get(tr.track_id, "")] + self._gesture_cols(g))
        return rows or [[f"{t:.4f}", "OK", r["x"], r["y"], r["yaw_deg"], r["vx"]] + [""] * 16 + [g.risk_level]
                        + self._gesture_cols(g)]

    @staticmethod
    def _gesture_cols(g: GestureState) -> list:
        return [g.command, g.raw_label or "", round(g.raw_prob, 3), g.target_state]

    def on_tracks(self, tracks: Sequence[TrackedPerson]) -> None:
        ids = [p.track_id for p in tracks if p.track_id >= 0]     # ID âm = đang chờ ReID
        self.id_frames.update(ids)
        self.max_people = max(self.max_people, len(ids))

    # ------------------------------------------------------------------ vẽ
    def label(self, track_id: int) -> str:
        """Nhãn thêm cạnh ID trên ảnh camera: khoảng cách tới tâm robot và tốc độ thật. '' = chưa có quỹ đạo."""
        for tr in self.trajs:
            if tr.track_id == track_id:
                return f"{math.hypot(*self.pose.world_to_base(tr.x, tr.y)):.1f}m {tr.speed:.1f}m/s"
        return ""

    def draw_map(self, height: int) -> np.ndarray:
        """Bản đồ nhìn từ trên, gốc = tâm robot: vệt 3 s vừa qua, quỹ đạo 2 s tới, X = chỗ đã dự đoán từ 1 s trước."""
        bird = BirdView(height, max_range=self.map_range)
        to_base = self.pose.world_to_base
        ok = self.last_status == "OK"
        hist = {tid: [(t, to_base(*xy)) for t, xy in q] for tid, q in self.history.items()} if ok else {}
        due = {c[1]: c for c in self._pending if c[0] <= self.t_last} if ok else {}
        img = bird.draw(hist, [trajectory_to_base(tr, self.pose) for tr in self.trajs],
                        [to_base(c[2], c[3]) for c in due.values()], "tam robot")
        cv2.circle(img, bird.px(0, 0), max(2, int(self.robot_radius * bird.s)), (255, 255, 255), 1)
        return img

    # ------------------------------------------------------------------ báo cáo
    def report(self, title: str = "") -> str:
        total = sum(self.status.values())
        L = ["#" * 76, "BAO CAO TEST TONG HOP TREN ROBOT: TRACKING + CU CHI + QUY DAO", "#" * 76]
        if title:
            L.append(title)
        if not total:
            return "\n".join(L + ["Khong nhan duoc /people/trajectories (gesture_node, trajectory_node co chay khong?)"])
        dur = max(1e-6, self.t_last - self.t_first)
        pct = lambda n, d: f"{100 * n / d:.0f}%" if d else "-"  # noqa: E731
        L.append(f"Thoi gian {dur:.1f} s, {total} ban tin ({total / dur:.1f} Hz)")
        if total / dur < 5:
            L.append("  !! Duoi 5 Hz: DD-Net can ~10 FPS, cu chi va quy dao deu kem tin cay. Xem 'ms' trong /perception/status.")
        L.append("Trang thai: " + ", ".join(f"{k} {pct(v, total)}" for k, v in self.status.most_common()))
        if self.status["OK"] < 0.95 * total:
            L.append("  !! Duoi 95% la OK: xem bang status o README muc Topic truoc khi tin cac so ben duoi.")
        if self.delays:
            L.append(f"Do tre anh -> quy dao: trung vi {np.median(self.delays):.2f} s, p90 {np.percentile(self.delays, 90):.2f} s")

        L += ["", "[1] TRACKING",
              f"  So ID da cap: {len(self.id_frames)}, dong nhat cung luc: {self.max_people} nguoi"
              "  (so ID nhieu hon so nguoi that = bi doi ID)",
              "  So frame moi ID: " + (", ".join(f"ID{i}={n}" for i, n in self.id_frames.most_common(10)) or "(khong co)")]
        L += ["", "[2] CU CHI",
              "  Lenh da phat (so lan): " + (", ".join(f"{k}={v}" for k, v in self.command_changes.most_common())
                                            or "(khong co)"),
              "  Nguoi chu lan luot: " + (", ".join(f"ID{i}" for i in self.commanders) or "(chua khoa ai)"),
              "  Trang thai khoa: " + ", ".join(f"{k} {pct(v, total)}" for k, v in self.state_frames.most_common())]
        L += ["", "[3] ODOM + QUY DAO",
              f"  He co dinh: '{self.world_frame}'. Robot di {self.robot_path:.2f} m, van toc lon nhat {self.robot_vmax:.2f} m/s, "
              f"dang chay {pct(self.robot_moving_frames, self.frames)} thoi gian"]
        for mov, name in ((False, "dung"), (True, "chay")):
            if self.speed_when[mov]:
                L.append(f"  Toc do nguoi khi robot {name}: trung vi {np.median(self.speed_when[mov]):.2f} m/s "
                         f"({len(self.speed_when[mov])} mau)")
        L.append("  Nguoi dung yen ma toc do khi robot chay cao ro (> 0.2 m/s) = odom, dong ho hoac cam_* sai.")
        L.append("  Nguy co: " + ", ".join(f"{k} {pct(v, total)}" for k, v in self.risk.most_common()))
        L += ["", self.stats.report()]
        return "\n".join(L)
