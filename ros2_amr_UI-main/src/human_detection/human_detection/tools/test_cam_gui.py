"""Cửa sổ test camera: hiện ảnh /image_front + kết quả gesture_node, bấm phím để quay lại một lượt test.
  SPACE : đếm ngược 3-2-1 rồi quay (tối đa DUR giây); đang quay bấm SPACE lần nữa để dừng sớm
  q/ESC : thoát
Mỗi lượt quay lưu vào <thư mục ra>/lan_HHMMSS/: raw.jsonl (/gesture/raw), name.jsonl (/gesture/name),
video.mp4 (15 fps, có in thời gian), video_t.txt (thời điểm của từng khung video) và tracks.jsonl
(/people/tracks + trạng thái khoá người chủ, để xem ReID có giữ đúng ID không). Có trajectory_node thì thêm:
traj.jsonl (/people/trajectories), test.csv (cả 3 phần theo từng frame), quan_sat.csv (cho tools/eval_trajectory),
bao_cao.txt (số ID, lệnh đã nhận, odom, sai số dự đoán).
Trên ảnh vẽ khung MỌI người McByte++ đang theo dõi kèm ID: xanh lá = người chủ (đã khoá bằng Start),
vàng = ứng viên đang được nhận diện, cam = đang giơ tay, xám = người khác. Bảng giữa có trạng thái khoá.
Cột phải là quỹ đạo (trajectory_node): bản đồ quanh robot, x = phía trước hướng lên; vệt nhạt = 3 s vừa qua, đường = 2 s dự
đoán, vòng = 1 sigma, X = chỗ đã dự đoán từ 1 s trước. Chữ đỏ = quỹ đạo đang mù (NO_ODOM, NO_DEPTH...) kèm cách xử lý.
Cần camera node và people_tracking.launch.py đang chạy (cùng ROS_AUTOMATIC_DISCOVERY_RANGE); chạy gesture.launch.py thì
vẫn test được tracking + cử chỉ, cột quỹ đạo báo chưa có dữ liệu.
Cách dùng (đã source install của gói): python -m human_detection.tools.test_cam_gui <thư mục ra> [DUR=60]"""
import csv
import json
import os
import sys
import time
import unicodedata

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String
from vision_msgs.msg import Detection2DArray

from human_detection.tools.robot_test_core import CSV_HEADER, GestureState, RobotTestSession
from human_detection.tracking.types import TrackedPerson

OUT, DUR = "test_cam", 60.0          # main() đọc từ dòng lệnh
NAMES = ["MoveForward", "Halt", "MoveInReverse", "Left", "Right", "Start", "End", "None"]
VID_FPS = 15.0
MAP_W, MAP_INFO_H = 420, 130        # cột quỹ đạo: bề rộng, chiều cao phần chữ
RISK_COLOR = {"SAFE": (0, 220, 0), "WARN": (0, 200, 255), "DANGER": (0, 0, 255)}
# status của trajectory_node -> (kiểu topic cần tìm, gợi ý)
BLIND_HINT = {
    "NO_ODOM": ("nav_msgs/msg/Odometry", "launch ... odom_topic:=<topic> (none = robot still)"),
    "NO_DEPTH": ("sensor_msgs/msg/Image", "need the camera package with depth"),
    "DEPTH_ERROR": (None, "depth encoding must be 16UC1 / 32FC1"),
    "NO_CAMERA_INFO": ("sensor_msgs/msg/CameraInfo", "check camera_info_topic"),
    "NO_TRACKS": (None, "gesture_node not running / too slow"),
}
WIN = "Gesture test  -  SPACE: record (3-2-1 countdown)   q: quit"


# Lý do từ gesture_node có dấu tiếng Việt, cv2.putText không vẽ được -> đổi sang tiếng Anh
REASON_EN = {
    "đang thu thập frame": "collecting frames...",
    "quá ít frame dùng được": "too few skeleton frames",
    "mất khung xương": "skeleton lost",
}


def reason_en(text):
    if text in REASON_EN:
        return REASON_EN[text]
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if ord(c) < 128)


class Gui(Node):
    def __init__(self):
        super().__init__("test_cam_gui")
        self.img, self.raw, self.cmd = None, None, "-"
        self.state, self.t_cd, self.t0 = "IDLE", 0.0, 0.0
        self.files, self.vw, self.last_v = None, None, 0.0
        self.folder = ""
        self.create_subscription(Image, "/image_front", self.on_img, qos_profile_sensor_data)
        self.create_subscription(String, "/gesture/raw", self.on_raw, 50)
        self.create_subscription(String, "/gesture/name", self.on_name, 50)
        # Tracking / khoá người chủ (có khi chạy bản McByte++ với enable_tracking)
        self.tracks, self.t_tracks = [], 0.0          # [(id, x1, y1, x2, y2)]
        self.lock_state, self.commander, self.status = "-", -1, {}
        self.create_subscription(Detection2DArray, "/people/tracks", self.on_tracks, 10)
        self.create_subscription(String, "/people/target_state", self.on_state, 10)
        self.create_subscription(Int32, "/people/target_id", self.on_target, 10)
        self.create_subscription(String, "/perception/status", self.on_status, 10)
        # Quỹ đạo (trajectory_node)
        self.gs, self.sess = GestureState(), RobotTestSession()
        self.t_traj, self.csv, self.csv_obs = 0.0, None, None
        self.hint, self.t_hint = "", 0.0
        self.create_subscription(String, "/people/trajectories", self.on_traj, 10)
        self.create_subscription(String, "/people/collision_risk", self.on_risk, 10)

    # ---------------------------------------------------------------- nhận dữ liệu
    def on_img(self, m):
        ch = 3
        im = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step // ch, ch)[:, :m.width]
        if m.encoding == "rgb8":
            im = im[:, :, ::-1]
        self.img = np.ascontiguousarray(im)
        if self.state == "REC" and time.time() - self.last_v >= 1.0 / VID_FPS:
            self.last_v = time.time()
            t = self.last_v - self.t0
            fr = self.img.copy()
            cv2.putText(fr, "%.1f s" % t, (8, 26), 0, 0.8, (0, 255, 255), 2)
            if self.vw is None:
                self.vw = cv2.VideoWriter(os.path.join(self.folder, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          VID_FPS, (fr.shape[1], fr.shape[0]))
            self.vw.write(fr)
            self.files["vt"].write("%.3f\n" % t)

    def on_raw(self, m):
        self.raw = json.loads(m.data)
        self.gs.raw_label, self.gs.raw_prob = self.raw.get("label") or None, float(self.raw.get("prob") or 0)
        if self.state == "REC":
            self.files["raw"].write(json.dumps({"t": round(time.time() - self.t0, 3), "raw": self.raw},
                                               ensure_ascii=False) + "\n")

    def on_name(self, m):
        self.cmd = self.gs.command = m.data
        self.sess.on_command(m.data)
        if self.state == "REC":
            self.files["name"].write(json.dumps({"t": round(time.time() - self.t0, 3), "name": m.data}) + "\n")

    def on_tracks(self, m):
        tr = []
        for d in m.detections:
            cx, cy, w, h = d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y
            try:
                tid = int(d.id)
            except ValueError:
                tid = -1
            tr.append((tid, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        self.tracks, self.t_tracks = tr, time.time()
        self.sess.on_tracks([TrackedPerson(i, (a, b, c, e), 0.0) for i, a, b, c, e in tr])
        if self.state == "REC":
            self.files["tracks"].write(json.dumps({
                "t": round(time.time() - self.t0, 3), "state": self.lock_state, "commander": self.commander,
                "tracks": [[i, round(a), round(b), round(c), round(e)] for i, a, b, c, e in tr]}) + "\n")

    def on_state(self, m):
        self.lock_state = self.gs.target_state = m.data

    def on_target(self, m):
        self.commander = self.gs.target_id = m.data
        self.sess.on_target(m.data)

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass

    def on_risk(self, m):
        d = json.loads(m.data)
        self.gs.risk_level = d["level"]
        self.gs.risk_by_id = {int(p["id"]): p["level"] for p in d["people"]}

    def on_traj(self, m):
        d = json.loads(m.data)
        self.t_traj = time.time()
        rows = self.sess.update(d, self.gs, self.t_traj - float(d["stamp"]))
        if self.state == "REC":
            self.files["traj"].write(json.dumps({"t": round(self.t_traj - self.t0, 3), "traj": d}) + "\n")
            self.csv.writerows(rows)
            self.csv_obs.writerows(self.sess.obs_rows)
        else:
            self.sess.stats.reset()              # không quay thì không tích luỹ số liệu

    def blind_hint(self, status):
        """Gợi ý khi quỹ đạo mù, kèm các topic cùng kiểu đang có trên mạng (2 s hỏi một lần)."""
        if time.time() - self.t_hint > 2.0:
            self.t_hint = time.time()
            kind, self.hint = BLIND_HINT.get(status, (None, ""))
            if kind:
                found = [n for n, types in self.get_topic_names_and_types() if kind in types
                         and (status != "NO_DEPTH" or "depth" in n) and self.count_publishers(n) > 0]
                self.hint += "|seen: " + (" ".join(found) or "(no such topic)")
        return self.hint

    def draw_tracks(self, frame):
        """Vẽ khung + ID của mọi người lên ảnh gốc (trước khi phóng to)."""
        if time.time() - self.t_tracks > 1.0:          # node không gửi tracks nữa -> không vẽ khung cũ
            return
        cand = self.status.get("candidate_id")
        active = set(self.status.get("active_ids") or [])
        for tid, x1, y1, x2, y2 in self.tracks:
            if tid == self.commander and tid >= 0:
                col, th, tag = (0, 220, 0), 3, "ID %d" % tid
            elif tid == cand:
                col, th, tag = (0, 220, 255), 2, "ID %d" % tid
            else:
                col, th, tag = (170, 170, 170), 1, "ID %d" % tid
            if tid in active:
                if col == (170, 170, 170):
                    col = (0, 140, 255)
            if time.time() - self.t_traj < 1.0:
                tag += " " + self.sess.label(tid)
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, col, th)
            (tw, tht), _ = cv2.getTextSize(tag, 0, 0.5, 1)
            y = max(tht + 4, p1[1])
            cv2.rectangle(frame, (p1[0], y - tht - 4), (p1[0] + tw + 4, y), col, -1)
            cv2.putText(frame, tag, (p1[0] + 2, y - 3), 0, 0.5, (0, 0, 0), 1)

    # ---------------------------------------------------------------- quay
    def start_rec(self):
        self.folder = os.path.join(OUT, "lan_" + time.strftime("%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.files = {k: open(os.path.join(self.folder, f), "w")
                      for k, f in (("raw", "raw.jsonl"), ("name", "name.jsonl"), ("vt", "video_t.txt"),
                                   ("tracks", "tracks.jsonl"), ("traj", "traj.jsonl"), ("csv", "test.csv"),
                                   ("obs", "quan_sat.csv"))}
        self.csv, self.csv_obs = csv.writer(self.files["csv"]), csv.writer(self.files["obs"])
        self.csv.writerow(CSV_HEADER)
        self.csv_obs.writerow(["t", "track_id", "x", "y", "std"])
        self.sess = RobotTestSession()           # báo cáo chỉ tính trong lượt quay này
        self.vw, self.last_v = None, 0.0
        self.t0 = time.time()
        self.state = "REC"
        print("RECORDING", self.folder, flush=True)

    def stop_rec(self):
        self.state = "IDLE"
        for f in self.files.values():
            f.close()
        if self.vw:
            self.vw.release()
        rep = self.sess.report(self.folder)
        with open(os.path.join(self.folder, "bao_cao.txt"), "w", encoding="utf-8") as f:
            f.write(rep + "\n")
        print(rep, flush=True)
        print("SAVED %s (%.1f s)" % (self.folder, time.time() - self.t0), flush=True)

    # ---------------------------------------------------------------- vẽ
    def draw_traj(self, H):
        """Cột quỹ đạo: bản đồ quanh robot + trạng thái, odom, nguy cơ."""
        col = np.full((H, MAP_W, 3), 25, np.uint8)
        s, y0 = self.sess, H - MAP_INFO_H
        alive = time.time() - self.t_traj < 2.0

        def put(i, text, c=(220, 220, 220), scale=0.5):
            cv2.putText(col, text, (8, y0 + 20 + i * 21), 0, scale, c, 1, cv2.LINE_AA)
        if not alive:
            put(0, "Trajectory: no data", (0, 0, 255), 0.6)
            put(1, "run people_tracking.launch.py")
            return col
        bird = s.draw_map(y0)
        col[:y0, :bird.shape[1]] = bird[:, :MAP_W]
        fps = self.status.get("fps")
        put(0, "Trajectory: %s   %s fps" % (s.last_status, "-" if fps is None else fps),
            (0, 220, 0) if s.last_status == "OK" else (0, 0, 255), 0.6)
        if s.last_status != "OK":
            for i, line in enumerate(self.blind_hint(s.last_status).split("|")):
                put(1 + i, line[:62], (0, 200, 255), 0.4)
            return col
        put(1, "Risk: %s" % self.gs.risk_level, RISK_COLOR.get(self.gs.risk_level, (180, 180, 180)))
        put(2, "Robot (%s): x %.2f  y %.2f  yaw %.0f  v %.2f" % (s.world_frame, s.pose.x, s.pose.y,
                                                                np.degrees(s.pose.yaw), s.pose.vx), scale=0.45)
        if s.world_frame == "base_link":
            put(3, "odom OFF: only valid while robot stands still", (0, 200, 255), 0.45)
        elif not s.trajs:
            put(3, "no person with depth yet (needs 5 detections)", scale=0.45)
        return col

    def draw(self):
        if self.img is None:
            frame = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(frame, "Waiting for /image_front ...", (40, 240), 0, 0.8, (255, 255, 255), 2)
        else:
            frame = self.img.copy()
            self.draw_tracks(frame)
        s = 960 / frame.shape[1]
        frame = cv2.resize(frame, (960, int(frame.shape[0] * s)))
        H = frame.shape[0]
        panel = np.full((H, 330, 3), 30, np.uint8)
        cv2.putText(panel, "Command (/gesture):", (12, 32), 0, 0.6, (200, 200, 200), 1)
        cv2.putText(panel, self.cmd, (12, 72), 0, 1.1, (0, 255, 0) if self.cmd != "None" else (180, 180, 180), 2)
        r = self.raw or {}
        probs = r.get("probs") or {}
        cv2.putText(panel, "Model: %s %.2f" % (r.get("label", "-"), r.get("prob", 0)), (12, 110), 0, 0.6,
                    (255, 255, 255), 1)
        if r.get("reason"):
            cv2.putText(panel, reason_en(r["reason"])[:34], (12, 134), 0, 0.5, (0, 200, 255), 1)
        # Trạng thái khoá người chủ
        st = self.lock_state
        col = {"LOCKED": (0, 220, 0), "SEARCHING": (0, 220, 255), "LOST": (0, 0, 255)}.get(st, (180, 180, 180))
        txt = "Lock: %s" % st + (" (ID %d)" % self.commander if st in ("LOCKED", "LOST") and self.commander >= 0 else "")
        cv2.putText(panel, txt, (12, 160), 0, 0.6, col, 2)
        lab, pr = r.get("label"), float(r.get("prob") or 0)
        if st == "SEARCHING" and lab not in (None, "None", "Halt", "Start") and pr >= 0.7 and self.cmd in ("None", "-"):
            cv2.putText(panel, "%s blocked: do Start first" % lab, (12, 184), 0, 0.5, (0, 140, 255), 1)
        elif st == "SEARCHING":
            cv2.putText(panel, "Do Start to lock", (12, 184), 0, 0.5, (200, 200, 200), 1)
        y0, bw = 200, 180
        for i, n in enumerate(NAMES):
            p = float(probs.get(n, 0.0))
            y = y0 + i * 34
            cv2.putText(panel, n, (12, y + 16), 0, 0.5, (220, 220, 220), 1)
            cv2.rectangle(panel, (135, y + 2), (135 + bw, y + 22), (80, 80, 80), 1)
            col = (0, 200, 0) if p >= 0.7 else (0, 200, 255) if p >= 0.5 else (150, 150, 150)
            cv2.rectangle(panel, (135, y + 2), (135 + int(bw * p), y + 22), col, -1)
            cv2.putText(panel, "%.2f" % p, (135 + bw - 44, y + 18), 0, 0.45, (255, 255, 255), 1)
        for th, c in ((0.6, (0, 200, 255)), (0.7, (0, 200, 0)), (0.8, (255, 255, 255))):
            x = 135 + int(bw * th)
            cv2.line(panel, (x, y0), (x, y0 + 8 * 34), c, 1)
        cv2.putText(panel, "lines: 0.6 / 0.7 / 0.8", (135, y0 + 8 * 34 + 18), 0, 0.42, (200, 200, 200), 1)

        now = time.time()
        if self.state == "COUNT":
            k = 3 - int(now - self.t_cd)
            if k <= 0:
                self.start_rec()
            else:
                cv2.putText(frame, str(k), (frame.shape[1] // 2 - 60, H // 2 + 60), 0, 6, (0, 0, 255), 14)
        if self.state == "REC":
            t = now - self.t0
            cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(frame, "REC %.1f / %.0f s" % (t, DUR), (50, 40), 0, 0.9, (0, 0, 255), 2)
            if t >= DUR:
                self.stop_rec()
        elif self.state == "IDLE":
            cv2.putText(frame, "SPACE: start recording", (14, 36), 0, 0.9, (0, 255, 255), 2)
        return np.hstack([frame, panel, self.draw_traj(H)])


def main():
    global OUT, DUR
    if len(sys.argv) < 2:
        sys.exit("Cach dung: python -m human_detection.tools.test_cam_gui <thu muc ra> [DUR=60]")
    OUT = sys.argv[1]
    DUR = float(sys.argv[2]) if len(sys.argv) > 2 else DUR
    rclpy.init()
    g = Gui()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    t_open = time.time()
    try:
        while True:
            # spin_once chỉ xử lý MỘT bản tin: nhận liên tục trong 15 ms để không dồn hàng đợi (~10 topic) làm hình trễ
            t_end = time.time() + 0.015
            while time.time() < t_end:
                rclpy.spin_once(g, timeout_sec=0.005)
            cv2.imshow(WIN, g.draw())
            k = cv2.waitKey(10) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == 32:
                if g.state == "IDLE":
                    g.state, g.t_cd = "COUNT", time.time()
                elif g.state == "REC":
                    g.stop_rec()
                elif g.state == "COUNT":
                    g.state = "IDLE"
            if time.time() - t_open > 2 and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # bấm X đóng cửa sổ
                break
    except KeyboardInterrupt:
        pass
    finally:
        if g.state == "REC":
            g.stop_rec()
        cv2.destroyAllWindows()
        print("QUIT", flush=True)


if __name__ == "__main__":
    main()
