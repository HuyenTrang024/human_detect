"""Cửa sổ test camera: hiện ảnh /image_front + kết quả gesture_node, bấm phím để quay lại một lượt test.
  SPACE : đếm ngược 3-2-1 rồi quay (tối đa DUR giây); đang quay bấm SPACE lần nữa để dừng sớm
  q/ESC : thoát
Mỗi lượt quay lưu vào <thư mục ra>/lan_HHMMSS/: raw.jsonl (/gesture/raw), name.jsonl (/gesture/name),
video.mp4 (15 fps, có in thời gian), video_t.txt (thời điểm của từng khung video) và tracks.jsonl
(/people/tracks + trạng thái khoá người chủ, để xem ReID có giữ đúng ID không).
Trên ảnh vẽ khung MỌI người McByte++ đang theo dõi kèm ID: xanh lá = người chủ (đã khoá bằng Start),
vàng = ứng viên đang được nhận diện, cam = đang giơ tay, xám = người khác. Bảng bên phải có trạng thái khoá.
Cần camera node và gesture_node đang chạy (cùng ROS_AUTOMATIC_DISCOVERY_RANGE).
Cách dùng: python test_cam_gui.py <thư mục ra> [DUR=60]"""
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

OUT = sys.argv[1]
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
NAMES = ["MoveForward", "Halt", "MoveInReverse", "Left", "Right", "Start", "End", "None"]
VID_FPS = 15.0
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
        if self.state == "REC":
            self.files["raw"].write(json.dumps({"t": round(time.time() - self.t0, 3), "raw": self.raw},
                                               ensure_ascii=False) + "\n")

    def on_name(self, m):
        self.cmd = m.data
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
        if self.state == "REC":
            self.files["tracks"].write(json.dumps({
                "t": round(time.time() - self.t0, 3), "state": self.lock_state, "commander": self.commander,
                "tracks": [[i, round(a), round(b), round(c), round(e)] for i, a, b, c, e in tr]}) + "\n")

    def on_state(self, m):
        self.lock_state = m.data

    def on_target(self, m):
        self.commander = m.data

    def on_status(self, m):
        try:
            self.status = json.loads(m.data)
        except ValueError:
            pass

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
                                   ("tracks", "tracks.jsonl"))}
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
        print("SAVED %s (%.1f s)" % (self.folder, time.time() - self.t0), flush=True)

    # ---------------------------------------------------------------- vẽ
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
        return np.hstack([frame, panel])


rclpy.init()
g = Gui()
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
T_OPEN = time.time()
while True:
    rclpy.spin_once(g, timeout_sec=0.01)
    cv2.imshow(WIN, g.draw())
    k = cv2.waitKey(15) & 0xFF
    if k in (ord("q"), 27):
        break
    if k == 32:
        if g.state == "IDLE":
            g.state, g.t_cd = "COUNT", time.time()
        elif g.state == "REC":
            g.stop_rec()
        elif g.state == "COUNT":
            g.state = "IDLE"
    if time.time() - T_OPEN > 2 and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # bấm X đóng cửa sổ
        break
if g.state == "REC":
    g.stop_rec()
cv2.destroyAllWindows()
print("QUIT", flush=True)
