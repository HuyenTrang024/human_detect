"""
Node ROS 2 nhận diện 5 cử chỉ (MoveForward, Halt, MoveInReverse, Left, Right) trên ảnh camera trước.

Pipeline (giống Human Detection/Human Detection/gesture_recognizer.py):
    ảnh -> YOLO tìm người (best.pt) -> MediaPipe Pose -> khung xương 15 khớp
        -> cửa sổ 32 frame @ 10 FPS (3,2 giây) -> DD-Net -> cử chỉ

Subscribe : /image_front              (sensor_msgs/Image, bgr8)
Publish   : /gesture                  (std_msgs/Int32) số hiệu lệnh đã lọc: 0 MoveForward, 1 Halt, 2 MoveInReverse,
                                        3 Left, 4 Right, 5 None (không có lệnh), 6 Start, 7 End
                                        (bảng GESTURE_IDS trong command_filter.py)
            /gesture/name             (std_msgs/String) tên của lệnh trên, để đọc/debug
            /gesture/raw              (std_msgs/String, JSON) dự đoán thô của model + xác suất mọi lớp của model
            /gesture/person           (vision_msgs/Detection2DArray) khung người đang được theo dõi (0 hoặc 1 người)
            /gesture/position         (std_msgs/String) vị trí đứng của người đang nhận diện: OK | TOO_CLOSE |
                                      TOO_FAR | OFF_CENTER | NONE (không có người); xem gesture/position_check.py
            /people/tracks            (vision_msgs/Detection2DArray) MỌI người trong khung, det.id = track_id
                                      (McByte++); chỉ khi enable_tracking = true
            /people/target_id         (std_msgs/Int32) track_id của người chủ đang khoá, -1 = chưa khoá
            /people/target_state      (std_msgs/String) IDLE | SEARCHING | LOCKED | LOST (khi enable_target_lock)
            /gesture/debug_image      (sensor_msgs/Image) ảnh có khung người + bảng xác suất
            /perception/status        (std_msgs/String, JSON, 1 Hz) chế độ tải, người chủ, ứng viên, ai đang giơ
                                      tay, CMC/mask bật hay tắt, FPS, thời gian từng bước -> để debug
            /cmd_vel                  (geometry_msgs/Twist) CHỈ khi enable_cmd_vel = true
Subscribe thêm: odom_topic (nav_msgs/Odometry, khi cmc_auto) để biết robot đứng yên hay đang chạy.

Liên kết 3 luồng (tracking McByte++ -> cử chỉ -> quỹ đạo IMM ở trajectory_node), máy trạng thái trong
tracking/target_selector.py:
    SEARCHING: quét thưa "ai đang giơ tay" (gesture/hand_activity.py) cho vài người gần nhất, DD-Net chỉ chạy cho
               ỨNG VIÊN (người giơ tay). Ứng viên làm Start -> LOCKED, gán track_id của người đó làm người chủ.
    LOCKED   : chỉ cử chỉ của người chủ được xử lý và gửi lên /gesture; /people/target_id = ID người chủ (IMM gắn
               is_commander). Người chủ làm End -> nhả khoá. Người chủ ra khỏi khung -> LOST, McByte++ nhận lại bằng
               ReID (cùng ID) trong lost_grace_sec thì về LOCKED, hết giờ thì nhả khoá.

Cái gì chạy lúc nào (cho nhẹ):
    không có ai > idle_after_sec : chỉ xử lý idle_hz frame/giây (YOLO + tracker), không pose, không DD-Net
    SEARCHING                    : pose + DD-Net cho ứng viên mỗi frame; pose thưa (scan_hz) cho tối đa
                                   scan_max_people người khác, chỉ khi có >= 2 người
    LOCKED / LOST                : pose + DD-Net chỉ cho người chủ, không quét người khác
    CMC (bù chuyển động camera)  : chỉ bật khi odom báo robot đang chạy (cmc_auto); chưa có odom thì giữ như yaml
    mask EdgeTAM (McByte++)      : mask_mode auto = chỉ bật khi có CUDA, lỗi thì tự chạy không mask
"""

import json
import math
import os
import threading
import time

import cv2
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from ..utils.image_utils import bgr_to_imgmsg, imgmsg_to_bgr

# cv2.putText không vẽ được chữ có dấu -> đổi lý do sang ASCII khi vẽ ảnh debug
REASON_ASCII = {
    'đang thu thập frame': 'collecting frames...',
    'quá ít frame dùng được': 'too few skeleton frames',
    'mất khung xương': 'skeleton lost',
}


def draw_panel(frame, res, conf_threshold: float = 0.7, halt_threshold: float = 0.6) -> None:
    """Một dòng ở góc ảnh: cử chỉ dự đoán và độ tin cậy (%). Chưa có dự đoán thì hiện lý do.
    Xác suất < ngưỡng (Halt: halt_threshold, cử chỉ khác: conf_threshold) thì hiện "None" (kèm %)."""
    reason = REASON_ASCII.get(res.reason, res.reason) if res.person else 'no person'
    if res.label and res.prob < (halt_threshold if res.label == "Halt" else conf_threshold):
        text = f"None ({res.prob * 100:.0f}%)"
    else:
        text = f"{res.label} {res.prob * 100:.0f}%" if res.label else reason or "..."
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(frame, (0, 0), (tw + 16, th + 16), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


class GestureNode(Node):

    def __init__(self):
        super().__init__('gesture_node')

        # 1. Declare & read parameters
        self.declare_parameter('image_topic', '/image_front')
        self.declare_parameter('yolo_model_path', '')        # '' -> models/best.pt
        self.declare_parameter('gesture_model_path', '')     # '' -> models/ddnet_gesture.pt
        self.declare_parameter('pose_model_path', '')        # '' -> models/pose_landmarker_lite.task
        self.declare_parameter('use_yolo', True)
        self.declare_parameter('enable_tracking', True)      # McByte++ + publish /people/tracks
        self.declare_parameter('tracker_config', '')         # '' -> config/mcbytepp_person.yaml; tương đối = theo gói
        self.declare_parameter('mask_mode', 'auto')          # McByte++: auto (có CUDA mới bật) | on | off
        # Khoá "người chủ": chỉ cử chỉ của người đã khoá bằng lock_gesture mới điều khiển robot
        self.declare_parameter('enable_target_lock', True)   # cần enable_tracking
        self.declare_parameter('lock_gesture', 'Start')
        self.declare_parameter('unlock_gesture', 'End')      # '' = không nhả khoá bằng cử chỉ
        self.declare_parameter('trust_tracker_ids', 'auto')  # auto = tin ID khi tracker có ReID (McByte++) | true | false
        self.declare_parameter('min_candidate_sec', 1.0)
        # Quét "ai đang giơ tay" lúc chưa khoá (gesture/hand_activity.py)
        self.declare_parameter('scan_enable', True)
        self.declare_parameter('scan_hz', 4.0)
        self.declare_parameter('scan_max_people', 3)
        self.declare_parameter('activity_window_sec', 1.5)
        self.declare_parameter('activity_min_hits', 2)
        self.declare_parameter('raise_margin', 0.25)
        self.declare_parameter('extend_ratio', 0.9)
        # Chế độ nhẹ khi không có ai
        self.declare_parameter('idle_hz', 3.0)
        self.declare_parameter('idle_after_sec', 2.0)
        # CMC theo odom
        self.declare_parameter('cmc_auto', True)
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('moving_lin', 0.03)           # m/s
        self.declare_parameter('moving_ang', 0.05)           # rad/s
        self.declare_parameter('moving_hold_sec', 1.0)       # dừng hẳn bấy nhiêu giây mới tắt CMC
        self.declare_parameter('halt_from_any', True)        # Halt của ứng viên chưa khoá vẫn có hiệu lực
        self.declare_parameter('lost_grace_sec', 1.5)        # chờ nối lại người chủ bị đổi ID (>= lost_sec)
        self.declare_parameter('miss_tolerance_sec', 0.3)    # người chủ trượt vài frame: chưa coi là mất
        self.declare_parameter('candidate_dwell_sec', 5.0)   # nhiều người: cứ bấy nhiêu giây đổi ứng viên (0 = tắt)
        self.declare_parameter('reassoc_dx_ratio', 1.5)
        self.declare_parameter('reassoc_size_ratio', 1.6)
        self.declare_parameter('device', '')                 # '' = tự chọn, 'cpu', 'cuda'
        self.declare_parameter('qos_reliability', 'sensor_data')
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('conf_threshold', 0.7)
        self.declare_parameter('halt_conf_threshold', 0.6)
        self.declare_parameter('confirm_count', 3)
        self.declare_parameter('hold_sec', 3.0)
        self.declare_parameter('lost_sec', 1.0)
        self.declare_parameter('enable_cmd_vel', False)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')

        models_dir = os.path.join(get_package_share_directory('human_detection'), 'models')

        def model_param(name, default_file):
            path = self.get_parameter(name).value or os.path.join(models_dir, default_file)
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Khong tim thay model ({name}): {path}')
            return path

        yolo_path = model_param('yolo_model_path', 'best.pt')
        gesture_path = model_param('gesture_model_path', 'ddnet_gesture.pt')
        pose_path = model_param('pose_model_path', 'pose_landmarker_lite.task')
        self.image_topic = self.get_parameter('image_topic').value
        use_yolo = bool(self.get_parameter('use_yolo').value)
        self.enable_tracking = use_yolo and bool(self.get_parameter('enable_tracking').value)
        tracker_cfg = None
        pkg_share = get_package_share_directory('human_detection')
        if self.enable_tracking:
            tracker_cfg = self.get_parameter('tracker_config').value or 'config/mcbytepp_person.yaml'
            if not os.path.isabs(tracker_cfg):
                tracker_cfg = os.path.join(pkg_share, tracker_cfg)
            if not os.path.isfile(tracker_cfg):
                raise FileNotFoundError(f'Khong tim thay tracker_config: {tracker_cfg}')
        device = self.get_parameter('device').value
        qos_type = self.get_parameter('qos_reliability').value
        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.enable_cmd_vel = bool(self.get_parameter('enable_cmd_vel').value)

        # 2. Load pipeline (import muộn để lỗi thiếu thư viện hiện rõ qua log)
        import torch
        from ..gesture.command_filter import CommandFilter, GESTURE_IDS, GESTURE_TO_MOTION, IDLE, STOP
        from ..gesture.gesture_recognizer import GestureRecognizer
        self._motions, self._stop = GESTURE_TO_MOTION, STOP
        self._ids, self._idle = GESTURE_IDS, IDLE

        if not device:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        overrides = self._tracker_overrides(tracker_cfg, device)

        def make_recognizer(ovr):
            return GestureRecognizer(
                gesture_path, yolo_weights=yolo_path if use_yolo else None,
                device=device, pose_model_path=pose_path, tracker_cfg=tracker_cfg, tracker_overrides=ovr)
        try:
            self.recognizer = make_recognizer(overrides)
        except Exception as e:  # noqa: BLE001
            if not (overrides or {}).get('use_mask'):
                raise
            # EdgeTAM không tải được (thiếu gói / GPU): vẫn chạy McByte++ nhưng không mask
            self.get_logger().warn(f'Khong bat duoc mask EdgeTAM ({e}) -> chay McByte++ KHONG mask')
            overrides['use_mask'] = False
            self.recognizer = make_recognizer(overrides)
        self.tracker = self.recognizer.tracker
        self.names = self.recognizer.class_names
        for g in (self.get_parameter('lock_gesture').value, self.get_parameter('unlock_gesture').value):
            if g and g not in self.names:
                raise ValueError(f'Cu chi "{g}" khong co trong model {self.names}')
        self.selector = None
        if self.enable_tracking and bool(self.get_parameter('enable_target_lock').value):
            from ..tracking.target_selector import TargetSelector
            trust = str(self.get_parameter('trust_tracker_ids').value).lower()
            trust_ids = (bool(getattr(self.tracker, 'keeps_identity', False)) if trust == 'auto'
                         else trust in ('true', '1', 'yes'))
            self.halt_from_any = bool(self.get_parameter('halt_from_any').value)
            self.selector = TargetSelector(
                lock_gesture=self.get_parameter('lock_gesture').value,
                unlock_gesture=self.get_parameter('unlock_gesture').value,
                trust_tracker_ids=trust_ids,
                min_candidate_sec=float(self.get_parameter('min_candidate_sec').value),
                lost_grace_sec=float(self.get_parameter('lost_grace_sec').value),
                miss_tolerance_sec=float(self.get_parameter('miss_tolerance_sec').value),
                candidate_dwell_sec=float(self.get_parameter('candidate_dwell_sec').value),
                reassoc_dx_ratio=float(self.get_parameter('reassoc_dx_ratio').value),
                reassoc_size_ratio=float(self.get_parameter('reassoc_size_ratio').value))
        self._epoch = self.recognizer.window_epoch
        self.filter = CommandFilter(
            conf=float(self.get_parameter('conf_threshold').value),
            confirm=int(self.get_parameter('confirm_count').value),
            hold_sec=float(self.get_parameter('hold_sec').value),
            lost_sec=float(self.get_parameter('lost_sec').value),
            halt_conf=float(self.get_parameter('halt_conf_threshold').value))
        if self.selector is not None and self.selector.lost_grace_sec < self.filter.lost_sec:
            self.get_logger().warn('lost_grace_sec nho hon lost_sec: lenh cu co the con sot lai khi nguoi chu bi mat')

        # Quét giơ tay (chỉ có nghĩa khi khoá người chủ)
        self.activity = None
        if self.selector is not None and bool(self.get_parameter('scan_enable').value):
            from ..gesture.hand_activity import HandActivity
            self.activity = HandActivity(
                window_sec=float(self.get_parameter('activity_window_sec').value),
                min_hits=int(self.get_parameter('activity_min_hits').value),
                raise_margin=float(self.get_parameter('raise_margin').value),
                extend_ratio=float(self.get_parameter('extend_ratio').value))
        self.scan_period = 1.0 / max(0.1, float(self.get_parameter('scan_hz').value))
        self.scan_max_people = int(self.get_parameter('scan_max_people').value)
        self._last_scan = 0.0
        self._active_ids = set()
        idle_hz = float(self.get_parameter('idle_hz').value)
        if 0 < idle_hz < 2.0:
            self.get_logger().warn('idle_hz < 2: trajectory_node (watchdog_sec 1.0) se bao NO_TRACKS -> dat 2.0')
            idle_hz = 2.0
        self.idle_period = 1.0 / idle_hz if idle_hz > 0 else 0.0
        self.idle_after_sec = float(self.get_parameter('idle_after_sec').value)
        self._last_person_t = time.time()
        self._last_processed = 0.0
        self.idle_mode = False

        # CMC theo odom
        self.cmc_auto = bool(self.get_parameter('cmc_auto').value) and hasattr(self.tracker, 'set_cmc_enabled')
        self.moving_lin = float(self.get_parameter('moving_lin').value)
        self.moving_ang = float(self.get_parameter('moving_ang').value)
        self.moving_hold_sec = float(self.get_parameter('moving_hold_sec').value)
        self._odom_seen = False
        self._moving_until = 0.0

        # Thống kê cho /perception/status
        self._stat_frames = 0
        self._stat_t0 = time.time()
        self._pose_ms = 0.0
        self._scan_ms = 0.0
        self._prev_state = None

        # 3. QoS subscriber phải tương thích với camera (mặc định Best Effort)
        reliability = (ReliabilityPolicy.RELIABLE if qos_type == 'reliable'
                       else ReliabilityPolicy.BEST_EFFORT)
        sub_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=reliability, durability=DurabilityPolicy.VOLATILE)

        self.create_subscription(Image, self.image_topic, self.image_callback, sub_qos)
        odom_topic = self.get_parameter('odom_topic').value
        if self.cmc_auto and odom_topic:
            from rclpy.qos import qos_profile_sensor_data
            self.create_subscription(Odometry, odom_topic, self.odom_callback, qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/perception/status', 10)
        self.create_timer(1.0, self.publish_status)
        self.gesture_pub = self.create_publisher(Int32, '/gesture', 10)
        self.gesture_name_pub = self.create_publisher(String, '/gesture/name', 10)
        self.raw_pub = self.create_publisher(String, '/gesture/raw', 10)
        self.person_pub = self.create_publisher(Detection2DArray, '/gesture/person', 10)
        self.position_pub = self.create_publisher(String, '/gesture/position', 10)
        if self.enable_tracking:
            self.tracks_pub = self.create_publisher(Detection2DArray, '/people/tracks', 10)
        if self.selector is not None:
            self.target_id_pub = self.create_publisher(Int32, '/people/target_id', 10)
            self.target_state_pub = self.create_publisher(String, '/people/target_state', 10)
        if self.publish_debug:
            self.debug_pub = self.create_publisher(Image, '/gesture/debug_image', sub_qos)
        if self.enable_cmd_vel:
            self.cmd_pub = self.create_publisher(
                Twist, self.get_parameter('cmd_vel_topic').value, 10)

        # 4. Thread suy luận riêng: callback chỉ giữ frame mới nhất
        self._lock = threading.Lock()
        self._pending = None
        self._new_frame = threading.Event()
        self._running = True
        self._last_cmd = None
        self._worker = threading.Thread(target=self.inference_loop, daemon=True)
        self._worker.start()

        self.get_logger().info(
            'GestureNode initialized.\n'
            f'  - Image topic: {self.image_topic} (qos={qos_type})\n'
            f'  - YOLO: {yolo_path if use_yolo else "TAT (dung ca khung hinh)"}\n'
            f'  - Tracking: {tracker_cfg if self.enable_tracking else "tat"}\n'
            f'  - Tracker: {self.tracker.describe() if hasattr(self.tracker, "describe") else type(self.tracker).__name__}\n'
            f'  - Khoa nguoi chu: {self._selector_desc()}\n'
            f'  - Quet gio tay: {"BAT " + format(1 / self.scan_period, "g") + " Hz" if self.activity else "tat"}'
            f' | idle: {format(1 / self.idle_period, "g") + " Hz" if self.idle_period else "tat"}'
            f' | CMC tu dong theo odom: {"BAT" if self.cmc_auto else "tat"}\n'
            f'  - DD-Net: {gesture_path} (T={self.recognizer.T}, fps={self.recognizer.fps:g})\n'
            f'  - Pose: {pose_path}\n'
            f'  - Classes: {self.names}\n'
            f'  - device={device} cmd_vel={"BAT" if self.enable_cmd_vel else "tat"}')

    # ------------------------------------------------------------------ cấu hình
    def _tracker_overrides(self, tracker_cfg, device):
        """Ghi đè yaml tracker theo máy đang chạy. McByte++: mask_mode auto = chỉ bật mask khi có CUDA."""
        if not tracker_cfg:
            return None
        mode = str(self.get_parameter('mask_mode').value).lower()
        if mode == 'auto':
            import torch
            return {'use_mask': bool(torch.cuda.is_available()) and device != 'cpu'}
        return {'use_mask': mode in ('on', 'true', '1')}

    def _selector_desc(self) -> str:
        if self.selector is None:
            return 'tat (ai cung dieu khien duoc)'
        sel = self.selector
        return (f'BAT, khoa={sel.lock_gesture}, nha={sel.unlock_gesture or "(khong)"}, '
                f'tin ID tracker={sel.trust_tracker_ids}, cho nguoi chu quay lai={sel.lost_grace_sec:g}s')

    # ------------------------------------------------------------------ callback
    def image_callback(self, msg: Image):
        with self._lock:
            self._pending = msg
        self._new_frame.set()

    def odom_callback(self, msg: Odometry):
        v = msg.twist.twist
        self._odom_seen = True
        if math.hypot(v.linear.x, v.linear.y) > self.moving_lin or abs(v.angular.z) > self.moving_ang:
            self._moving_until = time.time() + self.moving_hold_sec

    # ------------------------------------------------------------------ vòng xử lý
    def inference_loop(self):
        while self._running and rclpy.ok():
            got = self._new_frame.wait(timeout=0.2)
            with self._lock:
                msg, self._pending = self._pending, None
                self._new_frame.clear()

            if not got or msg is None:
                # Không có ảnh mới (camera dừng/mất kết nối): vẫn cập nhật bộ lọc để tự về None
                self.publish_command(self.gate_command(self.filter.step(None, 0.0, time.time())))
                continue

            # Chế độ nhẹ: không có ai lâu rồi -> chỉ xử lý idle_hz frame/giây
            now = time.time()
            self.idle_mode = self.idle_period > 0 and now - self._last_person_t > self.idle_after_sec
            if self.idle_mode and now - self._last_processed < self.idle_period:
                continue
            self._last_processed = now

            try:
                frame = imgmsg_to_bgr(msg)
            except ValueError as e:
                self.get_logger().error(str(e), throttle_duration_sec=5.0)
                continue

            self.update_cmc(now)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            target_fn = None
            if self.selector is not None:
                active = self._active_ids if self.activity is not None else None
                target_fn = lambda tracks: self.selector.update(tracks, time.time(), active)  # noqa: E731
            t0 = time.perf_counter()
            try:
                res = self.recognizer.update(frame, stamp, target_fn)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'Loi pipeline gesture: {e}', throttle_duration_sec=5.0)
                continue
            self._pose_ms = 1000 * (time.perf_counter() - t0) - sum(getattr(self.tracker, 'timing', {}).values())
            self._stat_frames += 1
            now = time.time()
            if res.person or self.recognizer.last_tracks:
                self._last_person_t = now

            if self.recognizer.window_epoch != self._epoch:      # đã đổi người -> bỏ lệnh đang xác nhận dở
                self._epoch = self.recognizer.window_epoch
                self.filter.reset()
            if (self.selector is not None and self._prev_state in ('LOCKED', 'LOST')
                    and self.selector.state in ('SEARCHING', 'IDLE')):
                self.filter.reset()                # vừa nhả khoá vì mất người: lệnh cũ (vd. Start) không được khoá người khác
            self.scan_activity(frame, now)
            cmd = self.filter.step(res.label, res.prob, now)
            event = None
            if self.selector is not None:
                event = self.selector.observe_command(cmd, now)  # có thể khoá / nhả người chủ ở đây
            if event == 'UNLOCK':
                self.publish_command(cmd)          # gửi End một lần cho bên nhận biết, rồi xoá để không lặp lại
                self.filter.reset()
            else:
                self.publish_command(self.gate_command(cmd))
            self.log_state(event)
            self.publish_target()
            self.publish_raw(res)
            self.publish_position(res)
            self.publish_person(msg.header)
            if self.enable_tracking:
                self.publish_tracks(msg.header)
            if self.publish_debug:
                self.publish_debug_image(frame, res, cmd, msg.header)

    def update_cmc(self, now: float) -> None:
        """CMC chỉ bật khi robot đang chạy. Chưa nhận odom lần nào thì giữ nguyên cấu hình yaml."""
        if self.cmc_auto and self._odom_seen:
            self.tracker.set_cmc_enabled(now < self._moving_until)

    def scan_activity(self, frame, now: float) -> None:
        """
        SEARCHING: ghi khung xương của ứng viên (đã có sẵn, không tốn thêm) vào HandActivity, và cứ scan_period
        thì chạy pose cho tối đa scan_max_people người khác (to nhất = gần nhất trước) để biết ai đang giơ tay.
        Trạng thái khác: không quét gì (LOCKED chỉ lo người chủ).
        """
        if self.activity is None:
            return
        if self.selector.state != 'SEARCHING':
            if self._active_ids:
                self._active_ids = set()
                self.activity.reset()
            return
        crop = self.recognizer.last_crop
        cand = None if crop is None else crop.track_id
        if cand is not None:
            self.activity.observe(cand, self.recognizer.last_keypoints, now)
        people = [t for t in self.recognizer.last_tracks if t.conf >= self.selector.min_conf]
        if len(people) >= 2 and now - self._last_scan >= self.scan_period:
            self._last_scan = now
            t0 = time.perf_counter()
            others = sorted((t for t in people if t.track_id != cand), key=lambda t: t.width * t.height, reverse=True)
            for t in others[:self.scan_max_people]:
                self.activity.observe(t.track_id, self.recognizer.pose_of_box(frame, t.bbox), now)
            self._scan_ms = 1000 * (time.perf_counter() - t0)
        self._active_ids = self.activity.active_ids(now, alive=[t.track_id for t in people])

    def log_state(self, event) -> None:
        if self.selector is None:
            return
        sel = self.selector
        if event == 'LOCK':
            self.get_logger().info(f'[KHOA] nguoi chu = ID {sel.locked_id} (lam {sel.lock_gesture})')
        elif event == 'UNLOCK':
            self.get_logger().info(f'[NHA KHOA] nguoi chu lam {sel.unlock_gesture}')
        if sel.state != self._prev_state:
            self.get_logger().info(f'Trang thai: {self._prev_state} -> {sel.state}'
                                   + ('' if sel.locked_id is None else f' (ID {sel.locked_id})'))
            self._prev_state = sel.state

    def publish_status(self):
        """1 Hz: mọi thứ cần để biết node đang làm gì và tốn bao nhiêu (ros2 topic echo /perception/status)."""
        now = time.time()
        fps = self._stat_frames / max(1e-3, now - self._stat_t0)
        self._stat_frames, self._stat_t0 = 0, now
        sel = self.selector
        data = {
            'mode': 'IDLE_SLOW' if self.idle_mode else 'NORMAL',
            'state': None if sel is None else sel.state,
            'commander_id': None if sel is None else sel.commander_id,
            'candidate_id': None if sel is None or sel.state != 'SEARCHING' else sel.candidate_id,
            'active_ids': sorted(self._active_ids),
            'people': len(self.recognizer.last_tracks),
            'fps': round(fps, 1),
            'cmc': getattr(self.tracker, 'cmc_active', None),
            'robot_moving': (now < self._moving_until) if self._odom_seen else None,
            'mask': getattr(self.tracker, 'masker', None) is not None,
            'ms': {**{k: round(v, 1) for k, v in getattr(self.tracker, 'timing', {}).items()},
                   'pose+ddnet': round(max(0.0, self._pose_ms), 1), 'scan': round(self._scan_ms, 1)},
        }
        self.status_pub.publish(String(data=json.dumps(data)))

    def gate_command(self, cmd: str) -> str:
        """Chưa khoá người chủ thì chỉ Halt (nếu halt_from_any) được đi qua, còn lại giữ None."""
        if self.selector is None or self.selector.state == 'LOCKED':
            return cmd
        if self.selector.state == 'SEARCHING':
            return cmd if (cmd == 'Halt' and self.halt_from_any) else 'None'
        return cmd      # IDLE / LOST: bộ lọc tự về None sau lost_sec

    def publish_target(self):
        if self.selector is None:
            return
        cid = self.selector.commander_id
        self.target_id_pub.publish(Int32(data=-1 if cid is None else int(cid)))
        self.target_state_pub.publish(String(data=self.selector.state))

    def publish_command(self, cmd: str):
        self.gesture_pub.publish(Int32(data=self._ids.get(cmd, self._ids[self._idle])))
        self.gesture_name_pub.publish(String(data=cmd))
        if self.enable_cmd_vel:
            m = self._motions.get(cmd, self._stop)
            twist = Twist()
            twist.linear.x, twist.angular.z = m.vx, m.wz
            self.cmd_pub.publish(twist)
        if cmd != self._last_cmd:
            self.get_logger().info(f'Lenh: {self._last_cmd} -> {cmd}')
            self._last_cmd = cmd

    def publish_raw(self, res):
        data = {
            'label': res.label,
            'prob': round(res.prob, 4),
            'person': res.person,
            'skeleton': bool(self.recognizer._frames and self.recognizer._frames[-1][1]),
            'reason': res.reason,
            'position': res.position,
            'position_info': res.position_info,
            'probs': (None if res.probs is None
                      else {n: round(float(p), 4) for n, p in zip(self.names, res.probs)}),
        }
        self.raw_pub.publish(String(data=json.dumps(data, ensure_ascii=False)))

    def publish_position(self, res):
        """Vị trí đứng đã ổn định (không nhấp nháy theo từng frame). Log khi cần nhắc người dùng."""
        from ..gesture.position_check import MESSAGES
        self.position_pub.publish(String(data=res.position or 'NONE'))
        if res.position_announce and res.position:
            self.get_logger().info(f'[VI TRI] {res.position}: {MESSAGES[res.position]}')

    def publish_person(self, header):
        """Khung người đang theo dõi (lấy từ YOLO bên trong pipeline, không chạy YOLO thêm lần nữa)."""
        out = Detection2DArray()
        out.header = header
        crop = self.recognizer.last_crop
        if crop is not None:
            x1, y1, x2, y2 = (float(v) for v in crop.person_box)
            det = Detection2D()
            det.header = header
            det.bbox.center.position.x = (x1 + x2) / 2
            det.bbox.center.position.y = (y1 + y2) / 2
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = 'Person'
            hyp.hypothesis.score = crop.conf   # 0 = YOLO trượt frame này, đang dùng lại bbox cũ
            det.results.append(hyp)
            out.detections.append(det)
        self.person_pub.publish(out)

    def publish_tracks(self, header):
        """Mọi người McByte++ đang theo dõi (kể cả người không phải người đang nhận diện cử chỉ).
        Luôn publish, kể cả danh sách rỗng, để trajectory_node biết frame này không thấy ai."""
        out = Detection2DArray()
        out.header = header
        for p in self.recognizer.last_tracks:
            x1, y1, x2, y2 = p.bbox
            det = Detection2D()
            det.header = header
            det.id = str(p.track_id)
            det.bbox.center.position.x = (x1 + x2) / 2
            det.bbox.center.position.y = (y1 + y2) / 2
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = 'Person'
            hyp.hypothesis.score = p.conf
            det.results.append(hyp)
            out.detections.append(det)
        self.tracks_pub.publish(out)

    def publish_debug_image(self, frame, res, cmd, header):
        img = frame.copy()
        crop = self.recognizer.last_crop
        if crop is not None:
            x1, y1, x2, y2 = crop.person_box.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2),
                          (0, 255, 0) if crop.detected else (0, 165, 255), 2)
        draw_panel(img, res, self.filter.conf, self.filter.halt_conf)
        if self.selector is not None:
            sel = self.selector
            text = sel.state
            if sel.commander_id is not None:
                text += f" id{sel.commander_id}"
            elif sel.state == 'SEARCHING' and sel.candidate_id is not None:
                text += f" cand id{sel.candidate_id}"
                if self._active_ids:
                    text += " | gio tay: " + ",".join(str(i) for i in sorted(self._active_ids))
            cv2.putText(img, text, (8, img.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        self.debug_pub.publish(bgr_to_imgmsg(img, header))

    def destroy_node(self):
        self._running = False
        self._new_frame.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        if self.enable_cmd_vel:
            self.cmd_pub.publish(Twist())   # dừng robot trước khi thoát
        self.recognizer.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GestureNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        rclpy.logging.get_logger('main').fatal(f'Loi khoi chay gesture_node: {e}')
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
