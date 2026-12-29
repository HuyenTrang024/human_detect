"""
Node ROS 2 dự đoán quỹ đạo của mọi người đang được theo dõi, toạ độ THẬT (mét) trong hệ thế giới (odom).

Subscribe : /people/tracks             (vision_msgs/Detection2DArray) từ gesture_node; det.id = track_id,
                                       header.stamp = stamp của ảnh màu đã dùng
            depth_topic                (sensor_msgs/Image, 16UC1 mm hoặc 32FC1 m) depth ĐÃ CĂN theo ảnh màu,
                                       cùng stamp với ảnh màu (node camera: /depth_front)
            camera_info_topic          (sensor_msgs/CameraInfo) thông số nội của ảnh màu. Không bắt buộc: khi chưa
                                       nhận được thì dùng intr_* (thông số front camera đo ngày 01/12/2026,
                                       xem camera_intrinsics.log); nhận được thì camera_info được ưu tiên.
                                       Có thể ghi nhiều tên cách nhau bằng dấu cách: dùng topic đầu tiên có
                                       dữ liệu hợp lệ. Chỉ nhận camera_info có frame_id = camera_frame_id
                                       (camera trước), không nhầm sang camera sau / camera khác
            odom_topic                 (nav_msgs/Odometry) pose robot trong hệ odom. Để trống = không có odom:
                                       hệ thế giới trùng base_link (coi robot đứng yên)
            /people/target_id          (std_msgs/Int32, từ gesture_node): người có id này được gắn "is_commander"
Publish   : /people/trajectories       (std_msgs/String, JSON) vị trí, vận tốc, điểm dự đoán + sigma, hệ odom;
                                       kèm "rel" = vị trí so với robot (x trước, y trái)
            /people/markers            (visualization_msgs/MarkerArray) quỹ đạo cho rviz, frame = hệ thế giới
            /people/collision_risk     (std_msgs/String, JSON) SAFE | WARN | DANGER (khi enable_collision_risk)

Định vị (tracking/depth_locator.py): điểm giữa thân trong bbox -> trung vị depth quanh điểm đó -> chiếu
ngược pinhole -> hệ base_link theo vị trí/góc lắp camera (cam_*) -> hệ odom theo pose robot NỘI SUY đúng
stamp của ảnh (tracking/odom.py). Kalman chạy trong hệ odom nên vận tốc là vận tốc thật của người, không
lẫn chuyển động của robot.

Thiếu dữ liệu (camera_info / odom / depth / gesture_node ngừng publish) thì node KHÔNG im lặng: cả
/people/trajectories và /people/collision_risk mang "status" khác "OK" (NO_CAMERA_INFO, NO_ODOM, NO_DEPTH,
DEPTH_ERROR, NO_TRACKS), danh sách người rỗng, và nguy cơ = "UNKNOWN". UNKNOWN KHÔNG có nghĩa là an toàn.

Tham số log_csv_path (mặc định trống = tắt): ghi mọi quan sát (t, track_id, x, y, std) hệ odom ra CSV để đo
sai số dự đoán offline bằng `python -m human_detection.tools.eval_trajectory`.
"""

import collections
import csv
import json
import math
import time

import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32, String
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import Detection2DArray

from ..tracking.collision_risk import UNKNOWN, RiskParams, assess_all
from ..tracking.depth_locator import (CameraIntrinsics, CameraMount, DepthLocator, DepthParams,
                                      depth_msg_to_meters)
from ..tracking.odom import OdomBuffer, Pose2D, trajectory_to_base, yaw_from_quaternion
from ..tracking.imm_predictor import make_trajectory_predictor
from ..tracking.types import Observation, TrackedPerson


def _sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class TrajectoryNode(Node):

    def __init__(self):
        super().__init__('trajectory_node')

        p = self.declare_parameter
        p('tracks_topic', '/people/tracks')
        p('depth_topic', '/depth_front')
        p('camera_info_topic', '/image_front/camera_info /camera_front/camera_info /camera_info')   # nhiều tên: cách nhau bằng dấu cách
        p('camera_frame_id', 'camera_front_link')   # chỉ nhận camera_info của frame này; '' = không kiểm tra
        # Thông số nội của front camera (RealSense D435i, serial 140122075302, ảnh màu 640x360), lấy từ
        # camera_intrinsics.log. Dùng khi chưa nhận camera_info; intr_fx <= 0 = bắt buộc chờ camera_info.
        p('intr_fx', 454.13995361328125)
        p('intr_fy', 453.8622131347656)
        p('intr_cx', 328.9217834472656)
        p('intr_cy', 186.5237274169922)
        p('intr_width', 640)
        p('intr_height', 360)
        p('depth_sync_tol_sec', 0.05)       # lệch stamp tối đa giữa tracks và ảnh depth
        p('odom_topic', '/odom')            # '' = không dùng odom (hệ thế giới = base_link)
        p('odom_max_extrap_sec', 0.2)       # odom trễ hơn mức này so với ảnh = bỏ frame
        p('world_frame_id', '')             # '' = lấy header.frame_id của odom (thường 'odom')
        p('base_frame_id', 'base_link')
        # Vị trí/góc lắp camera trước so với base_link (đã đo; góc tạm để 0)
        p('cam_x', 0.29735)
        p('cam_y', 0.0)
        p('cam_z', 0.1445)
        p('cam_yaw_deg', 0.0)
        p('cam_pitch_deg', 0.0)
        # Đọc depth
        p('body_ratio', 0.4)
        p('depth_radius_px', 10)
        p('depth_min_m', 0.3)
        p('depth_max_m', 8.0)
        p('depth_std_base', 0.05)
        p('depth_std_k', 0.01)
        p('depth_radius_ratio', 0.15)       # bán kính ô = ratio * bề rộng bbox (kẹp trong [min, depth_radius_px])
        p('depth_radius_min_px', 3)
        p('depth_cluster_gap_m', 0.35)      # khe depth > mức này = hai bề mặt khác nhau (người / nền)
        p('depth_cluster_min_frac', 0.2)
        # Dự đoán
        p('horizon_sec', 2.0)
        p('step_sec', 0.25)
        p('min_hits', 5)
        p('lost_sec', 1.0)
        p('accel_std', 0.3)
        # IMM CV/CA/CT + EKF (tracking/imm_predictor.py)
        p('imm_ca_jerk_std', 0.1)
        p('imm_ct_turn_std', 0.2)
        p('imm_mode_stay_prob', 0.99)
        p('imm_measurement', 'xy')          # hệ thế giới (odom) nên dùng xy; range_bearing chỉ đúng ở hệ camera
        p('imm_bearing_std', 0.03)
        p('imm_modes', 'CV CA CT')
        p('gate_chi2', 13.8)                # bỏ phép đo có Mahalanobis^2 > ngưỡng (0 = tắt)
        p('max_rejects', 3)                 # loại tối đa chừng này phép đo liên tiếp rồi nhận lại
        p('watchdog_sec', 1.0)              # không có /people/tracks quá lâu thì publish UNKNOWN (0 = tắt)
        p('publish_markers', True)
        # Nguy cơ va chạm. Mọi giá trị là khởi điểm CHƯA ĐO, xem collision_risk.py
        p('enable_collision_risk', True)
        p('robot_radius', 0.40)
        p('person_radius', 0.30)
        p('risk_sigma_k', 0.5)
        p('risk_warn_margin', 0.60)
        p('robot_vx', 0.0)                  # chỉ dùng khi KHÔNG có odom; có odom thì lấy twist.linear.x
        p('log_csv_path', '')

        g = lambda name: self.get_parameter(name).value  # noqa: E731

        self.sync_tol = float(g('depth_sync_tol_sec'))
        self.use_odom = bool(g('odom_topic'))
        self.base_frame = g('base_frame_id')
        self._world_frame_param = g('world_frame_id')
        self.world_frame = self._world_frame_param or ('odom' if self.use_odom else self.base_frame)
        self.publish_markers = bool(g('publish_markers'))
        self.enable_risk = bool(g('enable_collision_risk'))
        self._robot_vx_param = float(g('robot_vx'))

        self.locator = DepthLocator(
            CameraMount(x=float(g('cam_x')), y=float(g('cam_y')), z=float(g('cam_z')),
                        yaw_deg=float(g('cam_yaw_deg')), pitch_deg=float(g('cam_pitch_deg'))),
            DepthParams(body_ratio=float(g('body_ratio')), radius_px=int(g('depth_radius_px')),
                        radius_ratio=float(g('depth_radius_ratio')), radius_min_px=int(g('depth_radius_min_px')),
                        min_depth=float(g('depth_min_m')), max_depth=float(g('depth_max_m')),
                        cluster_gap=float(g('depth_cluster_gap_m')),
                        cluster_min_frac=float(g('depth_cluster_min_frac')),
                        std_base=float(g('depth_std_base')), std_k=float(g('depth_std_k'))))
        pred_keys = ('horizon_sec', 'step_sec', 'min_hits', 'lost_sec', 'accel_std', 'gate_chi2', 'max_rejects',
                     'imm_ca_jerk_std', 'imm_ct_turn_std', 'imm_mode_stay_prob', 'imm_measurement',
                     'imm_bearing_std', 'imm_modes')
        self.predictor = make_trajectory_predictor({k: g(k) for k in pred_keys})
        self.risk_params = RiskParams(
            robot_radius=float(g('robot_radius')), person_radius=float(g('person_radius')),
            sigma_k=float(g('risk_sigma_k')), warn_margin=float(g('risk_warn_margin')))

        self._intr = None
        self._intr_source = ''
        self._info_topic = None             # topic camera_info đang dùng (topic đầu tiên có dữ liệu hợp lệ)
        self._camera_frame = g('camera_frame_id')
        if float(g('intr_fx')) > 0:
            self._intr = CameraIntrinsics(float(g('intr_fx')), float(g('intr_fy')), float(g('intr_cx')),
                                          float(g('intr_cy')), int(g('intr_width')), int(g('intr_height')))
            self._intr_source = 'tham so intr_*'
        self._depth_buf = collections.deque(maxlen=90)       # (stamp, Image) ~3 s @ 30 FPS
        self._odom = OdomBuffer(keep_sec=3.0, max_extrap_sec=float(g('odom_max_extrap_sec')))
        self._commander_id = -1
        self._last_marker_ids = set()
        self._last_tracks_wall = time.monotonic()
        self._watchdog_sec = float(g('watchdog_sec'))
        if self._watchdog_sec > 0:
            self.create_timer(min(0.5, self._watchdog_sec / 2), self._watchdog)

        self._log_file = self._log_writer = None
        log_path = g('log_csv_path')
        if log_path:
            self._log_file = open(log_path, 'w', newline='', encoding='utf-8')
            self._log_writer = csv.writer(self._log_file)
            self._log_writer.writerow(['t', 'track_id', 'x', 'y', 'std'])

        self.create_subscription(Detection2DArray, g('tracks_topic'), self.tracks_callback, 10)
        self.create_subscription(Image, g('depth_topic'), self.depth_callback, qos_profile_sensor_data)
        for topic in g('camera_info_topic').split():
            self.create_subscription(CameraInfo, topic, lambda msg, t=topic: self.info_callback(msg, t),
                                     qos_profile_sensor_data)
        if self.use_odom:
            self.create_subscription(Odometry, g('odom_topic'), self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(Int32, '/people/target_id', self.target_callback, 10)

        self.traj_pub = self.create_publisher(String, '/people/trajectories', 10)
        if self.enable_risk:
            self.risk_pub = self.create_publisher(String, '/people/collision_risk', 10)
        if self.publish_markers:
            self.marker_pub = self.create_publisher(MarkerArray, '/people/markers', 10)

        m = self.locator.mount
        self.get_logger().info(
            'TrajectoryNode initialized (dinh vi bang depth, don vi met).\n'
            f'  - depth: {g("depth_topic")}  camera_info: {g("camera_info_topic")}\n'
            f'  - thong so noi: {self._describe_intr()}\n'
            f'  - odom: {g("odom_topic") or "(tat: he the gioi = " + self.base_frame + ", coi robot dung yen)"}\n'
            f'  - camera lap tai x={m.x} y={m.y} z={m.z} yaw={m.yaw_deg} pitch={m.pitch_deg} (CHUA DO thi sai)\n'
            f'  - horizon={self.predictor.horizon_sec}s step={self.predictor.step_sec}s '
            f'min_hits={self.predictor.min_hits} lost={self.predictor.lost_sec}s accel_std={self.predictor.accel_std}\n'
            f'  - bo du doan: {self.predictor.describe()}\n'
            f'  - Nguy co va cham: {"BAT" if self.enable_risk else "tat"}'
            + (f'\n  - Ghi log quan sat: {log_path}' if self._log_writer else ''))

    # ------------------------------------------------------------------ callbacks phụ
    def target_callback(self, msg: Int32):
        self._commander_id = msg.data

    def _describe_intr(self) -> str:
        i = self._intr
        if i is None:
            return 'chua co (cho camera_info)'
        return (f'fx={i.fx:.2f} fy={i.fy:.2f} cx={i.cx:.2f} cy={i.cy:.2f} {i.width}x{i.height} '
                f'({self._intr_source})')

    def info_callback(self, msg: CameraInfo, topic: str):
        if self._info_topic not in (None, topic) or not (msg.k[0] > 0 and msg.width > 0):
            return
        if self._camera_frame and msg.header.frame_id != self._camera_frame:
            self.get_logger().warn(
                f'Bo qua {topic}: frame_id "{msg.header.frame_id}" khac camera_frame_id "{self._camera_frame}" '
                '(khong phai camera truoc cua robot?)', throttle_duration_sec=10.0)
            return
        new = CameraIntrinsics.from_k(msg.k, msg.width, msg.height)
        if self._info_topic is None:
            old = self._intr
            if old is not None and (old.width, old.height) == (new.width, new.height):
                diff = max(abs(new.fx - old.fx) / old.fx, abs(new.fy - old.fy) / old.fy,
                           abs(new.cx - old.cx) / old.width, abs(new.cy - old.cy) / old.height)
                if diff > 0.02:
                    self.get_logger().warn(
                        f'camera_info khac tham so intr_* hon 2% (co the la camera khac): dung camera_info')
            elif old is not None:
                self.get_logger().warn(
                    f'camera_info {new.width}x{new.height} khac kich thuoc intr_* {old.width}x{old.height}: '
                    'dung camera_info')
            self._intr, self._intr_source, self._info_topic = new, topic, topic
            self.get_logger().info(f'Thong so noi: {self._describe_intr()}')
        else:
            self._intr = new

    def depth_callback(self, msg: Image):
        self._depth_buf.append((_sec(msg.header.stamp), msg))

    def odom_callback(self, msg: Odometry):
        q = msg.pose.pose.orientation
        pose = Pose2D(x=msg.pose.pose.position.x, y=msg.pose.pose.position.y,
                      yaw=yaw_from_quaternion(q.x, q.y, q.z, q.w),
                      vx=msg.twist.twist.linear.x, vy=msg.twist.twist.linear.y,
                      wz=msg.twist.twist.angular.z)
        self._odom.add(_sec(msg.header.stamp), pose)
        if not self._world_frame_param and msg.header.frame_id:
            self.world_frame = msg.header.frame_id

    # ------------------------------------------------------------------
    def _find_depth(self, stamp: float):
        best = None
        for t, msg in self._depth_buf:
            d = abs(t - stamp)
            if best is None or d < best[0]:
                best = (d, msg)
        if best is None or best[0] > self.sync_tol:
            return None
        return best[1]

    @staticmethod
    def _to_tracked(det) -> TrackedPerson:
        cx, cy = det.bbox.center.position.x, det.bbox.center.position.y
        w, h = det.bbox.size_x, det.bbox.size_y
        score = det.results[0].hypothesis.score if det.results else 0.0
        return TrackedPerson(int(det.id), (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), float(score))

    def tracks_callback(self, msg: Detection2DArray):
        self._last_tracks_wall = time.monotonic()
        stamp = _sec(msg.header.stamp)
        log = self.get_logger()

        # Thiếu dữ liệu thì PHẢI báo (status + level UNKNOWN), không được im lặng: bên nhận không phân biệt
        # được "không có ai / an toàn" với "node đang mù".
        if self._intr is None:
            log.warn('Chua nhan camera_info, bo qua frame.', throttle_duration_sec=5.0)
            self._publish_blind(stamp, 'NO_CAMERA_INFO')
            return
        if self._info_topic is None:
            log.warn('Chua nhan camera_info, dang dung thong so du phong intr_* trong yaml (chi dung voi front camera '
                     'serial 140122075302). Kiem tra camera_info_topic.', throttle_duration_sec=10.0)
        if self.use_odom:
            pose = self._odom.pose_at(stamp)
            if pose is None:
                log.warn('Khong co odom tai thoi diem anh (chua nhan / tre / lech dong ho), bo qua frame.',
                         throttle_duration_sec=5.0)
                self._publish_blind(stamp, 'NO_ODOM')
                return
        else:
            pose = Pose2D(vx=self._robot_vx_param)

        observations = []
        n_det = len(msg.detections)
        if n_det:
            depth_msg = self._find_depth(stamp)
            if depth_msg is None:
                log.warn(f'Khong co anh depth lech < {self.sync_tol}s so voi tracks, bo qua frame.',
                         throttle_duration_sec=5.0)
                self._publish_blind(stamp, 'NO_DEPTH')
                return
            try:
                depth_m = depth_msg_to_meters(depth_msg.data, depth_msg.width, depth_msg.height,
                                              depth_msg.step, depth_msg.encoding, bool(depth_msg.is_bigendian))
            except ValueError as e:
                log.error(str(e), throttle_duration_sec=5.0)
                self._publish_blind(stamp, 'DEPTH_ERROR')
                return
            for det in msg.detections:
                try:
                    person = self._to_tracked(det)
                except ValueError:          # det.id rong / khong phai so
                    continue
                ob = self.locator.locate(person, depth_m, self._intr)
                if ob is None:
                    continue
                wx, wy = pose.base_to_world(ob.x, ob.y)
                ob = Observation(ob.track_id, wx, wy, ob.std, ob.feet_visible, ob.method)
                observations.append(ob)
                if self._log_writer is not None:
                    self._log_writer.writerow([f'{stamp:.4f}', ob.track_id, f'{ob.x:.4f}', f'{ob.y:.4f}',
                                               f'{ob.std:.4f}'])

        trajectories = self.predictor.update(stamp, observations)
        self.publish_trajectories(stamp, pose, trajectories, n_det, observations)
        if self.enable_risk:
            self.publish_risk(stamp, pose, trajectories)
        if self.publish_markers:
            self.publish_marker_array(msg.header.stamp, trajectories)

    def _watchdog(self):
        """Không nhận /people/tracks quá watchdog_sec (gesture_node chết/treo) -> báo UNKNOWN."""
        if time.monotonic() - self._last_tracks_wall > self._watchdog_sec:
            self._publish_blind(self.get_clock().now().nanoseconds * 1e-9, 'NO_TRACKS')

    def _publish_blind(self, stamp, status: str):
        """Publish trạng thái "không đánh giá được": danh sách người rỗng + status, nguy cơ = UNKNOWN."""
        payload = {'stamp': stamp, 'frame': self.world_frame, 'unit': 'm', 'status': status,
                   'commander_id': self._commander_id, 'people': []}
        self.traj_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        if self.enable_risk:
            risk = {'stamp': stamp, 'level': UNKNOWN, 'status': status,
                    'commander_id': self._commander_id, 'people': []}
            self.risk_pub.publish(String(data=json.dumps(risk, ensure_ascii=False)))

    # ------------------------------------------------------------------ publish
    def publish_trajectories(self, stamp, pose: Pose2D, trajectories, detected: int = 0, observations=()):
        people = []
        meas = {o.track_id: o for o in observations}
        for t in trajectories:
            rx, ry = pose.world_to_base(t.x, t.y)
            d = dict(t.to_dict(), is_commander=(t.track_id == self._commander_id))
            d['rel'] = {'x': round(rx, 3), 'y': round(ry, 3), 'range': round(math.hypot(rx, ry), 3),
                        'bearing_deg': round(math.degrees(math.atan2(ry, rx)), 1)}
            ob = meas.get(t.track_id)       # vị trí đo được (chưa lọc) ở frame này; None = không đo được
            d['meas'] = None if ob is None else {'x': round(ob.x, 3), 'y': round(ob.y, 3), 'std': round(ob.std, 3)}
            people.append(d)
        payload = {
            'stamp': stamp,
            'status': 'OK',
            'frame': self.world_frame,
            'unit': 'm',
            'detected': detected,       # số người McByte++ báo trong frame
            'located': len(observations),         # số người đọc được depth (located < detected: depth bị thủng)
            'robot': {'x': round(pose.x, 3), 'y': round(pose.y, 3),
                      'yaw_deg': round(math.degrees(pose.yaw), 1), 'vx': round(pose.vx, 3)},
            'commander_id': self._commander_id,
            'people': people,
        }
        self.traj_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def publish_risk(self, stamp, pose: Pose2D, trajectories):
        """Luôn publish (kể cả không có ai -> SAFE) để bên nhận biết node còn sống.
        Quỹ đạo được đổi về hệ robot tại pose hiện tại; robot coi như đi thẳng với vận tốc pose.vx."""
        rel = [trajectory_to_base(t, pose) for t in trajectories]
        level, risks = assess_all(rel, pose.vx, self.risk_params)
        payload = {
            'stamp': stamp,
            'level': level,
            'status': 'OK',
            'robot_vx': round(pose.vx, 3),
            'commander_id': self._commander_id,
            'people': [dict(r.to_dict(), is_commander=(r.track_id == self._commander_id)) for r in risks],
        }
        self.risk_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def publish_marker_array(self, stamp, trajectories):
        arr = MarkerArray()
        ids = set()
        for t in trajectories:
            line = Marker()
            line.header.frame_id = self.world_frame
            line.header.stamp = stamp
            line.ns, line.id = 'people_path', t.track_id
            line.type, line.action = Marker.LINE_STRIP, Marker.ADD
            line.scale.x = 0.05
            line.color.r, line.color.g, line.color.b, line.color.a = 1.0, 0.6, 0.0, 1.0
            for x, y in [(t.x, t.y)] + [(q.x, q.y) for q in t.future]:
                line.points.append(Point(x=float(x), y=float(y), z=0.05))
            arr.markers.append(line)
            ids.add(t.track_id)
        for gone in self._last_marker_ids - ids:       # xoa marker cua nguoi da het track
            m = Marker()
            m.header.frame_id = self.world_frame
            m.ns, m.id, m.action = 'people_path', gone, Marker.DELETE
            arr.markers.append(m)
        self._last_marker_ids = ids
        self.marker_pub.publish(arr)

    def destroy_node(self):
        if self._log_file is not None:
            self._log_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TrajectoryNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        rclpy.logging.get_logger('main').fatal(f'Loi khoi chay trajectory_node: {e}')
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
