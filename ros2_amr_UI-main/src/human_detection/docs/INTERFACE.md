# Giao diện ROS 2: đầu ra cho Motion planning / Web / Backend

Tài liệu này mô tả đầu ra của `gesture_node` và `trajectory_node`. Gói này **chỉ xuất kết quả ra topic**, không điều khiển robot (không publish `/cmd_vel`). Robot đi thế nào do bên motion planning quyết định:
xem [mục 7](#7-dùng-cho-motion-planning).
Cách cài đặt, build và chạy xem [../README.md](../README.md).

## 1. Tóm tắt

```
Camera ──/image_front──► gesture_node ──/gesture (Int32)──► Backend ──► Web
                              │
                              ├─ /gesture/name (String)    tên cử chỉ
                              ├─ /people/target_id (Int32) người chủ
                              └─ /gesture/debug_image      ảnh debug
```

- **Đầu vào:** `/image_front` (`sensor_msgs/Image`, bgr8) từ gói `camera`.
- **Đầu ra chính:** `/gesture` (`std_msgs/Int32`), số hiệu cử chỉ đã lọc.

## 2. Topic chính: `/gesture`

| Thuộc tính | Giá trị |
|---|---|
| Kiểu | `std_msgs/Int32` (đọc trường `data`) |
| Publisher QoS | Reliable, depth 10 |
| Khi nào publish | Mỗi frame ảnh được xử lý. Không có cử chỉ thì vẫn publish `5` |
| Đã lọc | Có (ngưỡng tin cậy, xác nhận nhiều lần, giữ lệnh, mất người) |

### Bảng số hiệu → cử chỉ

| Int32 | Tên (`/gesture/name`) | Ý nghĩa |
|---|---|---|
| 0 | `MoveForward` | Đi tới |
| 1 | `Halt` | Dừng |
| 2 | `MoveInReverse` | Đi lùi |
| 3 | `Left` | Sang trái |
| 4 | `Right` | Sang phải |
| 5 | `None` | Không có lệnh / không đủ tin cậy |
| 6 | `Start` | Bắt đầu, khoá người chủ (thêm 16/12/2026) |
| 7 | `End` | Kết thúc, nhả khoá (thêm 16/12/2026) |

Nguồn của bảng: `GESTURE_IDS` trong `human_detection/gesture/command_filter.py`.
Bảng này **cố định**: 0..5 giữ nguyên như bản 5 lớp; `Start`/`End` lấy số 6, 7 (sau `None`)
nên bên nhận cũ không phải sửa. Số trên topic không trùng chỉ số lớp trong model (trong model 8 lớp, `Start` là lớp 5, `End` là 6, `None` là 7).
Thêm cử chỉ mới thì thêm vào cuối model và cuối bảng, rồi báo lại backend.

## 3. Các topic khác

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/gesture/name` | `std_msgs/String` | Tên cử chỉ đã lọc, cùng nội dung với `/gesture` |
| `/gesture/raw` | `std_msgs/String` (JSON) | Dự đoán thô: `label`, `prob`, `person`, `skeleton`, `reason`, `probs` |
| `/gesture/person` | `vision_msgs/Detection2DArray` | Khung người đang theo dõi (pixel) |
| `/gesture/debug_image` | `sensor_msgs/Image` | Ảnh có khung người và `<cử chỉ> <xx>%`, dùng để hiển thị trên web |
| `/people/tracks` | `vision_msgs/Detection2DArray` | Mọi người trong khung, `id` = track_id |
| `/people/target_id` | `std_msgs/Int32` | track_id người chủ, `-1` = chưa khoá |
| `/people/target_state` | `std_msgs/String` | `IDLE` / `SEARCHING` / `LOCKED` / `LOST` |
| `/people/trajectories` | `std_msgs/String` (JSON) | Từ `trajectory_node`: vị trí, vận tốc, quỹ đạo dự đoán (mét, hệ lấy từ `header.frame_id` của `/odom`, mẫu thật là `map`), kèm `rel` = vị trí so với robot |
| `/people/collision_risk` | `std_msgs/String` (JSON) | Từ `trajectory_node`: nguy cơ va chạm, xem mục 3.1 |
| `/gesture/position` | `std_msgs/String` | `OK` / `TOO_CLOSE` / `TOO_FAR` / `OFF_CENTER` / `NONE`: người đang đứng đúng chỗ để nhận cử chỉ chưa (để web nhắc người dùng) |
| `/perception/status` | `std_msgs/String` (JSON, 1 Hz) | Để debug: `mode` (`NORMAL`/`IDLE_SLOW`), `state`, `commander_id`, `candidate_id`, `active_ids` (ai đang giơ tay), `people`, `fps`, `cmc`, `robot_moving`, `mask`, `ms` (thời gian từng bước) |

`/people/*` (ngoài `/people/trajectories`) chỉ có khi `enable_tracking: true`.
`/people/target_id` và `/people/target_state` chỉ có khi `enable_target_lock: true`.

### 3.1 `/people/collision_risk` (JSON)

```json
{ "stamp": 1730800000.12, "level": "WARN", "robot_vx": 0.2, "commander_id": 3,
  "people": [ {"id": 5, "level": "WARN", "min_dist": 1.04, "t_min": 1.5, "is_commander": false},
              {"id": 3, "level": "SAFE", "min_dist": 2.90, "t_min": 0.0, "is_commander": true} ] }
```

- `level`: mức tệ nhất trong số mọi người; `SAFE` khi không có ai. Luôn publish mỗi frame có tracks (kể cả rỗng).
- **`UNKNOWN` (kèm `status`) nghĩa là node KHÔNG đánh giá được, không phải an toàn.** Xảy ra khi thiếu `camera_info` (`NO_CAMERA_INFO`), odom (`NO_ODOM`), ảnh depth khớp stamp (`NO_DEPTH`), depth sai định dạng (`DEPTH_ERROR`), hoặc `/people/tracks` ngừng đến quá `watchdog_sec` (`NO_TRACKS`). Bên nhận phải coi `UNKNOWN` là "mù" và xử lý thận trọng; `people` khi đó rỗng.
- `status` cũng có trong `/people/trajectories` (`OK` hoặc các giá trị trên). Khi `OK`, `detected` là số người McByte++ báo và `located` là số người đọc được depth; `located < detected` nghĩa là depth bị thủng ở một số người.
- `people`: sắp theo `min_dist` tăng dần (nguy hiểm nhất đứng đầu). `min_dist` (mét) là khoảng cách hiệu dụng nhỏ nhất trong thời gian dự đoán
  đã trừ bớt độ bất định, có thể âm; `t_min` (giây) là lúc đạt giá trị đó.
- Tính bằng mét từ camera depth + odom. Vị trí lắp camera `cam_x/y/z` đã đo; góc lắp và các ngưỡng (`robot_radius`...) là khởi điểm **chưa đo**.
- Đây là cảnh báo, không phải lệnh dừng. Chưa node nào trong gói tự dừng robot theo nó.
- **`/people/tracks` có độ trễ với người mới:** McByte++ so người mới với người cũ trước khi gán ID (tối đa 20 frame đã xử lý), trong lúc đó người này chưa có trong tracks, quỹ đạo và nguy cơ va chạm.

## 4. Hành vi cần biết khi hiển thị

- **Bộ lọc:** lệnh chỉ đổi khi cùng một cử chỉ có xác suất ≥ `conf_threshold` (0.7) trong `confirm_count` (3) lần liên tiếp. `Halt` dùng ngưỡng riêng `halt_conf_threshold` (0.6) và được nhận ngay.
- **Về `None` (5):** khi mất người quá `lost_sec` (1.0 s) hoặc không thấy cử chỉ quá `hold_sec` (3.0 s).
- **Độ trễ ban đầu:** cần khoảng 3,2 giây hình ảnh (cửa sổ 32 frame @ 10 FPS) mới có kết quả đầu tiên.
- **Khoá người chủ (mặc định BẬT từ 17/12/2026):**
  - Chưa khoá (`SEARCHING`): chỉ `Halt` đi qua, các cử chỉ khác thành `5`. Node quét thưa xem ai đang giơ tay và nhận cử chỉ của người đó.
  - Người làm `Start` được khoá: `/people/target_id` = track_id của người đó, `/gesture` gửi `6` (Start).
  - Khoá rồi (`LOCKED`): chỉ cử chỉ của người chủ được gửi lên `/gesture`, người khác bị bỏ qua.
  - Người chủ làm `End`: `/gesture` gửi `7` một lần, rồi nhả khoá (về `SEARCHING`).
  - Người chủ ra khỏi khung: `LOST`, không nhận lệnh của ai. McByte++ nhận lại đúng người đó (cùng ID) trong `lost_grace_sec` (10 s) thì về `LOCKED`, hết giờ thì nhả khoá.
  - Web nên hiển thị `/people/target_state` kèm `/gesture` để người dùng hiểu vì sao robot chưa phản hồi.

## 5. Kiểm tra nhanh

```bash
ros2 topic list
ros2 topic echo /gesture            # data: 0..7
ros2 topic echo /gesture/name
ros2 topic hz /gesture/raw          # cần khoảng ≥ 10 Hz
ros2 topic info /gesture -v         # xem kiểu và QoS
```

## 6. Kết nối từ Web / Backend

### Cách A: rosbridge (web subscribe trực tiếp)

```bash
sudo apt install ros-jazzy-rosbridge-suite
ros2 launch rosbridge_server rosbridge_websocket_launch.xml   # ws://<robot_ip>:9090
```

```js
// roslibjs
const ros = new ROSLIB.Ros({ url: 'ws://<robot_ip>:9090' });

const GESTURES = ['MoveForward', 'Halt', 'MoveInReverse', 'Left', 'Right', 'None', 'Start', 'End'];

new ROSLIB.Topic({ ros, name: '/gesture', messageType: 'std_msgs/Int32' })
  .subscribe(msg => console.log(msg.data, GESTURES[msg.data]));
```

### Cách B: backend dùng rclpy rồi đẩy xuống web (WebSocket/REST)

```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32

GESTURES = ['MoveForward', 'Halt', 'MoveInReverse', 'Left', 'Right', 'None', 'Start', 'End']

class GestureListener(Node):
    def __init__(self):
        super().__init__('gesture_listener')
        self.create_subscription(Int32, '/gesture', self.on_gesture, 10)

    def on_gesture(self, msg: Int32):
        name = GESTURES[msg.data] if 0 <= msg.data < len(GESTURES) else 'Unknown'
        self.get_logger().info(f'{msg.data} -> {name}')   # đẩy sang WebSocket ở đây

rclpy.init()
rclpy.spin(GestureListener())
```

Hiển thị ảnh debug: dùng `web_video_server` (`http://<robot_ip>:8080/stream?topic=/gesture/debug_image`)
hoặc subscribe `sensor_msgs/Image` qua rosbridge.

### Lưu ý mạng

Backend và robot phải cùng `ROS_DOMAIN_ID` và cùng mạng LAN. Khi test trên laptop một mình,
đặt `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` để không lẫn với camera robot trong LAN.

## 7. Dùng cho Motion planning

Chạy `ros2 launch human_detection people_tracking.launch.py`. Ba phần đầu ra nối với nhau bằng **`track_id`**:

| Phần | Topic | Lấy gì |
|---|---|---|
| Cử chỉ | `/gesture` (`Int32`) | Lệnh đã lọc của người chủ, số 0–7 (mục 2) |
| Tracking | `/people/tracks` (`Detection2DArray`) | Khung pixel của mọi người, `detections[i].id` = track_id (chuỗi) |
| | `/people/target_id` (`Int32`) | track_id của người chủ, `-1` = chưa khoá hoặc đang mất dấu |
| Quỹ đạo | `/people/trajectories` (`String`, JSON) | Vị trí (mét), vận tốc, 8 điểm dự đoán tới 2 giây của từng người |
| Nguy cơ | `/people/collision_risk` (`String`, JSON) | `SAFE` / `WARN` / `DANGER` / `UNKNOWN` (mục 3.1) |

**`/people/trajectories`** (số trong ví dụ chỉ để minh hoạ):

```json
{ "stamp": 1730800000.12, "status": "OK", "frame": "odom", "unit": "m", "detected": 1, "located": 1,
  "robot": {"x": 1.2, "y": 0.4, "yaw_deg": 0.0, "vx": 0.3}, "commander_id": 3,
  "people": [ { "id": 3, "is_commander": true, "hits": 25, "coasting": false,
      "x": 3.3, "y": 0.1, "vx": 0.5, "vy": 0.0, "speed": 0.5, "heading_deg": 0.0,
      "rel": {"x": 2.1, "y": -0.3, "range": 2.121, "bearing_deg": -8.1},
      "modes": {"CV": 0.2, "CA": 0.7, "CT": 0.1},
      "future": [ {"t": 0.25, "x": 3.425, "y": 0.1, "sigma": 0.12}, "...", {"t": 2.0, "x": 4.3, "y": 0.1, "sigma": 0.93} ] } ] }
```

| Trường | Nghĩa |
|---|---|
| `x, y, vx, vy, future` | Hệ cố định ghi ở `frame` (lấy từ `/odom`), mét và m/s. Dùng để lập đường đi |
| `rel` | Vị trí so với robot: `x` phía trước, `y` bên trái, `range` khoảng cách, `bearing_deg` góc (+ = bên trái) |
| `meas` | Vị trí đo được ở frame này, chưa lọc (cùng hệ với `x, y`); `null` = không đo được. Để đánh giá sai số, không dùng để lập đường đi |
| `future[].sigma` | Độ không chắc chắn (mét), tăng theo thời gian. Nên coi người là vòng tròn rộng thêm theo `sigma` |
| `is_commander` | Người đang ra lệnh, dùng khi cần bám theo |
| `coasting` | `true` = frame này không thấy người, đang ngoại suy |
| `modes` | Xác suất từng kiểu đi: CV đi đều, CA đổi tốc độ, CT rẽ |

**Bên motion planning cần lưu ý:**
- `status` khác `OK` hoặc `level` là `UNKNOWN` nghĩa là **không nhìn thấy, không phải an toàn**. Danh sách `people` lúc đó rỗng.
- Tự đặt thời gian chờ: nếu các topic ngừng đến (node chết) thì coi như `UNKNOWN`.
- `/gesture` gửi lặp lại mỗi frame. Riêng `End` (7) chỉ gửi **một lần**, nên phải bắt lúc nhận, đừng chỉ đọc giá trị mới nhất theo chu kỳ.
- `/gesture` = `5` nghĩa là không có lệnh mới; dừng hay tiếp tục là do motion planning chọn.
- Người mới xuất hiện có thể chưa có trong tracks và quỹ đạo vài giây (mục 3.1). Không dùng thay cho LiDAR hay cảm biến an toàn.
- Robot phải publish `/odom`; thiếu thì `status` là `NO_ODOM`.

```python
import json, rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String

class PerceptionInput(Node):
    def __init__(self):
        super().__init__('perception_input')
        self.create_subscription(Int32, '/gesture', self.on_gesture, 10)
        self.create_subscription(String, '/people/trajectories', self.on_traj, 10)
        self.create_subscription(String, '/people/collision_risk', self.on_risk, 10)

    def on_gesture(self, msg):
        pass                                  # msg.data: 0..7

    def on_traj(self, msg):
        d = json.loads(msg.data)
        if d['status'] != 'OK':
            return                            # không có dữ liệu: xử lý như "không nhìn thấy"
        for p in d['people']:
            path = [(q['t'], q['x'], q['y'], q['sigma']) for q in p['future']]

    def on_risk(self, msg):
        level = json.loads(msg.data)['level'] # SAFE | WARN | DANGER | UNKNOWN

rclpy.init()
rclpy.spin(PerceptionInput())
```
