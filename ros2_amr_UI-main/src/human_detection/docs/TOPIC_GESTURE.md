# Dữ liệu xuất ra của topic `/gesture`

Tài liệu này mô tả **kiểu dữ liệu và nội dung** mà `gesture_node` publish ra ngoài trên nhóm topic `/gesture*`,
để backend / web / node khác subscribe. Nguồn: `human_detection/nodes/gesture_node.py`.

## 1. Tổng quan

| Topic | Kiểu message | Tần suất | Dùng để |
|---|---|---|---|
| `/gesture` | `std_msgs/Int32` | mỗi frame được xử lý (tốc độ theo camera và GPU); mất camera vẫn publish ~5 Hz | **Lệnh chính** đã lọc, số 0..7 |
| `/gesture/name` | `std_msgs/String` | cùng lúc với `/gesture` | Tên của lệnh trên |
| `/gesture/raw` | `std_msgs/String` (chuỗi JSON) | mỗi frame | Dự đoán thô của model + xác suất mọi lớp của model (8 lớp) |
| `/gesture/person` | `vision_msgs/Detection2DArray` | mỗi frame | Khung người đang được nhận diện (0 hoặc 1) |
| `/gesture/position` | `std_msgs/String` | mỗi frame | Người đứng đúng chỗ chưa |
| `/gesture/debug_image` | `sensor_msgs/Image` (bgr8) | mỗi frame, nếu `publish_debug_image: true` | Ảnh có khung người + nhãn |

QoS publisher: Reliable, KEEP_LAST depth 10 (riêng `/gesture/debug_image` dùng Best Effort, depth 1 giống camera).
Tất cả do node `gesture_node` publish, đầu vào là `/image_front`.

## 2. `/gesture` — `std_msgs/Int32`

Định nghĩa message:

```
int32 data
```

Giá trị `data` (bảng cố định `GESTURE_IDS` trong `human_detection/gesture/command_filter.py`):

| `data` | Tên (`/gesture/name`) | Ý nghĩa |
|---|---|---|
| 0 | `MoveForward` | Đi tới |
| 1 | `Halt` | Dừng |
| 2 | `MoveInReverse` | Đi lùi |
| 3 | `Left` | Sang trái |
| 4 | `Right` | Sang phải |
| 5 | `None` | Không có lệnh / không đủ tin cậy / không có người |
| 6 | `Start` | Bắt đầu (khoá người chủ) |
| 7 | `End` | Kết thúc (nhả khoá người chủ) |

Ví dụ `ros2 topic echo /gesture`:

```yaml
data: 1
---
data: 1
---
data: 5
---
```

**Giá trị này đã qua bộ lọc** (không phải dự đoán từng frame):

- Đổi lệnh khi cùng một cử chỉ có xác suất ≥ `conf_threshold` (0.7) trong `confirm_count` (3) lần liên tiếp; `Halt` dùng ngưỡng `halt_conf_threshold` (0.6) và được nhận ngay ở lần đầu.
- Xác suất dưới ngưỡng thì coi như `None`.
- Về `5` (`None`) khi mất người quá `lost_sec` (1.0 s), hoặc giữ một lệnh quá `hold_sec` (3.0 s) mà không thấy lại.
- Khoảng 3,2 s đầu (cửa sổ 32 frame @ 10 FPS) luôn là `5`.
- `enable_target_lock` mặc định bật. Khi chưa khoá người chủ (`/people/target_state = SEARCHING`): chỉ `Halt` đi qua (khi `halt_from_any: true`), còn lại là `5`. Người làm `Start` được khoá và `6` được gửi; người chủ làm `End` thì `7` được gửi một lần rồi nhả khoá.
- Đổi người được theo dõi thì bộ lọc reset về `5`.

## 3. `/gesture/name` — `std_msgs/String`

Cùng nội dung với `/gesture` nhưng ở dạng tên, publish ngay sau `/gesture`:

```yaml
data: Halt
```

Giá trị: `MoveForward` | `Halt` | `MoveInReverse` | `Left` | `Right` | `None` | `Start` | `End`.

## 4. `/gesture/raw` — `std_msgs/String` chứa JSON

Dự đoán **thô** của model ở frame hiện tại (chưa qua bộ lọc), để debug / hiển thị thanh xác suất.

```json
{
  "label": "Halt",
  "prob": 0.9532,
  "person": true,
  "skeleton": true,
  "reason": "",
  "position": "OK",
  "position_info": "h=0.62 (ok 0.35-0.90) off=0.04 edges=- joints_out=0",
  "probs": {
    "MoveForward": 0.0121,
    "Halt": 0.9532,
    "MoveInReverse": 0.0089,
    "Left": 0.0060,
    "Right": 0.0048,
    "Start": 0.0050,
    "End": 0.0060,
    "None": 0.0040
  }
}
```

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `label` | string \| null | Lớp có xác suất cao nhất; `null` khi chưa đủ dữ liệu để dự đoán |
| `prob` | float 0..1 | Xác suất của `label` (0 khi `label = null`) |
| `person` | bool | Frame này có thấy người không |
| `skeleton` | bool | Frame mới nhất có lấy được khung xương (MediaPipe) không |
| `reason` | string | Lý do chưa có dự đoán: `"đang thu thập frame"`, `"quá ít frame dùng được"`, `"mất khung xương"`; rỗng khi có dự đoán |
| `position` | string \| null | Như `/gesture/position` (`null` khi không có người) |
| `position_info` | string | Số đo thô vị trí (tỉ lệ chiều cao, độ lệch tâm, cạnh bị chạm, số khớp ra ngoài ảnh); `"no person"` khi không có người |
| `probs` | object \| null | Xác suất mọi lớp của model (8 lớp), tổng ≈ 1; `null` khi chưa có dự đoán |

Lưu ý: JSON dùng `ensure_ascii=False` nên `reason` có tiếng Việt UTF-8. Ví dụ khi chưa có người:

```json
{"label": null, "prob": 0.0, "person": false, "skeleton": false, "reason": "",
 "position": null, "position_info": "no person", "probs": null}
```

## 5. `/gesture/person` — `vision_msgs/Detection2DArray`

Khung người đang được nhận diện cử chỉ, toạ độ **pixel** trên ảnh `/image_front`.
`detections` rỗng khi không có người, tối đa 1 phần tử.

```yaml
header: {stamp: ..., frame_id: <frame_id của ảnh camera>}
detections:
- bbox:
    center: {position: {x: 642.5, y: 360.0}, theta: 0.0}
    size_x: 210.0        # chiều rộng (px)
    size_y: 480.0        # chiều cao (px)
  results:
  - hypothesis: {class_id: "Person", score: 0.91}
```

- `header` lấy từ ảnh đầu vào (cùng `stamp`, `frame_id`).
- `score = 0` nghĩa là YOLO trượt frame này, node đang dùng lại khung cũ.
- Đổi sang góc: `x1 = cx - size_x/2`, `y1 = cy - size_y/2`, `x2 = cx + size_x/2`, `y2 = cy + size_y/2`.

## 6. `/gesture/position` — `std_msgs/String`

Người đang đứng đúng chỗ để nhận cử chỉ chưa (đã làm ổn định, không nhấp nháy theo frame):

| Giá trị | Ý nghĩa / gợi ý hiển thị |
|---|---|
| `OK` | Vị trí tốt, có thể làm cử chỉ |
| `TOO_CLOSE` | Đứng gần quá (người quá cao trong ảnh, chạm mép, hoặc khớp ra ngoài ảnh) |
| `TOO_FAR` | Đứng xa quá |
| `OFF_CENTER` | Lệch khỏi giữa khung hình |
| `NONE` | Không có người |

Ngưỡng nằm trong `human_detection/gesture/config.py` (`POS_*`), logic ở `gesture/position_check.py`.

## 7. `/gesture/debug_image` — `sensor_msgs/Image`

Ảnh `bgr8` cùng kích thước và `header` với `/image_front`, vẽ thêm:

- Khung người: xanh lá = YOLO thấy ở frame này, cam = dùng lại khung cũ.
- Góc trên trái: `<cử chỉ> <xx>%`, hoặc `None (xx%)` khi dưới ngưỡng, hoặc lý do (`collecting frames...`, `no person`...).
- Góc dưới (khi bật khoá người chủ): trạng thái `IDLE/SEARCHING/LOCKED/LOST` và `id` người chủ.

Xem trên web: `http://<robot_ip>:8080/stream?topic=/gesture/debug_image` (`web_video_server`).

## 8. Đọc dữ liệu từ bên ngoài

### Python (rclpy)

```python
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String

GESTURES = ['MoveForward', 'Halt', 'MoveInReverse', 'Left', 'Right', 'None', 'Start', 'End']


class GestureListener(Node):
    def __init__(self):
        super().__init__('gesture_listener')
        self.create_subscription(Int32, '/gesture', self.on_gesture, 10)
        self.create_subscription(String, '/gesture/raw', self.on_raw, 10)

    def on_gesture(self, msg: Int32):
        name = GESTURES[msg.data] if 0 <= msg.data < len(GESTURES) else 'Unknown'
        self.get_logger().info(f'lenh: {msg.data} ({name})')

    def on_raw(self, msg: String):
        raw = json.loads(msg.data)
        if raw['probs']:
            self.get_logger().info(f"tho: {raw['label']} {raw['prob']:.2f}")


rclpy.init()
rclpy.spin(GestureListener())
```

### Web (rosbridge + roslibjs)

```js
const ros = new ROSLIB.Ros({ url: 'ws://<robot_ip>:9090' });
const GESTURES = ['MoveForward', 'Halt', 'MoveInReverse', 'Left', 'Right', 'None', 'Start', 'End'];

new ROSLIB.Topic({ ros, name: '/gesture', messageType: 'std_msgs/Int32' })
  .subscribe(m => console.log('lenh', m.data, GESTURES[m.data]));

new ROSLIB.Topic({ ros, name: '/gesture/raw', messageType: 'std_msgs/String' })
  .subscribe(m => { const raw = JSON.parse(m.data); console.log(raw.probs); });

new ROSLIB.Topic({ ros, name: '/gesture/position', messageType: 'std_msgs/String' })
  .subscribe(m => console.log('vi tri', m.data));
```

### Kiểm tra nhanh bằng CLI

```bash
ros2 topic echo /gesture
ros2 topic echo /gesture/name
ros2 topic echo /gesture/raw --field data
ros2 topic info /gesture -v      # kiểu + QoS
ros2 topic hz /gesture           # tần suất publish
```

Các topic khác của node (`/people/tracks`, `/people/target_id`, `/people/target_state`) xem [INTERFACE.md](INTERFACE.md).
