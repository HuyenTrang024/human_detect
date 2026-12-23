# Kiểu dữ liệu topic `/gesture`

## `/gesture`

Kiểu: **`std_msgs/msg/Int32`**

```
int32 data
```

Mỗi message chỉ có một số nguyên:

```yaml
# ros2 topic echo /gesture
data: 1        # Halt
---
data: 5        # None
---
```

| `data` | Cử chỉ |
|---|---|
| 0 | MoveForward |
| 1 | Halt |
| 2 | MoveInReverse |
| 3 | Left |
| 4 | Right |
| 5 | None (không có lệnh) |
| 6 | Start (khoá người chủ) |
| 7 | End (nhả khoá) |

## Các topic con

| Topic | Kiểu | Ví dụ dữ liệu |
|---|---|---|
| `/gesture/name` | `std_msgs/msg/String` | `data: "Halt"` |
| `/gesture/raw` | `std_msgs/msg/String` (chứa JSON) | `data: '{"label": "Halt", "prob": 0.95, "probs": {...}, ...}'` |
| `/gesture/position` | `std_msgs/msg/String` | `data: "OK"` |
| `/gesture/person` | `vision_msgs/msg/Detection2DArray` | khung người (tâm x, y và rộng, cao) tính bằng pixel |
| `/gesture/debug_image` | `sensor_msgs/msg/Image` | ảnh bgr8 |

## Kiểm tra trên máy robot

```bash
ros2 topic info /gesture -v              # in ra: Type: std_msgs/msg/Int32
ros2 interface show std_msgs/msg/Int32   # in ra: int32 data
ros2 topic echo /gesture
```

Mô tả chi tiết từng trường (JSON của `/gesture/raw`, bộ lọc lệnh, code mẫu): xem [TOPIC_GESTURE.md](TOPIC_GESTURE.md).
