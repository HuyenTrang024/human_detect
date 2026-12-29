# Gói ROS 2 Human Detection + Gesture Recognition

Node **`gesture_node`** nhận diện cử chỉ trên ảnh camera trước `/image_front` của gói `camera`.
Lớp đích (8): MoveForward, Halt, MoveInReverse, Left, Right, Start, End, None (đứng yên, không ra lệnh).
Model `ddnet_gesture.pt` hiện là `checkpoints/v7_khong_rocog/best.pt` (trùng mã md5; test 99,2% trên 123 clip robot). Tên lớp lấy từ chính file model. Các file `.bak` trong `models/` là bản cũ 5 và 7 lớp.
Gói này **chỉ xuất kết quả ra topic**, không điều khiển robot (không publish `/cmd_vel`). Robot đi thế nào do bên motion planning quyết định; cách dùng: [docs/INTERFACE.md](docs/INTERFACE.md) mục 7.
Tracking dùng **McByte++** (mục 6b), dự đoán quỹ đạo dùng **IMM** (`trajectory_node`).

```
/image_front ─► YOLO tìm người ─► MediaPipe Pose ─► 15 khớp ─► cửa sổ 32 frame @ 10 FPS ─► DD-Net ─► CommandFilter ─► /gesture
                (best.pt)         (pose_landmarker_      (3,2 giây)             (ddnet_gesture.pt)
                    │              lite.task)
                    └─► /gesture/person (khung người)
```

Code pipeline nằm trong `human_detection/gesture/`, bắt nguồn từ `Human Detection/Human Detection/`.
Công cụ **`video_publisher`** phát video hoặc webcam lên `/image_front`, để test khi không có RealSense.

## Topic

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/gesture` | `std_msgs/Int32` | Số hiệu lệnh đã lọc: 0 MoveForward, 1 Halt, 2 MoveInReverse, 3 Left, 4 Right, 5 None (không có lệnh), 6 Start, 7 End |
| `/gesture/name` | `std_msgs/String` | Tên của lệnh trên (để đọc, debug) |
| `/gesture/raw` | `std_msgs/String` (JSON) | Dự đoán thô: `label`, `prob`, `person`, `skeleton`, `reason`, `position`, `probs` (8 lớp) |
| `/gesture/person` | `vision_msgs/Detection2DArray` | Khung người đang theo dõi (0 hoặc 1 người), đơn vị pixel; `score` là độ tin cậy YOLO (0 = đang dùng lại khung cũ) |
| `/gesture/position` | `std_msgs/String` | Vị trí đứng của người đang nhận diện: `OK` / `TOO_CLOSE` / `TOO_FAR` / `OFF_CENTER` / `NONE` (không có người). Đã làm ổn định, không nhấp nháy theo frame. Ngưỡng `POS_*` trong `gesture/config.py` **chưa đo** |
| `/gesture/debug_image` | `sensor_msgs/Image` | Ảnh có khung người và dòng `<cử chỉ> <xx>%` (độ tin cậy) |
| `/people/tracks` | `vision_msgs/Detection2DArray` | MỌI người trong khung, `id` = track_id (McByte++). Luôn publish, kể cả rỗng |
| `/people/target_id` | `std_msgs/Int32` | track_id của người chủ đã khoá, `-1` = chưa khoá |
| `/people/target_state` | `std_msgs/String` | `IDLE` / `SEARCHING` / `LOCKED` / `LOST` |
| `/people/trajectories` | `std_msgs/String` (JSON) | Từ `trajectory_node`: vị trí, vận tốc, quỹ đạo dự đoán (mét, hệ `odom`) của từng người, `rel` = vị trí so với robot, `is_commander`; kèm `status` |
| `/people/markers` | `visualization_msgs/MarkerArray` | Quỹ đạo cho rviz (frame `odom`) |
| `/people/collision_risk` | `std_msgs/String` (JSON) | Từ `trajectory_node`: nguy cơ va chạm robot-người `SAFE` / `WARN` / `DANGER` (chung và từng người); `UNKNOWN` + `status` khi thiếu dữ liệu (không phải an toàn) |
| `/perception/status` | `std_msgs/String` (JSON, 1 Hz) | Để debug: chế độ, trạng thái khoá, số người, `fps`, thời gian từng bước |

Lệnh chỉ đổi khi cùng một cử chỉ đạt xác suất ≥ `conf_threshold` (0.7) trong `confirm_count` (3) lần liên tiếp; riêng `Halt` dùng ngưỡng `halt_conf_threshold` (0.6) và được nhận ngay.
Mất người quá `lost_sec`, hoặc không thấy cử chỉ quá `hold_sec`, thì lệnh về `None`.
**Người chủ (mặc định BẬT, `enable_target_lock: true`):** chưa khoá ai thì cử chỉ chỉ chạy cho một ứng viên (ưu tiên người đang giơ tay, không ai giơ tay thì người gần nhất)
và chỉ `Halt` được đi qua. Ứng viên làm `Start` thì được khoá; từ đó chỉ cử chỉ của người đó có hiệu lực, tới khi họ làm `End`. Người chủ ra khỏi khung thì lệnh về `None`;
McByte++ nhận lại đúng ID trong `lost_grace_sec` (10 s) thì tiếp tục điều khiển, quá thời gian đó phải làm `Start` lại. Đặt `false` thì ai cũng điều khiển được.
Chạy cả quỹ đạo: `ros2 launch human_detection people_tracking.launch.py`.

**Đầu vào của `trajectory_node`** (toạ độ luôn là mét):

| Topic | Kiểu | Dùng để làm gì |
|---|---|---|
| `/people/tracks` | `vision_msgs/Detection2DArray` | Khung và `track_id` của mọi người (từ `gesture_node`); `stamp` = thời điểm chụp ảnh |
| `/depth_front` | `sensor_msgs/Image` (16UC1, mm) | Khoảng cách tới người; đã căn theo ảnh màu, cùng `stamp` (từ node camera) |
| `/image_front/camera_info`, `/camera_front/camera_info` hoặc `/camera_info` | `sensor_msgs/CameraInfo` | `fx, fy, cx, cy` để đổi pixel sang mét |
| `/odom` | `nav_msgs/Odometry` | Pose và vận tốc robot, để đổi vị trí người sang hệ cố định `odom`. Không có thì đặt `odom_topic: ""` (coi robot đứng yên) |
| `/people/target_id` | `std_msgs/Int32` | Đánh dấu `is_commander` |

Mỗi người: điểm giữa thân trong khung, depth lấy trung vị quanh điểm đó, chiếu ngược pinhole ra hệ robot (x trước, y trái) theo vị trí lắp camera `cam_*`,
đổi sang hệ `odom` bằng pose robot nội suy đúng thời điểm ảnh, rồi mỗi `track_id` có một bộ lọc IMM (CV/CA/CT + EKF, `tracking/imm_predictor.py`). Xem mục 5.

**`status` (trong `/people/trajectories` và `/people/collision_risk`):** `OK`, hoặc lý do node không đánh giá được. Khi khác `OK`, `people` rỗng và nguy cơ là `UNKNOWN`.

| `status` | Nghĩa | Kiểm tra |
|---|---|---|
| `OK` | Bình thường. `detected` = số người được báo, `located` = số người đọc được depth | `located < detected` thường xuyên: depth bị thủng |
| `NO_CAMERA_INFO` | Chưa nhận `/image_front/camera_info` | `ros2 topic echo /image_front/camera_info --once` |
| `NO_ODOM` | Không lấy được pose robot tại thời điểm ảnh (chưa nhận, trễ quá `odom_max_extrap_sec`, hoặc lệch đồng hồ) | `ros2 topic hz /odom`; odom và camera phải cùng đồng hồ |
| `NO_DEPTH` | Không có ảnh depth lệch < `depth_sync_tol_sec` so với `/people/tracks` | `ros2 topic hz /depth_front`; `front_enable_depth` của camera |
| `DEPTH_ERROR` | Ảnh depth có encoding không hỗ trợ (chỉ nhận `16UC1`, `32FC1`) | `ros2 topic echo /depth_front --once --no-arr` |
| `NO_TRACKS` | Quá `watchdog_sec` không nhận `/people/tracks` (`gesture_node` chết hoặc treo) | `ros2 topic hz /people/tracks`; log của `gesture_node` |

**Nguy cơ va chạm (`/people/collision_risk`):** robot được coi là hình tròn (`robot_radius`) đang chạy thẳng về trước với vận tốc `robot_vx`
(lấy từ `twist.linear.x` của `/odom`); người đi theo quỹ đạo dự đoán, trừ bớt `risk_sigma_k × sigma` (độ bất định) khỏi khoảng cách.
Gần hơn `robot_radius + person_radius` = `DANGER`; thêm `risk_warn_margin` nữa = `WARN`. Các ngưỡng đều là khởi điểm **chưa đo**: phải đo robot thật,
đo góc lắp camera (`cam_yaw_deg`, `cam_pitch_deg`; vị trí `cam_x/y/z` đã đo), rồi chỉnh bằng dữ liệu (xem mục 6). Hiện **chưa có node nào dùng topic này để dừng robot**: nó chỉ báo cho bên nhận (Navigation, web). `UNKNOWN` nghĩa là không đủ dữ liệu để đánh giá (xem `status`), **không phải an toàn**.

Bảng số hiệu cử chỉ (`GESTURE_IDS`) nằm ở `human_detection/gesture/command_filter.py`. Toàn bộ tham số nằm trong `config/gesture_params.yaml`.

## 1. Cài đặt (môi trường ảo, chạy CPU)

Đã test trên ROS 2 **Jazzy** / Ubuntu 24.04 / Python 3.12. Thư viện Python được cài vào **venv**, không cài vào Python hệ thống,
để không làm hỏng các gói ROS cài từ apt trên robot.

```bash
./scripts/setup_venv.sh                 # tạo ~/gesture_venv (hỏi sudo một lần để cài python3-venv, ros-jazzy-vision-msgs)
```

Script tạo venv với `--system-site-packages`, nên venv vẫn thấy rclpy và numpy 1.26 của apt. Script cũng đặt
`PYTHONNOUSERSITE=1` để venv không đọc thư viện trong `~/.local`, rồi cài theo `requirements.txt`
(torch CPU, ultralytics, mediapipe, opencv; phiên bản đã ghim). Phải giữ `numpy<2`.

## 2. Build (trong venv)

```bash
source /opt/ros/jazzy/setup.bash
source ~/gesture_venv/bin/activate
cd <ros2_ws>
python3 -m colcon build --symlink-install
source install/setup.bash
```

`setup.cfg` đặt dòng đầu của file chạy node là `#!/usr/bin/env python3`, nên node chạy bằng python của venv đang kích hoạt.

## 3. Chạy

Mỗi terminal: `source /opt/ros/jazzy/setup.bash && source ~/gesture_venv/bin/activate && source <ros2_ws>/install/setup.bash`

```bash
# Trên robot
ros2 launch camera camera.launch.py
ros2 launch human_detection people_tracking.launch.py   # cử chỉ + tracking + quỹ đạo (cần /odom)
python -m human_detection.tools.test_cam_gui ~/test_cam  # giao diện TEST cả 3 phần cùng lúc (mục 7)

# Test trên laptop bằng video (chỉ trong máy này, tránh lẫn camera robot trong LAN)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch human_detection gesture.launch.py
ros2 run human_detection video_publisher --ros-args -p source:=/duong/dan/video.mp4   # hoặc source:=0 cho webcam
```

## 4. Kiểm tra

```bash
ros2 topic echo /gesture
ros2 topic echo /gesture/raw
ros2 topic hz /gesture/raw                # cần khoảng ≥ 10 Hz
ros2 run rqt_image_view rqt_image_view    # chọn /gesture/debug_image

# Quỹ đạo (people_tracking.launch.py)
ros2 topic hz /depth_front                # cần ~30 Hz
ros2 topic hz /odom
ros2 topic echo /image_front/camera_info --once
ros2 topic echo /people/trajectories --once   # status phải là OK
ros2 topic echo /people/collision_risk --once # level không được là UNKNOWN khi mọi thứ đã nối
```

## Ghi chú

- QoS subscriber mặc định là **Best Effort** để khớp với camera (`qos_reliability: sensor_data`).
- Node chỉ xử lý frame mới nhất; frame cũ bị bỏ khi model chạy chậm hơn camera.
- Cần khoảng 3,2 giây hình ảnh cử chỉ mới ra kết quả đầu tiên.



ip: 1

## 5. Cấu hình quỹ đạo (depth + odom)

Tất cả nằm trong `config/trajectory_params.yaml`. `cam_x/y/z`, thông số nội camera và `accel_std` đã đo; các giá trị khác là **khởi điểm, chưa đo** (góc lắp camera, `depth_std_*`, `robot_radius`, ngưỡng nguy cơ).

| Nhóm | Tham số | Ý nghĩa |
|---|---|---|
| **Lắp camera** | `cam_x`, `cam_y`, `cam_z` | Vị trí camera so với tâm robot (`base_link`): trước, trái, cao (m). Đã đo: camera trước 0,29735 / 0 / 0,1445; camera sau −0,29735 / 0 / 0,1445 |
| | `cam_yaw_deg`, `cam_pitch_deg` | Camera quay trái / cúi xuống (độ). Tạm để 0 (không nghiêng). Sai yaw 2° thì người ở 4 m lệch ngang ~0,14 m |
| **Nguồn dữ liệu** | `odom_topic` | Mặc định `/odom`. `""` = không dùng odom (robot chạy thì vận tốc người sẽ sai) |
| | `depth_topic`, `camera_info_topic` | Tên topic từ node camera. `camera_info_topic` ghi được nhiều tên cách nhau bằng dấu cách, mặc định `/image_front/camera_info` (node camera của repo) và `/camera_info` (theo `camera_intrinsics.log`); dùng topic đầu tiên có dữ liệu. `depth_topic` cần kiểm tra lại |
| | `camera_frame_id` | Chỉ nhận `camera_info` có `frame_id` này (`camera_front_link`), để không nhầm sang camera sau. `""` = không kiểm tra |
| **Thông số nội front camera** | `intr_fx`, `intr_fy`, `intr_cx`, `intr_cy`, `intr_width`, `intr_height` | Đã điền từ `camera_intrinsics.log` (D435i serial 140122075302, 640×360). Dùng khi chưa nhận `camera_info`; nhận được thì `camera_info` được ưu tiên. `intr_fx: 0` = bắt buộc chờ `camera_info` |
| | `depth_sync_tol_sec`, `odom_max_extrap_sec` | Độ lệch thời gian tối đa khi ghép depth / odom với ảnh |
| **Đọc depth** | `body_ratio` | Điểm lấy depth cách đỉnh khung bao nhiêu phần chiều cao (0,4 = giữa thân) |
| | `depth_radius_ratio`, `depth_radius_min_px`, `depth_radius_px` | Bán kính ô lấy mẫu = tỉ lệ × bề rộng khung, kẹp trong khoảng [min, max] |
| | `depth_cluster_gap_m`, `depth_cluster_min_frac` | Khi ô có cả người và nền, lấy bề mặt gần nhất chiếm đủ tỉ lệ điểm |
| | `depth_min_m`, `depth_max_m`, `depth_std_base`, `depth_std_k` | Tầm tin cậy và độ nhiễu `std = base + k·Z²` |
| **Lọc (IMM)** | `accel_std`, `imm_ca_jerk_std`, `imm_ct_turn_std`, `imm_mode_stay_prob`, `imm_modes` | Độ "bất ngờ" của người theo từng mô hình CV / CA / CT; xác suất giữ nguyên kiểu đi |
| | `gate_chi2`, `max_rejects` | Cổng loại phép đo sai (`0` = tắt) |
| **An toàn** | `watchdog_sec` | Quá lâu không có `/people/tracks` thì báo `NO_TRACKS` |

Kiểm tra vị trí sau khi đo `cam_*`: cho người đứng ở 1, 2, 3 m thẳng phía trước và lệch trái/phải, rồi so với `rel.x`, `rel.y` trong `/people/trajectories`.
Sai lệch cố định thường do `cam_x` hoặc `cam_pitch_deg`; lệch tăng dần theo khoảng cách thường do `cam_yaw_deg` hoặc depth chưa căn đúng.

## 6a. Test tracking và dự đoán quỹ đạo với camera D435i cắm trực tiếp vào máy (không cần ROS)

Bản test dùng **camera D435i cắm vào máy tính** (không phải front camera của robot): fx, fy, cx, cy đọc từ chính camera
đang cắm. `intr_*` trong yaml là của camera robot, ở đây chỉ in ra để tham khảo. Toạ độ tính từ
camera (x phía trước, y sang trái, m); **không** dùng vị trí lắp so với robot (`cam_x`, `cam_y`, `cam_z`), nhóm này chỉ dành
cho `trajectory_node` chạy trên robot. Hai script dùng chung `tools/d435i_common.py`: mở camera giống node camera
(màu BGR8 640×360 @ 30 FPS, depth căn theo ảnh màu, đổi ra mét, bỏ 30 khung đầu), báo nếu không phải D435i hoặc không cắm USB 3.
Chạy từ `src/human_detection`, trong môi trường có ultralytics + pyrealsense2 (ví dụ conda `human_detect`).

**Tracking McByte++** (`tools/live_mcbytepp_test.py`): xem mục 6b.

**Dự đoán quỹ đạo** (`tools/live_trajectory_test.py`): cùng chuỗi với `trajectory_node` (YOLO + McByte++ → depth giữa thân → mét → IMM),
từ `config/trajectory_params.yaml` chỉ lấy tham số đọc depth và dự đoán (`accel_std`, `horizon_sec`...).

```bash
python -m human_detection.tools.live_trajectory_test                         # toạ độ tính từ camera (so thước dây)
python -m human_detection.tools.live_trajectory_test --cam-pitch 10          # nếu camera đặt cúi xuống 10 độ
python -m human_detection.tools.live_trajectory_test --log-csv di_thang.csv --report quy_dao.txt
```

- Bên phải màn hình là bản đồ nhìn từ trên xuống: vị trí đã đo, quỹ đạo dự đoán 2 s, vòng bất định 1σ, và dấu **X** = vị trí
  mà 1 s trước mô hình đã dự đoán cho lúc này (X sát chấm = dự đoán đúng). Phím `c`: đo vị trí người trong 2 s để so thước dây.
- Báo cáo: sai số dự đoán ở 0,5 / 1 / 1,5 / 2 s so với mốc "đứng yên", độ phủ 95%, tính riêng lúc người đang đi.
- Kịch bản: đứng yên ở 1,5/2/3 m (bấm `c`), đi thẳng lại gần/ra xa, đi ngang, dừng đột ngột, rẽ, hai người đi ngược chiều.
  Sau đó chọn `accel_std` bằng `eval_trajectory --data *.csv --sweep 0.3 0.5 0.7 1`.

## 6b. McByte++ (mask EdgeTAM + ReID nhận lại người ra khỏi khung) — tracker duy nhất của gói

`tracking/mcbytepp/` chuyển từ [McByte++](https://github.com/tstanczyk95/McBytePlusPlus) (Apache-2.0): ByteTrack + mask
lan truyền theo thời gian (EdgeTAM) để tách người đứng chồng nhau + bù chuyển động camera + ReID nhận lại ID cũ khi người
ra khỏi khung rồi quay lại. McByte++ gốc nạp cả video trước khi chạy mask; bản này chạy mask **từng frame** (camera trực
tiếp). Tham số ở `config/mcbytepp_person.yaml`; ReID (OSNet) ở `tracking/mcbytepp/reid.py`. Mask **cần GPU CUDA**; trên robot `mask_mode: auto`
(`gesture_params.yaml`) tự tắt mask khi không có CUDA, còn ghép khung + ReID chạy CPU.

Cài (một lần, trong conda env `human_detect` có torch CUDA; EdgeTAM đã chép ở `third_party/EdgeTAM` của repo):

```bash
conda activate human_detect
cd <repo>/third_party/EdgeTAM && SAM2_BUILD_CUDA=0 pip install --no-deps --no-build-isolation -e .
pip install "hydra-core>=1.3.2" "iopath>=0.1.10" timm
# trọng số (56 MB) -> models/edgetam.pt
curl -L -o <goi>/models/edgetam.pt https://github.com/facebookresearch/EdgeTAM/raw/main/checkpoints/edgetam.pt
```

Test với camera thật (không cần ROS), từ `src/human_detection`:

```bash
python -m human_detection.tools.live_mcbytepp_test --expected-people 2 --save-raw raw_mc.mp4 --report mcbytepp.txt
python -m human_detection.tools.live_mcbytepp_test --source 0            # webcam
python -m human_detection.tools.live_mcbytepp_test --no-mask             # như chạy trên robot không GPU
```

Báo cáo có: số lần **quay lại đúng ID**, số lần **cấp ID mới trong lúc có người vắng mặt** (người cũ quay lại mà bị ID
mới = ReID bỏ sót), các lần ReID nhận lại (độ giống), thời gian từng bước. Khác bản gốc (xem đầu `tracking/mcbytepp/tracker.py`):
`reid_include_lost` (nhận lại cả khi vắng < 1 s), `reid_border_sides: none` (camera robot thấp: người gần luôn chạm mép
ảnh, bản gốc không lấy được đặc trưng nào), ReID dùng OSNet-AIN của gói thay cho model "sports". Kết quả `cross.mp4`
(laptop RTX 3050 Ti 4 GB): 2 người = 2 ID, người quay lại nhận lại ID 1 (độ giống 0,97); khoảng 7–8 FPS, mask EdgeTAM
~115 ms/frame. Hai lần đo camera thật (2 người, 16–17/12): nhận lại đúng ID 8 và 7 lần, vắng lâu nhất 11,1 s, mỗi lần thừa 1 ID. Test logic không cần GPU: `python -m pytest test/test_mcbytepp_id.py`.

## 6. Đo và kiểm tra phần quỹ đạo, nguy cơ va chạm

```bash
# Test logic thuần (không cần ROS): từ src/human_detection
python -m pytest test -q

# Ghi quan sát thật để đo sai số: đặt log_csv_path trong config/trajectory_params.yaml, chạy một lúc, rồi
python -m human_detection.tools.eval_trajectory --data quan_sat.csv
python -m human_detection.tools.eval_trajectory --data quan_sat.csv --sweep 0.3 0.5 0.7 1.0   # thử nhiều accel_std
```

`eval_trajectory` in sai số trung bình, p90 và **độ phủ 95%** (tỉ lệ vị trí thật nằm trong 2,448σ quanh điểm dự đoán) theo từng mốc thời gian.
Độ phủ thấp hơn nhiều so với 95% nghĩa là `sigma` đang bị đánh giá thấp, và nguy cơ va chạm đang tin vào sigma đó. CSV do `trajectory_node` ghi (`log_csv_path`) là toạ độ mét trong hệ `odom`. Tài liệu kiến trúc đầy đủ, ưu nhược điểm và việc còn thiếu: [docs/KIEN_TRUC.md](docs/KIEN_TRUC.md); giải thích thuật toán và lý thuyết từng khối: [docs/KIEN_TRUC_CHI_TIET.md](docs/KIEN_TRUC_CHI_TIET.md).

## 7. Test trên robot thật: tracking + cử chỉ + quỹ đạo cùng lúc

```bash
ros2 launch camera camera.launch.py                                   # terminal 1: bản camera CÓ depth của repo này
ros2 launch human_detection people_tracking.launch.py                 # terminal 2: thêm odom_topic:=... nếu cần
python -m human_detection.tools.test_cam_gui ~/test_cam               # terminal 3: giao diện, cần màn hình (VNC)
```

Lệnh đầy đủ cho robot (ssh, VNC, source): README ở thư mục gốc, mục B.

| Tham số của `people_tracking.launch.py` | Ý nghĩa |
|---|---|
| `odom_topic:=/ten_topic` | Topic `nav_msgs/Odometry` của robot, áp dụng cho cả hai node. `none` = không dùng odom (robot **phải** đứng yên) |
| `cam_x`, `cam_y`, `cam_z`, `cam_yaw_deg`, `cam_pitch_deg` | Vị trí (m) và góc (độ) camera so với `base_link` |

Không ghi thì lấy từ `config/trajectory_params.yaml`. Giá trị ghi ở lệnh chỉ có hiệu lực lần chạy đó; đo xong thì sửa vào yaml.

**Giao diện `test_cam_gui`:** trái = camera, ID, khoảng cách, tốc độ; giữa = lệnh, xác suất, khoá người chủ; phải = bản đồ quanh robot
(vệt nhạt = 3 s vừa qua, đường = 2 s dự đoán, vòng = 1σ, `X` = chỗ mà 1 s trước đã dự đoán cho lúc này), nguy cơ, pose robot.
Chữ đỏ (`NO_ODOM`, `NO_DEPTH`...) = quỹ đạo đang mù; dòng `seen:` liệt kê các topic đúng kiểu đang có trên mạng.

**SPACE** quay một lượt, lưu vào `lan_HHMMSS/`: ngoài `raw/name/tracks.jsonl` và `video.mp4` có thêm `traj.jsonl`, `test.csv` (cả 3 phần theo từng frame),
`quan_sat.csv` (cho `eval_trajectory`), `bao_cao.txt`.

**Bài kiểm tra nhanh odom và vị trí camera:** một người đứng yên, cho robot tiến rồi quay tại chỗ. Tốc độ người phải gần 0 và vệt phải chụm lại.
Sai lúc tiến: xem dấu/đơn vị odom, đồng hồ. Sai lúc quay: xem `cam_x`, `cam_yaw_deg`, đồng hồ.

Quy trình đo đầy đủ (từ `src/human_detection`):

1. **Đo trước:** `cam_yaw_deg`, `cam_pitch_deg`, `robot_radius` (`cam_x/y/z` đã đo, kiểm tra lại nếu dời camera) trong `config/trajectory_params.yaml`. Sai các giá trị này thì mọi số đo sau đều lệch.
2. **Ghi dữ liệu:** trong `test_cam_gui`, mỗi kịch bản bấm SPACE một lượt (tự tạo thư mục riêng). Kiểm tra `status` là `OK`, `located` gần bằng `detected` (mục 4).
3. **Kịch bản nên ghi:** robot đứng yên với người đi thẳng, người rẽ, người đứng yên rồi bước đi; robot chạy hoặc quay với người đứng yên (kiểm tra bù odom: `speed` của người phải gần 0); hai người đi cắt nhau. Mỗi lượt 30–60 giây.
4. **Đánh giá:** `python -m human_detection.tools.eval_trajectory --data ~/test_cam/*/quan_sat.csv --tol 0.25 --max-gap 1.0 --sweep 0.3 0.5 0.7 1.0` (`--tol`, `--max-gap` nới ra vì robot chỉ chạy ~2,5 Hz). Độ phủ 95% ≈ 95% là tốt; thấp hơn nhiều thì tăng `accel_std` hoặc `risk_sigma_k`.
5. **Kiểm tra an toàn:** rút camera hoặc dừng `gesture_node` thì trong khoảng 1 s `collision_risk` phải là `UNKNOWN` kèm `status`, không được im lặng hoặc báo `SAFE`.

Công cụ so dự đoán với vị trí **đo được**, không phải vị trí thật; nếu `cam_*` sai thì vẫn có thể cho độ phủ đẹp. Nên đánh dấu vị trí thật trên sàn và đối chiếu bằng mắt với `/people/trajectories`.

## 8. Thay đổi gần đây

- **Test tổng hợp trên robot (29/12/2026):** `test_cam_gui` có thêm quỹ đạo; `people_tracking.launch.py` nhận `odom_topic`, `cam_*` (mục 7). `trajectory_node` nhận thêm `/camera_front/camera_info`; `/people/trajectories` có thêm `meas` (vị trí đo được, chưa lọc). Mới chạy với ROS giả lập, chưa chạy trên robot.
- **Bỏ phần điều khiển robot (23/12/2026):** xoá `/cmd_vel`, tham số `enable_cmd_vel`, `cmd_vel_topic`, bảng cử chỉ → vận tốc và `apps/robot_control.py` ở thư mục train. Gói chỉ còn xuất topic.
- **Thư mục train cũng bỏ ByteTrack (23/12/2026):** `apps/demo_camera.py` dùng chung McByte++ và `mcbytepp_person.yaml` của gói này.
- **`camera_info` (23/12/2026):** `trajectory_node` nhận cả `/image_front/camera_info` và `/camera_info`, chỉ nhận `frame_id` của camera trước.
- **Model v7 (17/12/2026):** 8 lớp (thêm `None`), ngưỡng `Halt` 0,6, các lớp khác 0,7.
- **Chỉ giữ McByte++ và IMM (23/12/2026):** đã xoá ByteTrack / BoT-SORT / Deep OC-SORT, `IdKeeper`, Kalman CV (`kalman_cv.py`, `trajectory_predictor.py`) cùng config, test và tool đi kèm. ReID chuyển từ `tracking/deep_ocsort/` sang `tracking/mcbytepp/`. Bỏ tham số `predictor` (luôn là IMM); `eval_trajectory` bỏ `--predictor`, `--image` và lấy mặc định của `IMMParams`.
- **Bỏ bản `motion/` ở thư mục `Human Detection/Human Detection/`:** bản dự đoán quỹ đạo độc lập (chưa từng commit) đã bị xoá cùng `apps/predict_motion.py`, `apps/record_trajectory.py`, `training/eval_trajectory.py` và khối cấu hình `MOTION_*`, `KF_*`, `RISK_*`, `ROBOT_RADIUS`, `PERSON_RADIUS`, `CAM_HFOV_DEG` trong `gesture/config.py`. Phần dự đoán quỹ đạo chỉ còn ở `tracking/` của gói này (bản đầy đủ hơn: bù odom, cổng Mahalanobis, góc lắp camera).
- **Báo cáo thuật toán:** [`BAO_CAO_THUAT_TOAN_TRACKING.docx`](../../../BAO_CAO_THUAT_TOAN_TRACKING.docx) ở thư mục gốc, gồm công thức, lý do chọn và hình minh họa cho từng khối (bản 05/11, còn dùng ByteTrack và Kalman CV: định vị depth, odom, Kalman, cổng Mahalanobis, nguy cơ va chạm, chọn người chủ). Các hình là mô phỏng chạy qua chính code của gói, không phải số đo thật.
- **Chưa làm:** chưa chạy hai node trên robot thật với `/odom`; chưa đo `depth_std_*`, `risk_sigma_k`, góc lắp camera, `robot_radius`; chưa có node nào dùng `/people/collision_risk` để dừng robot.

