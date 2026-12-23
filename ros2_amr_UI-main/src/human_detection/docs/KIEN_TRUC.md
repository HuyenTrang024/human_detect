# Kiến trúc gói `human_detection`: cử chỉ, tracking, dự đoán quỹ đạo, nguy cơ va chạm

> **Lưu ý (23/12/2026):** code nay chỉ còn tracking **McByte++** (`tracking/mcbytepp/`) và dự đoán quỹ đạo **IMM** (`tracking/imm_predictor.py`). Các phần nói về ByteTrack (ultralytics), `kalman_cv.py`, `trajectory_predictor.py`, `tracking_demo` bên dưới là của bản cũ.

Mô tả code **đang có trong gói này** (đây là code chính của robot): mỗi phần nhận gì, làm gì, trả gì,
mạnh yếu ở đâu, cần cải thiện gì và còn thiếu gì. Cách cài, build, chạy: [../README.md](../README.md).
Topic cho web/backend: [INTERFACE.md](INTERFACE.md).
**Muốn hiểu thuật toán/mô hình bên trong và lý thuyết của chúng** (YOLO, ByteTrack, Kalman, DD-Net, hình học camera...): đọc [KIEN_TRUC_CHI_TIET.md](KIEN_TRUC_CHI_TIET.md).

> **[ĐÃ CHẠY]** = đã chạy kiểm tra thật (ghi rõ bằng cách nào). **[CHƯA CHẠY]** = viết xong nhưng chưa kiểm tra
> trên robot/camera thật. **[CHƯA ĐO]** = hằng số khởi điểm, chưa có số liệu thật hỗ trợ.

---

## 0. Bức tranh tổng thể

```
 camera (C++)                        gesture_node                                   trajectory_node
 ───────────                         ────────────                                   ───────────────
 /image_front ──(bgr8, 640×360, ──►  YOLO + ByteTrack (chạy MỘT lần)  ──/people/tracks──►  bbox+depth→mét, odom→hệ thế giới
  30 fps, Best Effort)                 │                                                    Kalman mỗi người
                                       ├─ chọn 1 người (TargetSelector) ► crop ► MediaPipe   quỹ đạo 2 s + sigma
                                       │    ► 15 khớp ► cửa sổ 32 frame ► DD-Net             │
                                       │    ► CommandFilter ► gate theo người chủ            ├─/people/trajectories (JSON)
                                       │                                                     ├─/people/collision_risk (JSON)
                                       ├─/gesture, /gesture/name, /gesture/raw               └─/people/markers (rviz)
                                       ├─/gesture/position, /gesture/person, /gesture/debug_image
                                       ├─/people/target_id, /people/target_state
                                       └─/cmd_vel  (CHỈ khi enable_cmd_vel, mặc định TẮT)
```

- **Hai node, một lần chạy YOLO.** `gesture_node` chạy YOLO+ByteTrack đúng một lần mỗi frame; kết quả vừa dùng để chọn người nhận
  diện cử chỉ, vừa publish `/people/tracks` cho `trajectory_node`. Đây là điểm thiết kế tốt (không chạy YOLO hai lần).
- Camera chỉ publish **ảnh màu** (`/image_front`, `/image_rear`), **không có depth**. Mọi vị trí người tính từ ảnh.

```
src/human_detection/
  human_detection/
    nodes/       gesture_node, trajectory_node, record_node (thu dữ liệu cử chỉ), video_publisher (phát video thử)
    gesture/     person_crop, pose_estimate, skeleton_adapter, ddnet_model, gesture_recognizer,
                 command_filter, position_check, config
    tracking/    person_tracker (ByteTrack), target_selector, depth_locator, odom, kalman_cv,
                 trajectory_predictor, collision_risk, types
    tools/       tracking_demo (chạy trên video), eval_trajectory (đo sai số trên dữ liệu ghi)
  config/        gesture_params, trajectory_params, bytetrack_person (*.yaml)
  models/        best.pt (YOLO), ddnet_gesture.pt (= checkpoints/v3_5cls, trùng md5), pose_landmarker_lite.task
  test/          test_collision_risk, test_position_check, test_eval_trajectory, test_depth_odom
```

Mã **huấn luyện** DD-Net và YOLO nằm ngoài workspace này, trong `Human Detection/Human Detection/` (trích keypoint,
train, đánh giá). Phần `gesture/` ở đây là bản chạy thật, được đồng bộ từ đó.

---

# PHẦN A. NHẬN DIỆN CỬ CHỈ (`gesture_node`)

## A1. Luồng xử lý

| # | Module | Đầu vào | Đầu ra | Ghi chú |
|---|---|---|---|---|
| 1 | `PersonTracker` (`tracking/person_tracker.py`) | Ảnh BGR | `TrackedPerson(track_id, bbox, conf)` cho mọi người | YOLO `best.pt` + ByteTrack (ultralytics), gọi YOLO với `conf=0.1` để ByteTrack có detection yếu cho lượt ghép thứ hai |
| 2 | `TargetSelector` (`tracking/target_selector.py`) | Danh sách track, thời gian | `track_id` được xử lý cử chỉ / `NO_TARGET` / `None` | Máy trạng thái IDLE→SEARCHING→LOCKED→LOST (xem phần B) |
| 3 | `PersonCropper` (`gesture/person_crop.py`) | Box YOLO + `target_id` | `CropResult`: crop, `person_box`, `track_id`, `conf` | Chỉ nhận box `conf ≥ 0.4`; nếu có `target_id` thì chọn đúng track đó, không thì chọn theo IoU với bbox trước; nới lề 25%; EMA bbox; chịu mất 5 frame |
| 4 | `PoseEstimator` (`gesture/pose_estimate.py`) | Ảnh crop | 33 điểm `(x,y,visibility)` | MediaPipe PoseLandmarker lite, chế độ IMAGE |
| 5 | `SkeletonAdapter` (`gesture/skeleton_adapter.py`) | 33 điểm (toạ độ ảnh gốc) | 15 khớp `(15,2)` chuẩn hoá | Bố cục JHMDB; gốc = giữa hai vai; thước = dài thân ÷ 1.3 (EMA 0.3); điền khớp bị che; bỏ frame có <8 khớp thấy |
| 6 | `GestureRecognizer` (`gesture/gesture_recognizer.py`) | Ảnh + timestamp | `GestureResult(label, prob, probs, position...)` | Resample theo thời gian thật về 10 fps, cửa sổ **T=32 (3,2 s)**, EMA xác suất 0.5; đổi người thì xoá cửa sổ (không trộn khung xương hai người) |
| 7 | `DDNet` (`gesture/ddnet_model.py`) | `(B,32,15,2)` | Logit 5 lớp | Bản lite f=16, **~146 nghìn tham số** (đã đếm) |
| 8 | `PositionChecker` (`gesture/position_check.py`) | `person_box` + khớp | `OK/TOO_CLOSE/TOO_FAR/OFF_CENTER` | Làm ổn định (giữ 0.7 s), nhắc lại sau 3 s; ngưỡng **[CHƯA ĐO]** |
| 9 | `CommandFilter` (`gesture/command_filter.py`) | `label, prob, now` | Lệnh đang hiệu lực | Xem dưới |
| 10 | `gate_command` (`gesture_node.py`) | Lệnh + trạng thái selector | Lệnh cuối cùng | Chưa khoá: chỉ `Halt` đi qua (`halt_from_any`) |
| 11 | `publish_command` | Tên lệnh | `/gesture` (Int32 0–5), `/gesture/name`, `/cmd_vel` (nếu bật) | MoveForward +0.20 m/s, MoveInReverse −0.15, còn lại 0. **Left/Right chưa gắn chuyển động** (để Navigation quyết định) |

5 lớp, thứ tự cố định: `MoveForward=0, Halt=1, MoveInReverse=2, Left=3, Right=4`, thêm `None=5` (không có lệnh).
Model **không có lớp None**: `None` là do bộ lọc suy ra.

**`CommandFilter` (đã đọc code):**
- Dự đoán có `prob < conf_threshold (0.8)` được coi là `None` và vẫn **đếm** như một dự đoán `None`.
  Nhờ vậy khi người hạ tay, sau `confirm_count=3` dự đoán liên tiếp lệnh sẽ về `None`, không phải đợi hết `hold_sec`.
- Đổi lệnh cần cùng một nhãn qua ngưỡng `confirm_count=3` lần liên tiếp; riêng `Halt` chỉ cần 1 lần.
- Không thấy cử chỉ mới quá `hold_sec=3 s` thì về `None`; mất người/khung xương quá `lost_sec=1 s` thì về `None`.

## A2. Đầu vào cần có
- Ảnh màu `/image_front` (`bgr8`, QoS Best Effort khớp camera). Không cần depth.
- Người đứng đủ thấy thân trên và hai tay. Cần ~3,2 s đầu để có kết quả đầu tiên.
- Ba file model trong `models/`; PyTorch (`requirements.txt` ghim bản **CPU**; node tự chọn CUDA nếu có), ultralytics, mediapipe, `lap`/`lapx`.

## A3. Dữ liệu và kết quả huấn luyện (offline, trong `Human Detection/Human Detection/`)

| Tập | Người | Số clip | Phân bố lớp |
|---|---|---|---|
| train | S01 S03 S05 S07 S08 (RoCoG) + S11–S14 (tự quay) | 158 | MoveInReverse 43, Halt 55, Left 20, Right 23, MoveForward 17 |
| val | S02 S10 (RoCoG) + S15 | 53 | Halt 17, MoveInReverse 12, MoveForward 10, Left 7, Right 7 |
| test | S00 S04 S04b S06 S09 (RoCoG) + S16 S17 | 105 | Halt 35, MoveInReverse 26, MoveForward 18, Left 15, Right 11 |

Chia theo người, không người nào ở hai tập (đã kiểm tra). Model đang chạy là `v3_5cls`: val 0.981, **test 1.000** theo video
(0.987 theo cửa sổ), `best_epoch = 5`.

**Cách đọc con số này:** test 100% *không* có nghĩa là nhận đúng 100% ngoài thực tế.
Dữ liệu là cử chỉ được dàn dựng, rõ ràng; 77/105 clip test thuộc hai người tự quay (S16, S17);
Left/Right chỉ có 15 và 11 clip test từ 2 người; hội tụ ở epoch 5 cho thấy bài toán dễ trên dữ liệu này.
**Chưa có phép đo nào** cho: người đi lại/vẫy tay bình thường (báo nhầm lệnh), nhà máy, khoảng cách khác, nhiều người.

## A4. Ưu điểm
- Nhẹ, không cần depth; chạy CPU được. Tiền xử lý lúc train và lúc chạy dùng chung mã → ít lệch.
- Dựa trên khung xương, ít phụ thuộc màu áo/nền hơn mạng ảnh.
- Bộ lọc nhiều lớp: ngưỡng, xác nhận liên tiếp, Halt tức thì, mất người thì dừng, hạ tay thì về `None` sau 3 lần dự đoán.
- **Có khoá người chủ** (`TargetSelector`, xem phần B) để chỉ một người ra lệnh được; đổi người thì xoá cửa sổ cử chỉ.
- `/cmd_vel` **tắt mặc định** và node dừng robot (`Twist()` rỗng) khi thoát.
- Xử lý frame mới nhất, bỏ frame cũ khi model chậm (không dồn hàng đợi).

## A5. Nhược điểm / rủi ro
| # | Vấn đề | Ghi chú |
|---|---|---|
| 1 | **Không có lớp negative**: người đi lại, vẫy tay vẫn bị ép vào một trong 5 lớp, chỉ ngưỡng 0.8 + xác nhận 3 lần chặn lại | Chưa đo tỉ lệ báo nhầm lệnh trên giờ |
| 2 | **Mặc định `enable_target_lock` không nhất quán**: `gesture_node.py` khai báo mặc định `True`, còn `config/gesture_params.yaml` đặt `false` | Chạy bằng launch + yaml thì TẮT (ai cũng ra lệnh được); `ros2 run` không nạp yaml thì BẬT. Dễ gây hiểu nhầm |
| 3 | `lock_gesture` mặc định là `Right`, trùng với một lớp lệnh | Làm `Right` để khoá người chủ thì cũng là lệnh `Right` (hiện chưa gắn chuyển động nên chưa xung đột) |
| 4 | Ứng viên đầu tiên là người có **bbox to nhất** (coi là gần nhất) | Người đứng gần nhưng không phải chủ có thể chiếm lượt 5 s (`candidate_dwell_sec`); vật to bị nhận nhầm là người cũng có thể chiếm |
| 5 | Mất người chủ: lệnh cũ còn hiệu lực thêm khoảng 1–1,5 s (`miss_tolerance_sec` 0,3 s + `lost_sec` 1 s) rồi mới về `None` | Với `enable_cmd_vel` bật, robot chạy thêm khoảng đó sau khi chủ mất (ước từ code, chưa đo) |
| 6 | Bản torch ghim trong `requirements.txt` là CPU: FPS xử lý có thể thấp (chưa đo), cửa sổ 32 frame @10fps cần đủ frame | Nếu <10 fps, resample nội suy nhiều; ByteTrack `track_buffer` cũng tính theo frame đã xử lý |
| 7 | Dữ liệu ít và một môi trường; Left/Right ít | Khái quát kém khi đổi đồng phục, ánh sáng, khoảng cách, góc camera |
| 8 | MediaPipe lite: tay xa/bị che/ngược sáng thì khung xương hỏng | Cổ tay là khớp quan trọng nhất cho cử chỉ tay |
| 9 | YOLO 1 lớp, hay nhận nhầm ghế/vật to thành người | Crop sai thì mọi bước sau sai |
| 10 | Độ trễ: cửa sổ 3,2 s + xác nhận 3 lần | Chậm khi đổi lệnh (trừ Halt) |

## A6. Cải thiện và cách làm
| Ưu tiên | Việc | Cách làm |
|---|---|---|
| **Cao** | Đo tỉ lệ báo nhầm lệnh | Quay 20–30 phút người đi lại/vẫy tay/làm việc bình thường, chạy `gesture_node` (không bật `enable_cmd_vel`), đếm số lần `/gesture` ≠ 5 trên giờ. Quan trọng hơn accuracy |
| **Cao** | Thêm lớp `None`/negative | Dữ liệu từ bước trên (30–50% mẫu), thêm vào CUỐI `CLASS_NAMES` và `GESTURE_IDS`, train lại; báo backend (bảng số hiệu cố định) |
| **Cao** | Thống nhất mặc định khoá người chủ | Đặt mặc định trong code giống yaml, hoặc ngược lại; ghi vào README |
| **Cao** | Quyết định `lock_gesture` | Dùng cử chỉ riêng (không trùng lớp lệnh), hoặc xác thực bằng thẻ (AprilTag) nếu đồng phục giống nhau |
| Trung bình | Dữ liệu nhà máy + finetune | Dùng `record_node` quay đúng đồng phục/ánh sáng/khoảng cách; chia theo người; finetune từ `v3_5cls` |
| Trung bình | Tăng FPS | Đo FPS thật (`ros2 topic hz /gesture/raw`); thử GPU hoặc ONNX/TensorRT cho YOLO |
| Thấp | Pose tốt hơn | MediaPipe `full` hoặc RTMPose/MoveNet, so sánh trên cùng tập test |

---

# PHẦN B. TRACKING VÀ NGƯỜI CHỦ

## B1. Thành phần

**`PersonTracker`** (`tracking/person_tracker.py`): `model.track(persist=True, tracker=bytetrack_person.yaml, conf=0.1)`; trả
`TrackedPerson` cho track đã xác nhận (có `id`). `reset()` xoá bộ nhớ ID. Tham số ByteTrack (`config/bytetrack_person.yaml`):

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `track_high_thresh` / `new_track_thresh` | 0.4 / 0.4 | Lượt ghép 1, và ngưỡng để tạo track mới (bằng `YOLO_CONF` của nhánh cử chỉ) |
| `track_low_thresh` | 0.1 | Lượt ghép 2: giữ người bị che một phần |
| `track_buffer` | 20 | Giữ ID tối đa bấy nhiêu frame **đã xử lý** (không phải frame camera) |
| `match_thresh` | 0.8 | Ngưỡng ghép IoU |

**`TargetSelector`** (`tracking/target_selector.py`, Python thuần, có tham số trong `gesture_params.yaml`):

```
IDLE ──có người──► SEARCHING ──ứng viên làm lock_gesture (đã qua CommandFilter)──► LOCKED
                    ▲  │ ứng viên: người bbox to nhất; ≥2 người thì cứ candidate_dwell_sec (5 s) đổi người
                    │                                                                  │ chủ mất > miss_tolerance_sec (0.3 s)
                    └──── hết lost_grace_sec (1.5 s) ◄──────────── LOST ◄───────────────┘
                                   LOST: nếu có track MỚI (id lớn hơn mọi id trước lúc mất) gần chỗ cũ ► coi là cùng người, kế thừa khoá
```

- Chỉ track `conf ≥ min_conf (0.4)` mới được xét.
- Nối lại sau khi ByteTrack đổi ID: track mới phải lệch ngang ≤ 1.5× bề rộng bbox cũ và tỉ lệ chiều cao trong [1/1.6, 1.6].

## B2. Đầu vào / đầu ra
- Vào: ảnh BGR liên tiếp **của cùng một luồng** (ByteTrack có trạng thái giữa các frame).
- Ra: `/people/tracks` (`Detection2DArray`, `det.id` = track_id, luôn publish kể cả rỗng), `/people/target_id`, `/people/target_state`.

## B3. Ưu điểm
- Một lần YOLO cho cả cử chỉ lẫn tracking; tracking nhiều người (không chỉ người chủ).
- Khoá người chủ + nối lại sau khi đổi ID bằng vị trí/kích thước: xử lý được tình huống ByteTrack đổi ID.
- `TargetSelector` là Python thuần, tách khỏi ROS → test được dễ.
- Có `tools/tracking_demo.py` chạy trên video và báo số ID/thời gian sống từng ID (video 1 người mà ra nhiều ID = tracking bị đứt).

## B4. Nhược điểm
- **Không có ReID/ngoại hình**: hai người đi chéo/che nhau lâu thì có thể đổi ID; nối lại chỉ dựa vị trí + kích thước (heuristic).
  Với đồng phục giống nhau, ReID ngoại hình cũng không cứu được.
- Nối lại chỉ khi track mới có `id` lớn hơn mọi id đã thấy: đúng với ByteTrack (id tăng dần) nhưng sẽ hỏng nếu tracker bị `reset` giữa chừng.
- Khoá người chủ bằng cử chỉ (không xác thực): ai làm đúng `lock_gesture` trước thì thành chủ.
- Ứng viên chọn theo bbox to nhất, luân phiên mỗi 5 s: người xa phải chờ lượt (đã có `candidate_dwell_sec`, nhưng vẫn là độ trễ).
- Chưa đo ID switch của ByteTrack với video thật nhiều người trong tài liệu này. **[CHƯA CHẠY]** ở phạm vi tôi kiểm tra.
- Thiếu `lapx`/`lap` thì ultralytics tự cài lúc chạy (cần mạng).

## B5. Cải thiện
1. Quay video 2–3 người đi chéo nhau, chạy `tracking_demo`, đếm ID switch → có số liệu thật.
2. Chỉnh `track_buffer` theo FPS xử lý thật (`ros2 topic hz /people/tracks`).
3. Xác thực người chủ bằng **AprilTag** trên áo/mũ (đồng phục giống nhau làm ReID ngoại hình kém); ReID chỉ làm phụ.
4. YOLO đa lớp (person + vật hay bị nhầm) để giảm track giả.

---

# PHẦN C. DỰ ĐOÁN QUỸ ĐẠO VÀ NGUY CƠ VA CHẠM (`trajectory_node`)

## C1. Luồng xử lý

| # | Module | Đầu vào | Đầu ra | Cách làm |
|---|---|---|---|---|
| 1 | `DepthLocator.locate` (`tracking/depth_locator.py`) | `TrackedPerson` (bbox) + ảnh depth đã căn theo ảnh màu + `CameraInfo` | `Observation(x, y, std)` hệ `base_link` | Trung vị depth quanh điểm giữa thân → chiếu ngược pinhole → xoay/tịnh tiến theo vị trí lắp camera (`cam_*`). **x = phía trước, y = bên trái** (mét). `std = 0.05 + 0.01·Z²` |
| 1b | `OdomBuffer.pose_at` + `Pose2D.base_to_world` (`tracking/odom.py`) | `/odom`, stamp ảnh | `Observation` hệ **odom** | Nội suy pose robot đúng stamp ảnh rồi đổi hệ, để Kalman không lẫn chuyển động robot |
| 2 | `TrajectoryPredictor` (`tracking/trajectory_predictor.py`) | Mọi quan sát của frame | `PersonTrajectory`: vị trí, vận tốc, **các điểm tương lai (t, x, y, sigma)** | Mỗi `track_id` một Kalman vận tốc không đổi (`kalman_cv.py`); nhiễu gia tốc `accel_std`; `horizon_sec=2`, `step_sec=0.25`, `min_hits=5`; **ngoại suy qua frame mất người** (`coasting`) tới `lost_sec=1 s` |
| 3 | `trajectory_node` | `/people/tracks`, `/depth_front`, `/image_front/camera_info`, `/odom`, `/people/target_id` | `/people/trajectories` (JSON, hệ odom + `rel` so với robot), `/people/markers` | Luôn tính bằng mét. `odom_topic: ""` = không odom (hệ thế giới = base_link) |
| 4 | `collision_risk.assess_all` | Quỹ đạo đã đổi về hệ robot (`trajectory_to_base`), `robot_vx` từ odom | `/people/collision_risk` (JSON) | Robot = hình tròn đi thẳng +x; mỗi người: `d_eff(t) = khoảng cách − sigma_k·σ(t)`, nội suy mịn 0.05 s giữa các điểm dự đoán |

Mức nguy cơ: `DANGER` nếu `d_eff < robot_radius + person_radius` (0.70 m); `WARN` nếu thêm `risk_warn_margin` (1.30 m); còn lại `SAFE`. **[CHƯA ĐO]**

### Đầu vào cần có
- `/people/tracks` từ `gesture_node` (cần `enable_tracking: true`). Timestamp dùng `header.stamp` của ảnh.
- Node camera bật `front_enable_depth: true` → `/depth_front` (16UC1 mm, căn theo ảnh màu, cùng stamp) + `/image_front/camera_info`.
- `/odom` (`nav_msgs/Odometry`) cùng đồng hồ với camera (`use_sensor_time: false`).
- Vị trí/góc lắp camera `cam_*` **đã đo**; `robot_radius` theo robot thật.

### Kiểm chứng đã làm
- **[ĐÃ CHẠY]** 20 test logic (`test/`): đi thẳng vào robot → `DANGER`; đứng yên xa → `SAFE`; đi ra xa → `SAFE`; robot chạy vào người đứng yên → `DANGER`;
  người chạy nhanh lướt qua giữa hai điểm dự đoán vẫn bị bắt; công cụ `eval_trajectory` ghép đúng cặp và không ghép qua chỗ đứt track.
- **[ĐÃ CHẠY]** Pipeline thật (YOLO+ByteTrack+MediaPipe+DD-Net trên CPU, model trong `models/`) trên ảnh người thật: `position_check` cho ra
  `TOO_FAR/TOO_CLOSE` kèm số đo hợp lý.
- **[CHƯA CHẠY]** `trajectory_node`/`gesture_node` như node ROS (môi trường kiểm tra không có `rclpy`); toạ độ mét với camera thật; ByteTrack với nhiều người thật.

## C2. Phát hiện khi kiểm tra (đã xử lý)
Với `accel_std = 1.0` mặc định, `sigma` của dự đoán ở mốc 2 s là **2.03 m** (tăng theo ~t²; ở 1 s chỉ 0.53 m). Nếu trừ `sigma_k = 1.0` thì
người **đứng yên cách 2.5 m bị báo `DANGER` dù robot đứng yên** (báo động giả). Mặc định `risk_sigma_k` được đặt **0.5**
(đứng yên 2.0 m = `WARN`, ≥ 2.5 m = `SAFE`; đi thẳng vào robot từ 3.5 m vẫn `DANGER`) và có test hồi quy. Giá trị đúng phải chọn bằng
dữ liệu thật qua `eval_trajectory` (độ phủ 95%).

## C3. Ưu điểm
- Nhiều người cùng lúc, mỗi người một Kalman; xuất **độ bất định** (`sigma` theo thời gian), không chỉ một điểm.
- Ngoại suy qua vài frame mất người (`coasting`) thay vì bỏ ngay.
- **Dùng depth thật** của RealSense: không cần giả định mặt đất phẳng/chiều cao người, không cần thấy chân.
- **Bù chuyển động robot bằng odometry**: Kalman chạy trong hệ odom nên vận tốc là của người thật.
- Python thuần (tracking/), test được không cần ROS; có `tracking_demo` (trên video, có mốc "đứng yên" để so) và `eval_trajectory` (trên dữ liệu ghi).
- Timestamp theo ảnh (`header.stamp`), không theo thời gian xử lý.

## C4. Nhược điểm
- **Vận tốc không đổi**: người rẽ gấp/dừng đột ngột/tăng tốc → dự đoán sai ở lần đầu. Mức bất định bù một phần.
- **Depth**: tầm tin cậy ~0.3–8 m, sai số tăng theo Z²; kính/đồ đen/ánh nắng làm thủng depth (frame đó mất quan sát người). Điểm đo là **bề mặt thân** nên lệch ~0.1 m so với tâm người.
- **Vị trí lắp camera `cam_*` [CHƯA ĐO]**: sai yaw 2° → người ở 4 m lệch ngang 0.14 m.
- Nguy cơ va chạm coi robot **chạy thẳng** với vận tốc odom hiện tại trong 2 s tới (không tính robot đang quay).
- Odom trôi theo thời gian; không sao với dự đoán 2 s nhưng toạ độ odom không phải toạ độ bản đồ (`map`).
- Robot là **vòng tròn quanh base_link**, không phải hình dạng thật.
- Chạy ở tốc độ xử lý của `gesture_node` (nếu thấp thì Kalman cập nhật thưa, vận tốc nhiễu hơn; chưa đo FPS thật).
- Không mô hình hoá tương tác giữa người, lối đi hay vật cản tĩnh. Chỉ phát hiện **người**.
- **Chưa có node nào dùng `/people/collision_risk` để dừng/giảm tốc robot.** Hiện chỉ là cảnh báo.
- Phụ thuộc ByteTrack: đổi ID → track mới → mất lịch sử vận tốc (cần `min_hits=5` mới xuất quỹ đạo).

## C5. Cải thiện và cách làm
| Ưu tiên | Việc | Cách làm |
|---|---|---|
| **Cao** | Đo vị trí lắp camera | Đo `cam_x, cam_y, cam_z`, góc cúi, góc quay; đặt người ở 1, 2, 3 m (và lệch trái/phải), so với `rel.x, rel.y` trong `/people/trajectories` |
| **Cao** | Đo robot | Đặt `robot_radius` theo kích thước thật |
| **Cao** | Chỉnh `accel_std`, `risk_sigma_k` bằng dữ liệu | `log_csv_path` ghi quan sát → `python -m human_detection.tools.eval_trajectory --data ... --sweep ...`; chọn `accel_std` sao cho **độ phủ 95% ≈ 90–95%** |
| **Cao** | Dùng nguy cơ để dừng robot | Thêm node/khoá an toàn: `DANGER` → dừng, `WARN` → giảm tốc, ưu tiên cao hơn `/cmd_vel` từ cử chỉ. **Cần cân nhắc an toàn và đồng ý của nhóm Navigation trước khi làm** |
| Trung bình | Toạ độ bản đồ | Đặt `odom_topic` tới nguồn pose trong hệ `map` (hoặc dùng TF `map→base_link`) nếu cần vị trí trên bản đồ |
| Thấp | Cải thiện khi đổi hướng | Chỉ khi `eval_trajectory` chứng minh Kalman chưa đủ: thêm hướng thân (hướng vai) làm đặc trưng, mô hình nhỏ; phải **thắng Kalman** trên ADE/FDE |

---

# PHẦN D. ĐANG THIẾU GÌ

## D1. Dữ liệu / đo đạc
| Thiếu | Ảnh hưởng |
|---|---|
| Dữ liệu cử chỉ trong môi trường nhà máy (đồng phục, ánh sáng, khoảng cách) | Chưa biết độ chính xác thực tế |
| Dữ liệu negative (hành vi bình thường) | Không đo/giảm được báo nhầm lệnh |
| Đo vị trí lắp camera (`cam_*`), sai số depth và kích thước robot | Toạ độ mét và nguy cơ va chạm chưa đáng tin |
| Dữ liệu quỹ đạo nhiều người (đi chéo, rẽ, dừng gấp) | Không chỉnh được `accel_std`, `risk_sigma_k` |
| Số đo FPS/độ trễ toàn hệ thống trên robot | Chưa biết có kịp thời gian thực |

## D2. An toàn
| Thiếu | Ghi chú |
|---|---|
| Nối `/people/collision_risk` vào điều khiển | Hiện chỉ cảnh báo |
| Xác thực người ra lệnh (thẻ/ReID) | Khoá hiện chỉ dựa vào cử chỉ `lock_gesture` |
| Phát hiện vật cản (LiDAR/depth) | Chỉ phát hiện người |
| Dừng khẩn cấp độc lập camera | Phải có nút dừng vật lý, không thay bằng cử chỉ |

## D3. Kiểm thử / tích hợp
| Thiếu | Ghi chú |
|---|---|
| Test cho `TargetSelector`, `CommandFilter`, `TrajectoryPredictor` | Các lớp này là Python thuần, test được ngay; hiện chỉ có test cho phần mới (`test/`) |
| Chạy thật hai node trên robot với rviz (`/people/markers`) | Chưa kiểm tra |
| Nhất quán cấu hình mặc định | Xem A5 mục 2 |

---

# PHẦN E. THAM SỐ QUAN TRỌNG

| Tham số | Nơi | Mặc định | Đã đo? |
|---|---|---|---|
| `conf_threshold`, `confirm_count`, `hold_sec`, `lost_sec` | `gesture_params.yaml` | 0.8, 3, 3.0, 1.0 | Chưa |
| `enable_cmd_vel` | `gesture_params.yaml` | false | — |
| `enable_target_lock`, `lock_gesture`, `candidate_dwell_sec`, `lost_grace_sec` | `gesture_params.yaml` | **false (yaml) / true (code)**, Right, 5.0, 1.5 | Chưa |
| `track_high_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh` | `bytetrack_person.yaml` | 0.4, 0.4, 20, 0.8 | Chưa |
| `cam_x`, `cam_y`, `cam_z`, `cam_yaw_deg`, `cam_pitch_deg` | `trajectory_params.yaml` | 0, 0, 0.5, 0, 0 | **Chưa, phải đo** |
| `depth_std_base`, `depth_std_k`, `odom_topic` | `trajectory_params.yaml` | 0.05, 0.01, /odom | Chưa |
| `horizon_sec`, `min_hits`, `lost_sec`, `accel_std` | `trajectory_params.yaml` | 2.0, 5, 1.0, 1.0 | Chưa (dùng `eval_trajectory`) |
| `robot_radius`, `person_radius`, `risk_sigma_k`, `risk_warn_margin` | `trajectory_params.yaml` | 0.40, 0.30, 0.5, 0.60 | **Chưa, phải đo robot** |
| `POS_*` | `gesture/config.py` | xem file | Chưa |

---

# PHẦN F. LỆNH THƯỜNG DÙNG

```bash
# Chạy (trong venv, đã source ROS + install)
ros2 launch camera camera.launch.py
ros2 launch human_detection people_tracking.launch.py      # gesture_node + trajectory_node

# Xem kết quả
ros2 topic echo /gesture/name
ros2 topic echo /gesture/position
ros2 topic echo /people/trajectories
ros2 topic echo /people/collision_risk

# Không cần ROS (từ src/human_detection)
python -m pytest test -q
python -m human_detection.tools.tracking_demo --video v.mp4 --out preview.mp4
python -m human_detection.tools.eval_trajectory --data quan_sat.csv --sweep 0.3 0.6 1.0 2.0
```
