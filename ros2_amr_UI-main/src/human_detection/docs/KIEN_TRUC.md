# Kiến trúc gói `human_detection`: cử chỉ, tracking, dự đoán quỹ đạo, nguy cơ va chạm

> Cập nhật 23/12/2026 theo code hiện tại: tracking **McByte++**, dự đoán quỹ đạo **IMM**, model cử chỉ `v7_khong_rocog` (8 lớp).

Mô tả code **đang có trong gói này** (đây là code chính của robot): mỗi phần nhận gì, làm gì, trả gì,
mạnh yếu ở đâu, cần cải thiện gì và còn thiếu gì. Cách cài, build, chạy: [../README.md](../README.md).
Topic cho web/backend: [INTERFACE.md](INTERFACE.md).
**Muốn hiểu thuật toán/mô hình bên trong và lý thuyết của chúng** (YOLO, McByte++, IMM, DD-Net, hình học camera...): đọc [KIEN_TRUC_CHI_TIET.md](KIEN_TRUC_CHI_TIET.md).

> **[ĐÃ CHẠY]** = đã chạy kiểm tra thật (ghi rõ bằng cách nào). **[CHƯA CHẠY]** = viết xong nhưng chưa kiểm tra
> trên robot/camera thật. **[CHƯA ĐO]** = hằng số khởi điểm, chưa có số liệu thật hỗ trợ.

---

## 0. Bức tranh tổng thể

```
 camera (C++)                        gesture_node (1 luồng xử lý)                    trajectory_node
 ───────────                         ────────────────────────────                    ───────────────
 /image_front ──(bgr8, 640×360, ──►  YOLO + McByte++ (chạy MỘT lần)  ──/people/tracks──►  bbox+depth→mét, odom→hệ thế giới
  30 fps, Best Effort)                 │                                                    IMM (CV/CA/CT) mỗi người
 /depth_front, camera_info ────────────┼──────────────────────────────────────────────►     quỹ đạo 2 s + sigma
 /odom (từ robot) ─────────────────────┼──────────────────────────────────────────────►     │
                                       ├─ chọn 1 người (TargetSelector) ► crop ► MediaPipe   ├─/people/trajectories (JSON)
                                       │    ► 15 khớp ► cửa sổ 32 frame ► DD-Net             ├─/people/collision_risk (JSON)
                                       │    ► CommandFilter ► gate theo người chủ            └─/people/markers (rviz)
                                       ├─/gesture, /gesture/name, /gesture/raw
                                       ├─/gesture/position, /gesture/person, /gesture/debug_image
                                       └─/people/target_id, /people/target_state, /perception/status
```

- **Chỉ xuất topic, không điều khiển robot.** Motion planning nhận các topic này và quyết định robot đi thế nào: [INTERFACE.md](INTERFACE.md) mục 7.
- **Bốn phần, hai node.** Tìm người, tracking và cử chỉ chạy nối tiếp trong **một luồng** của `gesture_node`; quỹ đạo và nguy cơ va chạm chạy riêng
  trong `trajectory_node`. YOLO chỉ chạy một lần mỗi frame.
- **Mắt xích nối các phần là `track_id`:** McByte++ gán ID → `TargetSelector` chọn ID được nhận lệnh → `trajectory_node` giữ một IMM cho mỗi ID.
- **Khớp thời gian:** `/people/tracks` mang `stamp` của ảnh gốc, nên `trajectory_node` lấy đúng ảnh depth và đúng pose robot lúc chụp dù tracking tới trễ.
- **Tốc độ phụ thuộc nhau:** `/people/tracks` chỉ được gửi sau khi xử lý xong cử chỉ, nên cử chỉ/mask chậm thì quỹ đạo cập nhật thưa theo.
- **Khi một node chết:** mất `gesture_node` thì mất cả detect, tracking, cử chỉ, và sau `watchdog_sec` (1 s) `trajectory_node` báo `NO_TRACKS`/`UNKNOWN`.
  Mất `trajectory_node` thì cử chỉ và tracking vẫn chạy.
- Gói `camera` publish ảnh màu trước/sau, depth và `camera_info` của **camera trước**. **`/odom` phải do robot cung cấp**, repo này không có node nào publish nó.

```
src/human_detection/
  human_detection/
    nodes/       gesture_node, trajectory_node, record_node (thu dữ liệu cử chỉ), video_publisher (phát video thử)
    gesture/     person_crop, pose_estimate, skeleton_adapter, ddnet_model, gesture_recognizer,
                 command_filter, position_check, hand_activity (ai đang giơ tay), config
    tracking/    person_tracker (YOLO + McByte++), target_selector, depth_locator, odom,
                 imm_predictor (quỹ đạo), collision_risk, types
      mcbytepp/  tracker, kalman_filter (khung trong ảnh), gmc (bù camera), mask_stream (EdgeTAM), reid + osnet_ain
    tools/       live_mcbytepp_test, live_trajectory_test (camera cắm máy), eval_trajectory, d435i_common
  config/        gesture_params, trajectory_params, mcbytepp_person (*.yaml)
  models/        best.pt (YOLO), ddnet_gesture.pt (= checkpoints/v7_khong_rocog), pose_landmarker_lite.task,
                 osnet_ain_x1_0_msmt17.pth (ReID), edgetam.pt (mask, cần GPU)
  test/          8 file, 64 test logic (không cần ROS)
```

Mã **huấn luyện** DD-Net và YOLO nằm ngoài workspace này, trong `Human Detection/Human Detection/` (trích keypoint,
train, đánh giá). Phần `gesture/` ở đây là bản chạy thật. `apps/demo_camera.py`
bên đó dùng lại McByte++ của gói này (code và `mcbytepp_person.yaml`), không có tracker riêng.

---

# PHẦN A. NHẬN DIỆN CỬ CHỈ (`gesture_node`)

## A1. Luồng xử lý

| # | Module | Đầu vào | Đầu ra | Ghi chú |
|---|---|---|---|---|
| 1 | `McBytePPPersonTracker` (`tracking/person_tracker.py`) | Ảnh BGR | `TrackedPerson(track_id, bbox, conf)` cho mọi người | YOLO `best.pt` + McByte++, gọi YOLO với `conf=0.1` để có detection yếu cho lượt ghép thứ hai |
| 2 | `TargetSelector` (`tracking/target_selector.py`) | Danh sách track, thời gian | `track_id` được xử lý cử chỉ / `NO_TARGET` / `None` | Máy trạng thái IDLE→SEARCHING→LOCKED→LOST (xem phần B) |
| 3 | `PersonCropper` (`gesture/person_crop.py`) | Box YOLO + `target_id` | `CropResult`: crop, `person_box`, `track_id`, `conf` | Chỉ nhận box `conf ≥ 0.4`; nếu có `target_id` thì chọn đúng track đó, không thì chọn theo IoU với bbox trước; nới lề 25%; EMA bbox; chịu mất 5 frame |
| 4 | `PoseEstimator` (`gesture/pose_estimate.py`) | Ảnh crop | 33 điểm `(x,y,visibility)` | MediaPipe PoseLandmarker lite, chế độ IMAGE |
| 5 | `SkeletonAdapter` (`gesture/skeleton_adapter.py`) | 33 điểm (toạ độ ảnh gốc) | 15 khớp `(15,2)` chuẩn hoá | Bố cục JHMDB; gốc = giữa hai vai; thước = dài thân ÷ 1.3 (EMA 0.3); điền khớp bị che; bỏ frame có <8 khớp thấy |
| 6 | `GestureRecognizer` (`gesture/gesture_recognizer.py`) | Ảnh + timestamp | `GestureResult(label, prob, probs, position...)` | Resample theo thời gian thật về 10 fps, cửa sổ **T=32 (3,2 s)**, EMA xác suất 0.5; đổi người thì xoá cửa sổ (không trộn khung xương hai người) |
| 7 | `DDNet` (`gesture/ddnet_model.py`) | `(B,32,15,2)` | Logit 8 lớp | Bản lite f=16, **146.088 tham số** (đã đếm) |
| 8 | `PositionChecker` (`gesture/position_check.py`) | `person_box` + khớp | `OK/TOO_CLOSE/TOO_FAR/OFF_CENTER` | Làm ổn định (giữ 0.7 s), nhắc lại sau 3 s; ngưỡng **[CHƯA ĐO]** |
| 9 | `CommandFilter` (`gesture/command_filter.py`) | `label, prob, now` | Lệnh đang hiệu lực | Xem dưới |
| 10 | `gate_command` (`gesture_node.py`) | Lệnh + trạng thái selector | Lệnh cuối cùng | Chưa khoá: chỉ `Halt` đi qua (`halt_from_any`). `Start` được gửi ở frame khoá, `End` gửi một lần rồi nhả khoá |
| 11 | `publish_command` | Tên lệnh | `/gesture` (Int32 0–7), `/gesture/name` | Chỉ xuất lệnh; chuyển động do motion planning quyết định |

8 lớp, thứ tự trong model: `MoveForward, Halt, MoveInReverse, Left, Right, Start, End, None`. **Số trên `/gesture` khác chỉ số lớp:**
`0–4` như trên, `None=5`, `Start=6`, `End=7` (`GESTURE_IDS`). `None` nay vừa là một lớp của model (đứng yên, thả tay), vừa là kết quả của bộ lọc khi không đủ tin cậy.

**`CommandFilter` (đã đọc code):**
- Dự đoán có `prob` dưới ngưỡng (`conf_threshold` 0.7; riêng `Halt` là `halt_conf_threshold` 0.6) được coi là `None` và vẫn **đếm** như một dự đoán `None`.
  Nhờ vậy khi người hạ tay, sau `confirm_count=3` dự đoán liên tiếp lệnh sẽ về `None`, không phải đợi hết `hold_sec`.
- Đổi lệnh cần cùng một nhãn qua ngưỡng `confirm_count=3` lần liên tiếp; riêng `Halt` chỉ cần 1 lần.
- Không thấy cử chỉ mới quá `hold_sec=3 s` thì về `None`; mất người/khung xương quá `lost_sec=1 s` thì về `None`.

## A2. Đầu vào cần có
- Ảnh màu `/image_front` (`bgr8`, QoS Best Effort khớp camera). Không cần depth.
- Người đứng đủ thấy thân trên và hai tay. Cần ~3,2 s đầu để có kết quả đầu tiên.
- Các file model trong `models/`; PyTorch (`requirements.txt` ghim bản **CPU**; node tự chọn CUDA nếu có), ultralytics, mediapipe, `lap`, `scipy`.

## A3. Dữ liệu và kết quả huấn luyện (offline, trong `Human Detection/Human Detection/`)

Model đang chạy: **`v7_khong_rocog`** (17/12/2026), chỉ dùng video quay bằng camera robot, bỏ hết clip RoCoG; chọn ở epoch 88.

| Tập | File chia | Số clip | Kết quả v7 |
|---|---|---|---|
| train | `robot8_train` | 179 | – |
| val | `robot8_val` | 80 | 100% |
| test | `robot8_test` (S16, S17) | 123 | **99,2%, macro-F1 99,0%** |
| test có người đứng xa | `all8_test` (thêm RoCoG) | 151 | 96,7%, macro-F1 95,9% |

Clip train theo lớp: MoveForward 15, Halt 34, MoveInReverse 21, Left 20, Right 23, Start 22, End 25, None 15. Chia theo người.

**Cách đọc con số này:** 99,2% *không* có nghĩa là nhận đúng 99,2% ngoài thực tế. Test chỉ có 2 người (S16, S17), cử chỉ dàn dựng, khoảng cách ~2 m.
Người đứng xa (~10 m) kém hơn: `MoveInReverse` bị nhầm `Start` 4 clip. **Chưa đo:** báo nhầm lệnh khi người đi lại/vẫy tay bình thường, nhà máy, người lạ.
Chi tiết: `checkpoints/v7_khong_rocog/GHI_CHU.md`.

## A4. Ưu điểm
- Nhẹ, không cần depth; chạy CPU được. Tiền xử lý lúc train và lúc chạy dùng chung mã → ít lệch.
- Dựa trên khung xương, ít phụ thuộc màu áo/nền hơn mạng ảnh.
- Bộ lọc nhiều lớp: ngưỡng, xác nhận liên tiếp, Halt tức thì, mất người thì dừng, hạ tay thì về `None` sau 3 lần dự đoán.
- **Có khoá người chủ** (`TargetSelector`, xem phần B) để chỉ một người ra lệnh được; đổi người thì xoá cửa sổ cử chỉ.
- Không có ai trong khung quá `idle_after_sec` (2 s) thì chỉ xử lý `idle_hz` (3) frame/giây cho nhẹ.
- Xử lý frame mới nhất, bỏ frame cũ khi model chậm (không dồn hàng đợi).

## A5. Nhược điểm / rủi ro
| # | Vấn đề | Ghi chú |
|---|---|---|
| 1 | Lớp `None` còn ít dữ liệu (15 clip train, chủ yếu đứng thả tay): người đi lại, vẫy tay, cầm đồ vẫn có thể bị ép vào một lớp lệnh | Chưa đo tỉ lệ báo nhầm lệnh trên giờ |
| 2 | **Người chưa khoá vẫn dừng được robot** (`halt_from_any: true`) | Cố ý, vì dừng nhầm an toàn hơn bỏ lỡ; nhưng người ngoài có thể làm robot dừng |
| 3 | Khoá bằng `Start` không xác thực danh tính | Ai làm `Start` trước thì thành người chủ |
| 4 | Có ≥ 2 người mà không ai được thấy đang giơ tay thì ứng viên là người có bbox to nhất, đổi lần lượt mỗi 5 s | Bình thường node quét xem ai đang giơ tay (`hand_activity.py`) nên ít khi phải chờ lượt |
| 5 | Mất người chủ: lệnh cũ còn trên `/gesture` thêm khoảng 1–1,5 s (`miss_tolerance_sec` 0,3 s + `lost_sec` 1 s) rồi mới về `None` | Bên nhận cần tính tới khoảng trễ này; có thể xem `/people/target_state` (ước từ code, chưa đo) |
| 6 | Bản torch ghim trong `requirements.txt` là CPU: FPS xử lý có thể thấp (chưa đo), cửa sổ 32 frame @10fps cần đủ frame | Nếu <10 fps, resample nội suy nhiều; `track_buffer`, `reid_new_max_len` của McByte++ cũng tính theo frame đã xử lý |
| 7 | Dữ liệu ít (179 clip train) và một môi trường | Khái quát kém khi đổi đồng phục, ánh sáng, khoảng cách, góc camera |
| 8 | MediaPipe lite: tay xa/bị che/ngược sáng thì khung xương hỏng | Cổ tay là khớp quan trọng nhất cho cử chỉ tay |
| 9 | YOLO 1 lớp, hay nhận nhầm ghế/vật to thành người | Crop sai thì mọi bước sau sai |
| 10 | Độ trễ: cửa sổ 3,2 s + xác nhận 3 lần | Chậm khi đổi lệnh (trừ Halt) |

## A6. Cải thiện và cách làm
| Ưu tiên | Việc | Cách làm |
|---|---|---|
| **Cao** | Đo tỉ lệ báo nhầm lệnh | Quay 20–30 phút người đi lại/vẫy tay/làm việc bình thường, chạy `gesture_node`, đếm số lần `/gesture` ≠ 5 trên giờ. Quan trọng hơn accuracy |
| **Cao** | Thêm dữ liệu cho lớp `None` | Dữ liệu từ bước trên (đi lại, vẫy tay, cầm đồ), gộp vào lớp `None` đã có rồi train lại |
| **Cao** | Thử v7 với camera robot thật, 2–5 m, người ngoài S11–S17 | Ghi lại lệnh nhầm và khoảng cách bắt đầu kém |
| Trung bình | Xác thực người chủ | Thẻ AprilTag nếu cần chắc chắn đúng người |
| Trung bình | Dữ liệu nhà máy + finetune | Dùng `record_node` quay đúng đồng phục/ánh sáng/khoảng cách; chia theo người; finetune từ `v7_khong_rocog` |
| Trung bình | Tăng FPS | Đo FPS thật (`ros2 topic hz /gesture/raw`); thử GPU hoặc ONNX/TensorRT cho YOLO |
| Thấp | Pose tốt hơn | MediaPipe `full` hoặc RTMPose/MoveNet, so sánh trên cùng tập test |

---

# PHẦN B. TRACKING VÀ NGƯỜI CHỦ

## B1. Thành phần

**`McBytePPPersonTracker`** (`tracking/person_tracker.py`, tạo bằng `make_person_tracker`): YOLO → McByte++ (`tracking/mcbytepp/`). Đây là tracker **duy nhất** của gói.
McByte++ phát triển từ cách ghép hai lượt của ByteTrack, thêm ba thứ:

| Phần | Làm gì | Khi nào chạy |
|---|---|---|
| Mask EdgeTAM | Tách hai người đứng chồng nhau khi ghép khung bị mơ hồ | `mask_mode: auto` = chỉ khi có CUDA; không có GPU thì tự tắt |
| CMC (ORB) | Bù chuyển động camera | `cmc_auto`: chỉ khi `/odom` cho thấy robot đang chạy |
| ReID (OSNet-AIN) | Nhớ ngoại hình, trả lại **ID cũ** cho người ra khỏi khung rồi quay lại | Luôn bật, chạy được CPU |

Tham số chính (`config/mcbytepp_person.yaml`):

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `track_thresh` / `low_thresh` | 0.6 / 0.1 | Lượt ghép 1 dùng khung > 0.6; lượt 2 dùng khung 0.1–0.6 (người bị che) |
| `new_track_margin` | 0.1 | Chỉ khung > 0.7 mới tạo track mới |
| `track_buffer` | 30 | Giữ track mất dấu tối đa 30 frame **đã xử lý**; sau đó người được cất vào bộ nhớ ReID |
| `reid_sim_thresh` | 0.80 | Giống từ mức này trở lên mới trả ID cũ |
| `reid_new_max_len` | 20 | Người mới xuất hiện chờ tối đa 20 frame để so ReID |
| `output_provisional` | false | Đang chờ ReID thì chưa publish người đó |
| `bank_size` / `bank_max_age` | 0 / 0 | Nhớ không giới hạn số người và thời gian (mất khi khởi động lại node) |

**`TargetSelector`** (`tracking/target_selector.py`, Python thuần, tham số trong `gesture_params.yaml`):

```
IDLE ──có người──► SEARCHING ──ứng viên làm Start──► LOCKED ──làm End──► SEARCHING
                    ▲  ứng viên: người đang giơ tay;      ▲ │ chủ mất > miss_tolerance_sec (0.3 s)
                    │  không ai giơ tay thì người to nhất  │ ▼
                    └──── hết lost_grace_sec (10 s) ◄──── LOST ── McByte++ trả lại đúng ID cũ ──► LOCKED
```

- Chỉ track `conf ≥ min_conf (0.4)` mới được xét. Khoá **mặc định BẬT** (`enable_target_lock: true`).
- `trust_tracker_ids: auto`: có ReID thì chỉ tin ID của McByte++, không đoán theo vị trí. Luật đoán vị trí (`reassoc_*`) chỉ dùng khi tắt ReID.

## B2. Đầu vào / đầu ra
- Vào: ảnh BGR liên tiếp **của cùng một luồng** (tracker có trạng thái giữa các frame).
- Ra: `/people/tracks` (`Detection2DArray`, `det.id` = track_id, luôn publish kể cả rỗng), `/people/target_id`, `/people/target_state`.

## B3. Ưu điểm và số đo
- Một lần YOLO cho cả cử chỉ lẫn tracking; theo dõi mọi người, không chỉ người chủ.
- **Nhận lại người quay lại.** Hai lần đo với D435i cắm laptop, có mask, mỗi lần 2 người:

| Báo cáo | Quay lại đúng ID | Vắng lâu nhất mà vẫn đúng | ID thừa | Tốc độ |
|---|---|---|---|---|
| `mcbytepp.txt` | 8 lần | 11,1 s | 1 (3 ID cho 2 người) | 7,2 FPS |
| `mcbytepp_v2.txt` | 7 lần | 6,1 s | 1 (3 ID cho 2 người) | 9,9 FPS |

  Thời gian mỗi frame (RTX 3050 Ti): YOLO ~11 ms, mask 63–98 ms, ReID + ghép 5–8 ms. Mask là phần nặng nhất.
- `TargetSelector` và phần ghép là Python thuần, có test (`test_mcbytepp_id.py`, `test_commander_link.py`).

## B4. Nhược điểm
- **ReID vẫn bỏ sót:** cả hai lần đo đều có một lần cấp ID mới cho người cũ. Dễ sai khi người chỉ lộ một phần thân, đổi hướng, đổi ánh sáng, thay áo.
- **Mặc giống nhau** (đồng phục) có thể bị nhận nhầm ID của nhau; chưa đo trường hợp này.
- **Người mới có ID trễ** tối đa 20 frame đã xử lý (khoảng 2 s ở 8–10 FPS), trong lúc đó không có trong `/people/tracks`, tức là **quỹ đạo và nguy cơ va chạm chưa thấy họ**.
- Không GPU thì không có mask: hai người chồng nhau dễ đổi ID hơn. **[CHƯA ĐO]** tốc độ và độ ổn định ID trên máy của robot.
- Người chủ vắng quá 10 s thì mất quyền điều khiển, dù quay lại vẫn đúng ID cũ.

## B5. Cải thiện
1. Đo trên robot: cho một người ra khỏi khung 5, 15, 30 giây rồi quay lại; ghi số lần sai ID.
2. Nếu hay bị cấp ID mới thì hạ `reid_sim_thresh` (đánh đổi: dễ nhầm hai người hơn). Đo bằng `live_mcbytepp_test --expected-people N`.
3. Chỉnh `track_buffer`, `reid_new_max_len` theo FPS thật (`ros2 topic hz /people/tracks`).
4. Xác thực người chủ bằng **AprilTag** nếu mọi người mặc đồng phục giống nhau.

---

# PHẦN C. DỰ ĐOÁN QUỸ ĐẠO VÀ NGUY CƠ VA CHẠM (`trajectory_node`)

## C1. Luồng xử lý

| # | Module | Đầu vào | Đầu ra | Cách làm |
|---|---|---|---|---|
| 1 | `DepthLocator.locate` (`tracking/depth_locator.py`) | `TrackedPerson` (bbox) + ảnh depth đã căn theo ảnh màu + `CameraInfo` | `Observation(x, y, std)` hệ `base_link` | Trung vị depth quanh điểm giữa thân → chiếu ngược pinhole → xoay/tịnh tiến theo vị trí lắp camera (`cam_*`). **x = phía trước, y = bên trái** (mét). `std = 0.05 + 0.01·Z²` |
| 1b | `OdomBuffer.pose_at` + `Pose2D.base_to_world` (`tracking/odom.py`) | `/odom`, stamp ảnh | `Observation` hệ **odom** | Nội suy pose robot đúng stamp ảnh rồi đổi hệ, để bộ lọc không lẫn chuyển động robot |
| 2 | `IMMTrajectoryPredictor` (`tracking/imm_predictor.py`) | Mọi quan sát của frame | `PersonTrajectory`: vị trí, vận tốc, **các điểm tương lai (t, x, y, sigma)**, xác suất từng mô hình | Mỗi `track_id` một IMM gồm 3 EKF chạy song song: **CV** (đi đều), **CA** (tăng/giảm tốc), **CT** (rẽ); `horizon_sec=2`, `step_sec=0.25`, `min_hits=5`; **ngoại suy qua frame mất người** (`coasting`) tới `lost_sec=1 s` |
| 3 | `trajectory_node` | `/people/tracks`, `/depth_front`, `/image_front/camera_info`, `/odom`, `/people/target_id` | `/people/trajectories` (JSON, hệ odom + `rel` so với robot), `/people/markers` | Luôn tính bằng mét. `odom_topic: ""` = không odom (hệ thế giới = base_link) |
| 4 | `collision_risk.assess_all` | Quỹ đạo đã đổi về hệ robot (`trajectory_to_base`), `robot_vx` từ odom | `/people/collision_risk` (JSON) | Robot = hình tròn đi thẳng +x; mỗi người: `d_eff(t) = khoảng cách − sigma_k·σ(t)`, nội suy mịn 0.05 s giữa các điểm dự đoán |

Mức nguy cơ: `DANGER` nếu `d_eff < robot_radius + person_radius` (0.70 m); `WARN` nếu thêm `risk_warn_margin` (1.30 m); còn lại `SAFE`; `UNKNOWN` + `status` khi thiếu dữ liệu (**không phải an toàn**). **[CHƯA ĐO]**

### Đầu vào cần có
- `/people/tracks` từ `gesture_node` (cần `enable_tracking: true`). Timestamp dùng `header.stamp` của ảnh.
- Node camera bật `front_enable_depth: true` → `/depth_front` (16UC1 mm, căn theo ảnh màu, cùng stamp) + `/image_front/camera_info`. Node nhận cả `/camera_info` (lấy topic đầu tiên có dữ liệu),
  chỉ nhận `frame_id` = `camera_front_link`; chưa có thì dùng `intr_*` của camera robot trong yaml.
- `/odom` (`nav_msgs/Odometry`) cùng đồng hồ với camera (`use_sensor_time: false`).
- Vị trí lắp camera `cam_x/y/z` (đã đo 12/2026: 0,29735 / 0 / 0,1445 m); góc `cam_yaw/pitch_deg` tạm để 0; `robot_radius` theo robot thật.

### Kiểm chứng đã làm
- **[ĐÃ CHẠY]** 64 test logic (`test/`): nguy cơ va chạm, depth + odom, độ bền với dữ liệu xấu, giữ ID của McByte++, khoá người chủ, chọn `camera_info`, công cụ đo sai số.
- **[ĐÃ CHẠY]** `eval_trajectory` trên `quy_dao.csv` (5.355 quan sát, D435i cắm laptop, camera đứng yên): sai số trung bình 0,12 m sau 1 s, **0,23 m sau 2 s**; độ phủ 95% là 97–100%.
- **[ĐÃ CHẠY]** McByte++ + cử chỉ v7 trên video `cross.mp4` (CPU không mask, GPU có mask).
- **[CHƯA CHẠY]** Hai node trên robot thật với `/odom` thật; toạ độ mét so với vị trí thật trên sàn khi robot chạy.

## C2. Mức nguy cơ với tham số hiện tại
Tính bằng code với `accel_std = 0.3`, `risk_sigma_k = 0.5`; người đi thẳng vào tâm robot:

| Tình huống | `DANGER` từ | `WARN` từ | `SAFE` từ |
|---|---|---|---|
| Người đứng yên, robot đứng yên | ≤ 1,0 m | 1,25–1,5 m | ≥ 1,75 m |
| Người đi tới 0,5 m/s | ≤ 2,0 m | 2,25–2,75 m | ≥ 3,0 m |
| Người đi tới 1 m/s | ≤ 3,0 m | 3,25–3,75 m | ≥ 4,0 m |
| Robot tiến 0,2 m/s, người đứng yên | ≤ 1,5 m | 1,75–2,0 m | ≥ 2,25 m |

(Thử theo bước 0,25 m; khoảng cách tính từ tâm robot.) So với bản Kalman cũ (`accel_std = 1.0`), σ ở mốc 2 s giảm từ ~2,0 m xuống ~0,9 m nên ít báo động giả hơn,
nhưng cũng **báo muộn hơn**: người đi tới 1 m/s từ 3,5 m trước là `DANGER`, nay là `WARN`. Cần thử thật trước khi dùng để dừng robot.

## C3. Ưu điểm
- Nhiều người cùng lúc, mỗi người một IMM; xuất **độ bất định** (`sigma` theo thời gian), không chỉ một điểm.
- Ngoại suy qua vài frame mất người (`coasting`) thay vì bỏ ngay.
- **Dùng depth thật** của RealSense: không cần giả định mặt đất phẳng/chiều cao người, không cần thấy chân.
- **Bù chuyển động robot bằng odometry**: IMM chạy trong hệ odom nên vận tốc là của người thật.
- Python thuần (tracking/), test được không cần ROS; có `live_trajectory_test` (D435i cắm máy, so với mốc "đứng yên") và `eval_trajectory` (trên dữ liệu ghi).
- Timestamp theo ảnh (`header.stamp`), không theo thời gian xử lý.

## C4. Nhược điểm
- **Đổi hướng/dừng đột ngột** vẫn sai ở những frame đầu: IMM cần vài phép đo mới chuyển sang mô hình phù hợp. Trên `quy_dao.csv` IMM chỉ hơn Kalman CV chút ít (sai số 2 s: 0,229 so với 0,235 m).
- **Depth**: tầm tin cậy ~0.3–8 m, sai số tăng theo Z²; kính/đồ đen/ánh nắng làm thủng depth (frame đó mất quan sát người). Điểm đo là **bề mặt thân** nên lệch ~0.1 m so với tâm người.
- **Góc lắp camera [CHƯA ĐO]** (tạm để 0): sai yaw 2° → người ở 4 m lệch ngang 0.14 m.
- Nguy cơ va chạm coi robot **chạy thẳng** với vận tốc odom hiện tại trong 2 s tới (không tính robot đang quay).
- Odom trôi theo thời gian; không sao với dự đoán 2 s nhưng toạ độ odom không phải toạ độ bản đồ (`map`).
- Robot là **vòng tròn quanh base_link**, không phải hình dạng thật.
- Chạy ở tốc độ xử lý của `gesture_node` (nếu thấp thì IMM cập nhật thưa, vận tốc nhiễu hơn; chưa đo FPS thật).
- Không mô hình hoá tương tác giữa người, lối đi hay vật cản tĩnh. Chỉ phát hiện **người**.
- **Chưa có node nào dùng `/people/collision_risk` để dừng/giảm tốc robot.** Hiện chỉ là cảnh báo.
- Phụ thuộc McByte++: đổi ID, hoặc vắng quá `lost_sec` (1 s) dù giữ đúng ID → track mới → mất lịch sử vận tốc (cần `min_hits=5` mới xuất quỹ đạo).

## C5. Cải thiện và cách làm
| Ưu tiên | Việc | Cách làm |
|---|---|---|
| **Cao** | Đo vị trí lắp camera | `cam_x/y/z` đã đo; còn góc cúi, góc quay. Đặt người ở 1, 2, 3 m (và lệch trái/phải), so với `rel.x, rel.y` trong `/people/trajectories` |
| **Cao** | Đo robot | Đặt `robot_radius` theo kích thước thật |
| **Cao** | Chỉnh `accel_std`, `risk_sigma_k` bằng dữ liệu | `log_csv_path` ghi quan sát → `python -m human_detection.tools.eval_trajectory --data ... --sweep ...`; chọn `accel_std` sao cho **độ phủ 95% ≈ 90–95%** |
| **Cao** | Dùng nguy cơ để dừng robot | **Việc của bên motion planning:** `DANGER`/`UNKNOWN` → dừng, `WARN` → giảm tốc (gợi ý, cần thống nhất) |
| Trung bình | Toạ độ bản đồ | Đặt `odom_topic` tới nguồn pose trong hệ `map` (hoặc dùng TF `map→base_link`) nếu cần vị trí trên bản đồ |
| Thấp | Cải thiện khi đổi hướng | Chỉ khi `eval_trajectory` chứng minh IMM chưa đủ: thêm hướng thân (hướng vai) làm đặc trưng, mô hình nhỏ; phải **thắng IMM** trên ADE/FDE |

---

# PHẦN D. ĐANG THIẾU GÌ

## D1. Dữ liệu / đo đạc
| Thiếu | Ảnh hưởng |
|---|---|
| Dữ liệu cử chỉ trong môi trường nhà máy (đồng phục, ánh sáng, khoảng cách) | Chưa biết độ chính xác thực tế |
| Thêm dữ liệu cho lớp `None` (đi lại, vẫy tay, cầm đồ) | Không đo/giảm được báo nhầm lệnh |
| Đo góc lắp camera, sai số depth và kích thước robot | Toạ độ mét và nguy cơ va chạm chưa đáng tin |
| Dữ liệu quỹ đạo nhiều người (đi chéo, rẽ, dừng gấp) | Không chỉnh được `accel_std`, `risk_sigma_k` |
| Số đo FPS/độ trễ toàn hệ thống trên robot | Chưa biết có kịp thời gian thực |

## D2. An toàn
| Thiếu | Ghi chú |
|---|---|
| Nối `/people/collision_risk` vào điều khiển | Hiện chỉ cảnh báo |
| Xác thực người ra lệnh (thẻ) | Ai làm `Start` trước thì thành người chủ; ReID chỉ giữ đúng người đã khoá |
| Dùng `UNKNOWN` | Bên điều khiển phải coi `UNKNOWN` là "mù" và giảm tốc/dừng |
| Phát hiện vật cản (LiDAR/depth) | Chỉ phát hiện người |
| Dừng khẩn cấp độc lập camera | Phải có nút dừng vật lý, không thay bằng cử chỉ |

## D3. Kiểm thử / tích hợp
| Thiếu | Ghi chú |
|---|---|
| Test riêng cho `CommandFilter` | Các phần khác đã có test |
| Chạy thật hai node trên robot với rviz (`/people/markers`) | Chưa kiểm tra |
| Nguồn `/odom` | Repo không có node publish; cần xác nhận tên topic và đồng hồ trên robot |

---

# PHẦN E. THAM SỐ QUAN TRỌNG

| Tham số | Nơi | Mặc định | Đã đo? |
|---|---|---|---|
| `conf_threshold`, `halt_conf_threshold`, `confirm_count`, `hold_sec`, `lost_sec` | `gesture_params.yaml` | 0.7, 0.6, 3, 3.0, 1.0 | Hai ngưỡng: đã thử với camera (17/12) |
| `enable_target_lock`, `lock_gesture`, `unlock_gesture`, `candidate_dwell_sec`, `lost_grace_sec` | `gesture_params.yaml` | true, Start, End, 5.0, 10.0 | Chưa |
| `track_thresh`, `track_buffer`, `reid_sim_thresh`, `reid_new_max_len` | `mcbytepp_person.yaml` | 0.6, 30, 0.80, 20 | `reid_sim_thresh`: đo trên `cross.mp4` |
| `cam_x`, `cam_y`, `cam_z` / `cam_yaw_deg`, `cam_pitch_deg` | `trajectory_params.yaml` | 0.29735, 0, 0.1445 / 0, 0 | Vị trí: đã đo. **Góc: chưa** |
| `depth_std_base`, `depth_std_k`, `odom_topic` | `trajectory_params.yaml` | 0.05, 0.01, /odom | Chưa |
| `horizon_sec`, `min_hits`, `lost_sec`, `accel_std`, `imm_*` | `trajectory_params.yaml` | 2.0, 5, 1.0, 0.3, xem file | `accel_std`: đo trên `quy_dao.csv` (camera đứng yên) |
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
ros2 topic echo /perception/status        # fps, thời gian từng bước, trạng thái khoá

# Không cần ROS (từ src/human_detection)
python -m pytest test -q
python -m human_detection.tools.live_mcbytepp_test --source 0        # tracking với webcam
python -m human_detection.tools.live_trajectory_test                 # tracking + quỹ đạo, cần D435i
python -m human_detection.tools.eval_trajectory --data quan_sat.csv --sweep 0.2 0.3 0.5 1.0
```
