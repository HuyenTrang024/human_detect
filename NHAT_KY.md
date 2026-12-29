# Nhật ký dự án: Human Detection trên ROS 2

## Mục tiêu

**Nhận diện cử chỉ (gesture) của người trước camera trước để điều khiển robot AMR**, chạy trong ROS 2.

- Ban đầu có 7 cử chỉ (bộ dữ liệu RoCoG-v2): Advance, Attention, Rally, MoveForward, Halt, FollowMe, MoveInReverse.
  Từ 2026-10-23 model còn 5 lớp: MoveForward, Halt, MoveInReverse, Left, Right (mục 21, 29).
  **Từ 2026-12-17 model có 8 lớp:** thêm Start, End, None; chỉ train bằng video camera robot (`v7_khong_rocog`, mục 32–39 của ngày 17/12).
- Package `camera` (C++, có sẵn) đọc 2 camera Intel RealSense và publish ảnh lên `/image_front` và `/image_rear`.
- Package `human_detection` (Python, mới viết) subscribe `/image_front`, nhận diện cử chỉ, rồi publish lệnh.
- **Mở rộng (2026-10-19):** theo dõi mọi người (ban đầu bằng ByteTrack, **nay là McByte++**), chỉ nghe lệnh của "người chủ" đã khoá (ban đầu bằng `FollowMe`, **nay là `Start`, nhả bằng `End`**),
  và dự đoán quỹ đạo từng người (`trajectory_node`) để sau này robot dừng/đổi hướng tránh người. **Chưa làm phần né người.**
- **Mở rộng (2026-11-05):** thêm đánh giá nguy cơ va chạm `SAFE/WARN/DANGER` từ quỹ đạo dự đoán (`/people/collision_risk`), kiểm tra vị trí đứng
  (`/gesture/position`), công cụ đo sai số quỹ đạo và test (mục 32–38 của ngày 05/11). **Mới chỉ cảnh báo, chưa có gì dùng nó để dừng robot.**
- **Hiện tại (2026-12-23):** tracking chỉ còn **McByte++**, dự đoán quỹ đạo chỉ còn **IMM** (mục 40–46).

```
Camera ─► camera node ─► /image_front ─► gesture_node ───────────────────────────────────────────► /gesture      (lệnh đã lọc)
          (C++)          (bgr8 640x360,  YOLO best.pt → MediaPipe Pose → 15 khớp → 32 frame @10FPS   /gesture/raw  (JSON xác suất)
                          30 FPS)        → DD-Net ddnet_gesture.pt → CommandFilter                   /gesture/person (khung người)
                                                                                                     /gesture/debug_image

   gesture_node cũng chạy McByte++ (cùng một lần YOLO) rồi publish thêm:
        /people/tracks (mọi người, id) ─► trajectory_node (IMM) ─► /people/trajectories (JSON), /people/markers
        /depth_front, /image_front/camera_info (camera), /odom (robot) ─► trajectory_node
        /people/target_id, /people/target_state  (người chủ đã khoá)  ─► trajectory_node gắn is_commander
        trajectory_node ─► /people/collision_risk  (SAFE | WARN | DANGER | UNKNOWN = thiếu dữ liệu)
        gesture_node    ─► /gesture/position       (OK | TOO_CLOSE | TOO_FAR | OFF_CENTER | NONE)
```

## Cấu trúc thư mục

```
human_detect/
├── Human Detection/                       ← phần train model (copy từ ~/Downloads/Human Detection, 2,8 GB)
│   ├── Human Detection/                   code train/thử nghiệm (đã chia lại thành package, xem mục 25)
│   │   ├── gesture/                       thư viện lõi: config, skeleton_adapter, pose_estimate, person_crop, ddnet_model, gesture_recognizer
│   │   ├── training/                      rocog_labels, extract_keypoints, gesture_dataset, train_ddnet, evaluate_ddnet, finetune_human, merge_dataset
│   │   ├── apps/                          camera_source, demo_camera, detect_person, test_inference
│   │   ├── data/                          keypoints/, keypoints_v2/, keypoints_v3/ (không đưa lên git)
│   │   └── checkpoints/v7_khong_rocog/best.pt  ← DD-Net 8 lớp đang dùng (robot8_test 99,2%, 123 clip); scratch_f16, v2_5cls, v3_5cls, v4_7cls là bản cũ
│   ├── weights/pose_landmarker_{lite,full}.task   MediaPipe Pose
│   ├── Dataset/                           person_*, Merged_Human_Dataset, real_ground (video RoCoG + robot)
│   │   └── Dataset_Used/                  316 video của v3_5cls (train 158, val 53, test 105), xếp đúng cấu trúc code đọc (mục 31)
│   └── runs/detect/runs/detect/robot_person_detect/weights/best.pt   ← YOLO tìm người
├── ros2_amr_UI-main/                      ← ROS 2 WORKSPACE (chạy colcon build ở đây)
│   └── src/
│       ├── camera/                        package C++ có sẵn
│       └── human_detection/               package Python mới viết
│           ├── human_detection/
│           │   ├── nodes/                 các node ROS (từ mục 26)
│           │   │   ├── gesture_node.py    ← NODE CHÍNH: tìm người + McByte++ + cử chỉ + khoá người chủ
│           │   │   ├── trajectory_node.py ← NODE: dự đoán quỹ đạo từng người (nhận /people/tracks)
│           │   │   ├── record_node.py     thu dataset cử chỉ từ camera robot
│           │   │   └── video_publisher.py công cụ test: phát video/webcam lên /image_front
│           │   ├── gesture/               pipeline copy từ code gốc (sửa import cho package) + command_filter.py, position_check.py, hand_activity.py
│           │   ├── tracking/              Python thuần, không import ROS: person_tracker (YOLO + McByte++), mcbytepp/ (ghép, mask, ReID),
│           │   │                          target_selector (khoá người chủ), depth_locator, odom, imm_predictor (quỹ đạo),
│           │   │                          collision_risk (nguy cơ va chạm), types
│           │   ├── utils/image_utils.py   chuyển sensor_msgs/Image <-> numpy
│           │   └── tools/                 live_mcbytepp_test, live_trajectory_test (camera cắm máy), eval_trajectory (đo sai số), KHÔNG cần ROS
│           ├── config/gesture_params.yaml, mcbytepp_person.yaml, trajectory_params.yaml
│           ├── launch/gesture.launch.py, people_tracking.launch.py
│           ├── test/                  8 file, 64 test (không cần ROS)
│           ├── models/best.pt, ddnet_gesture.pt, pose_landmarker_lite.task, osnet_ain_x1_0_msmt17.pth, edgetam.pt
│           ├── scripts/setup_venv.sh      ← tạo venv để chạy trên robot
│           ├── docs/INTERFACE.md          topic và bảng số hiệu /gesture cho web/backend
│           ├── docs/KIEN_TRUC.md          kiến trúc, đầu vào/ra, ưu nhược điểm, việc còn thiếu (mục 36)
│           └── requirements.txt, setup.py, setup.cfg, package.xml, resource/, README.md
│       (ngoài ra có README.md ở gốc workspace `ros2_amr_UI-main/`)
├── install_ros2_jazzy.sh                  script cài ROS 2 + thư viện
├── BAO_CAO_HUAN_LUYEN.md                  báo cáo huấn luyện
├── KET_QUA_HUAN_LUYEN.md                  kết quả YOLO, MediaPipe, DD-Net + đầu vào/đầu ra từng khối
├── DATASET_ROBOT.md                       mô tả dataset (robot + RoCoG), chia tập theo người
└── NHAT_KY.md                             file này
```

## Đã làm

### 2026-10-16

1. **Phân tích code ban đầu**
   - `Human Detection` chỉ có model, dataset và kết quả train. Chưa có code inference, chưa có node ROS.
   - Model `best.pt` có 1 class `{0: 'Person'}`, train YOLOv5n với imgsz=640.
     Epoch 55: Precision 0.84, Recall 0.72, mAP50 0.81, mAP50-95 0.47.
   - Package `camera` publish `sensor_msgs/Image` dạng bgr8, 640x360, 30 FPS, QoS **Best Effort** (`SensorDataQoS`).
   - `camera/lib/libunilidar_sdk2.a` là thư viện LiDAR Unitree, không được dùng, có lẽ bị copy nhầm vào.

2. **Viết package `human_detection`**
   - Subscribe `/image_front` với QoS Best Effort cho khớp với camera. Dùng Reliable thì sẽ không nhận được ảnh.
   - Không dùng cv_bridge mà tự chuyển Image ↔ numpy, để tránh xung đột phiên bản numpy.
   - Chạy YOLO trên thread riêng và chỉ xử lý frame mới nhất, để không bị trễ dồn khi model chậm.
   - Publish `vision_msgs/Detection2DArray` lên `/image_front/detections`, và ảnh đã vẽ khung lên `/image_front/detections_image`.
   - Tham số: `conf_threshold=0.5`, `iou_threshold=0.45`, `imgsz=640`, `device=""` (tự chọn), `publish_annotated=true`.
   - Ban đầu node đọc cả `/image_front` và `/image_rear`. Sau đó đổi sang **chỉ `/image_front`**.
     Muốn thêm camera sau thì thêm `"/image_rear"` vào `image_topics` trong file yaml.

3. **Cài môi trường trên laptop** (Ubuntu 24.04, chạy `install_ros2_jazzy.sh`)
   - Đã cài ROS 2 **Jazzy**: `ros-jazzy-ros-base`, `ros-dev-tools`, `vision-msgs`, `rqt-image-view`, `librealsense2`.
   - Đã cài `ultralytics` 8.4.178 và torch bản CPU. numpy giữ ở 1.26.4: **không được lên numpy 2**, vì ROS cài từ apt được build với numpy 1.x.
   - Đã thêm `source /opt/ros/jazzy/setup.bash` vào `~/.bashrc`.
   - Đã kiểm tra: `ros2` chạy được, pub/sub test OK, `import rclpy, vision_msgs, ultralytics` OK.

### 2026-10-16 (chiều): chuyển sang nhận diện cử chỉ

4. **Nhận code gesture mới** từ `~/Downloads/Human Detection` và copy (rsync) vào `Human Detection/`.
   Bản cũ là tập con của bản mới, nên không mất gì; YOLO `best.pt` giống hệt bản cũ.
   - Pipeline: YOLO tìm người → crop + làm mượt bbox → MediaPipe Pose (33 điểm) → 15 khớp chuẩn hoá
     → cửa sổ T=32 frame @ 10 FPS → DD-Net (16 filters) → 7 cử chỉ → CommandFilter.
   - DD-Net `checkpoints/scratch_f16/best.pt`: test accuracy 95%, macro F1 0.95.
5. **Cài thêm `mediapipe` 1.1.1** bằng pip (`--user --break-system-packages "numpy<2"`), numpy vẫn ở 1.26.4.
   Chạy thử `demo_camera.py` trên video Halt: ra **Halt 93%**.
6. **Đưa pipeline vào package ROS**:
   - Copy `config, ddnet_model, person_crop, pose_estimate, skeleton_adapter, gesture_recognizer` vào
     `human_detection/gesture/`, đổi sang import tương đối. `GestureRecognizer` thêm tham số `pose_model_path`,
     thuộc tính `last_crop` và hàm `close()`.
   - `command_filter.py`: tách `CommandFilter` và `GESTURE_TO_MOTION` ra từ `robot_control.py`.
   - `gesture_node.py`: subscribe `/image_front` (Best Effort), dùng thread riêng và chỉ lấy frame mới nhất,
     dùng `header.stamp` làm thời gian. Publish `/gesture`, `/gesture/raw` (JSON), `/gesture/debug_image`,
     và `/cmd_vel` khi bật `enable_cmd_vel` (mặc định TẮT).
   - `video_publisher.py`: phát video/webcam lên `/image_front` (giữ tỉ lệ, thêm viền đen) để test không cần RealSense.
   - Copy model vào `models/`: `ddnet_gesture.pt`, `pose_landmarker_lite.task`.
7. **`colcon build` cả workspace thành công** (cả `camera` lẫn `human_detection`).
8. **Test end-to-end qua ROS** (video tập test, người S00):
   Halt → lệnh **Halt** (100% frame), MoveForward → **MoveForward** (100%),
   Attention → phần lớn Attention, thỉnh thoảng nhầm Rally. Node xử lý được khoảng 10 FPS trên CPU.
9. **Gộp còn 1 node**: xoá `human_detection_node`, vì `gesture_node` đã chạy YOLO bên trong, chạy 2 node sẽ phải chạy YOLO 2 lần.
   - Hai hàm chuyển ảnh chuyển sang `image_utils.py`.
   - `gesture_node` publish thêm `/gesture/person` (`vision_msgs/Detection2DArray`), là khung người đang theo dõi lấy
     từ YOLO bên trong pipeline. `score` là độ tin cậy YOLO (`CropResult` có thêm trường `conf`).
   - Đã build sạch lại và test với video Halt: ra lệnh Halt, `/gesture/person` có bbox đúng.
10. **Chuẩn bị môi trường ảo (venv) để chạy trên robot** (robot dùng ROS 2 **Jazzy**, **không có GPU** → torch CPU).
    - Lý do: hiện thư viện được cài bằng `pip --user --break-system-packages` vào Python hệ thống. Trên robot, cách này có thể
      làm hỏng các gói ROS từ apt (ví dụ khi numpy bị nâng lên 2.x), mà robot còn đang chạy nhiều node khác. Docker thì quá nặng cho một node Python.
    - `requirements.txt`: ghim phiên bản đã test là torch 2.14.1+cpu, torchvision 0.29.1+cpu, ultralytics 8.4.178,
      mediapipe 1.1.1, opencv(-contrib)-python 4.11.0.86, `numpy<2`.
    - `setup_venv.sh [đường_dẫn]` (mặc định `~/gesture_venv`):
      1. cài `python3-venv` và `ros-jazzy-vision-msgs` nếu thiếu (cần sudo);
      2. tạo venv với `--system-site-packages` (để dùng numpy 1.26 của apt và yaml mà ROS cần), thêm `COLCON_IGNORE`;
      3. thêm `PYTHONNOUSERSITE=1` vào `activate` để venv không đọc thư viện trong `~/.local`;
      4. `pip install -r requirements.txt`, rồi kiểm tra import và numpy < 2.
    - `setup.cfg` thêm `[build_scripts] executable = /usr/bin/env python3`. Đã kiểm tra: khi build **không** có `--symlink-install`,
      dòng đầu của file `install/.../gesture_node` là `#!/usr/bin/env python3`, nên node chạy bằng python của venv đang kích hoạt.
      Khi build **có** `--symlink-install`, dòng này vẫn là `#!/usr/bin/python3`; muốn dùng venv thì build bằng
      `python3 -m colcon build` khi đang kích hoạt venv. **Chưa test.**
    - **Đang chờ:** máy thiếu `python3-venv` (cần sudo), nên bạn cần tự chạy `setup_venv.sh`.
11. **Đã tạo venv `~/gesture_venv` trên laptop và test thành công.**
    - `setup_venv.sh` chạy xong: đã cài `python3-venv`. torch, ultralytics, cv2, mediapipe nằm trong venv; numpy 1.26.4 lấy từ apt.
    - Build bằng `python3 -m colcon build --symlink-install` khi đang kích hoạt venv. Dòng đầu file chạy node là `#!/usr/bin/env python3`
      (với setuptools mới trong venv thì `--symlink-install` cũng nhận `[build_scripts]`).
    - Kiểm tra tiến trình node đang chạy: torch và cv2 nạp từ `~/gesture_venv`, **không có file nào từ `~/.local`**, có `PYTHONNOUSERSITE=1`.
      (`exe` hiện là `/usr/bin/python3.12`; bình thường, vì python của venv là symlink tới python hệ thống.)
    - Test video MoveInReverse (S00): lệnh **MoveInReverse** (229 lần dự đoán), nhưng có 79 lần nhầm sang MoveForward, nên lệnh
      nhảy qua lại giữa hai cử chỉ. Đây là lỗi nhầm của model (hai cử chỉ có động tác tay giống nhau, ngược chiều), không phải lỗi venv.
      Clip ngắn chỉ 3–4 giây và phát lặp lại, nên mỗi lần quay về đầu clip cũng làm chuyển động bị đứt đoạn.
12. **Dọn `~/.local` trên laptop**: gỡ 32 gói đã cài bằng `pip --user` trong buổi này (torch, ultralytics, mediapipe, opencv...),
    giải phóng 1,6 GB. Tất cả các gói đều được cài trong ngày 2026-10-16 khoảng 08:43–09:19, không có gói nào có từ trước.
    Đã kiểm tra lại: Python hệ thống quay về dùng `setuptools`, `typing_extensions`, numpy 1.26.4 của apt; ROS (`rclpy`, colcon) vẫn chạy;
    venv vẫn đủ thư viện; `gesture_node` trong venv vẫn nhận đúng Halt.
    Từ giờ **mọi thư viện Python của gesture chỉ nằm trong `~/gesture_venv`**, nên chạy node phải kích hoạt venv trước.
    (pip cache `~/.cache/pip` 451 MB vẫn giữ lại, dùng khi cài lại venv cho nhanh. Có thể xoá bằng `pip cache purge`.)
13. **Chốt cách triển khai lên robot: WORKSPACE RIÊNG** (chưa làm, đang chờ robot rảnh vì có người khác đang SSH vào).
    - Bối cảnh: robot dùng chung, có nhiều chức năng và node của nhóm (SLAM, Path planning...). Mình chỉ phụ trách mảng gesture,
      nên **không được đụng vào workspace hay package của người khác**.
    - Chỉ chép package `human_detection` (12 MB, đã gồm 3 model) vào **`~/gesture_ws/src/`** trên robot. Không chép:
      `Human Detection/` (2,8 GB dữ liệu train), `build/ install/ log/`, venv (venv không chép sang máy khác được, phải tạo lại bằng `setup_venv.sh`),
      `camera/` (robot đã có sẵn).
    - Làm vậy được vì package không phụ thuộc package nào của nhóm khi build (chỉ cần `/opt/ros/jazzy`). Khi chạy,
      node nhận `/image_front` từ camera node của nhóm qua DDS.
    - Lợi ích: build không ảnh hưởng người khác; gỡ chỉ cần `rm -rf ~/gesture_ws ~/gesture_venv`; thư viện Python nằm riêng trong venv.
    - Code nên quản lý bằng **repo git riêng** cho package (không push vào repo của nhóm); trên robot chỉ cần `git pull` rồi build lại.
14. **Thêm `.gitignore` ở thư mục gốc `human_detect/`** (thư mục này chưa phải git repo).
    Bỏ qua: `build/ install/ log/`, cache Python, venv, `Human Detection/{Dataset,runs,weights}`, `keypoints/`, video `*.mp4`, rosbag, IDE.
    Giữ lại: code, config, nhật ký, model trong `src/human_detection/models/` và `checkpoints/scratch_f16/best.pt`.
    Đã thử bằng một git tạm đặt ngoài dự án: còn **63 file / 13 MB** (thay vì hơn 2,8 GB).

### 2026-10-19

15. **Tracking người (ByteTrack) + dự đoán quỹ đạo — giai đoạn A** (tracking và quỹ đạo chạy song song; phần chọn người cho nhánh cử chỉ làm ở mục 16):
    - Thư mục mới `human_detection/tracking/` (Python thuần, không import ROS): `person_tracker.py` (YOLO + ByteTrack của ultralytics),
      `kalman_cv.py`, `trajectory_predictor.py` (Kalman vận tốc không đổi cho mỗi track_id), `camera_model.py` (pixel → mặt đất), `types.py`.
    - Node mới `trajectory_node` (subscribe `/people/tracks`, publish `/people/trajectories` JSON và `/people/markers`),
      `tracking_demo.py` (chạy video không cần ROS, in số ID và sai số dự đoán), launch `people_tracking.launch.py`,
      config `bytetrack_person.yaml`, `camera_model.yaml`, `trajectory_params.yaml`.
    - Code cũ đã sửa: `person_crop.py` (`YoloPersonDetector` nhận `tracker_cfg`, vẫn trả `Box` như cũ, thêm `last_tracks`),
      `gesture_recognizer.py` (`tracker_cfg`, `last_tracks`, `reset()` xoá ID), `gesture/config.py`, `gesture_node.py`
      (publish `/people/tracks` mọi người, `enable_tracking`), `setup.py` (thêm package `tracking`, entry `trajectory_node`),
      `package.xml`, `requirements.txt` (thêm `lapx`).
    - Đã test trên laptop (conda, không có ROS): nhánh cử chỉ có tracker cho kết quả giống hệt không tracker (150/150 frame);
      Kalman bám đúng người đi thẳng giả lập; `camera_model` ground↔pixel khớp 2 chiều.
    - **Chưa test:** `gesture_node` và `trajectory_node` trong ROS (máy này không có ROS); dự đoán với người ĐI THẬT
      (video RoCoG chỉ có người đứng, nên sai số dự đoán chưa tốt hơn mốc "đứng yên"; tham số `accel_std`/`pixel_std` chưa chỉnh);
      `camera_model.yaml` là giá trị giả định, phải đo chiều cao, góc cúi và FOV thật.
    - Lưu ý: ByteTrack kích hoạt người mới sau 1 frame, nên người mới xuất hiện chậm 1 frame so với YOLO thuần. Điểm chân lấy từ tâm đáy bbox
      nên khi người giơ tay, x của điểm chân bị lệch theo tay.

16. **Tích hợp tracking vào nhánh cử chỉ — giai đoạn B (khoá "người chủ")**:
    - File mới `tracking/target_selector.py`: máy trạng thái IDLE → SEARCHING → LOCKED → LOST. Ứng viên là người gần nhất, nhiều người thì
      xoay ứng viên mỗi `candidate_dwell_sec` (5 s); ứng viên làm `FollowMe` thì bị khoá; mất người chủ thì chỉ nối lại với track MỚI (id lớn hơn
      mọi id đã thấy trước lúc mất) gần chỗ cũ, nên người đứng cạnh không bị khoá nhầm.
    - Code cũ đã sửa: `person_crop.py` (`PersonCropper.process(frame, target_fn)`, `_choose(boxes, target_id)`, `CropResult.track_id`),
      `gesture_recognizer.py` (đổi người thì xoá buffer 32 frame, adapter, xác suất; `window_epoch`), `command_filter.py` (thêm `reset()`),
      `gesture_node.py` (gọi selector, chặn lệnh khi chưa khoá trừ `Halt`, publish `/people/target_id` và `/people/target_state`),
      `trajectory_node.py` (gắn `is_commander`), `gesture_params.yaml`.
    - Quyết định mặc định (chưa hỏi nhóm, đều là tham số): khoá bằng `FollowMe`; `Halt` của ứng viên chưa khoá vẫn có hiệu lực (`halt_from_any`);
      người chủ mất thì về `Attention` sau `lost_sec`, đổi người chủ thì bộ lọc lệnh reset về `Attention`.
    - Đã test trên laptop (không có ROS): 5 kịch bản của selector (nối lại ID, người đứng cạnh không bị khoá, ID cũ quay lại, xoay ứng viên);
      video ghép 2 người (Halt trái + FollowMe phải, lặp): Halt đi qua khi chưa khoá, sau khi xoay ứng viên thì khoá đúng người FollowMe và giữ
      khoá; đổi track_id giữa chừng thì buffer về 1 frame.
    - **Chưa test:** trong ROS (`gesture_node` nay có thêm publisher/tham số); người thật đi qua lại trước camera; khi chỉ có ứng viên xoay thì người
      chủ phải chờ tới `candidate_dwell_sec` x (số người - 1) mới tới lượt, có thể thấy lệnh `FollowMe` bị bỏ lỡ nếu làm cử chỉ ngắn hơn cửa sổ 3,2 s.

17. **Quyết định thiết kế và môi trường (2026-10-19)**:
    - **Không finetune ByteTrack**: nó là thuật toán ghép detection giữa các frame (Kalman + IoU), không có trọng số. Phần có trọng số là YOLO `best.pt`,
      đã finetune cho người. Chỉ finetune thêm YOLO nếu thực tế detector trượt người (xa, ngược sáng, bị che). Chỉnh bằng `config/bytetrack_person.yaml`.
    - **Tracking đặt trong `gesture_node`**, không tách node riêng, vì YOLO chỉ nên chạy một lần mỗi frame (robot không có GPU). Tắt được bằng
      `enable_tracking: false` (về hành vi cũ) hoặc `enable_target_lock: false` (có tracking, không khoá người chủ).
    - `PersonCropper.reset()` KHÔNG xoá ID tracker (nó tự gọi khi mất người 5 frame, xoá ID lúc đó sẽ làm người quay lại bị đổi ID).
      Chỉ `GestureRecognizer.reset()` xoá ID.
    - `requirements.txt`: thêm `lapx` (ByteTrack cần; thiếu thì ultralytics tự pip install lúc chạy) và `pyyaml`; `matplotlib`, `pyrealsense2` để dạng comment
      (chỉ cho phần train). Conda env `human_detect` (Python 3.11): cần thêm `pip install matplotlib`.
    - `install_ros2_jazzy.sh` chưa liệt kê `ros-jazzy-visualization-msgs` và `python3-yaml` (trajectory_node và camera_model cần); cài thêm bằng apt.
    - Máy `trangto` (`~/Trang/human_detect`, Ubuntu 24.04) **chưa cài ROS** (`/opt/ros` không có), nên toàn bộ phần tracking mới chỉ test được trong conda,
      chưa chạy trong ROS. Các mục "đã test" ở trên (colcon build, chạy trong venv) là của máy `~/kiet/human_detect`.

### 2026-10-21

18. **Cài môi trường train trên máy `trangto`** (conda env `human_detect`, Python 3.12, đã có ROS, GPU NVIDIA, chọn CUDA 12.1):
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # nếu không có bản phù hợp: torch==2.5.1 torchvision==0.20.1
    pip install ultralytics lapx mediapipe matplotlib
    pip install "numpy<2"                                   # chạy lại cuối cùng, vì ultralytics/mediapipe đôi khi kéo numpy 2.x
    pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
    pip install opencv-python==4.11.0.86 opencv-contrib-python==4.11.0.86   # env đang có opencv 5.0.0, headless + full trùng nhau
    ```
    - Không cài từ `requirements.txt` trên máy train, vì file đó ghim torch **CPU** cho robot (sẽ mất GPU).
    - `pyrealsense2` chỉ cần cho `camera_source.py`/`demo_camera.py` (đọc RealSense trực tiếp). `record_node` nhận ảnh qua topic `/image_front` nên không cần.
    - Kiểm tra: `python -c "import torch, cv2, numpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, cv2.__version__)"`
      (mong muốn: `True`, numpy `1.26.x`).

19. **`record_node.py` (thu dataset cử chỉ từ camera robot)**: file mới, nằm ở `src/human_detection/human_detection/`, đã đăng ký trong `setup.py`.
    - Chạy: `ros2 run human_detection record_node --ros-args -p subject:=S11 -p out_dir:=/đường/dẫn`. Cần camera node publish `/image_front` và cần màn hình
      (`$DISPLAY`) hoặc `ssh -X`; cửa sổ OpenCV hiện ảnh camera, trạng thái, đếm ngược / thời gian quay.
    - Kết quả: `<out_dir>/real/robot/<Lớp>/S11_5m_Left_take01.mp4` và `<out_dir>/annotations/robot_all.txt` (số nhãn theo `CLASS_NAMES` trong `rocog_labels.py`).
    - Tham số: `countdown` (3 s), `duration` (5 s), `distances`, `manual` (false), `image_topic`, `out_dir`, `subject`.
    - **Thêm nút bấm thủ công** (cùng ngày):
      - `m`: đổi chế độ TỰ ĐỘNG (đếm ngược rồi tự quay `duration` giây) và THỦ CÔNG (chọn nhãn, bấm `SPACE` mới quay, `SPACE` lần nữa để dừng).
      - `SPACE` khi đang đếm ngược = TẠM DUNG (người chưa vào kịp); bấm lại để đếm ngược lại từ đầu.
      - `SPACE` khi đang quay chỉ có tác dụng ở chế độ thủ công; chế độ tự động muốn bỏ clip thì bấm `x`. Clip thủ công ngắn hơn
        `MIN_CLIP_SECS` = 3,5 s thì bỏ, không lưu (cửa sổ train ~3,2 s nên clip ngắn vô dụng). Quên dừng thì tự dừng sau 30 s.
    - **Chưa test với camera thật**, mới kiểm tra cú pháp.

20. **Quy trình thêm dữ liệu mới vào dataset rồi train lại** (chưa chạy thử; đường dẫn và tên file chia suy ra từ code):
    1. Quay bằng `record_node` (nhiều người, nhiều khoảng cách; đổi người bằng `p` để chia tập theo người).
    2. Chép vào `Human Detection/Dataset/real_ground/real/robot/` và `annotations/robot_all.txt`, rồi chia file `robot_train/val/test.txt` **theo người** (grep theo `S1x`).
       Gộp với RoCoG bằng `cat real_ground_train_tsonly.txt robot_train.txt > all_train.txt` (tương tự val, test).
    3. Trong `Human Detection/Human Detection/`: `python extract_keypoints.py --splits all_train all_val all_test --device 0`
       (video đã có `.npz` thì bỏ qua; xem `keypoints/extract_report.csv`).
    4. `python train_ddnet.py --mode scratch --train-splits all_train --val-split all_val --name v2`, rồi
       `python evaluate_ddnet.py --ckpt checkpoints/v2/best.pt --split all_test`.
    - 7 lớp (có Left/Right/None) nên model cũ 5 lớp phải train lại. **(Đã đổi ngày 2026-10-23: còn 5 lớp, không có None/FollowMe, xem mục 21.)**

### 2026-10-23

21. **Làm sạch dataset robot quay thêm** (`~/robot_gesture_data`, mô tả đầy đủ trong [DATASET_ROBOT.md](DATASET_ROBOT.md)).
    - 230 clip, 7 người (S11–S17), 2 m, 5 s, 30 FPS. `robot_all.txt` có 268 dòng nhưng 38 dòng trỏ tới file đã xoá
      (17 FollowMe, 20 Right, 1 MoveForward) → lọc còn 230 dòng khớp file (bản gốc: `robot_all.txt.bak`).
    - **Bỏ lớp `None` và `FollowMe`** khỏi bộ lớp của model. Còn 5 lớp: MoveForward 0, Halt 1, MoveInReverse 2, Left 3, Right 4
      (sửa `rocog_labels.py`: bỏ `None`/`MERGED_TO_NONE`; video RoCoG Advance/Attention/Rally/FollowMe bị bỏ qua khi đọc file chia;
      sửa `record_node.py`: 5 phím `1 2 3 l r`). Đã đánh lại số nhãn trong `robot_all.txt` theo tên thư mục.
      Video RoCoG còn dùng được: train 69, val 18, test 42 (đếm tay từ file annotation).
      **Chưa sửa phía robot:** `lock_gesture: "FollowMe"` (`gesture_params.yaml`, `target_selector.py`) và `GESTURE_IDS` trong
      `command_filter.py` (`"None"` ở đó là lệnh đứng yên, không phải lớp model). Model mới không bao giờ ra FollowMe nên khoá người chủ sẽ không chạy.
    - **Không cắt clip 5 s.** Đo bằng chuyển động cổ tay (162 clip tốt): cử chỉ bắt đầu ~0,4 s, kết thúc ~4,0–4,4 s. Cửa sổ 3,2 s (sau `TRIM_SEC`)
      có 91–98% thời gian đang cử động. Muốn sạch hơn thì tăng `TRIM_SEC` lên 0,4–0,5 thay vì cắt file.
    - **Lỗi chọn người:** trích keypoint, 68 clip (S11–S13 và 1 clip S14) có `ok_ratio` < 0,5. Nguyên nhân không phải pose kém:
      phòng S11–S13 camera sát sàn, người nhỏ và xa, YOLO nhận cái ghế là người, `PersonCropper._choose` chọn bbox **to nhất**
      nên chọn ghế, MediaPipe vẽ khung xương lên ghế. Hạ ngưỡng tin cậy pose chỉ làm khung xương bám ghế nhiều hơn (không dùng được).
    - **Sửa `person_crop.py`** (`_choose`): khi chưa có bbox trước, chọn theo `conf x độ gần giữa khung` thay vì diện tích.
      Chạy lại 68 clip hỏng: `ok_ratio` 0,23 → 0,99, 67/68 dùng được; 14 clip tốt kiểm tra lại không đổi (1,00). Xem khung hình: khung xương bám đúng người.
      Bản copy trong ROS (`gesture/person_crop.py`) **chưa sửa** (robot dùng ByteTrack chọn người chủ nên ít bị).
      Giữ cả 230 clip, kể cả clip "xa", để model học được cả người nhỏ.
    - **Chia theo người:** train S11–S14, val S15, test S16–S17; ghép RoCoG thành `all_train/val/test.txt`.
      Số video mỗi lớp (train/val/test): MoveForward 46/11/30, Halt 55/17/35, MoveInReverse 43/12/26, Left 20/7/15, Right 23/7/11.
      Left và Right ít ở train (chỉ có từ data robot), cần theo dõi khi đánh giá.
    - **Loại clip hỏng:** sau khi trích keypoint (người dùng chạy), chỉ còn `MoveInReverse/S14_2m_MoveInReverse_take03.mp4` có `ok_ratio` < 0,5 (0,027).
      Đã chuyển video sang `rejected/` (không xoá; cả `~/robot_gesture_data/rejected/` và `Dataset/real_ground/rejected/`), bỏ khỏi `robot_all/robot_train/all_train.txt`
      và chuyển `.npz` sang `keypoints_v2/rejected/`. Còn 229 clip robot (MoveInReverse 39); các lớp khác không đổi.
    - **Keypoint lưu ở `keypoints_v2/`** (chép keypoint RoCoG cũ sang, thư mục `keypoints/` cũ không bị đè; đã thêm vào `.gitignore`).
      Trích keypoint do người dùng tự chạy: `python extract_keypoints.py --splits all_train all_val all_test --device 0 --out-dir keypoints_v2`.
      (Mình có chạy thử và dừng sau 28/230 clip; `.npz` đã trích còn nguyên, lần sau tự bỏ qua.)
    - **Train (người dùng tự chạy):**
      `python train_ddnet.py --mode scratch --train-splits all_train --val-split all_val --kp-dir keypoints_v2 --name v2_5cls --device cuda`
      rồi `python evaluate_ddnet.py --ckpt checkpoints/v2_5cls/best.pt --split all_test --kp-dir keypoints_v2`.
      Không bật `--use-mirror` (lật ngang lẫn Left với Right). Model cũ (`scratch_f16`, 7 lớp) không dùng được với bảng 5 lớp.

22. **Sửa phía robot cho model 5 lớp (ai cũng điều khiển được).** Nhận diện không cần sửa code vì `gesture_node` lấy `class_names` từ file `.pt`
    và `command_filter.py` tra theo tên lớp. Lỗi cần sửa: `lock_gesture: "FollowMe"` không còn trong danh sách lớp nên `gesture_node` sẽ báo lỗi và dừng
    ngay khi khởi động (`gesture_node.py`, kiểm tra `lock_gesture not in self.names`).
    - `gesture_params.yaml`: `enable_target_lock: false` (không khoá người chủ, ai cũng điều khiển được); `lock_gesture: "Right"` (chỉ dùng khi bật khoá).
    - Đổi giá trị mặc định `lock_gesture` từ `FollowMe` sang `Right` trong `gesture_node.py` và `tracking/target_selector.py` (tránh lỗi khi ai đó bật lại khoá).
      Chọn `Right`/`Left` vì chưa gắn chuyển động nên khoá nhầm cũng không làm robot chạy; không dùng `Halt`, `MoveForward`, `MoveInReverse`.
    - Cập nhật chú thích trong `gesture_params.yaml`, docstring `gesture_node.py`, `README.md` của package. `GESTURE_IDS` giữ nguyên (bên nhận `/gesture` dùng bảng số này).
    - **Giới hạn khi tắt khoá:** mỗi lúc chỉ nhận diện 1 người (chọn theo IoU với khung trước; chưa có thì người to nhất), nên người đứng trước camera
      làm cử chỉ vẫn có thể bị người khác chen vào. Bản `gesture/person_crop.py` trong ROS vẫn chọn bbox to nhất (lỗi ghế thành người có thể lặp lại).
    - Chưa test trên robot. Cần chép `best.pt` thành `models/ddnet_gesture.pt` và chỉnh `conf_threshold`/`confirm_count` vì không còn lớp `None`.

23. **Đổi output `/gesture` và giao diện debug theo 5 lớp mới.**
    - **Bảng số hiệu `/gesture` (`GESTURE_IDS` trong `command_filter.py`) đã ĐỔI** theo thứ tự lớp của model:
      MoveForward 0, Halt 1, MoveInReverse 2, Left 3, Right 4, None 5 (không có lệnh). Trước đây là 0 MoveForward, 1 Halt, 2 FollowMe, 3 MoveInReverse,
      4 Left, 5 Right, 6 None. **Phần Navigation của nhóm đọc `/gesture` phải đổi theo bảng mới** (`/gesture/name` vẫn là tên chữ, không đổi cách dùng).
    - Bỏ `FollowMe` và trường `follow` khỏi `GESTURE_TO_MOTION`, bỏ `IGNORED_GESTURES` (Advance/Attention/Rally) khỏi `CommandFilter`.
    - **`draw_panel` (ảnh `/gesture/debug_image`) rút gọn:** chỉ còn một dòng ở góc ảnh `<cử chỉ> <xx>%` (độ tin cậy của dự đoán); chưa có dự đoán thì hiện lý do
      (`collecting frames...`, `no person`, ...). Bỏ thanh xác suất từng lớp và dòng `CMD`. Test cục bộ bằng ảnh giả (không chạy trong ROS).
      `CommandFilter` test: 3 lần `Left` 0,9 → `Left`, `Halt` đi qua ngay, mất người quá `lost_sec` → `None`.

24. **Rà soát toàn bộ code sau khi đổi sang 5 lớp** (đọc lại mọi file `.py`/`.yaml`/`.md` có nhắc tới tên lớp). Kết quả:
    - **Đã sửa:** `Human Detection/Human Detection/robot_control.py` (bản chạy tay trên máy train): bảng cử chỉ còn 5 lớp + `None`, trạng thái nghỉ đổi từ
      `Attention` sang `None`, bỏ `follow`; trước đó model 5 lớp ra `Left`/`Right` thì bảng không có, và trạng thái nghỉ `Attention` không còn tồn tại.
    - **Đã sửa chú thích "7 lớp"** ở `demo_camera.py`, `train_ddnet.py`, `ddnet_model.py` (hai bản), `gesture_node.py`, `camera_source.py`.
    - **Đã kiểm tra, không cần sửa:** `train_ddnet.py`/`evaluate_ddnet.py`/`gesture_dataset.py` (lấy `CLASS_NAMES`/`class_names` động; `mirror_label_map` vẫn đúng với Left/Right),
      `extract_keypoints.py`, `gesture_recognizer.py` (hai bản, lấy tên lớp từ checkpoint), `demo_camera.py` (vẽ theo `class_names`), `trajectory_node.py`
      (`/people/target_id` mặc định -1 khi tắt khoá), hai file launch, `test_inference.py` (chỉ test YOLO).
    - `rocog_labels.py` chạy thật bằng env `human_detect`: `all_train` 187, `all_val` 54, `all_test` 117 video, đủ 5 lớp mỗi tập (khớp mục 21).
    - `BAO_CAO_HUAN_LUYEN.md` và bảng "Accuracy test 95%" trong `README.md` là của model 7 lớp cũ; sẽ cập nhật sau khi train xong `v2_5cls`.

### 2026-10-26

25. **Chia lại thư mục train `Human Detection/Human Detection/` thành package** (trước đây 20 file `.py` nằm phẳng):
    - `gesture/` (thư viện lõi dùng cả khi train lẫn trên robot), `training/` (dữ liệu, train, đánh giá), `apps/` (demo, điều khiển robot, camera),
      `data/` (keypoint, không đưa lên git). Thêm `README.md` mô tả. Dùng `git mv` nên giữ được lịch sử.
    - Import đổi sang dạng package (`from . import config`, `from gesture import config`). `gesture/config.py`: `PROJECT_DIR` lên một cấp,
      `KEYPOINT_DIR` = `data/keypoints`. `.gitignore` ở gốc sửa theo (`data/`).
    - **Cách chạy mới là dạng module, từ thư mục `Human Detection/Human Detection/`:** `python -m training.train_ddnet ...`,
      `python -m training.evaluate_ddnet ...`, `python -m training.extract_keypoints ...`, `python -m apps.demo_camera ...`.
      Các lệnh `python train_ddnet.py ...` trong mục 20 và 21 phải đổi theo; `--kp-dir keypoints_v2` thành `--kp-dir data/keypoints_v2`.
    - `merge_dataset.py` và `finetune_human.py` là script chạy thẳng khi import (không có `if __name__ == "__main__"`), không import như thư viện.
      (Lúc kiểm tra tôi lỡ import `merge_dataset` nên nó tạo thư mục rỗng `Dataset/`; đã xoá.)
    - Mới kiểm tra tĩnh (biên dịch + mọi import tương đối trỏ đúng file); **chưa chạy thật** vì máy này không có numpy/torch. Cần chạy thử một lệnh train hoặc demo.
    - `gesture/` ở đây và `human_detection/gesture/` trong gói ROS vẫn là hai bản riêng (bản ROS có `command_filter.py`, `config.py` hơi khác);
      sửa bên này phải đồng bộ sang bên kia.

26. **Chia lại workspace `ros2_amr_UI-main` (package `human_detection`)**:
    - Trong `human_detection/human_detection/`: `nodes/` (gesture_node, trajectory_node, record_node, video_publisher), `utils/` (image_utils),
      `tools/` (tracking_demo); `gesture/` và `tracking/` giữ nguyên. Ngoài package: `scripts/setup_venv.sh`, `docs/INTERFACE.md`.
      Thêm `README.md` ở gốc workspace. Package `camera` không đụng tới.
    - `setup.py`: danh sách package thêm `nodes`, `tools`, `utils`; `console_scripts` trỏ tới `human_detection.nodes.*`.
      Import trong node đổi thành `..gesture`, `..tracking`, `..utils`. `setup_venv.sh` sửa đường dẫn tới `requirements.txt`.
    - **Tên package, tên executable, topic, launch và config không đổi** (so từng node với bản git: chỉ khác các dòng import). `ros2 launch/run` chạy như cũ.
    - Cách chạy mới: `./scripts/setup_venv.sh`; `python -m human_detection.tools.tracking_demo ...`.
    - **Chưa chạy `colcon build` sau khi chia** (máy này không có ROS); cần build và chạy thử `gesture.launch.py`.
    - Còn lại: `camera/lib/libunilidar_sdk2.a` (SDK lidar, mục 1) vẫn nằm trong package camera; `models/ddnet_gesture_7cls.pt.bak` chưa nằm trong git.

27. **Tài liệu giao diện cho web/backend** `src/human_detection/docs/INTERFACE.md`: topic chính `/gesture` (`std_msgs/Int32`, Reliable depth 10),
    bảng 0 MoveForward, 1 Halt, 2 MoveInReverse, 3 Left, 4 Right, 5 None; các topic phụ; cách nối bằng rosbridge/roslibjs hoặc rclpy.
    - Lưu ý trong tài liệu: mặc định `enable_target_lock: false`, nên cử chỉ khác `Halt` không bị chặn trước khi khoá; chỉ khi bật khoá mới bị đổi thành `None`.
    - `README.md` cũ của package có dòng rác `ip: 1` ở cuối, chưa xoá.

28. **Xác nhận model đang dùng và thử bỏ Halt robot (thất bại, đã bỏ)**:
    - `v2_5cls` (mục 21) đã train xong: `all_test` 117 video, **accuracy theo video 99,1%**, macro F1 0,993, accuracy theo cửa sổ 97,1% (525 cửa sổ).
    - `models/ddnet_gesture.pt` trong gói ROS **giống hệt** `checkpoints/v2_5cls/best.pt` (MD5 `2775e4fa…`); `ddnet_gesture_7cls.pt.bak` giống `scratch_f16/best.pt`
      (MD5 `3ada7ac1…`). Cả hai file trong `models/` có ngày sửa 23/10 11:09, tức việc thay model xảy ra trước ngày này.
    - **Thí nghiệm:** train lại bỏ các video Halt robot (S11–S17) khỏi train và val (31 + 11 video), lưu sang `checkpoints/v2_5cls_noRobotHalt/` để không đè model cũ.
      Kết quả trên `all_test` **kém hơn** `v2_5cls`, nên bỏ: đã xoá thư mục checkpoint đó và hai file chia `all_{train,val}_noRobotHalt.txt`.
      Kết luận: video Halt robot có ích, giữ trong train. Muốn cải thiện Halt thì thu thêm dữ liệu hoặc xem Halt bị nhầm sang lớp nào trong `confusion_all_test.png`.
      (Cần lưu ý: `all_test` vẫn còn 21 video Halt robot mà model thí nghiệm chưa thấy, nên so sánh này có lợi cho model cũ.)

### 2026-10-28

29. **Thay dữ liệu MoveForward và train lại `v3_5cls`.**
    - **Dataset (đối chiếu từ file trên đĩa, chi tiết ở [DATASET_ROBOT.md](DATASET_ROBOT.md)):**
      - Bộ MoveForward robot được thay bằng 45 clip mới (S11, S12, S15, S16, S17; **S13 và S14 không có clip MoveForward**). Bản cũ giữ ở
        `Dataset/real_ground/old_MoveForward_backup/`. Thêm `S12_2m_MoveForward_take06.mp4` vào `rejected/`. Robot còn **230 clip** (mục 21 ghi 229, lúc đó MoveForward là 44).
      - 43 video MoveForward của RoCoG (train 23, val 6, test 14) bị gỡ khỏi `all_train/val/test.txt`; bản cũ là `all_*.txt.bak_rocog_mf`.
        Nên MoveForward giờ chỉ có data robot (train 17, val 10, test 18).
      - Lý do thay MoveForward và gỡ MoveForward RoCoG **chưa được ghi lại ở đâu**; mục này chỉ ghi hiện trạng.
    - **Trích keypoint** vào `data/keypoints_v3/` (316 video, không video nào có `ok_ratio` < 0,5), rồi **train `v3_5cls`** (`all_train` 158 video, `scratch`, 16 filters, seed 42):
      tốt nhất ở epoch 5, dừng ở epoch 45 (~14 giây trên GPU).
    - **Kết quả:** val (53 video) accuracy 98,1% (1 video MoveForward của S15 bị đoán Right); **`all_test` (105 video) accuracy 100%**, macro F1 1,000, accuracy theo cửa sổ 98,7% (455 cửa sổ).
      Tập test của `v3` khác tập test của `v2` (117 video, còn MoveForward RoCoG) nên **không so trực tiếp** được 99,1% với 100%.
    - **Đã chép model vào ROS:** `models/ddnet_gesture.pt` giống hệt `checkpoints/v3_5cls/best.pt`; bản `v2` giữ ở `models/ddnet_gesture_v2_5cls.pt.bak`.
    - `README.md` của thư mục train đổi trỏ sang `v3_5cls`.

30. **Hiển thị `None` khi xác suất thấp.** Model không có lớp `None`, nên khi dự đoán dưới ngưỡng thì chỉ **hiển thị** `None (xx%)` để dễ chỉnh ngưỡng:
    - `apps/demo_camera.py`: thêm tham số `--conf` (mặc định 0,8); dưới ngưỡng thì vẽ và in `None`.
    - `nodes/gesture_node.py`: `draw_panel(img, res, self.filter.conf)` lấy ngưỡng từ `CommandFilter`.
    - Chỉ đổi phần hiển thị (so với commit trước chỉ khác các dòng vẽ/in); logic lọc lệnh trong `command_filter.py` không đổi trong lần sửa này. Chưa thử trên robot.

### 2026-10-29

31. **Xếp lại dataset đúng cấu trúc code đọc, viết lại tài liệu, đo thêm số liệu.**
    - **`Dataset/Dataset_Used/`** (bản sao, 601 MB): đúng 316 video model dùng (train 158, val 53, test 105; robot 230 + RoCoG 86),
      `real/{ground,robot}/<Lớp>/...` và `annotations/all_{train,val,test}.txt` (đã bỏ các dòng lớp không dùng).
      Kiểm tra bằng chính code: `python -m training.rocog_labels --ann-dir ../Dataset/Dataset_Used/annotations --dataset-root ../Dataset/Dataset_Used --splits all_train all_val all_test --check-files`
      → đọc được cả 3 file, tìm thấy 316/316 video (kể cả khi chỉ dùng đường dẫn đúng, không cần tìm theo tên file), không video hay người nào trùng giữa các tập;
      cả 316 video đều có `.npz` trong `keypoints_v3`. (Lúc đầu tôi tạo nhầm `Train_Videos/` chỉ có train; đã xoá.)
    - **`DATASET_ROBOT.md`** viết lại theo dữ liệu thật: thêm bảng tổng quan hai dataset (robot + RoCoG), ID người và số video theo từng tập, bảng chi tiết train/val/test.
      Sửa các số cũ sai: MoveForward 45 (không phải 44), robot train/val/test 112/41/77 (không phải 118/36/75), ảnh 640x480 (không phải 640x360), thêm S04b vào test RoCoG.
    - **Số liệu thành phần (đo lại hôm nay, chi tiết ở [KET_QUA_HUAN_LUYEN.md](KET_QUA_HUAN_LUYEN.md)):**
      YOLO trên **tập test 1.044 ảnh** (trước đây chỉ có validation): precision 0,847, recall 0,764, mAP50 0,859, mAP50-95 0,537; validation 0,856 / 0,721 / 0,828 / 0,515.
      MediaPipe (không train) trên 314 video: frame có pose dùng được 99,96% trung bình, thấp nhất 96,7%. DD-Net: 145.701 tham số, ~1,4 ms mỗi cửa sổ trên 1 luồng CPU.
    - **Cập nhật `BAO_CAO_HUAN_LUYEN.md` và `README.md`** theo model 5 lớp `v3_5cls` (trước đó là số liệu model 7 lớp cũ, xem mục 24).
    - Đánh giá YOLO dùng yaml tạm trong thư mục scratchpad, vì `data.yaml` gốc của `Merged_Human_Dataset` trỏ tới `/media/itvkist/...` (máy khác). Việc chạy tạo
      `labels/test.cache` (đã xoá) và ghi lại `labels/valid.cache` (cache của Ultralytics, vô hại).
    - **Đã sửa:** `KEYPOINT_DIR` mặc định trong `gesture/config.py` từ `data/keypoints` (bản RoCoG 7 lớp cũ) sang `data/keypoints_v3`. Bản copy `config.py` trong gói ROS không dùng đường dẫn này nên không đổi.
      `ANNOTATION_DIR` và `DATASET_ROOT` mặc định vẫn là `Dataset/real_ground`; dùng `Dataset_Used` thì truyền `--ann-dir`.

### 2026-11-05

32. **Đối chiếu với gói ROS và chốt `ros2_amr_UI-main` là code chính.** Trong lúc làm phần dự báo quỹ đạo, tôi đã viết thêm ở thư mục train
    (`Human Detection/Human Detection/`): ByteTrack trong `PersonCropper` (`use_tracking`, `YoloPersonDetector.track()`), package `motion/`
    (Kalman trên toạ độ mặt đất **dùng depth RealSense**, `risk.py`), `apps/predict_motion.py`, `apps/record_trajectory.py`, `training/eval_trajectory.py`.
    Sau đó mới đối chiếu và thấy gói ROS **đã có sẵn** ByteTrack nhiều người (`PersonTracker`), khoá người chủ (`TargetSelector`), Kalman nhiều người
    (`TrajectoryPredictor`), `CameraModel` (pixel → mét bằng điểm chân, **không cần depth**) và `trajectory_node` (mục 15, 16).
    - Bản ở thư mục train **trùng và kém hơn** (không nối vào node, và camera robot không có depth: `camera_handler.cpp` chỉ có
      `enable_stream(RS2_STREAM_COLOR, ...)`, hai topic duy nhất là `/image_front`, `/image_rear`), nên **không chép sang gói ROS**.
    - Chỉ đưa sang những thứ gói chưa có: mục 33 (nguy cơ va chạm), 34 (vị trí đứng), 35 (đo sai số + test).
    - **Phần trùng ở thư mục train vẫn còn, chưa commit, chưa dọn** (`motion/`, `apps/predict_motion.py`, `apps/record_trajectory.py`, `training/eval_trajectory.py`,
      và các dòng ByteTrack thêm vào `person_crop.py`, `gesture_recognizer.py`, `config.py`). Chờ quyết định xoá/hoàn tác (xem Việc tiếp theo 7).
      Các file `demo_camera.py`, `robot_control.py`, `config.py`, `gesture_recognizer.py` ở đó còn lẫn thay đổi có từ trước, cần tách khi dọn.

33. **Nguy cơ va chạm robot–người.**
    - **`tracking/collision_risk.py`** (Python thuần, không import ROS), hệ toạ độ x trước / y trái: robot là hình tròn `robot_radius` chạy thẳng +x với `robot_vx`;
      mỗi người dùng vị trí hiện tại + các điểm dự đoán (nội suy tuyến tính mỗi 0,05 s); `d_eff(t) = khoảng cách − sigma_k·σ(t)`;
      `DANGER` nếu < `robot_radius + person_radius` (0,70 m), `WARN` nếu thêm `risk_warn_margin` (0,60 m), còn lại `SAFE`.
    - **`trajectory_node.py`:** topic mới `/people/collision_risk` (JSON: `level` tệ nhất + `people[]` sắp theo nguy hiểm, có `is_commander`), luôn publish mỗi frame có tracks.
      **Chỉ khi `use_ground: true`** (quỹ đạo tính bằng mét); ở chế độ pixel thì log cảnh báo và tắt. Tham số mới trong `trajectory_params.yaml`:
      `enable_collision_risk, robot_radius, person_radius, risk_sigma_k, risk_warn_margin, robot_vx, cmd_vel_topic, log_csv_path`.
      Mọi giá trị là khởi điểm **chưa đo** (`robot_radius` phải đặt theo robot thật).
    - **Phát hiện khi test:** với `accel_std = 1,0` mặc định, `sigma` của dự đoán là 0,53 m ở 1 s nhưng **2,03 m ở 2 s** (tăng ~t²). `risk_sigma_k = 1,0` làm người
      **đứng yên cách 2,5 m bị DANGER dù robot đứng yên** (báo động giả). Đã đặt mặc định `risk_sigma_k = 0,5` (đứng yên 2,0 m = WARN, ≥ 2,5 m = SAFE; đi thẳng vào robot
      từ 3,5 m vẫn DANGER) và thêm test hồi quy. Giá trị đúng phải chọn bằng dữ liệu thật (mục 35).
    - **Lỗi đã biết, CHƯA sửa:** `robot_vx` làm **chuyển động robot bị cộng hai lần**. Kalman chạy trong hệ camera (gắn trên robot) nên vận tốc tương đối đã chứa chuyển động của robot.
      Ví dụ người đứng yên cách 4 m, robot tiến 0,5 m/s: Kalman đo `vx = −0,50`; `d_eff` nhỏ nhất = +0,53 m khi `robot_vx = 0` nhưng −0,47 m khi `robot_vx = 0,5`.
      Test `test_robot_driving_into_stationary_person_is_danger` và tham số `cmd_vel_topic` đang trộn hai hệ quy chiếu (cho người đứng yên trong hệ camera rồi đặt `robot_vx`).
      Hai hướng sửa: **A** giữ hệ camera và đặt `robot_vx = 0` (sửa mặc định, test, tài liệu); **B** bù chuyển động bằng odometry (cần `/odom` hoặc TF `odom → base_link`).
    - **Chưa có node nào dùng `/people/collision_risk` để dừng robot** (tìm trong cả workspace). Chỉ là cảnh báo.

34. **Kiểm tra vị trí đứng (`position_check`).** Chép `gesture/position_check.py` (bản có sẵn ở thư mục train, chưa commit) sang gói và nối vào pipeline:
    - `gesture/config.py` thêm các hằng số `POS_*` (ngưỡng chưa đo); `GestureRecognizer` thêm `position`, `position_announce`, `position_info` vào `GestureResult`
      (reset cùng `adapter` khi đổi người); `gesture_node` publish `/gesture/position` (`OK|TOO_CLOSE|TOO_FAR|OFF_CENTER|NONE`, đã làm ổn định, không nhấp nháy),
      thêm `position`, `position_info` vào `/gesture/raw`, và log khi cần nhắc người dùng.
    - **Đã chạy thử bằng model thật của gói** (YOLO + ByteTrack + MediaPipe + DD-Net, CPU) trên ảnh người từ `Merged_Human_Dataset`: ra `TOO_FAR` / `TOO_CLOSE` kèm số đo hợp lý
      (ví dụ `h=0.24`, `h=0.38 off=0.45 edges=left`); thông báo xuất hiện đúng sau khi giữ ổn định 0,7 s; ảnh trống → `None`.

35. **Công cụ đo sai số quỹ đạo và test.**
    - `tools/eval_trajectory.py` (không cần ROS): đọc CSV `t, track_id, x, y, std` do `trajectory_node` ghi khi đặt `log_csv_path`, chạy lại `TrajectoryPredictor`, in sai số
      trung bình / p90, **độ phủ 95%** (tỉ lệ vị trí thật nằm trong 2,448σ; thấp hơn nhiều so với 95% = sigma bị đánh giá thấp), ADE/FDE, và `--sweep` nhiều `accel_std`.
      Bổ sung cho `tools/tracking_demo.py` (đo trên video). Không ghép cặp dự đoán/thực tế qua chỗ đứt track.
    - `test/` có 3 file, **20 test, đã chạy 20/20 qua** (env conda `human_detect`): nguy cơ va chạm, vị trí đứng, công cụ đo. Env này **chưa có `pytest`** nên chạy bằng đoạn runner nạp theo đường dẫn file
      (thư mục tên `test` trùng package chuẩn của Python nên không `import test.xxx` được); trên robot dùng `python -m pytest test -q` từ `src/human_detection` (`package.xml` đã có `python3-pytest`).
    - **Chưa chạy `gesture_node` / `trajectory_node` như node ROS** (env `human_detect` không có `rclpy`); mới `py_compile` và chạy các lớp bên trong.

36. **Tài liệu.** `docs/KIEN_TRUC.md` (mới, viết cho gói ROS: luồng, đầu vào/ra, ưu nhược điểm, cải thiện, còn thiếu gì, tham số, lệnh); cập nhật `README.md` của gói
    (topic mới, mục 5 đo sai số/test), `docs/INTERFACE.md` (mục 3.1 `/people/collision_risk`, `/gesture/position`), `ros2_amr_UI-main/README.md`.
    Sửa `README.md` của gói: model là `v3_5cls` (`models/ddnet_gesture.pt` trùng md5 với `checkpoints/v3_5cls/best.pt`), không phải `v2_5cls`.
    Xoá `KIEN_TRUC.md` cũ ở thư mục train (nó mô tả code train, không phải code chính).
    Thêm `docs/KIEN_TRUC_CHI_TIET.md`: giải thích từng khối (YOLO, ByteTrack + TargetSelector, MediaPipe, SkeletonAdapter, DD-Net, CommandFilter, CameraModel, Kalman, collision_risk) kèm
    lý thuyết và ví dụ bằng số tính từ chính code của gói; đã đối chiếu mã nguồn ByteTrack (ultralytics 8.4.183) và kiến trúc `best.pt` (yolov5n, 2.508.659 tham số, stride 8/16/32).
    Có bản Word `docs/KIEN_TRUC_CHI_TIET.docx` (A4, bảng 7 cột ở mục 6 đặt trang ngang). Đây là **bản chụp** tạo từ file `.md` bằng script docx-js (không nằm trong repo); sửa `.md` thì phải tạo lại.
    Máy không có LibreOffice/Word nên chưa xem được ảnh render; mới xác thực cấu trúc XSD và đối chiếu nội dung với `.md` (27 bảng, 40 tiêu đề, 10 liên kết nội bộ, đủ 71 dòng code).

37. **Độ nhạy của `CameraModel` (cách không dùng depth).** Tính bằng chính `CameraModel` với tham số mặc định **chưa đo** (cao 0,5 m, cúi 0°, FOV 69°, ảnh 640×360):
    - **Sai chiều cao khai báo** 10% → khoảng cách sai đúng 10%. **Sai góc cúi** khai 2° / 5°: người thật ở 3 m tính ra 2,47 / 1,94 m (−18% / −35%); ở 4 m tính ra 3,11 / 2,33 m (−22% / −42%).
      Góc cúi là tham số nhạy và khó đo nhất.
    - **Sai 4 pixel ở đáy bbox:** khoảng ±0,07 m ở 2 m, ±0,16 m ở 3 m, ±0,28 m ở 4 m, ±0,6 m ở 6 m (`std` của phép đo `foot` tăng ∝ x²).
    - **Vùng mù:** nửa góc nhìn dọc ≈ 21° nên với camera cao 0,5 m, cúi 0° thì chỉ thấy chân người khi cách ≳ 1,3 m. Gần hơn buộc dùng cách `height` (`std ≥ 0,3 m`);
      người thật cao 1,5 m / 1,9 m thay vì 1,7 m làm khoảng cách tính ra sai khoảng +13% / −11%.
    - **Robot tự chuyển động (chưa bù):** người đứng yên cách 3 m, robot quay 20°/s → camera báo người chạy 1,05 m/s; dự đoán sau 2 s lệch 0,93 m so với vị trí thật trong hệ camera.
    - Mới chỉ tính trên mô hình, **chưa đo bằng camera/người thật**.

38. **Rà soát yêu cầu đề tài (bỏ ReID), các chỗ còn hổng:**
    - **Không có phát hiện vật** (YOLO chỉ lớp person). `camera/lib/libunilidar_sdk2.a` (SDK LiDAR Unitree) có trong repo nhưng không file nào trong package `camera` tham chiếu; chưa rõ LiDAR do phần Navigation xử lý hay không.
    - **Camera sau không được dùng:** `/image_rear` có publish nhưng không có gì trong `human_detection` đọc nó, trong khi `MoveInReverse` điều khiển robot lùi 0,15 m/s.
    - **Không node nào nhận `/people/collision_risk`**; chưa có khâu an toàn ưu tiên `DANGER`/`Halt` hơn lệnh cử chỉ.
    - **Mặc định `enable_target_lock` mâu thuẫn:** `gesture_node.py` khai báo `True`, `gesture_params.yaml` đặt `false` (cố ý từ mục 22). Chạy bằng launch thì tắt, `ros2 run` không nạp yaml thì bật.
    - Dự báo hiện là Kalman, **không phải mô hình học sâu**; chỉ nên thêm mô hình học khi `eval_trajectory` cho thấy nó thắng Kalman trên dữ liệu thật.
    - Chưa có test cho `TargetSelector`, `CommandFilter`, `CameraModel`, `TrajectoryPredictor` (đều Python thuần, test được ngay).
    - Chi tiết từng mục ở [src/human_detection/docs/KIEN_TRUC.md](ros2_amr_UI-main/src/human_detection/docs/KIEN_TRUC.md).

### 2026-12-17

32. **Lấy bản 7 lớp của Trang (commit `6102aac`, 16/12): thêm Start, End.** Merge `--ff-only trang/main` vào nhánh `trang`.
    Model `v4_7cls` (train từ đầu): test 98,5% (130 clip), val 100%. Số trên `/gesture`: 0–5 như cũ (5 = None), Start = 6, End = 7.
    Dữ liệu robot 7 lớp (332 clip) chép từ `~/Downloads/robot_gesture_data/real/robot` vào `Dataset/Dataset_Used/real/robot`
    (230 clip đã có giống hệt, thêm 102 clip mới); `annotations/all7_*.txt` chép vào `Dataset_Used/annotations/`.
33. **Lỗi khi test camera (RealSense D435i cắm laptop): đứng thả tay thì model đoán Start > 90%.**
    Nguyên nhân: không có lớp "không làm gì", và clip Start có khoảng nửa thời gian là thả tay (tay ở ngực chỉ ~1,1–3,3 s trong 5 s).
    Sửa bằng dữ liệu (script và log ở `Dataset_Used/_tools/`):
    - **Start tua chậm**: đo độ cao cổ tay từng khung (`do_tay.py`: YOLO + MediaPipe, r = (y_hông − y_cổ tay)/(y_hông − y_vai)), kéo đoạn tay ở ngực
      ra khoảng 0,6–4,4 s (`tao_start.py`, chậm 1,1–1,8 lần). Thay 21 clip Start tập train (S11–S13), giữ tên file; bản gốc cất ở
      `Dataset/Start_goc_truoc_tua_cham/`. Đo lại: mọi đoạn 3,2 s có trung bình 83% khung tay ở ngực.
    - **Lớp None**: 50 clip 5 s (`tao_none.py`, nguồn ngẫu nhiên seed 0, trừ Start): đoạn thả tay đầu + cuối của cùng một clip gốc, lặp tới–lui.
      Vào tập theo người của clip gốc: train 15, val 14, test 21.
    - `training/rocog_labels.py`: thêm `"None"` (lớp 7). File chia `all8_*.txt` (225 / 92 / 151 clip).
    - Trích lại khung xương toàn bộ vào `data/keypoints_robot8` (468 clip, ~50 phút CPU; log `data/extract_robot8.log`).
      Phải trích hết vì máy này không có `keypoints_robot7` của Trang. Cần `weights/pose_landmarker_lite.task` (chép từ gói ROS) và `--yolo <gói ROS>/models/best.pt`.
34. **Train `v5_8cls`** (CPU, cấu hình giống hệt v4; chi tiết và lệnh ở `checkpoints/v5_8cls/GHI_CHU.md`): chọn epoch 35, val 100% (92 clip),
    **test 98,0% (151 clip), macro-F1 97,5%**. Trên 35 clip None (val + test): **v4 đoán Start 35/35, v5 đoán None 35/35**.
    Lỗi còn lại: Halt → End 2 clip, MoveForward → End 1 clip (đều S17). Log: `train.log`, `log.csv`, `test.log`, `results_*.json`.
    Đã chép vào gói ROS để test camera.
35. **Test camera với v5: End bị nhầm với MoveForward** (End = khoanh tay chữ X trước ngực; MoveForward = hai tay lên ngực vẫy vào; trên khung xương 2D
    gần giống nhau). Tua chậm End như Start (`tao_start.py . End`): thay 22 clip End tập train (S11–S13), bản gốc cất ở `Dataset/End_goc_truoc_tua_cham/`;
    bỏ qua S11_take01/02 (khung xương 66% / 36%) và S13_take05 (đã đủ dài). Trích lại 22 clip vào `data/keypoints_robot8_v6` (copy của `keypoints_robot8`).
    **Train `v6_8cls`** (cấu hình như v5): test **98,7%, macro-F1 99,0%** (v5: 98,0% / 97,5%); End không còn nhầm; còn Halt → MoveForward 2 clip (S17).
    Chi tiết: `checkpoints/v6_8cls/GHI_CHU.md`. Đã chép thành `models/ddnet_gesture.pt` (bản v5 giữ ở `models/ddnet_gesture_v5_8cls.pt.bak`).

36. **Test camera v6 (cửa sổ `Dataset_Used/_tools/test_cam_gui.py`: xem camera + xác suất, SPACE đếm ngược 3-2-1 rồi quay; lưu `Dataset/test_cam/lan_*`).**
    Lượt `lan_150537` (làm đúng động tác): None, MoveForward (0,92–0,96), MoveInReverse (0,75–0,85), Halt, Right, Left, Start, End đều đúng.
    (Lượt `lan_144908` MoveForward bị lẫn là do làm sai động tác.) **Halt luôn chỉ ~0,80–0,83**, sát ngưỡng 0,8 nên lệnh Halt chập chờn.
    Nguyên nhân có thể: Halt nhiều clip nhất nên trọng số lớp chỉ 0,48, và trộn hai nguồn (robot 2 m + RoCoG 10 m); MoveInReverse cũng vậy (0,64).
    **Sửa bộ lọc lệnh:** thêm `halt_conf_threshold` (0,6) vào `command_filter.py`, `gesture_node.py`, `gesture_params.yaml`; `conf_threshold` 0,8 → 0,7.
    Chạy lại 3 lượt quay qua bộ lọc mới: Halt không còn chập chờn, lên sớm hơn ~0,6–1 s. Cập nhật README, `docs/INTERFACE.md`.

37. **Thử `v7a_canbac2` (lúc đầu tên `v7_8cls`): trọng số lớp nhẹ hơn** (thêm tùy chọn `--class-weight-power`, chạy 0,5; mặc định 1 như cũ). Test 98,0% (v6: 98,7%);
    trên video `lan_150537`: Halt 0,80 → 0,86 nhưng MoveInReverse 0,72 → 0,69 (đúng 92% → 81%). **Không dùng**, giữ v6 + ngưỡng mới.
    Chi tiết: `checkpoints/v7a_canbac2/GHI_CHU.md`. (Đã bàn bỏ Start, dùng động tác End làm một cử chỉ bật/tắt: quyết định không làm.)

38. **Đánh giá trọng số lớp và thử `v7_khong_rocog`: bỏ hết clip RoCoG (`real/ground`), chỉ dùng dữ liệu robot.**
    - **Trọng số lớp tính thế nào:** w = N / (K · n_lớp) (N tổng clip train, K số lớp, n_lớp số clip của lớp): lớp nhiều clip thì trọng số nhỏ.
      Trọng số của các model: v4 (7 lớp) MF 1,67 / Halt 0,51 / MIR 0,70 / Left 1,50 / Right 1,30 / Start 1,36 / End 1,20;
      v5, v6 MF 1,84 / Halt 0,48 / MIR 0,64 / Left 1,38 / Right 1,20 / Start 1,26 / End 1,11 / None 1,84;
      v7a (căn bậc hai, mục 37) 1,26 / 0,64 / 0,74 / 1,09 / 1,01 / 1,04 / 0,97 / 1,26.
      Căn bậc hai là cách làm "nhẹ tay" hay dùng (He & Garcia 2009; Cui và cs. CVPR 2019; Mahajan và cs. ECCV 2018), mức 0,5 là chọn theo kinh nghiệm.
    - **Halt và MoveInReverse trọng số thấp vì có thêm RoCoG** (Halt 44 clip, MoveInReverse 42 clip; các lớp khác không có). Clip train
      (`all8_train` → bỏ RoCoG): Halt 58 → 34, MoveInReverse 43 → 21, các lớp khác giữ nguyên (MF 15, Left 20, Right 23, Start 22, End 25, None 15).
      Trọng số mới (công thức như v6): MF 1,46 / **Halt 0,64** / **MIR 1,04** / Left 1,09 / Right 0,95 / Start 0,99 / End 0,88 / None 1,46
      (căn bậc hai: 1,18 / 0,78 / 1,00 / 1,02 / 0,95 / 0,97 / 0,91 / 1,18). Bỏ RoCoG thì dữ liệu gần cân bằng, nên dùng công thức như v6.
    - **Sửa lỗi:** tùy chọn `--class-weight-power` thêm ở mục 37 vô tình chuẩn hóa lại trọng số cả khi power = 1 (MF ra 1,51 thay vì 1,84).
      Sửa `gesture_dataset.class_weights`: chỉ chuẩn hóa khi power ≠ 1; power = 1 cho đúng số của v5, v6. v6 không bị ảnh hưởng (train trước khi thêm).
      v7a không bị ảnh hưởng (power 0,5 vẫn chuẩn hóa như lúc train).
    - File chia mới `annotations/robot8_{train,val,test}.txt` (179 / 80 / 123 clip) = `all8_*` bỏ các dòng `real/ground`.
      Lưu ý: test chỉ còn người của nhóm (S16, S17), không còn người lạ RoCoG, nên so với v6 phải chạy v6 trên cùng `robot8_test`.
    - Train `v7_khong_rocog` (cấu hình như v6, `--train-splits robot8_train --val-split robot8_val`): epoch 88, val 100% (80 clip).
      **Test `robot8_test` (123 clip): v7 99,2% / F1 99,0%, v6 98,4% / 98,9%.** Test `all8_test` (có RoCoG, 151 clip): v7 96,7% (MoveInReverse → Start
      4 clip RoCoG), v6 98,7%. Video camera `lan_150537` (p TB, EMA 0,5, cách tính như mục 36, 37): **Halt 0,80 → 0,87, MoveInReverse 0,72 → 0,80**
      (qua ngưỡng 74% → 81%), MoveForward 0,89 → 0,92, Start đúng 96% → 100%, End qua ngưỡng 92% → 100%, các lớp khác ngang hoặc nhỉnh hơn; không lớp nào kém đi.
      Kết luận: ở ~2 m tốt hơn v6; người đứng xa (kiểu RoCoG ~10 m) kém hơn, nhưng robot không cần nhận lệnh ở 10 m. Chi tiết: `checkpoints/v7_khong_rocog/GHI_CHU.md`.
      (v6 chấm thêm trên `robot8_test`: `checkpoints/v6_8cls/test_robot8_test.log`.)

39. **Chọn `v7_khong_rocog` làm model chính** (bỏ qua v5, v6, v7a). Chép thành `models/ddnet_gesture.pt` (md5 8875f7b5…), build lại gói;
    v6 giữ ở `models/ddnet_gesture_v6_8cls.pt.bak` (không đưa lên git). Đưa lên repo của Trang (nhánh `trang`, trên `6102aac`): code train
    (lớp None, `--class-weight-power`), ngưỡng Halt 0,6 / các lớp 0,7, model v7, `checkpoints/v7_khong_rocog/` (không có `last.pt`), nhật ký.
    Không đưa: checkpoint v5, v6, v7a; dữ liệu (`Dataset/` bị gitignore: 50 clip None, Start/End tua chậm, `annotations/robot8_*`, `all8_*`) phải gửi riêng.

### 2026-12-23

> Số mục 32–38 bị dùng hai lần (ngày 05/11 và 17/12, do hai nhánh nhật ký ghép lại). Từ đây đánh số tiếp từ 40.

40. **Ghi bù: những gì đã đổi trong gói ROS từ 05/11 đến 17/12** mà nhật ký chưa ghi (tổng hợp từ code, ghi chú trong file cấu hình và các file kết quả, không phải ghi lúc làm):
    - **Định vị bằng depth + odom:** `depth_locator.py`, `odom.py` thay `camera_model.py` (ước lượng từ bbox). Vì vậy các mục 33, 37 của ngày 05/11 về `robot_vx`, `use_ground`,
      `camera_model.yaml` **không còn áp dụng**: chuyển động robot đã được bù bằng `/odom`.
    - **Thông số camera trước của robot** (D435i, 640×360, `camera_intrinsics.log` ngày 01/12): fx 454,14, fy 453,86, cx 328,92, cy 186,52. Vị trí lắp đã đo: x 0,29735 m, y 0, z 0,1445 m.
    - **IMM thay Kalman CV:** `imm_predictor.py` (CV + CA + CT). Đo trên `quy_dao.csv` (03/12, 5.355 quan sát): sai số 2 s 0,229 m, Kalman CV 0,235 m. `accel_std` 0,5 → 0,3.
    - **McByte++** (mask EdgeTAM + ReID OSNet-AIN) để giữ ID khi người ra khỏi khung rồi quay lại. Hai lần đo với camera, 2 người: quay lại đúng ID 8 và 7 lần,
      vắng lâu nhất 11,1 s, mỗi lần thừa 1 ID (`mcbytepp.txt`, `mcbytepp_v2.txt`).
    - **Khoá người chủ bật mặc định:** khoá bằng `Start`, nhả bằng `End`; `hand_activity.py` tìm ai đang giơ tay; người chủ vắng dưới 10 s vẫn giữ quyền.
    - `UNKNOWN` + `status` khi thiếu dữ liệu; `/perception/status`; chế độ nhẹ khi không có người.
41. **Dọn gói ROS, chỉ giữ McByte++ và IMM.** Xoá ByteTrack / BoT-SORT / Deep OC-SORT, `id_keeper`, `kalman_cv`, `trajectory_predictor`, `tracking_demo` cùng config, test, file kết quả
    và 2 trọng số ReID không dùng. ReID chuyển vào `tracking/mcbytepp/`. So trước/sau: IMM giống hệt trên 2.500 frame của `quy_dao.csv`, McByte++ giống hệt trên 150 frame của `cross.mp4`.
42. **Sửa `camera_info` cho đúng camera robot:** node camera trong repo dùng `/image_front/camera_info`, bản đo trên robot là `/camera_info`. `trajectory_node` nhận cả hai, dùng topic đầu tiên
    có dữ liệu, chỉ nhận `frame_id` = `camera_front_link`, và cảnh báo khi phải dùng `intr_*` trong yaml. Script test camera cắm máy vẫn đọc thông số từ chính camera đó. Thêm `test_trajectory_node.py`.
43. **Bỏ ByteTrack ở thư mục train.** `demo_camera` và `robot_control` dùng chung McByte++ của gói ROS; mất người quá 5 frame không còn xoá bộ nhớ ReID. Xoá bản sao thừa `checkpoints/gesture/`.
    Chạy thử v7 + McByte++ trên `cross.mp4`: ~8 FPS (CPU, không mask), ~4 FPS (GPU, có mask), hai lượt chạy cùng lúc. Trích dữ liệu train không đổi. Chưa thử với webcam.
44. **Rà lại cách các phần nối nhau:** tìm người, tracking, cử chỉ chạy nối tiếp trong một luồng của `gesture_node`; quỹ đạo ở `trajectory_node`; nối với nhau qua `track_id`.
    Robot cần có `/odom` (repo không có node publish). Xem `docs/KIEN_TRUC.md` mục 0.
45. **Tính lại mức nguy cơ với tham số hiện tại:** σ ở 2 s giảm từ ~2,0 m xuống ~0,9 m, nên người đi thẳng vào robot 1 m/s từ 3,5 m nay là `WARN` (tài liệu cũ ghi `DANGER`); `DANGER` từ 3,0 m.
    Bảng đầy đủ ở `docs/KIEN_TRUC.md` mục C2. Mới tính bằng mô phỏng.
46. **Cập nhật tài liệu:** viết lại các phần tracking/quỹ đạo trong `docs/KIEN_TRUC.md`, `docs/KIEN_TRUC_CHI_TIET.md`; sửa số lớp, ngưỡng, khoá người chủ trong các README và tài liệu topic;
    thêm ghi chú vào các báo cáo huấn luyện (giữ nguyên số liệu cũ). `docs/KIEN_TRUC_CHI_TIET.docx` chưa tạo lại.
    Test: 64/64 qua. Đã đưa code lên GitHub (`766f0a4`, `3f4c54c`). **Chưa chạy node ROS thật** (máy này không có ROS).

47. **Bỏ hết phần điều khiển robot, chỉ xuất topic.** Robot đi thế nào là phần motion planning của người khác. Đã xoá: publish `/cmd_vel`, `enable_cmd_vel`, `cmd_vel_topic`,
    bảng cử chỉ → vận tốc (`GESTURE_TO_MOTION`), và `apps/robot_control.py`. Các mục cũ nhắc tới những phần này chỉ còn giá trị lịch sử.
    Giữ việc **đọc** `/odom` (tracking và quỹ đạo cần). Hướng dẫn cho bên motion planning: `docs/INTERFACE.md` mục 7.

48. **Kéo bản của Trang về máy kiệt (`766f0a4` → `231d6f9`) và kiểm tra.** Build lại gói phải xoá `build/human_detection` và `install/human_detection`
    (link cũ tới `bytetrack_person.yaml` đã bị xoá làm `colcon build` lỗi); **trên robot cũng phải làm vậy**. Test 64/64 qua.
    - **Đo tải trên laptop** (i7-11800H, 16 luồng; `video_publisher` phát clip robot 30 FPS lặp lại + `people_tracking.launch.py`, 1 người, ~30 s):
      `gesture_node` CPU TB 544% (max 720%), RAM ~600 MB; `trajectory_node` 6%, 75 MB; `/gesture/raw` ~15 Hz (chỉ xử lý ~một nửa số khung 30 FPS).
      Riêng tracking trên CPU 4 luồng (video `lan_150537`): ByteTrack thuần 13,7 ms/khung, McByte++ có ReID 22,9 ms/khung (ReID thêm ~9 ms).
      Robot là Intel Core Ultra 5 125U (14 luồng, 30 GB RAM, còn trống ~26 GB): RAM không đáng lo, CPU cần đo thật; nếu chiếm nhiều thì giới hạn `OMP_NUM_THREADS`.
    - **Lưu ý về `so_sanh.txt`:** khi người đang đi, cả IMM lẫn Kalman đều kém hơn "giả sử đứng yên" (1 s: 0,725 / 0,710 m so với 0,469 m),
      ngược với `imm_test.txt` (0,385 m so với 0,491 m). Cần hỏi Trang lượt đo nào đúng điều kiện.
    - **Web HMI trên robot** (`~/projects/ROBOT_HMI`, nhánh `codex/combine-total`, CHƯA commit, chưa build lại web): thêm `Start` (6), `End` (7) vào
      `packages/contracts/src/gesture.js`, nhãn "Bắt đầu"/"Kết thúc" vào `frontend/src/utils/gestureStatus.js`, sửa 2 test tương ứng (17/12).
      Trước đó web hiện "Không xác định" khi nhận 6, 7. Chưa chạy được test của web (phải nạp node qua nvm).
    - Đã chép `test_cam_gui.py` lên robot (`~/projects/human_detect/test_cam_gui.py`) để chạy cửa sổ test ngay trên màn hình robot.
    - Soạn `KE_HOACH_TEST_ROBOT.md`: phiếu test trên robot (khoảng cách 1–5 m, góc, người mới, ánh sáng, báo động giả, nhiều người) và tên các chỉ số
      (Accuracy, Recall, Precision, F1, false alarm rate, detection/release latency). Cần thêm case khoá người chủ (Start/End, người chủ ra khỏi khung rồi quay lại).

49. **Đưa bản `231d6f9` lên robot (24/12), chưa chạy node.** `~/projects/human_detect`: `git merge --ff-only trang/main` (trước đó ở `bd21749`, không có file sửa),
    xoá `build/ install/ log/` của gói rồi `colcon build --symlink-install`: thành công; model vẫn `8875f7b5…`; venv robot có `lap`, scipy 1.11.4, torchvision 0.29.1+cpu;
    test 64/64 qua trên robot. **Camera của nhóm trên robot (`~/projects/ros2_ws/src/camera`) chưa có depth** (không có `RS2_STREAM_DEPTH`, chỉ `/camera_info`):
    `/depth_front` sẽ không có, nên `trajectory_node` không định vị được người bằng mét (`collision_risk` ra `UNKNOWN`); cử chỉ và tracking không bị ảnh hưởng.

50. **Cửa sổ test (`test_cam_gui.py`) hiện tracking và khoá người chủ** (đã chép lên robot). Lý do: khi chưa Start, model vẫn chạy cho ứng viên nên thanh
    xác suất vẫn "nhận" động tác, dễ tưởng khoá không chạy (log robot cho thấy lúc SEARCHING `/gesture` chỉ ra Halt/None, đúng thiết kế).
    Thêm: khung + nhãn "ID n" của mọi người từ `/people/tracks`, phân biệt bằng màu (xanh lá = người chủ, vàng = ứng viên, cam = đang giơ tay, xám = người khác; lấy từ
    `/people/target_id`, `/perception/status`), dòng `Khoa: SEARCHING/LOCKED/LOST`, dòng "chan X: chua lam Start"; lượt quay lưu thêm `tracks.jsonl`.
    Đã thử bằng video `lan_150537` qua `people_tracking.launch.py`: Start → LOCKED (ID 1), End → SEARCHING.

51. **Rà code camera trên robot (25/12, chỉ đọc).** Có 3 nguồn: (1) gói `camera` của nhóm `~/projects/ros2_ws/src/camera` (đang dùng): chỉ luồng màu,
    **không có depth**, `fps: 15`, `front_camera_info_topic: /camera_info`, có `rear_camera_info_topic`; workspace có **6 file sửa chưa commit** (+288/−39 dòng);
    (2) bản của Trang `~/projects/human_detect/ros2_amr_UI-main/src/camera`: **có depth** (`front_enable_depth: true`, `/depth_front`, căn theo ảnh màu),
    `fps: 30`, chưa build; khác bản nhóm 227 dòng (`intel_camera_node.cpp`) và 141 dòng (`camera_handler.cpp`), thiếu các sửa đổi mới của nhóm → không ghi đè được, phải gộp;
    (3) driver chính thức `realsense2_camera` đã cài trong `/opt/ros/jazzy` (xuất được depth đã căn, nhưng tên topic khác và tranh camera với node của nhóm).
    Topic đang có trên robot: `/image_front`, `/image_rear`, `/camera_front/camera_info`, `/camera_rear/camera_info`; không có depth, không có `/odom`.

52. **Build gói camera của Trang trên robot, tách riêng, chưa gộp, chưa chạy (25/12).** `~/projects/human_detect/ros2_amr_UI-main/src/camera`:
    `colcon build --symlink-install` trong thư mục gói (giống cách build `human_detection`), xong trong 11 s, ra
    `src/camera/install/camera/lib/camera/intel_camera_node`. Cấu hình đã cài: `front_enable_depth: true`, `/depth_front`,
    `/image_front/camera_info`, `fps: 30`. **Không đụng** gói camera của nhóm (`~/projects/ros2_ws`), không chạy node nào.
    Lúc build có thể robot đang chạy việc khác của nhóm (chưa kiểm tra); build chỉ ghi vào thư mục của mình.
    Khi test: tắt camera của nhóm rồi chạy
    `source /opt/ros/jazzy/setup.bash && source ~/projects/human_detect/ros2_amr_UI-main/src/camera/install/setup.bash && ros2 launch camera camera.launch.py`;
    test xong tắt và bật lại camera của nhóm. Hai gói cùng tên `camera`: chỉ source MỘT trong hai install trong cùng terminal.

53. **Đo CPU trên laptop, dựng lại bản gesture cũ, ghi lệnh chạy vào README (25/12).**
    - Đo khi chạy đủ (camera D435i cắm laptop 30 fps + `people_tracking.launch.py` + giao diện test), i7-11800H 16 luồng:
      `gesture_node` ~630–685% (≈ 6,5–7 luồng), ~620 MB; `test_cam_gui.py` ~190%, 150 MB (chỉ dùng khi test);
      `intel_camera_node` ~28%, 65 MB; `trajectory_node` ~10%, 120 MB. Cả máy bận ~63%, RAM dùng 7/62 GB.
    - Bản gesture cũ (trước khi có ReID, khoá người chủ và quỹ đạo) = commit `bd21749` (DD-Net v7 8 lớp + ByteTrack, khoá tắt):
      `git worktree add --detach ../human_detect_v7_cu bd21749`, build `human_detection` riêng ở đó, không đụng code mới.
      Chạy thử 30 s: khởi động đúng (`bytetrack_person.yaml`, "Khoa nguoi chu: tat", model md5 `8875f7b5…` = v7).
      Bản này build không ghi đường dẫn venv vào node, nên phải `source ~/kiet/human_detect/gesture_venv/bin/activate` trước khi launch.
    - Tắt ReID trên bản mới (không cần về bản cũ): `reid_backend: none` trong `config/mcbytepp_person.yaml` (chưa làm).
    - README gốc: thêm mục chạy 3 terminal trên laptop, chạy bản cũ, chạy trên robot, VNC.

54. **Báo cáo phần tích hợp (28/12): `bao_cao/BAO_CAO_TICH_HOP.docx` + `.pdf`, 37 trang, 14 hình, 13 bảng.**
    Cùng khung với báo cáo 3.5.2 (mẫu `m122.docx`), mã dựng ở `~/Documents/bao_cao_ros2_src/tich_hop/` (xem `README.txt` trong đó).
    Nội dung: kiến trúc 2 node, ROS 2 (topic, QoS, tem thời gian, 2 luồng), McByte++ (Kalman, IoU, Hungarian, ghép 3 lượt, CMC ORB, ReID OSNet-AIN, EdgeTAM),
    khoá người chủ + quét giơ tay, nối vào cử chỉ, định vị depth + odom, Kalman/IMM (CV, CA, CT), nguy cơ va chạm, tiết kiệm tài nguyên, giao diện topic,
    triển khai trên xe, trích mã nguồn, hạn chế. Số liệu lấy từ `docs/KIEN_TRUC_CHI_TIET.md`, `KIEN_TRUC.md`, nhật ký (không tự đặt số mới).
    Hình gốc kèm nguồn: ByteTrack Fig. 2 (arXiv 2110.06864), OSNet Fig. 2 (arXiv 1905.00953), sơ đồ McByte++ (kho mã), xác suất mô hình IMM (kho IMM-Pedestrian-Tracking).
    Ảnh thật: chạy `live_mcbytepp_test` (CPU, không mask) trên `test_cam/lan_150537/video.mp4`: 423 khung, 417 có người, 1 ID, không đổi ID; YOLO 18,0 ms, ReID + ghép 9,3 ms.
    Bìa ghi "6. Nhận dạng / 6.4 ..." giống báo cáo cử chỉ (đoán, cần xác nhận mã công việc); tên thành viên để trống.
    Tải 15 bài báo gốc vào `bao_cao/tai_lieu_goc/` (danh sách trong `DANH_SACH.md`).
55. **Viết lại phần lý thuyết báo cáo tích hợp theo cách trình bày của bài báo gốc (28/12): 47 trang, 20 hình, 15 bảng, 44 công thức.**
    - ROS 2 (theo Macenski 2022): các lớp rclpy → rcl → rmw → DDS, topic/service/action, các chính sách QoS (reliability, durability, history); thêm bảng QoS thật của mô-đun (ảnh: best effort, keep last 1; depth/odom: `sensor_data`; kết quả: reliable, 10).
    - Theo dõi: trạng thái Kalman của SORT [u, v, s, r, u̇, v̇, ṡ] và bản 8 số trong mã; IoU + Hungarian, IoU_min; DeepSORT (Mahalanobis, ngưỡng 9,4877, cosine với 100 mẫu, cascade); mã giả BYTE (Thuật toán 1); CMC có điều kiện của McByte++ (affine ORB + RANSAC, thu nhỏ ảnh 4 lần, giữ ước lượng tin cậy gần nhất; mã: co giãn 0,70–1,40, dịch ≤ 25% ảnh; biến đổi trạng thái `I4 ⊗ A`).
    - OSNet: Lite 3×3, khối dư đa tỉ lệ, cổng AG + đạo hàm, bảng kiến trúc (2,2M tham số); OSNet-AIN: IN, tìm kiến trúc bằng Gumbel-Softmax; ReID của McByte++ (công thức 4–7, tốt nhất của nhau, chốt trễ); EdgeTAM (2D Spatial Perceiver), mc/mf và công thức sửa chi phí.
    - Stereo: z = f·B/d, sai số ∝ z² (Keselman 2017) làm cơ sở cho σ = σ0 + k·Z².
    - IMM (theo báo cáo Eliassen và cộng sự): phương trình liên tục CV/CA/CT, rời rạc hoá e^{AT}, Van Loan, Q của CA, ω suy từ v và a, đủ 4 bước có số hạng bất đồng, log-likelihood.
    - Thêm 6 hình gốc (ROS 2 Fig. 1–2, OSNet Fig. 3–4, McByte++ Fig. 2, EdgeTAM Fig. 3). Sửa tên tài liệu IMM thành "Pedestrian motion estimation using EKF-, iEKF-, and UKF-based IMM estimators".
    - Hình/bảng/công thức/mục trong `content.py` giờ tự đánh số: viết `{H:tên_ảnh}`, `{B:khoá}`, `{E:khoá}`, `{M:khoá}`. Không thay đổi số liệu cũ.
56. **Sửa cách trình bày công thức trong báo cáo tích hợp (28/12, user chê kiểu viết một dòng `a / ‖a‖, (1/N)·∑...` khó đọc): 49 trang.**
    - Phân số viết thành tử/mẫu thật, dấu ngã/chấm đặt trên chữ, chuẩn ‖x‖ và căn bậc hai đúng ký hiệu; mỗi công thức một dòng (nhiều dòng chung một số).
    - Mỗi công thức nằm trong bảng ẩn viền 3 cột (công thức ở giữa, số bên phải) để hiển thị cỡ đầy đủ; tên hàm (sim, avg, exp, log) để chữ đứng.
    - Cú pháp trong `content.py`: `\f{tử}{mẫu}`, `\t{x}` (ngã), `\d{x}` (chấm), `\n{x}` (‖x‖), `\r{x}` (căn), `;;` xuống dòng. Không đổi số liệu.
57. **Đo tài nguyên trên robot (28/12, 15:38–15:43, chạy cùng camera depth của Trang).** Máy có 14 lõi. `gesture_node` dùng 85–92% của 1 lõi
    (≈ 6% cả máy), RAM 573–609 MB; `intel_camera_node` 27–29%; `trajectory_node` 7,5–8%. Phần của mình tổng ≈ 9% CPU, 0,8 GB RAM; cả máy dùng 22–42%.
    **`/people/tracks` chỉ 2,2–2,7 Hz khi có người** (`/perception/status` báo 1–3 fps): bị nghẽn ở một luồng. Cần xử lý tốc độ trước khi test gesture/ReID.
    Chưa lấy được chi tiết thời gian từng bước (ms), lệnh để lấy:
    `ros2 topic echo /perception/status --once --full-length | sed -n "s/^data: '\(.*\)'$/\1/p" | python3 -m json.tool`.
58. **Sửa báo cáo camera 3.4.3 và 3.5 cho thống nhất (28/12, theo phiếu nhận xét: lệch thời điểm chụp, tên hàm đọc ảnh, kích thước ảnh, số hình/giây; thêm mã nguồn đầy đủ).**
    - Chuẩn chung: lớp `CameraHandling` **đang chạy trên robot** (`~/projects/ros2_ws/src/camera`, bản sao ở scratchpad `cam_full/`): 640×360, 15 fps,
      một hàng đợi 5 ảnh, `get_latest_frame`, `get_new_frame(timeout_ms=100)`, `get_intrinsics(K,D)` và `get_intrinsics(rs2_intrinsics&)`, hàm tạo nhận `rs2::context`,
      chờ khung 200 ms, 3 s không có ảnh thì dừng để node mở lại; nhãn thời gian: miền SYSTEM_TIME/GLOBAL_TIME → giờ của SDK, còn lại → giờ máy; C++17.
      Báo cáo 3.4.3 bản Trang gửi (có phụ lục) lại tả bản SLAM (`slam/camera_handler`, 640×480@30, bộ đệm hai lớp, `get_frame_near`, `start_external`, `push_frame`, chờ 5 s).
    - `3.4.3.Camera algorithm report(3)_sua.docx/.pdf` (29 trang): sửa Bảng 1, 2, 4, 5, các mục 2.4.1–2.4.3, 2.5.1–2.5.2, 2.5.4–2.5.7, Thuật toán 1–2, kết luận;
      giữ nguyên lý thuyết SDK (miền thời gian, Theil–Sen, cơ chế đồng bộ của SDK). Vẽ lại Hình 5–10 (cùng kiểu màu cũ), bỏ Hình 11 cũ (ví dụ `get_frame_near`),
      Hình 12 → 11. Phụ lục A.1/A.2 thay bằng mã robot (82 + 199 dòng) kèm giải thích theo số dòng. Tài liệu [12] đổi sang ISO/IEC 14882:2017. Cập nhật mục lục, số trang.
    - `3.5_..._sua.docx/.pdf` (45 trang, từ bản gộp gốc): mục 2.3 vốn đúng với robot, chỉ thêm tên hàm (`CameraHandling`, `start`, `pollAndPublish`, `is_running`,
      `get_latest_frame`, trường `timestamp`), ô 3.5.2 của Bảng 2.1.2 ghi tên tệp; thêm "PHỤ LỤC. MÃ NGUỒN CHƯƠNG TRÌNH DRIVER CAMERA" và mục lục. User thấy 8 tệp là thừa (sau còn thêm mã động cơ, LiDAR) → chỉ giữ `intel_camera_node.hpp/.cpp` (524 dòng), `camera_handler` dẫn chiếu sang phụ lục 3.4.3; tên mục ngắn `PL.1. include/intel_camera_node.hpp`; bỏ chữ "toàn văn". 38 trang.
      Bỏ cách cũ (thêm mục 2.3.6 so sánh hai bản). Động cơ (3.5.1) và LiDAR/IMU (3.5.3) chưa thêm phụ lục (người khác viết).
    - Script: `~/Documents/bao_cao_ros2_src/sua_camera/` (`sua343.py`, `sua35b.py`, `pages.py` tính số trang mục lục, `mk.py` + `.dot` vẽ hình). PDF dựng bằng `x2t.sh`.

59. **App Android chụp ảnh từ RealSense để thu dữ liệu biển báo (29/12, mảng mới: nhận diện biển báo).** User muốn cắm D435i vào điện thoại qua OTG thay vì cầm laptop.
    - APK: `~/Documents/realsense_android/ChupAnh_RealSense.apk` (17,6 MB, arm64, Android 7+, package `com.kiet.chupanh`). Chưa thử trên điện thoại thật.
    - Mã: module `examples/chupanh` trong `~/Documents/realsense_android/librealsense/wrappers/android` (librealsense v2.59.2). Chỉ bật luồng màu RGB8 15 fps; nút đổi 640×360 / 1280×720 / 1920×1080; nút CHỤP hoặc phím âm lượng; "Liên tục" = 2 ảnh/giây; lưu JPEG 95 vào `Pictures/RealSense_BienBao/BB_<thời gian>.jpg`.
    - Build lại: `cd` vào thư mục wrapper trên, `GRADLE_OPTS=-Djava.net.preferIPv4Stack=true ~/Documents/realsense_android/gradle-8.11.1/bin/gradle :examples:chupanh:assembleRelease`.
    - Đã sửa trong mã Intel: `Option.java` dòng 101 thừa `;` (lỗi biên dịch); `abiFilters` chỉ còn `arm64-v8a`. App phải khai `ndkVersion` thì Gradle mới strip `librealsense2.so` (218 MB → 15 MB).
    - Lỗi môi trường: mạng LAN không có IPv6 nên curl/Gradle/`sdkmanager` treo; phải ép IPv4 (`curl -4`, `-Djava.net.preferIPv4Stack=true`). `sdkmanager` mới gọi `android-cli` (bỏ qua cờ Java) nên NDK r28 và CMake 3.22.1 phải tải zip tay vào `~/Android/Sdk/ndk/28.0.13004108` và `~/Android/Sdk/cmake/3.22.1`.

60. **Đưa quỹ đạo vào `test_cam_gui.py`, test cả 3 phần cùng lúc (29/12).** Gộp `f839cc5` rồi sửa tiếp trên bản đó:
    - Giao diện thêm cột bản đồ quanh robot (quỹ đạo, nguy cơ, pose từ odom), báo thiếu gì kèm topic đang có; mỗi lượt quay lưu thêm `traj.jsonl`, `test.csv`, `quan_sat.csv`, `bao_cao.txt`.
      Phần tính ở `tools/robot_test_core.py`. Chạy bằng `python -m human_detection.tools.test_cam_gui <thư mục>`.
    - `people_tracking.launch.py` nhận `odom_topic`, `cam_*`. `trajectory_node` nhận thêm `/camera_front/camera_info` (tên của nhóm, mục 51).
    - Test 74/74 qua với ROS giả lập, có trường hợp 2,5 Hz. **Chưa chạy trên ROS / robot thật**; còn vướng `/odom` (mục 51) và tốc độ 2–3 Hz (mục 57).

## Trạng thái hiện tại

- [x] ROS 2 Jazzy cài xong; thư viện Python nằm trong venv `~/gesture_venv`
- [x] `colcon build` thành công (build trong venv)
- [x] `gesture_node` chạy được qua ROS **trong venv** với video test và nhận đúng cử chỉ
- [x] Đã viết `requirements.txt` và `setup_venv.sh`, đã test trên laptop
- [x] Đã gỡ các gói cũ cài kiểu `pip --user` trong `~/.local` (laptop gọn, chỉ còn venv)
- [x] Đã chốt cách triển khai: workspace riêng `~/gesture_ws` trên robot (mục 13)
- [ ] Chép package lên robot, chạy `setup_venv.sh` và build (chờ robot rảnh)
- [ ] Thống nhất với nhóm: tên topic, mức dùng CPU (xem Ghi chú)
- [ ] MoveForward và MoveInReverse đôi khi nhầm lẫn nhau, cần thử với người thật
- [ ] Chưa test với người thật đứng trước camera robot
- [x] Bỏ `/cmd_vel` khỏi gói: chỉ xuất topic, chuyển động do motion planning xử lý (mục 47); [ ] gửi họ `docs/INTERFACE.md` mục 7
- [x] Bám người, né người: không thuộc phần này. Đã xuất đủ ID, vị trí, quỹ đạo của người chủ cho motion planning
- [x] Tracking McByte++ + khoá người chủ (`Start`/`End`) + quỹ đạo IMM: đã viết, 64 test logic qua (mục 40–42)
- [ ] Chạy `colcon build` và thử `people_tracking.launch.py` trong ROS (gesture_node đã sửa nhiều, trajectory_node mới)
- [ ] Thử với người đi thật (video RoCoG chỉ có người đứng): chỉnh `accel_std`, `reid_sim_thresh`, `track_buffer`, `candidate_dwell_sec`
- [x] Đo vị trí lắp và thông số nội của camera trước robot (mục 40); [ ] còn **góc cúi / góc quay** (tạm để 0)
- [x] Cài thư viện train trên máy `trangto` (mục 18) và viết `record_node` có nút tạm dừng / thủ công (mục 19)
- [x] Làm sạch dataset robot (230 clip), bỏ lớp None/FollowMe, sửa `person_crop.py`, chia theo người (mục 21)
- [x] Trích keypoint vào `keypoints_v2/`; loại clip `S14 MoveInReverse take03` (ok=0,027) sang `rejected/` (mục 21)
- [x] Train `v2_5cls`, `all_test` acc 99,1%; đã chép `best.pt` thành `models/ddnet_gesture.pt` (mục 21, 28)
- [x] Thay bộ MoveForward, train `v3_5cls`: val 98,1%, `all_test` 100% (105 video); đã chép thành `models/ddnet_gesture.pt` (mục 29)
- [x] Xếp dataset đúng cấu trúc code đọc (`Dataset_Used/`), viết lại `DATASET_ROBOT.md`, `KET_QUA_HUAN_LUYEN.md`, `BAO_CAO_HUAN_LUYEN.md`, `README.md` (mục 31)
- [x] Đổi `KEYPOINT_DIR` mặc định trong `gesture/config.py` sang `data/keypoints_v3` (mục 31)
- [ ] Quay thêm MoveForward của S13, S14 (hoặc người mới) và đánh giá `v2`, `v3` trên cùng một tập test
- [ ] Đo FPS/CPU toàn pipeline (v7 + McByte++, không mask) **trên máy của robot**: xem `/perception/status`
- [ ] Test trên robot theo `KE_HOACH_TEST_ROBOT.md` (thêm case khoá người chủ Start/End) (mục 48)
- [ ] Test camera có depth (bản của Trang, đã build, mục 52) để `trajectory_node` có quỹ đạo; còn thiếu `/odom`
- [ ] Gộp phần depth của Trang vào gói camera của nhóm (chưa làm, chờ quyết định; nhóm có 6 file sửa chưa commit, mục 51)
- [ ] Commit hoặc báo nhóm web phần sửa Start/End trong `ROBOT_HMI` trên robot, rồi build lại web (mục 48)
- [ ] Chạy thử code sau khi chia lại thư mục: `python -m training...` / `apps...` (mục 25) và `colcon build` + `gesture.launch.py` (mục 26)
- [x] Viết `docs/INTERFACE.md` cho web/backend (mục 27); [ ] báo nhóm web/backend dùng bảng số hiệu 0–7 (`Start` 6, `End` 7)
- [x] Khoá người chủ: từng tắt (mục 22), **nay bật lại**, `Start` để khoá, `End` để nhả (mục 40)
- [x] `person_crop.py` ở hai bên đều dùng McByte++ (mục 43)
- [ ] Test `record_node` với camera thật
- [x] Lấy bản 7 lớp của Trang (Start, End) và dữ liệu robot 332 clip (mục 32)
- [x] Thêm lớp None, Start tua chậm, train `v5_8cls`: test 98,0%, clip đứng thả tay ra None (mục 33, 34)
- [x] Chép `v5_8cls/best.pt` vào gói ROS và test camera: đứng yên ra None, nhưng End nhầm với MoveForward (mục 35)
- [x] End tua chậm, train `v6_8cls`: test 98,7%; đã chép vào gói ROS (mục 35)
- [x] Test camera với v6: đúng hết; ngưỡng Halt 0,6, các lớp khác 0,7 (mục 36)
- [x] Thử trọng số lớp nhẹ hơn (`v7a_canbac2`): không tốt hơn v6, không dùng (mục 37)
- [x] Thử bỏ RoCoG (`v7_khong_rocog`): gần tốt hơn v6, xa kém hơn (mục 38)
- [x] Chọn `v7_khong_rocog` cho gói ROS (mục 39)
- [ ] Test camera lại với v7_khong_rocog trong gói ROS
- [ ] Gửi Trang dữ liệu mới (None, Start/End tua chậm, file chia `all8_*`, `robot8_*`)
- [ ] Báo Trang: thay đổi dữ liệu (21 clip Start, 50 clip None), `CLASS_NAMES` có None; nhầm Halt/MoveForward → End trên S17
- [ ] None mới có 15 clip train, nên quay thêm người đứng yên/đi lại
- [x] Thêm nguy cơ va chạm `/people/collision_risk`, `/gesture/position`, `tools/eval_trajectory`, 20 test (mục 33–35); 20/20 test qua, **chưa chạy như node ROS**
- [x] Viết `docs/KIEN_TRUC.md` cho gói ROS, cập nhật README / INTERFACE (mục 36)
- [x] Lỗi `robot_vx` cộng chuyển động robot hai lần (mục 33 ngày 05/11): đã xử lý bằng bù odometry; `robot_vx` chỉ dùng khi không có odom
- [ ] Đo **góc lắp camera** và kích thước robot (`cam_yaw_deg`, `cam_pitch_deg`, `robot_radius`); kiểm chứng toạ độ mét lúc robot đứng yên
- [ ] Nối `/people/collision_risk` vào khâu dừng/giảm tốc (cần nhóm Navigation đồng ý; `DANGER` và `Halt` ưu tiên hơn cử chỉ)
- [x] Phần trùng ở thư mục train: đã xoá `motion/` và ByteTrack (mục 43)
- [ ] Camera sau `/image_rear` chưa dùng (robot có lệnh lùi); chưa có phát hiện vật cản (mục 38)
- [ ] Quay dữ liệu negative (người đi lại, vẫy tay) và đo tỉ lệ báo nhầm lệnh trên giờ; bổ sung vào lớp `None` đã có
- [ ] Xác nhận robot có publish `/odom` và cùng đồng hồ với camera; chạy thử hai node trên robot
- [ ] Đo ReID trên robot: ra khỏi khung 5, 15, 30 s rồi quay lại; thử hai người mặc giống nhau
- [ ] Tạo lại `docs/KIEN_TRUC_CHI_TIET.docx` từ bản `.md` mới

## Việc tiếp theo

**Model 8 lớp (mục 34, 35, 38, 39; đang dùng `v7_khong_rocog`):** chép model rồi test camera:
```bash
cp "Human Detection/Human Detection/checkpoints/v7_khong_rocog/best.pt" ros2_amr_UI-main/src/human_detection/models/ddnet_gesture.pt
cd ros2_amr_UI-main && python3 -m colcon build --symlink-install --packages-select human_detection
```

0. **Triển khai lên robot bằng workspace riêng** (khi robot rảnh; báo trước cho người quản lý robot vì có bước dùng sudo):
   ```bash
   # Laptop → robot: chỉ chép package (thay user@IP_robot cho đúng)
   ssh user@IP_robot "mkdir -p ~/gesture_ws/src"
   rsync -av --exclude='__pycache__' \
     ~/kiet/human_detect/ros2_amr_UI-main/src/human_detection/ \
     user@IP_robot:~/gesture_ws/src/human_detection/

   # Trên robot
   ~/gesture_ws/src/human_detection/scripts/setup_venv.sh      # sudo 1 lần; chỉ cài thêm python3-venv / vision-msgs nếu thiếu
   source /opt/ros/jazzy/setup.bash
   source ~/gesture_venv/bin/activate
   cd ~/gesture_ws && python3 -m colcon build --symlink-install
   head -1 install/human_detection/lib/human_detection/gesture_node     # phải là: #!/usr/bin/env python3
   source install/setup.bash
   ros2 launch human_detection gesture.launch.py       # camera node của nhóm đã chạy sẵn
   ```
   Mỗi lần chạy: source ROS → kích hoạt venv → `source ~/gesture_ws/install/setup.bash` → `ros2 launch`.
   **Không** build trong workspace của nhóm, **không** sửa package `camera`.
   Trên laptop vẫn build như cũ trong `~/kiet/human_detect/ros2_amr_UI-main`.

1. **Test với camera robot thật** qua mạng LAN. Robot đang publish `/image_front` trên domain 0, nên chỉ cần **không** đặt
   `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`:
   ```bash
   source ~/gesture_venv/bin/activate
   cd ~/kiet/human_detect/ros2_amr_UI-main && source install/setup.bash
   ros2 launch human_detection gesture.launch.py
   ros2 topic echo /gesture
   ros2 run rqt_image_view rqt_image_view      # chọn /gesture/debug_image
   ```
   Đứng trước robot, cách 2–10 m, thấy cả thân người, rồi làm từng cử chỉ khoảng 3 giây.
2. **Kiểm tra tốc độ và CPU trên robot**: `ros2 topic hz /gesture/raw` (cần khoảng ≥10 Hz), và `htop` để xem node có làm SLAM/Nav
   của nhóm chậm đi không. Robot không có GPU; nếu nặng quá thì tắt `publish_debug_image` hoặc giảm `imgsz` của YOLO.
3. **Gửi `docs/INTERFACE.md` mục 7 cho bên motion planning** và thống nhất: ý nghĩa từng cử chỉ, xử lý `End` (chỉ gửi một lần), `UNKNOWN`, và khi topic ngừng đến.
4. Bám người, né người, dừng robot: do motion planning làm, dùng `/people/trajectories`, `/people/target_id`, `/people/collision_risk`.
5. **Kiểm tra tracking trong ROS và với người thật** (xem mục 15, 16, 17):
   ```bash
   ros2 launch human_detection people_tracking.launch.py
   ros2 topic echo /people/target_state      # SEARCHING -> LOCKED sau khi làm Start
   ros2 topic echo /people/trajectories
   ros2 topic hz /people/tracks              # tốc độ xử lý thật, dùng để chỉnh track_buffer
   ```
   Thử: một người, hai người (người gần không phải người chủ), người đi chéo nhau (có đổi ID không), người chủ ra khỏi khung rồi quay lại.
   Không có robot thì chạy `python -m human_detection.tools.live_mcbytepp_test --source 0` (webcam) từ `src/human_detection`.
6. Thống nhất với nhóm: robot publish `/odom` ở topic nào, cùng đồng hồ với camera không; ai quyết định dừng/đổi hướng khi người sắp vào đường đi.
7. **Thống nhất cách xử lý `/people/collision_risk`:** `DANGER` và `UNKNOWN` thì bên điều khiển làm gì.
8. **Kiểm tra trên robot thật** (chưa làm): `colcon build`, chạy `people_tracking.launch.py`, rồi
   ```bash
   ros2 topic echo /gesture/position
   ros2 topic echo /people/trajectories
   ros2 topic echo /people/collision_risk        # level không được là UNKNOWN khi depth, camera_info, odom đã có
   ```
   Kiểm chứng toạ độ: đặt người đứng yên ở 1,5 / 2 / 3 / 4 m (và lệch trái/phải) **lúc robot đứng yên**, so với `x, y` trong `/people/trajectories`.
9. **Đo sai số quỹ đạo thật:** đặt `log_csv_path` trong `trajectory_params.yaml`, cho vài người đi (thẳng, rẽ, dừng đột ngột, đi chéo nhau), rồi
   `python -m human_detection.tools.eval_trajectory --data quan_sat.csv --sweep 0.2 0.3 0.5 1.0` từ `src/human_detection`. Chọn `accel_std` sao cho độ phủ 95% khoảng 90–95%, rồi chỉnh `risk_sigma_k`.
10. Viết test cho `CommandFilter` (các phần tracking, khoá người chủ, quỹ đạo đã có test).

## Ghi chú và lỗi đã gặp

- `ros2: command not found` → terminal mở trước khi cài xong. Chạy `source ~/.bashrc` hoặc mở terminal mới.
- `BrokenPipeError` khi chạy `ros2 pkg list | head` → vô hại, do `head` đóng pipe sớm.
- `ros2 doctor` bị treo lâu → bỏ qua, kiểm tra bằng pub/sub thay thế.
- Package Python **không có thư mục `src/`**. Code nằm trong `human_detection/human_detection/`, đúng chuẩn ament_python. Không đổi tên thư mục này.
- `build/`, `install/`, `log/` do `colcon build` tự sinh ra và đã nằm trong `.gitignore`.
- Laptop `trangto` có GPU RTX 3050 Ti dùng được CUDA (conda env `human_detect`). Laptop kia trước đây chưa cài driver NVIDIA nên YOLO chạy bằng CPU.
- Cần ROS 2 Humble trở lên, vì `vision_msgs` ≥ 4 dùng `bbox.center.position.x`.
- **Trong mạng LAN có máy khác (robot) đang publish `/image_front`** (ảnh văn phòng) trên domain 0. Khi test bằng
  `video_publisher`, ảnh hai nguồn bị trộn lẫn, khiến khung xương nhận được xen kẽ True/False và node báo "quá ít frame dùng được".
  Muốn test riêng trên laptop: `export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` ở **mọi** terminal (và chạy `ros2 daemon stop` một lần).
- Video RoCoG có kích thước vuông 1148×1148. `video_publisher` giữ tỉ lệ và thêm viền đen; nếu ép thẳng về 640×360, người sẽ bị méo.
- Cử chỉ cần khoảng 3,2 giây (32 frame @ 10 FPS) mới ra kết quả đầu tiên. Đây là thiết kế của model, không phải lỗi.
- Attention và Rally đều là cử chỉ vẫy tay nên đôi khi bị nhầm với nhau.
- McByte++ chỉ tạo track mới từ khung có conf > 0,7 (`track_thresh` + `new_track_margin`), rồi chờ ReID tối đa 20 frame đã xử lý. Vì vậy người mới xuất hiện có ID chậm vài giây;
  người ở xa hoặc bị che (conf thấp) có thể chưa có ID, nên chưa được nhận cử chỉ và chưa có quỹ đạo.
- Chưa khoá người chủ thì cử chỉ chỉ chạy cho một ứng viên (ưu tiên người đang giơ tay) và chỉ `Halt` đi qua. Nên giữ `Start` khoảng 3–4 giây (cửa sổ cử chỉ 3,2 s).
- Người chủ ra khỏi khung: quay lại đúng ID trong `lost_grace_sec` (10 s) thì điều khiển tiếp, quá thì phải làm `Start` lại.
- **`risk_sigma_k` và `accel_std` phải chỉnh cùng nhau:** σ càng lớn thì người đứng xa càng dễ bị báo động; σ nhỏ thì báo muộn hơn. Với `accel_std` 0,3, σ khoảng 0,3 m ở 1 s và 0,8–1,0 m ở 2 s.
- **`robot_vx` trong `trajectory_params.yaml` chỉ dùng khi `odom_topic: ""`**; có odom thì vận tốc robot lấy từ `/odom`.
- `UNKNOWN` ở `/people/collision_risk` nghĩa là thiếu dữ liệu, **không phải an toàn**.
- Môi trường conda `base` không có torch, ultralytics, mediapipe; phải `conda activate human_detect`. Env này có `lap` (không phải `lapx` như `requirements.txt`), `rclpy` thì không có (cần `source /opt/ros/<distro>/setup.bash`).
- Thư mục `test/` trong package trùng tên package chuẩn `test` của Python: chạy bằng `python -m pytest test -q` từ `src/human_detection`, đừng `import test.xxx`.
- Lỗi `PoseLandmarker.__del__ ... NoneType` khi tắt `demo_camera.py` là vô hại. Trong node đã gọi `close()` để tránh lỗi này.
- **Venv + ROS 2**: phải tạo venv với `--system-site-packages`, và node phải chạy bằng python của venv (xem mục 10). Venv thường sẽ không thấy được thư viện của ROS.
  Nếu venv nằm trong workspace thì cần có file `COLCON_IGNORE` (script đã tự tạo).
- Venv tạo bằng `--system-site-packages` vẫn đọc thư viện trong `~/.local`, và `~/.local` còn được ưu tiên trước. Vì vậy script đặt `PYTHONNOUSERSITE=1`.
- **Robot dùng chung, nhiều node của nhóm**:
  - Gói `human_detection` không publish `/cmd_vel` (đã xoá, mục 47), nên không giành quyền điều khiển với Navigation.
  - Hỏi nhóm xem `/gesture`, `/gesture/raw`, `/gesture/person`, `/gesture/debug_image` có trùng topic nào không.
  - YOLO + MediaPipe + DD-Net chạy CPU khá nặng, có thể làm chậm SLAM; cần đo khi chạy chung.
  - Laptop và robot ở cùng domain 0 nên tự thấy nhau (DDS multicast). Nếu đang test trên laptop mà không muốn ảnh hưởng robot,
    đặt `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` hoặc `ROS_DOMAIN_ID` khác.
