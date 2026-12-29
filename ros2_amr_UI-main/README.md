# ros2_amr_UI

Workspace ROS 2 (Jazzy) cho robot AMR đi theo người bằng cử chỉ.

```
ros2_amr_UI-main/
└── src/
    ├── camera/            (C++)    Đọc camera Intel RealSense, publish /image_front, /image_rear,
    │                               và /depth_front + /image_front/camera_info (depth căn theo ảnh màu)
    └── human_detection/   (Python) Nhận diện người, cử chỉ, theo dõi và dự đoán quỹ đạo
        ├── human_detection/
        │   ├── nodes/       Các node ROS: gesture_node, trajectory_node, record_node, video_publisher
        │   ├── gesture/     Pipeline cử chỉ: YOLO → MediaPipe Pose → DD-Net → bộ lọc lệnh
        │   ├── tracking/    McByte++, chọn người chủ, định vị bằng depth, đổi hệ odom, quỹ đạo IMM, nguy cơ va chạm
        │   ├── utils/       Hàm dùng chung (chuyển ảnh ROS ↔ numpy)
        │   └── tools/       Công cụ chạy không cần ROS (live_mcbytepp_test, live_trajectory_test, eval_trajectory)
        ├── launch/          gesture.launch.py, people_tracking.launch.py
        ├── test/            Test logic thuần (không cần ROS): giữ ID, khoá người chủ, depth + odom, nguy cơ va chạm...
        ├── config/          Tham số (*.yaml)
        ├── models/          Trọng số: best.pt (YOLO), ddnet_gesture.pt (v7, 8 lớp), pose_landmarker_lite.task,
        │                    osnet_ain_x1_0_msmt17.pth (ReID), edgetam.pt (mask, cần GPU)
        ├── scripts/         setup_venv.sh (tạo môi trường ảo cài thư viện Python)
        └── docs/            INTERFACE.md: topic và bảng số hiệu cử chỉ cho web/backend
                             KIEN_TRUC.md: kiến trúc, ưu nhược điểm, việc còn thiếu
                             KIEN_TRUC_CHI_TIET.md: giải thích thuật toán từng khối
```

## Luồng dữ liệu

```
camera ──/image_front──► gesture_node ──/gesture (Int32)──► motion planning / web
   │                     (YOLO → McByte++ → MediaPipe → DD-Net)
   │                          └──/people/tracks (mọi người, track_id)──┐
   ├──/depth_front (căn theo ảnh màu) ───────────────────────────────┤
   ├──/image_front/camera_info ──────────────────────────────────────┤
robot ──/odom (pose, vận tốc) ───────────────────────────────────────┤
                                                                     ▼
                                                              trajectory_node (IMM)
                                          ├──/people/trajectories   (mét, hệ odom, kèm vị trí so với robot)
                                          ├──/people/collision_risk (SAFE | WARN | DANGER | UNKNOWN)
                                          └──/people/markers        (rviz)
```

Tìm người, tracking và cử chỉ chạy chung trong `gesture_node`; quỹ đạo và nguy cơ va chạm chạy riêng trong `trajectory_node`, nối với nhau qua `track_id`.
Gói này **chỉ xuất kết quả ra topic**, không điều khiển robot (không publish `/cmd_vel`). Robot đi thế nào do bên motion planning quyết định ([INTERFACE.md](src/human_detection/docs/INTERFACE.md) mục 7).
`/odom` phải do robot cung cấp (repo không có node publish).

## Bắt đầu nhanh

```bash
cd src/human_detection && ./scripts/setup_venv.sh          # một lần
source /opt/ros/jazzy/setup.bash && source ~/gesture_venv/bin/activate
cd <ros2_ws> && python3 -m colcon build --symlink-install && source install/setup.bash
ros2 launch camera camera.launch.py
ros2 launch human_detection gesture.launch.py          # chỉ cử chỉ
ros2 launch human_detection people_tracking.launch.py  # cử chỉ + quỹ đạo (cần depth và /odom)
python -m human_detection.tools.test_cam_gui ~/test_cam  # giao diện test cả 3 phần: xem, ghi, báo cáo
```

Chi tiết: [src/human_detection/README.md](src/human_detection/README.md).
Topic và bảng số hiệu cử chỉ cho web: [src/human_detection/docs/INTERFACE.md](src/human_detection/docs/INTERFACE.md).
Mã huấn luyện model nằm ngoài workspace này, trong thư mục `Human Detection/Human Detection/`.
