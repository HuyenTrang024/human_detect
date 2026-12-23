# Gói ROS 2 Camera Node (Intel RealSense D435 / D435i / D455)

Gói ROS 2 này quản lý việc thu thập dữ liệu hình ảnh từ 2 camera Intel RealSense (Camera trước và Camera sau) và xuất bản lên các ROS 2 topic:

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/image_front` | `sensor_msgs/Image` (bgr8) | Ảnh màu camera trước |
| `/depth_front` | `sensor_msgs/Image` (16UC1, **milimet**) | Depth camera trước, **đã căn theo ảnh màu** (pixel `(u, v)` của depth trùng pixel `(u, v)` của ảnh màu), cùng `stamp` với `/image_front`. Chỉ khi `front_enable_depth: true` |
| `/image_front/camera_info` | `sensor_msgs/CameraInfo` | Thông số nội của ảnh màu (`fx, fy, cx, cy`, méo), cùng `stamp` với `/image_front` |
| `/image_rear` | `sensor_msgs/Image` (bgr8) | Ảnh màu camera sau (không có depth) |

Depth và `CameraInfo` dùng cho `trajectory_node` của gói `human_detection` để đổi vị trí người từ pixel ra mét.

Thông số stream được tối ưu hóa cho giao diện Web HMI (tỉ lệ khung hình **16:9** `640x360 @ 30 FPS` phù hợp với các trang `MappingPage` và `NavigationPage`).

---

## 1. Yêu cầu hệ thống trên Ubuntu

- **Hệ điều hành**: Ubuntu 22.04 (ROS 2 Humble) hoặc Ubuntu 24.04 (ROS 2 Jazzy)
- **ROS 2**: Humble / Iron / Jazzy
- **Thư viện phụ thuộc**:
  ```bash
  # Cài đặt librealsense2
  sudo apt-get update
  sudo apt-get install -y librealsense2-dev librealsense2-utils

  # Cài đặt OpenCV và các package ROS2 cần thiết
  sudo apt-get install -y libopencv-dev ros-$ROS_DISTRO-sensor-msgs ros-$ROS_DISTRO-cv-bridge
  ```

---

## 2. Hướng dẫn Build trong ROS 2 Workspace

Package camera hiện nằm trong `src/camera` của ROS 2 workspace:

```bash
# 1. Di chuyển vào workspace ROS 2
cd /home/vistar/projects/ros2_ws

# 2. Source môi trường ROS 2
source /opt/ros/$ROS_DISTRO/setup.bash

# 3. Build gói camera bằng colcon
colcon build --packages-select camera --symlink-install

# 4. Source workspace sau khi build
source install/setup.bash
```

---

## 3. Hướng dẫn Chạy Node

### Cách 1: Chạy trực tiếp bằng `ros2 run`
```bash
ros2 run camera intel_camera_node
```

### Cách 2: Chạy với file tham số YAML qua `ros2 launch`
```bash
ros2 launch camera camera.launch.py
```

### Cách 3: Ghi đè tham số trực tiếp từ dòng lệnh
```bash
# Chạy với serial camera tùy biến hoặc topic khác:
ros2 run camera intel_camera_node --ros-args \
  -p front_camera_serial:="140122075302" \
  -p rear_camera_serial:="146322072685" \
  -p image_width:=640 \
  -p image_height:=360 \
  -p fps:=30 \
  -p front_enable_depth:=true
```

---

## 4. Kiểm tra dữ liệu Camera

Sau khi node khởi chạy thành công:

1. **Kiểm tra danh sách topic:**
   ```bash
   ros2 topic list
   # Kết quả sẽ có:
   # /image_front
   # /image_front/camera_info
   # /depth_front          (nếu front_enable_depth: true và camera mở được depth)
   # /image_rear
   ```

2. **Kiểm tra tần số khung hình (FPS):**
   ```bash
   ros2 topic hz /image_front
   ros2 topic hz /image_rear
   # Kết quả: ~30.0 Hz
   ```

3. **Kiểm tra depth và CameraInfo (camera trước):**
   ```bash
   ros2 topic hz /depth_front                       # ~30 Hz, gần bằng /image_front
   ros2 topic echo /image_front/camera_info --once  # k[0]=fx, k[2]=cx, k[4]=fy, k[5]=cy phải khác 0
   ros2 topic echo /depth_front --once --no-arr     # encoding: 16UC1, cùng width/height với ảnh màu
   ```
   Nếu không thấy `/depth_front`, xem log khi khởi động: node in cảnh báo `khong mo duoc depth, chi publish anh mau`.

4. **Xem hình ảnh trực quan trên Ubuntu:**
   ```bash
   ros2 run rqt_image_view rqt_image_view
   # Chọn topic /image_front hoặc /image_rear trên giao diện rqt
   ```

---

## 5. Depth và CameraInfo

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `front_enable_depth` | `true` | Bật luồng depth của camera trước |
| `front_depth_topic` | `/depth_front` | Tên topic depth |
| `front_camera_info_topic` | `/image_front/camera_info` | Tên topic CameraInfo |

- **Căn theo ảnh màu:** node dùng `rs2::align` đưa depth về hệ của ảnh màu, nên `camera_info` của ảnh màu dùng chung cho cả hai. Việc căn tốn CPU ở 30 fps.
- **Đơn vị:** `16UC1` là milimet (chuẩn ROS). Giá trị 0 nghĩa là không đo được (kính, vật đen, quá gần hoặc quá xa).
- **Cùng stamp:** ảnh màu, depth và CameraInfo của cùng một frame mang cùng `header.stamp`, để `trajectory_node` ghép đúng.
- **`use_sensor_time`:** mặc định `false`, stamp lấy từ đồng hồ ROS (`this->now()`). `/odom` phải dùng cùng đồng hồ, nếu không `trajectory_node` sẽ không ghép được pose robot theo thời điểm ảnh.
- **Không mở được depth:** nếu camera không hỗ trợ cấu hình depth `image_width x image_height @ fps`, node tự chạy chỉ ảnh màu và in cảnh báo. Độ phân giải `640x360` cho depth **chưa được kiểm tra** trên camera của dự án; nếu bị từ chối, đổi sang độ phân giải mà cả hai luồng cùng hỗ trợ (ví dụ `848x480`) và đo lại `cx, cy` bằng `camera_info`.
- **Camera sau:** chưa có depth.
