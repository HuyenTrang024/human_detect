# Human Detection / Gesture Recognition (huấn luyện và thử nghiệm)

Chạy mọi lệnh từ thư mục này, dưới dạng module (`python -m ...`).

```
gesture/     Thư viện lõi dùng cả lúc train lẫn lúc chạy trên robot
             config, skeleton_adapter, pose_estimate, person_crop, ddnet_model, gesture_recognizer
training/    Chuẩn bị dữ liệu, train, đánh giá
             rocog_labels, extract_keypoints, gesture_dataset, train_ddnet, evaluate_ddnet,
             finetune_human (YOLO), merge_dataset
apps/        Chạy thử
             camera_source, demo_camera, detect_person, test_inference
checkpoints/ Model DD-Net đã train (v7_khong_rocog, 8 lớp, là bản đang dùng trên robot)
data/        Keypoint .npz sinh ra khi trích dữ liệu (không đưa lên git)
```

`gesture/` ở đây dùng cho train và demo; bản chạy trên robot nằm ở `ros2_amr_UI-main/src/human_detection/human_detection/gesture/`
và đã khác một phần (khoá người chủ, nhận biết ai đang giơ tay). Sửa phần tiền xử lý (`skeleton_adapter`, `pose_estimate`, `ddnet_model`) thì phải đồng bộ cả hai.

**Tracking:** `demo_camera` dùng McByte++ của gói ROS (`MCBYTEPP_PKG`, `USE_TRACKING` trong `gesture/config.py`), nên hai thư mục
`Human Detection/` và `ros2_amr_UI-main/` phải nằm cùng repo. Mask EdgeTAM tự bật khi có GPU. Trích dữ liệu train (`extract_keypoints`) không dùng tracking.

## Lệnh thường dùng

Lệnh train dưới đây là của `v3_5cls`; cấu hình và file chia của v7: `checkpoints/v7_khong_rocog/GHI_CHU.md`.

```bash
A=../Dataset/Dataset_Used      # 316 video model dùng: train 158, val 53, test 105
python -m training.extract_keypoints --splits all_train all_val all_test --device 0 \
    --ann-dir $A/annotations --dataset-root $A --out-dir data/keypoints_v3
python -m training.train_ddnet --mode scratch --train-splits all_train --val-split all_val \
    --ann-dir $A/annotations --kp-dir data/keypoints_v3 --name v3_5cls --device cuda
python -m training.evaluate_ddnet --ckpt checkpoints/v3_5cls/best.pt --split all_test \
    --ann-dir $A/annotations --kp-dir data/keypoints_v3
python -m apps.demo_camera --ckpt checkpoints/v7_khong_rocog/best.pt --camera 0 --conf 0.7           # webcam
python -m apps.demo_camera --ckpt checkpoints/v7_khong_rocog/best.pt --camera realsense --conf 0.7   # D435i (chỉ ảnh màu)
```

`training/merge_dataset.py` và `training/finetune_human.py` là script chạy thẳng khi import,
không dùng như thư viện. Chạy bằng `python -m training.merge_dataset`.
