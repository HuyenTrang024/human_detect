# Đánh giá thí nghiệm: YOLOv5n vs YOLOX-nano và số frame T của DD-Net

Code, checkpoint và kết quả nằm trong `ros2_amr_UI-main/src/exp_yolox_T/` (xem README trong thư mục đó cách chạy).
Tên file này khác `README.md` để không ghi đè README của dự án.

> **Lưu ý (23/12/2026):** thí nghiệm này làm với model 5 lớp trên `all_val`. Robot vẫn dùng YOLOv5n và T = 32, với model 8 lớp `v7_khong_rocog`; chưa lặp lại thí nghiệm với model mới.
> Thư mục `exp_yolox_T/` chưa đưa lên GitHub.

## 1. Mục đích

Trả lời hai câu hỏi:

1. Thay detector YOLOv5n bằng YOLOX-nano (COCO, chưa finetune) thì nhận diện cử chỉ có tốt hơn không?
2. Giảm số frame mỗi cửa sổ T (32 → 24 → 16 frame ở 10 FPS, tức 3.1s → 2.3s → 1.5s) thì mất bao nhiêu độ chính xác? T nhỏ thì robot phản ứng nhanh hơn.

## 2. Cách thí nghiệm

- Dữ liệu: 5 lớp `MoveForward`, `Halt`, `MoveInReverse`, `Left`, `Right`. Đánh giá trên tập **`all_val`: 53 video**, khoảng 7760 frame.
- Chuỗi xử lý: detector tìm người → MediaPipe Pose (15 khớp) → DD-Net phân loại cửa sổ T frame.
- Có hai nhóm thí nghiệm:
  - **Nhóm 1 (model gốc):** dùng DD-Net đã train sẵn cho YOLOv5 và T=32, chỉ đổi T và đổi detector lúc chạy. Không train lại.
  - **Nhóm 2 (train lại riêng):** DD-Net train lại từ đầu cho từng cấu hình (detector, T).
- Train: 300 epoch tối đa, dừng sớm với patience 40 (thực tế dừng sau 46–104 epoch), batch 64, lr 1e-3, seed 42, train trên `all_train`.
- Chỉ số: `video` (độ chính xác theo video), `cửa sổ-acc` (độ chính xác theo cửa sổ trượt), `macroF1`, `loss`, `p(đúng)` (xác suất trung bình gán cho lớp đúng, càng cao càng tự tin).

## 3. Kết quả nhóm 1: model gốc, chưa train lại

| Detector | T | Cửa sổ | Video | Cửa sổ-acc | macroF1 | Loss | p(đúng) | Recall MoveForward |
|---|---|---|---|---|---|---|---|---|
| YOLOv5n | 32 | 3.1s | 98.1% | 98.3% | 97.6% | 0.137 | 0.885 | 90% |
| YOLOv5n | 24 | 2.3s | 98.1% | 95.9% | 97.6% | 0.236 | 0.824 | 90% |
| YOLOv5n | 16 | 1.5s | 100% | 86.5% | 100% | 0.560 | 0.654 | 100% |
| YOLOX-nano | 32 | 3.1s | 86.8% | 87.2% | 82.6% | 0.461 | 0.794 | 30% |
| YOLOX-nano | 24 | 2.3s | 86.8% | 86.7% | 82.6% | 0.511 | 0.743 | 30% |
| YOLOX-nano | 16 | 1.5s | 96.2% | 80.0% | 95.3% | 0.714 | 0.594 | 80% |

Nhận xét:

- **Đổi detector mà không train lại thì YOLOX kém rõ rệt.** Lỗi tập trung ở lớp `MoveForward` (recall 30% ở T=32 và T=24). Keypoint do YOLOX cắt khung người khác YOLOv5 một chút nên lệch phân phối so với dữ liệu DD-Net đã học. Đây chưa phải bằng chứng YOLOX phát hiện người kém: tỉ lệ thấy người của YOLOX là 99.96%.
- **Giảm T mà không train lại thì chất lượng tụt:** `cửa sổ-acc` của YOLOv5 giảm từ 98.3% xuống 86.5% và loss tăng gấp 4 (0.137 → 0.560). Model gốc chỉ được học với T=32.
- Cột `Video` ở T=16 trông cao (100% với YOLOv5) nhưng không đáng tin: nó vừa cao hơn T=32 vừa đi kèm loss tệ nhất. Với 53 video, một video đổi kết quả là lệch ~1.9%. Nên nhìn `cửa sổ-acc` và `loss`.

## 4. Kết quả nhóm 2: train lại riêng từng cấu hình

| Detector | T | Cửa sổ | Video | Cửa sổ-acc | macroF1 | Loss | p(đúng) | Số epoch train |
|---|---|---|---|---|---|---|---|---|
| YOLOv5n | 32 | 3.1s | 98.1% | 98.3% | 97.6% | 0.137 | 0.885 | (dùng model gốc) |
| YOLOv5n | 24 | 2.3s | 100% | 100% | 100% | 0.131 | 0.880 | 79 |
| YOLOv5n | 16 | 1.5s | 100% | 98.9% | 100% | 0.142 | 0.877 | 104 |
| YOLOX-nano | 32 | 3.1s | 100% | 100% | 100% | **0.109** | **0.896** | 46 |
| YOLOX-nano | 24 | 2.3s | 100% | 99.4% | 100% | 0.138 | 0.879 | 72 |
| YOLOX-nano | 16 | 1.5s | 100% | 98.2% | 100% | 0.163 | 0.868 | 83 |

Ghi chú: dòng YOLOv5n T=32 trong nhóm 2 chính là model gốc (không train lại), nên trùng với nhóm 1.

## 5. Phân tích

### So sánh các T (trong cùng một detector)

- **Train lại thì T nhỏ gần như không mất độ chính xác.** Với T=16, `cửa sổ-acc` vẫn ≥ 98.2% cho cả hai detector, trong khi model gốc ở T=16 chỉ còn 80–86.5%. Vậy phần lớn thiệt hại ở nhóm 1 do lệch cấu hình, không phải do T nhỏ bản chất kém.
- **Vẫn có xu hướng nhẹ:** T càng nhỏ thì `loss` càng cao và `p(đúng)` càng thấp (YOLOX: 0.109 → 0.138 → 0.163). Cửa sổ ngắn có ít thông tin hơn nên model kém chắc chắn hơn, dù nhãn vẫn đúng.
- **Đánh đổi độ trễ:** T=16 cho lệnh sau 1.5s thay vì 3.1s, tức nhanh gấp đôi, đổi lại loss tăng khoảng 50% (YOLOX).

### So sánh YOLOv5n và YOLOX-nano

- **Khi cả hai được train lại ở cùng T, hai detector ngang nhau về độ chính xác.** Ở T=32, YOLOX nhỉnh hơn (loss 0.109 so với 0.137, 100% so với 98.3%); ở T=24 và T=16 hai bên sai khác dưới 1.2 điểm phần trăm, YOLOv5n nhỉnh hơn một chút ở T=16.
- **Cách so sánh T=32 không công bằng hoàn toàn:** YOLOX T=32 được train lại, còn YOLOv5n T=32 là model gốc (có thể train với dữ liệu hoặc siêu tham số khác). Để so sánh công bằng cần train lại YOLOv5n T=32 với đúng cấu hình này.
- **Tỉ lệ khung xương dùng được:** YOLOv5n 99.8%, YOLOX-nano 96.7%. YOLOX mất khoảng 3% frame vì không ra khung xương. Đây là điểm yếu thật của YOLOX, dù chưa ảnh hưởng đến độ chính xác trên val.
- **Tốc độ trích keypoint của YOLOX:** 43 ms/frame (YOLOX + pose + adapter, 1 luồng, CPU). Chưa có số tương ứng cho YOLOv5n trong thí nghiệm này.

## 6. Giới hạn của kết quả (cần đọc trước khi dùng)

1. **Tập val nhỏ và đã gần bão hòa.** Chỉ 53 video, nhiều cấu hình đạt 100%. Chênh lệch giữa các cấu hình trong nhóm 2 nằm trong nhiễu; chưa đủ cơ sở để nói YOLOX hơn YOLOv5.
2. **Checkpoint chọn theo val.** `best.pt` được chọn theo `all_val` và các cấu hình cũng chọn theo val, nên số trên val hơi lạc quan.
3. **Mỗi cấu hình chỉ train một lần (seed 42).** Chưa biết độ dao động giữa các seed.
4. **Train rất nhanh (~0.3–0.4 phút/cấu hình, 46–104 epoch).** Dữ liệu nhỏ; early stopping kích hoạt sớm.
5. **YOLOX-nano dùng trọng số COCO, chưa finetune** trên dữ liệu robot.

## 7. Kết luận tạm thời

- **Không nên đổi detector mà không train lại DD-Net.** YOLOX với model gốc chỉ đạt 82.6% macroF1 (so với 97.6%).
- **Nếu train lại, YOLOX-nano dùng được và ngang YOLOv5n.** Nó tốt nhất ở T=32 (loss 0.109, 100% mọi chỉ số).
- **Chọn T:**
  - Ưu tiên độ chắc chắn: **T=32** (cửa sổ 3.1s).
  - Ưu tiên phản ứng nhanh: **T=24** (2.3s). Mất rất ít độ chính xác (YOLOv5n train lại đạt 100%, YOLOX 99.4%).
  - **T=16** (1.5s) dùng được nhưng độ tự tin thấp nhất.
- Khuyến nghị tạm thời: **YOLOX-nano hoặc YOLOv5n train lại ở T=24**; cần kiểm lại bằng tập test.

## 8. Việc còn lại

- [ ] **Chưa chạy tập test.** Chốt cấu hình trước, rồi chạy **một lần**: `./run.sh eval_all --split all_test` (trong `exp_yolox_T/`). Không chọn lại cấu hình sau khi xem kết quả test.
- [ ] Train lại YOLOv5n T=32 cùng cấu hình để so sánh công bằng.
- [ ] Chạy nhiều seed để đo độ dao động.
- [ ] Đo tốc độ YOLOv5n trên cùng máy để so với 43 ms/frame của YOLOX.
- [ ] Nếu chọn YOLOX: kiểm tra vì sao ~3% frame không ra khung xương.

## 9. Tái hiện kết quả

```bash
cd ros2_amr_UI-main/src/exp_yolox_T
./run.sh test_A_yolov5_T     # nhóm 1, YOLOv5n
./run.sh test_B_yolox_T      # nhóm 1, YOLOX-nano
./run.sh train_all --device cuda --force   # nhóm 2, train lại
./run.sh eval_all            # nhóm 2, đánh giá trên val
```

File kết quả thô: `exp_yolox_T/results/*.json` (`A_yolov5n_all_val.json`, `B_yolox_nano_all_val.json`, `trained_*_all_val.json`).
