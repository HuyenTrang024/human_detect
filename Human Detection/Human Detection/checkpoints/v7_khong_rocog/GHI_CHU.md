# v7_khong_rocog — như v6_8cls, bỏ hết clip RoCoG (`real/ground`), 17/12/2026

Mục đích: Halt và MoveInReverse chỉ ~0,8 trên camera; hai lớp này có thêm clip RoCoG (người đứng xa ~10 m) nên trọng số lớp thấp.
Thay đổi duy nhất so với v6: `--train-splits robot8_train --val-split robot8_val` (= `all8_*` bỏ dòng `real/ground`; 179 / 80 / 123 clip).
Cùng `data/keypoints_robot8_v6`, cùng mọi tham số khác, trọng số công thức như v6 (power 1):
MoveForward 1,46, Halt 0,64, MoveInReverse 1,04, Left 1,09, Right 0,95, Start 0,99, End 0,88, None 1,46. Chọn epoch 88, val 100% (80 clip).

| | v6_8cls | v7_khong_rocog |
|---|---|---|
| Test `robot8_test` (123 clip, chỉ người nhóm) | 98,4%, F1 98,9% (Halt → MoveForward 2) | **99,2%, F1 99,0%** (MoveForward → End 1) |
| Test `all8_test` (151 clip, có RoCoG) | **98,7%**, F1 99,0% | 96,7%, F1 95,9% (MoveInReverse → Start 4 clip RoCoG, MoveForward → End 1) |
| Video camera `lan_150537` (mọi cửa sổ trong đoạn, EMA 0,5): p TB / đúng / qua ngưỡng | | |
| None | 0,96 / 100% / 100% | 0,95 / 100% / 100% |
| MoveForward | 0,89 / 100% / 89% | 0,92 / 100% / 93% |
| MoveInReverse | 0,72 / 92% / 74% | **0,80** / 92% / **81%** |
| Halt (ngưỡng 0,6) | 0,80 / 100% / 100% | **0,87** / 100% / 100% |
| Right | 0,80 / 92% / 82% | 0,81 / 92% / 85% |
| Left | 0,91 / 100% / 100% | 0,92 / 100% / 100% |
| Start | 0,85 / 96% / 86% | 0,85 / 100% / 89% |
| End | 0,89 / 100% / 92% | 0,89 / 100% / 100% |

(Đoạn theo giây: None 1–5, MF 7–9, MIR 11–13, Halt 16–21, Right 23–25, Left 27–28, Start 34–36, End 38–40; ngưỡng 0,7, Halt 0,6. Cùng cách tính với mục 36, 37.)
Kết luận: ở khoảng cách robot (~2 m) tốt hơn v6, Halt và MoveInReverse tự tin hơn rõ; nhưng với người đứng xa (RoCoG) kém hơn
(MoveInReverse xa bị nhầm Start). **Đã chọn dùng** (robot nhận lệnh ở ~2–5 m, không cần người đứng 10 m): chép thành `models/ddnet_gesture.pt` trong gói ROS (17/12/2026).
Log: `train.log`, `log.csv`, `test_robot8_test.log`, `test_all8_test.log`, `results_*.json`, `confusion_*.png`.
