# Giải thích chi tiết: cử chỉ, tracking và dự đoán quỹ đạo

> Cập nhật 23/12/2026 theo code hiện tại: tracking **McByte++**, dự đoán quỹ đạo **IMM**, model cử chỉ `v7_khong_rocog` (8 lớp).
> Bản Word `KIEN_TRUC_CHI_TIET.docx` là bản chụp cũ, chưa tạo lại.

Tài liệu này giải thích **từng khối** của gói `human_detection`: nó nhận gì, trả gì, dùng thuật toán/mô hình nào,
**lý thuyết đằng sau** thuật toán/mô hình đó, và tham số nào trong code điều khiển nó. Viết cho người chưa quen với các
thuật toán này, nên có nhiều ví dụ bằng số.

- **Mọi ví dụ bằng số trong tài liệu được tính bằng chính code của gói** (`DDNet`, `CommandFilter`, `TargetSelector`,
  `DepthLocator`, `IMMTrajectoryPredictor`), không phải số bịa. Chỗ nào là số của
  riêng tôi tự giả định thì có ghi rõ.
- Phần "thế nào là tốt/xấu, còn thiếu gì" nằm ở [KIEN_TRUC.md](KIEN_TRUC.md). Tài liệu này tập trung vào **cách hoạt động**.
- Topic cho web/backend: [INTERFACE.md](INTERFACE.md).

## Mục lục

0. [Từ điển thuật ngữ](#0-từ-điển-thuật-ngữ)
1. [Bức tranh tổng thể và "kho" mô hình](#1-bức-tranh-tổng-thể-và-kho-mô-hình)
2. [Khối 1: Nhận ra người (YOLO)](#2-khối-1-nhận-ra-người-yolo)
3. [Khối 2: Tracking (McByte++) và người chủ](#3-khối-2-tracking-mcbyte-và-người-chủ)
4. [Khối 3: Nhận diện cử chỉ](#4-khối-3-nhận-diện-cử-chỉ)
5. [Khối 4: Dự đoán quỹ đạo và nguy cơ va chạm](#5-khối-4-dự-đoán-quỹ-đạo-và-nguy-cơ-va-chạm)
6. [Bảng tổng hợp thuật toán và mô hình](#6-bảng-tổng-hợp-thuật-toán-và-mô-hình)
7. [Các chỉ số đánh giá nghĩa là gì](#7-các-chỉ-số-đánh-giá-nghĩa-là-gì)
8. [Tài liệu tham khảo](#8-tài-liệu-tham-khảo)

---

## 0. Từ điển thuật ngữ

| Từ | Nghĩa dễ hiểu |
|---|---|
| **Frame** | Một ảnh trong luồng video. Camera ở đây 30 ảnh/giây, nhưng node chỉ xử lý được bấy nhiêu ảnh mà CPU kịp. |
| **bbox** (bounding box) | Hình chữ nhật bao quanh một người trong ảnh, ghi bằng `x1, y1, x2, y2` (góc trên-trái và dưới-phải, đơn vị pixel). |
| **conf** (confidence) | "Độ tin" của YOLO rằng hộp đó đúng là người, từ 0 đến 1. |
| **IoU** | Độ chồng lấp hai hộp = diện tích phần chung ÷ diện tích phần hợp. 1 = trùng khít, 0 = không chạm nhau. |
| **track_id** | Số hiệu mà tracker gán cho một người. Cùng người qua nhiều frame thì giữ cùng số. |
| **Khớp / keypoint** | Điểm trên cơ thể (vai, khuỷu tay, cổ tay...). Một "khung xương" là tập các khớp. |
| **Tensor** | Mảng số nhiều chiều mà mạng nơ-ron xử lý. Ví dụ `(1, 32, 15, 2)` = 1 mẫu, 32 frame, 15 khớp, mỗi khớp 2 toạ độ. |
| **Logit** | Điểm thô mạng cho mỗi lớp, trước khi đổi thành xác suất. |
| **Softmax** | Hàm đổi các logit thành xác suất (dương, cộng lại bằng 1). |
| **Kalman filter** | Bộ lọc kết hợp "dự đoán theo quy luật chuyển động" với "phép đo nhiễu" để ra ước lượng tốt hơn cả hai. |
| **σ (sigma)** | Độ lệch chuẩn = "độ không chắc chắn". σ = 0.3 m nghĩa là vị trí thật khả năng cao nằm trong khoảng ±0.3 m. |
| **Odometry (`odom`)** | Phép đo robot tự đi/quay bao nhiêu (từ bánh xe, IMU). `trajectory_node` dùng để đổi vị trí người sang hệ cố định; `gesture_node` dùng để biết robot có đang chạy không. |
| **ReID** | Nhận lại một người theo ngoại hình (so hai dãy số đặc trưng rút từ ảnh). |
| **Mask** | Vùng pixel thuộc về một người, chính xác hơn hình chữ nhật bbox. |
| **EKF / IMM** | EKF: Kalman cho chuyển động không tuyến tính (ví dụ rẽ). IMM: chạy nhiều EKF song song rồi trộn theo mức phù hợp. |
| **Hệ toạ độ robot** | x = phía trước, y = bên **trái**, đơn vị mét, gốc ở tâm robot (`base_link`). |

---

## 1. Bức tranh tổng thể và "kho" mô hình

```
                         ┌────────────────────── gesture_node ──────────────────────┐
 /image_front ──ảnh──►   │ [YOLO] tìm người ─► [McByte++] gán ID ──┬─► /people/tracks  ──┐
 (màu, 640×360)          │                                         │                    │
                         │      [TargetSelector] chọn 1 người ◄────┘                    │
                         │              │                                               │
                         │   crop ─► [MediaPipe Pose] 33 điểm ─► [SkeletonAdapter] 15 khớp
                         │              ─► gom 32 frame ─► [DD-Net] ─► xác suất 8 lớp    │
                         │              ─► [CommandFilter] ─► lệnh ─► /gesture           │
                         └──────────────────────────────────────────────────────────────┘
                                                                                         │
                         ┌──────────────── trajectory_node ───────────────────────────────┘
                         │ [DepthLocator] bbox+depth → mét ─► [odom] hệ thế giới ─► [IMM] ─► quỹ đạo 2 s
                         │ ─► /people/trajectories ; [collision_risk] ─► /people/collision_risk
                         └──────────────────────────────────────────────────────────────┘
```

Hệ thống có **hai loại thành phần**. Phân biệt chúng giúp hiểu cái nào cần dữ liệu để huấn luyện, cái nào chỉ cần chỉnh tham số:

| Loại | Thành phần | Có trọng số học từ dữ liệu? | Ai huấn luyện |
|---|---|---|---|
| **Mô hình học sâu** | YOLO (`models/best.pt`, 2,5 triệu tham số) | Có | Nhóm, finetune từ `yolov5n.pt` |
| | MediaPipe PoseLandmarker lite (`pose_landmarker_lite.task`) | Có | Google, nhóm **không** huấn luyện |
| | DD-Net (`models/ddnet_gesture.pt`, 146.088 tham số) | Có | Nhóm, từ đầu (scratch) |
| | OSNet-AIN (`osnet_ain_x1_0_msmt17.pth`, ReID) | Có | Có sẵn (bộ MSMT17), nhóm **không** huấn luyện |
| | EdgeTAM (`edgetam.pt`, mask, cần GPU) | Có | Meta, nhóm **không** huấn luyện |
| **Thuật toán cổ điển** (không học) | Phần ghép của McByte++: Kalman + IoU + ghép tối ưu | Không, chỉ có tham số | — |
| | TargetSelector (máy trạng thái), CommandFilter (bộ lọc lệnh) | Không | — |
| | SkeletonAdapter, PositionChecker | Không | — |
| | DepthLocator (hình học + depth), đổi hệ odom, IMM, collision_risk | Không | — |

Hiểu như vậy: **"mắt" là các mô hình học sâu** (thấy người, nhận lại người, thấy khung xương, hiểu cử chỉ); **"trí nhớ và lý lẽ"** là các thuật toán cổ điển
(nhớ ai là ai, nội suy vị trí tương lai, quyết định có chấp nhận lệnh không).

---

## 2. Khối 1: Nhận ra người (YOLO)

### 2.1 Vào / ra

| | Nội dung |
|---|---|
| **Vào** | Một ảnh BGR (`640×360`). YOLO tự đổi cỡ về `imgsz = 640`. |
| **Ra** | Danh sách các hộp: `(x1, y1, x2, y2, conf)`, chỉ lớp `Person`. |
| **File** | `tracking/person_tracker.py` (gọi YOLO), `models/best.pt` (trọng số) |

### 2.2 Lý thuyết: YOLO là gì

**Bài toán nhận diện đối tượng (object detection)**: cho một ảnh, trả về *ở đâu* có vật gì. Ý tưởng của họ **YOLO** ("You Only Look Once"):
chỉ cần **một lần** cho ảnh qua mạng là ra toàn bộ hộp, khác với các phương pháp cũ quét nhiều cửa sổ rồi phân loại từng cái.

Cách hiểu từng bước:

1. **Backbone (xương sống)**: chuỗi lớp tích chập (convolution) biến ảnh thành các "bản đồ đặc trưng". Tích chập là một ô cửa sổ nhỏ trượt
   khắp ảnh để phát hiện hình dạng (cạnh, góc, rồi dần dần là "đầu", "vai"...). Qua mỗi tầng, ảnh nhỏ lại nhưng "hiểu" nhiều hơn.
2. **Neck + Head (đầu ra)**: lấy bản đồ ở **3 độ phân giải** khác nhau (code in ra: `stride = 8, 16, 32`). Bản đồ stride 8 (ảnh 640 → lưới 80×80)
   tốt cho người nhỏ/xa; stride 32 (lưới 20×20) tốt cho người to/gần. Mỗi ô lưới dự đoán: *"có người ở quanh đây không (conf)? hộp của họ
   là hộp nào?"*.
3. **Hậu xử lý NMS (Non-Maximum Suppression)**: một người thường kích hoạt nhiều ô lân cận → ra nhiều hộp chồng nhau. NMS giữ hộp có conf cao nhất,
   bỏ các hộp trùng nó (IoU lớn) để mỗi người còn **một** hộp.
4. **Ngưỡng `conf`**: chỉ giữ hộp có conf ≥ ngưỡng. Ngưỡng thấp → bắt được nhiều người hơn nhưng nhiều báo nhầm; cao → ngược lại.

**Huấn luyện** là điều chỉnh các trọng số sao cho hộp dự đoán trùng hộp do người gán nhãn. Hàm mất mát gồm: sai lệch vị trí hộp, sai lệch conf,
và (nếu nhiều lớp) sai lệch phân loại.

### 2.3 Mô hình của nhóm (đã kiểm tra trong file `best.pt`)

| Thuộc tính | Giá trị |
|---|---|
| Họ mô hình | `yolov5n` (n = nano, nhỏ nhất) qua thư viện ultralytics, đầu `Detect` |
| Số lớp | 1 (`Person`) |
| Số tham số | 2.508.659 |
| Huấn luyện | Finetune từ `yolov5n.pt`, 60 epoch, `imgsz 640`, `lr0 0,002`, `mosaic 1,0`, `fliplr 0,5`, xoay ±10°, dịch 0,1 |
| Dữ liệu | `Merged_Human_Dataset` (gộp 3 bộ ảnh người) |
| Kết quả (theo `NHAT_KY.md` mục 31) | Trên tập test 1.044 ảnh: precision 0,847, recall 0,764, mAP50 0,859, mAP50-95 0,537 |

**Finetune** nghĩa là: lấy mô hình đã học nhận diện 80 loại vật trên ảnh COCO rồi huấn luyện tiếp trên dữ liệu người của nhóm.
Nhờ vậy cần ít dữ liệu và hội tụ nhanh hơn học từ đầu. **Mosaic** là kỹ thuật ghép 4 ảnh thành 1 khi huấn luyện để mô hình quen với nhiều người/bối cảnh.

### 2.4 Cách code dùng YOLO: hai ngưỡng khác nhau

```
YOLO chạy với conf = 0.1  ──►  last_tracks  (MỌI người, kể cả hộp yếu)  ──►  McByte++, /people/tracks
                          └─►  lọc conf ≥ 0.4 ─► boxes  ──►  nhánh cử chỉ (crop, pose)
```

Lý do: McByte++ **cần** các hộp điểm thấp để giữ ID khi người bị che một phần (xem phần 3). Còn nhánh cử chỉ chỉ nên nhận hộp chắc chắn,
nếu không sẽ cắt ảnh sai và đưa vào MediaPipe một "người" không có thật.

---

## 3. Khối 2: Tracking (McByte++) và người chủ

### 3.1 Bài toán

YOLO chỉ cho biết *"trong ảnh này có mấy người, ở đâu"*. Nó **không nhớ** gì giữa hai ảnh. Nếu hai người ở frame này, thì ai là ai ở frame sau?
Đó là bài toán **theo dõi nhiều đối tượng (Multi-Object Tracking)**. Cách làm phổ biến là **tracking-by-detection**: ở mỗi frame, lấy các hộp YOLO rồi
**ghép** chúng với các "track" (người đang theo dõi) đã có từ frame trước.

### 3.2 Vào / ra

| | Nội dung |
|---|---|
| **Vào** | Ảnh liên tiếp **của cùng một luồng** (tracker có trạng thái; trộn hai luồng ảnh sẽ phá ID). |
| **Ra** | `TrackedPerson(track_id, bbox, conf)` cho mỗi người đã chốt ID. Publish thành `/people/tracks`. |
| **File** | `tracking/person_tracker.py` (gọi), thuật toán ở `tracking/mcbytepp/` |
| **Cấu hình** | `config/mcbytepp_person.yaml` |

### 3.3 Lý thuyết: McByte++ hoạt động thế nào

McByte++ giữ cách ghép hai lượt của ByteTrack (a–d), rồi thêm mask (e), bù chuyển động camera (f) và ReID (g).

#### (a) Dự đoán vị trí hộp bằng Kalman filter

Mỗi track có một Kalman mô tả hộp bằng **8 số**: tâm `(cx, cy)`, rộng `w`, cao `h`, và **vận tốc** của cả 4 số đó. Trước khi ghép ở frame mới, mỗi track dùng
vận tốc để **đoán hộp sẽ nằm đâu**. Đây là Kalman *trong ảnh* (`mcbytepp/kalman_filter.py`), khác với IMM trên *mặt đất* ở phần 5.

#### (b) Đo "hộp dự đoán" và "hộp YOLO" có khớp nhau không: IoU

```
IoU = diện tích phần chung / diện tích phần hợp          khoảng cách = 1 − IoU
```

| So với A = (100,100,200,300) | Giao | Hợp | IoU | Khoảng cách (1−IoU) |
|---|---|---|---|---|
| B = (110,105,210,310), người nhích nhẹ | 17.550 | 22.950 | **0,76** | 0,24 (rất giống) |
| C = (150,100,250,300), người dịch nửa thân | 10.000 | 30.000 | **0,33** | 0,67 (kém giống) |

Ở lượt 1, IoU còn được **nhân với conf** của hộp YOLO, nên hộp yếu khó chen vào track của hộp mạnh.

#### (c) Ghép tối ưu: bài toán gán (Hungarian)

Có 3 track và 3 hộp YOLO thì lập **ma trận chi phí** 3×3 rồi chọn cách ghép có **tổng chi phí nhỏ nhất** (thuật toán Hungarian). Không ghép "tham lam"
(mỗi track lấy hộp gần nhất) vì hai track có thể cùng "thèm" một hộp. Cặp có chi phí vượt ngưỡng thì bị bỏ.

#### (d) Dùng cả hộp điểm thấp

Khi một người bị che một phần, YOLO vẫn thấy họ nhưng conf tụt xuống. Vứt hộp đó thì track bị mất. Vì vậy ghép **nhiều lượt**:

```
Mỗi frame:
 1. Chia hộp YOLO:  CAO  (conf > track_thresh = 0.6)     THẤP  (0.1 .. 0.6)
 2. Mọi track dự đoán vị trí mới bằng Kalman (có bù chuyển động camera nếu bật).
 3. LƯỢT 1: track đang theo + track mất dấu ↔ hộp CAO     (chi phí 1 − IoU·conf, tối đa 0.9)
 4. LƯỢT 2: track đang theo còn lại ↔ hộp THẤP            (chi phí 1 − IoU, tối đa 0.5)
 5. LƯỢT 3: track mới thấy 1 frame ↔ hộp CAO còn lại      (tối đa 0.7)
 6. Track không ghép được → MẤT DẤU. Mất quá track_buffer = 30 frame → xoá, cất người vào bộ nhớ ReID.
 7. Hộp CAO còn thừa, conf > 0.7 → tạo track MỚI, chờ ReID (g).
```

#### (e) Mask EdgeTAM: khi ghép bằng hộp bị mơ hồ

Hai người đứng chồng nhau thì hai hộp gần trùng nhau, IoU không phân biệt được. McByte++ cho EdgeTAM lan truyền **mask** (vùng pixel) của từng người qua các frame:

- Cặp **rõ ràng** (chỉ có một lựa chọn hợp lệ) thì giữ nguyên, không cần mask.
- Cặp **mơ hồ** thì xét mask: nếu mask của track nằm gọn ≥ 90% trong hộp (`min_mm1`) và phủ ≥ 5% hộp (`min_mm2`) thì giảm chi phí của cặp đó.

Mask cần GPU CUDA (~63–98 ms/frame trên RTX 3050 Ti). `mask_mode: auto` tự tắt khi không có CUDA; khi đó còn ghép bằng hộp + ReID.

#### (f) Bù chuyển động camera (CMC)

Robot quay thì mọi người "chạy" ngang trong ảnh và dự đoán Kalman bị lệch. CMC so các điểm đặc trưng ORB giữa hai frame để tính ảnh dịch bao nhiêu, rồi dời
hộp dự đoán theo. `cmc_auto: true`: chỉ chạy khi `/odom` cho thấy robot đang chuyển động.

#### (g) ReID: trả lại ID cũ cho người quay lại

1. Mạng **OSNet-AIN** biến ảnh crop một người thành một dãy số đặc trưng. Hai ảnh cùng người cho hai dãy gần giống nhau, đo bằng **độ giống cosine** (1 = giống hệt).
2. Mỗi track lấy đặc trưng tối đa 1 lần / 5 frame, giữ tối đa 50 mẫu.
3. Người ra khỏi khung được giữ trong **bộ nhớ** (không giới hạn số người và thời gian, mất khi khởi động lại node).
4. Người mới xuất hiện được so với bộ nhớ khi đủ 2 đặc trưng: giống ≥ `reid_sim_thresh` = 0,80 **và** hai bên là lựa chọn tốt nhất của nhau → nhận **ID cũ**.
   Quá `reid_new_max_len` = 20 frame mà không khớp ai → chốt là người mới.
5. Trong lúc chờ, tracker giữ một ID tạm (số âm) và **chưa xuất** người đó ra `/people/tracks` (`output_provisional: false`).

Trên `cross.mp4`: cùng một người giống 0,81–0,87 (mức 5% thấp nhất), hai người khác nhau tối đa 0,78, nên ngưỡng đặt 0,80. Khoảng cách này hẹp: người mặc giống nhau có thể bị nhầm.

**Vòng đời một track:**

```
 hộp CAO thừa ─► CHỜ REID (chưa xuất) ─┬─ giống người cũ ─► ID CŨ ─┐
                                       └─ quá 20 frame ───► ID MỚI ─┴─► ĐANG THEO ◄──ghép lại──► MẤT DẤU
                                                                                                  │ quá 30 frame
                                                       bộ nhớ ReID (vẫn nhận lại được ID cũ) ◄────┘
```

### 3.4 Tham số hay chỉnh

| Tham số (`mcbytepp_person.yaml`) | Giá trị | Nếu tăng thì... |
|---|---|---|
| `track_thresh` | 0,6 | Ít hộp "cao" hơn; người có conf ≤ `track_thresh` + 0,1 không tạo được track mới |
| `track_buffer` | 30 | Giữ track mất dấu lâu hơn trước khi chuyển sang bộ nhớ ReID. **Đơn vị là frame đã xử lý** |
| `reid_sim_thresh` | 0,80 | Ít nhầm hai người hơn, nhưng hay cấp ID mới cho người cũ hơn |
| `reid_new_max_len` | 20 | Có thêm thời gian nhận ra người cũ, nhưng người mới có ID trễ hơn |
| `use_mask` | true | (true/false) `mask_mode` trong `gesture_params.yaml` quyết định trên robot |

### 3.5 Giới hạn

- Hai lần đo thật (2 người, có mask) nhận lại đúng 8 và 7 lần, vắng tới 11 giây; nhưng mỗi lần vẫn **thừa 1 ID**, tức ReID có bỏ sót.
- Dễ sai khi người chỉ lộ một phần thân, đổi hướng, đổi ánh sáng, thay áo, hoặc nhiều người mặc giống nhau.
- Người mới có ID trễ tối đa 20 frame đã xử lý; trong lúc đó `trajectory_node` chưa thấy họ.
- Người quay lại **đúng ID nhưng vắng quá 1 giây** thì IMM vẫn bắt đầu lại từ đầu (mục 5.4).

### 3.6 TargetSelector: khoá "người chủ" (`tracking/target_selector.py`)

**Mục đích:** có nhiều người trong khung nhưng chỉ **một** người được ra lệnh cho robot. Python thuần, là một **máy trạng thái hữu hạn**
(finite-state machine: tại mỗi thời điểm ở đúng một trạng thái; sự kiện làm chuyển trạng thái).

| | |
|---|---|
| **Vào** | Danh sách `TrackedPerson` mỗi frame + thời gian; và lệnh đã lọc của frame trước (`observe_command`). |
| **Ra** | `track_id` (chỉ xử lý cử chỉ người này) / `NO_TARGET = −1` (không xử lý ai) / `None` (không còn ai). Cộng thêm `state`, `commander_id`. |

```
             có người                       ứng viên làm Start
  IDLE  ────────────────►  SEARCHING  ─────────────────────────────►  LOCKED
   ▲                         ▲   ▲                                     │ │ ▲
   │ hết người               │   └──────────── người chủ làm End ──────┘ │ │ McByte++ trả lại
   │                         │                 chủ mất > 0.3 s ──────────┘ │ đúng ID cũ
   └─────────────────────────┴──── hết lost_grace_sec (10 s) ◄── LOST ─────┘
```

- **Chọn ứng viên:** khi có ≥ 2 người, node quét khung xương 4 lần/giây (`hand_activity.py`) để biết ai **đang giơ tay** và chuyển sang người đó (sau ít nhất
  `min_candidate_sec` = 1 s). Không ai giơ tay thì lấy người có bbox **to nhất**, rồi cứ `candidate_dwell_sec` = 5 s đổi người.
- **Khoá:** ứng viên làm `Start` và `CommandFilter` đã xác nhận → thành người chủ. **Nhả khoá:** người chủ làm `End`.
- **Chủ mất rồi quay lại:** chỉ tin ID của McByte++ (`trust_tracker_ids: auto`). Người lạ đứng đúng chỗ cũ **không** được kế thừa khoá.
  Luật đoán theo vị trí/kích thước (`reassoc_*`) chỉ dùng khi tắt ReID.

**Chạy thử thật bằng code** (người 1 đứng gần, người 2 đứng xa):

| t (s) | Tình huống | Xử lý cử chỉ của | Trạng thái | Người chủ |
|---|---|---|---|---|
| 0,0 | Có 1 và 2, chưa ai giơ tay | 1 (to nhất) | SEARCHING | — |
| 1,1 | Người 2 giơ tay | **2** | SEARCHING | — |
| 4,5 | Người 2 làm `Start` | 2 | **LOCKED** | 2 |
| 6,0 | Người 2 ra khỏi khung | 2 (còn dung sai 0,3 s) | LOCKED | 2 |
| 6,5 | Chỉ còn người 1 | không ai | **LOST** | — |
| 12,0 | Người lạ (ID 9) đứng đúng chỗ người 2 | không ai | LOST | — |
| 14,0 | Người 2 quay lại, đúng ID | 2 | **LOCKED** | 2 |
| 16,0 | Người 2 làm `End` | 2 | **SEARCHING** | — |

Nếu vắng quá 10 giây kể từ lúc `LOST` thì mất khoá: quay lại vẫn đúng ID nhưng phải làm `Start` lại.

**Cách `TargetSelector` tác động vào cử chỉ:** `PersonCropper.process(frame, target_fn)` gọi `target_fn(last_tracks)` sau mỗi lần YOLO.
Nếu trả `track_id` thì cropper chọn **đúng** hộp của track đó (không chuyển sang người khác); nếu `NO_TARGET` thì bỏ qua frame. Nhờ vậy cửa sổ cử chỉ
không bao giờ trộn khung xương của hai người (đổi người thì `GestureRecognizer._new_person()` xoá bộ đệm).

> Khoá người chủ **mặc định BẬT** (`enable_target_lock: true`, từ 17/12/2026). Đặt `false` thì ai cũng điều khiển được.

---

## 4. Khối 3: Nhận diện cử chỉ

### 4.1 Bài toán và vì sao dùng khung xương

Cần phân biệt **7 cử chỉ tay** (`MoveForward, Halt, MoveInReverse, Left, Right, Start, End`) và lớp **`None`** (không làm gì) từ video. Có hai hướng:

1. Đưa thẳng ảnh vào mạng (CNN 3D...). Nặng, và dễ bị đánh lừa bởi màu áo, nền, ánh sáng.
2. **Nhận dạng hành động từ khung xương (skeleton-based action recognition)**: trước hết tìm các khớp người, rồi chỉ phân tích *chuyển động của các khớp*.
   Đây là hướng của gói: nhẹ (mô hình cuối chỉ ~146 nghìn tham số), ít phụ thuộc bề ngoài.

Chuỗi xử lý (mỗi bước có vào/ra riêng):

```
 ảnh ─► crop người ─► 33 điểm (MediaPipe) ─► 15 khớp chuẩn hoá (SkeletonAdapter)
     ─► gom theo thời gian thành cửa sổ 32 frame ─► DD-Net ─► 8 xác suất ─► làm mượt (EMA)
     ─► CommandFilter ─► lệnh ─► (cổng người chủ) ─► /gesture
```

### 4.2 Bước 1: Cắt ảnh người (`PersonCropper`)

| | |
|---|---|
| **Vào** | Hộp YOLO (conf ≥ 0,4) + `target_id` tuỳ chọn |
| **Ra** | `CropResult`: ảnh crop, `person_box`, `track_id`, `conf`, `detected` |

Việc làm: chọn một người (đúng track nếu có `target_id`, nếu không thì hộp có IoU lớn nhất với hộp trước); **làm mượt hộp** bằng EMA
(`hộp = 0,5·hộp_mới + 0,5·hộp_cũ`) để crop không rung; **nới lề 25% mỗi phía** để tay giơ ra ngoài thân vẫn nằm trong ảnh; chịu mất YOLO tối đa 5 frame
(dùng lại hộp cũ, `detected = False`).

> **EMA (trung bình trượt mũ)**: `y_mới = α·x_mới + (1−α)·y_cũ`. α nhỏ → mượt nhưng trễ; α = 1 → không làm mượt. Gói dùng kỹ thuật này ở nhiều nơi (hộp, thước đo, xác suất).

### 4.3 Bước 2: Tìm khung xương (MediaPipe Pose)

| | |
|---|---|
| **Vào** | Ảnh crop một người |
| **Ra** | 33 điểm `(x, y, visibility)`, toạ độ pixel của ảnh crop |
| **Mô hình** | MediaPipe PoseLandmarker bản `lite` (gốc: BlazePose của Google) |

**Lý thuyết (ý chính):** BlazePose chia hai giai đoạn: (1) một mạng nhỏ **tìm vùng chứa người**; (2) một mạng thứ hai nhìn vùng đó và
**hồi quy ra 33 điểm** (mũi, mắt, tai, vai, khuỷu, cổ tay, hông, gối, cổ chân, bàn tay/chân...). Mỗi điểm kèm `visibility` ∈ [0,1] = độ tự tin rằng điểm đó
*nhìn thấy được* (không bị che/ngoài khung). Bản `lite` nhỏ và nhanh nhất, đổi lại kém chính xác hơn `full`/`heavy`.

Trong gói, MediaPipe chạy ở chế độ **IMAGE**: mỗi lần gọi là một ảnh độc lập, không nhớ gì giữa các frame (không tự theo dõi theo thời gian).
Việc nhớ/làm mượt theo thời gian do `SkeletonAdapter` và DD-Net đảm nhiệm. MediaPipe **không được huấn luyện thêm** bởi nhóm.

### 4.4 Bước 3: Chuẩn hoá khung xương (`SkeletonAdapter`)

**Mục đích:** mạng chỉ nên thấy *dáng điệu*, không bị ảnh hưởng bởi người đứng chỗ nào trong ảnh, to hay nhỏ (gần hay xa camera).

| | |
|---|---|
| **Vào** | 33 điểm theo toạ độ ảnh gốc |
| **Ra** | Mảng `(15, 2)` toạ độ đã chuẩn hoá + cờ `visible` từng khớp; hoặc `None` nếu frame không dùng được |

Các việc làm:

1. **Chọn 15 khớp theo bố cục JHMDB** (bộ dữ liệu mà DD-Net gốc dùng): `neck, belly, face, r/l shoulder, r/l hip, r/l elbow, r/l knee, r/l wrist, r/l ankle`.
   `neck` = trung điểm hai vai, `belly` = trung điểm hai hông.
2. **Dời gốc (bất biến theo vị trí):** gốc toạ độ = trung điểm hai vai. Từ đó, người đứng bên trái hay bên phải ảnh đều cho cùng số.
3. **Co giãn (bất biến theo kích thước):** chia mọi toạ độ cho **thước đo** = `độ dài thân ÷ 1,3`, làm mượt EMA với hệ số 0,3.
   Độ dài thân là khoảng cách từ trung điểm vai tới trung điểm hông.
   *Vì sao không dùng bề rộng vai?* Khi người xoay nghiêng, hai vai gần chồng nhau và bề rộng co lại rất nhiều, còn độ dài thân gần như không đổi.
4. **Khớp bị che:** giữ giá trị gần nhất từng thấy (hoặc vị trí mặc định của người đứng thẳng nếu chưa từng thấy).
5. **Loại frame xấu:** bắt buộc thấy cả hai vai; ít nhất 8 trong 15 khớp thấy được (`visibility ≥ 0,5`); không thì trả `None`.

Sau bước này, toạ độ có đơn vị "độ rộng vai chuẩn", trục y hướng **xuống** (y âm = cao hơn vai). Tay giơ cao có y của cổ tay âm.

### 4.5 Bước 4: Gom thành cửa sổ thời gian (`GestureRecognizer._make_window`)

Cử chỉ là **chuyển động**, một ảnh đơn không đủ. Nên gom khung xương của khoảng **3,2 giây**.

- Camera/CPU cho số frame mỗi giây **không đều**, nhưng DD-Net được huấn luyện với đúng **10 frame/giây, 32 frame/cửa sổ** (`fps = 10`, `T = 32`, `window_sec = (32−1)/10 = 3,1 s`).
- Vì vậy code **nội suy tuyến tính theo thời gian thật** các khớp về một lưới đều: `t0 + k/10`, k = 0..31 (với `t0 = now − 3,1 s`). Giống như vẽ lại đường cong chuyển động rồi lấy mẫu đều đặn.
- Điều kiện để có kết quả (không thì trả `label = None` kèm lý do): có ≥ 2 điểm, điểm đầu không muộn hơn `t0 + 0,6 s`; ≥ 60% frame trong cửa sổ có khung xương dùng được;
  điểm cuối không cũ hơn 0,6 s.
- Đổi người (track khác) thì **xoá cả cửa sổ**.

### 4.6 Bước 5: Mô hình DD-Net

**DD-Net** = *Double-feature Double-motion Network* (Yang và cộng sự, 2019): mạng **rất nhỏ** để phân loại hành động từ khung xương. Tên "double" vì dùng hai cặp đặc trưng:

| Đặc trưng | Là gì | Vì sao hữu ích |
|---|---|---|
| **JCD** (Joint Collection Distances) | Khoảng cách Euclid giữa **mọi cặp khớp** trong một frame: 15 khớp → 15·14/2 = **105 số/frame** | Khoảng cách **không đổi khi dịch hoặc xoay** cả khung xương → mạng chỉ thấy "dáng". Sau đó chuẩn hoá `(M − trung bình)/trung bình` để không phụ thuộc người to/nhỏ |
| **Chuyển động chậm** | Hiệu giữa khớp ở frame `t+1` và `t` (vận tốc), trên cả chuỗi 32 frame | Cho biết khớp đang đi đâu, nhanh cỡ nào |
| **Chuyển động nhanh** | Lấy **cách một frame**, rồi lấy hiệu (vận tốc ở thang thời gian thô hơn, 16 bước) | Bắt các chuyển động lớn, chậm hơn mà "chậm" bỏ sót |

(Cách hiểu "chậm/nhanh": hai thang thời gian khác nhau. Cùng một cú vẫy tay, cả mắt nhìn chi tiết lẫn mắt nhìn tổng quát đều có thông tin riêng.)

**Kiến trúc từng tầng.** Số liệu kích thước dưới đây in ra từ chính `models/ddnet_gesture.pt` (f = 16):

```
 Đầu vào P                           (1, 32, 15, 2)    32 frame × 15 khớp × 2 toạ độ
   ├─ JCD            (1, 32, 105) ─► nhánh JCD  ─► (1, 16, 16)   [kênh 16, thời gian 16]
   ├─ chuyển động chậm (1, 32, 30) ─► nhánh chậm ─► (1, 16, 16)
   └─ chuyển động nhanh(1, 16, 30) ─► nhánh nhanh─► (1, 16, 16)
 Ghép 3 nhánh theo kênh                (1, 48, 16)
 block1 + MaxPool                      (1, 32, 8)
 block2 + MaxPool                      (1, 64, 4)
 block3                                (1, 128, 4)
 GlobalMaxPool theo thời gian          (1, 128)           ← "dấu vân tay" của cả đoạn chuyển động
 fc1 (128) → fc2 (128) → classifier    (1, 8)             ← 8 logit, mỗi lớp một số
```

**Các khối xây dựng (giải thích bằng hình ảnh):**

- **Conv1D (tích chập 1 chiều theo thời gian):** một "cửa sổ trượt" quét dọc trục thời gian. Với `kernel = 3` nó nhìn 3 frame liền nhau để nhận ra một mẫu chuyển động ngắn
  (ví dụ "đang đi lên rồi dừng"). Với `kernel = 1` nó không nhìn lân cận mà chỉ **trộn các kênh đặc trưng tại cùng một thời điểm** (như trộn màu).
  Nhiều bộ lọc song song → nhiều "kênh", mỗi kênh học một kiểu mẫu.
- **BatchNorm:** chuẩn hoá đầu ra mỗi tầng (trung bình 0, độ lệch 1) trong từng lô, giúp huấn luyện ổn định, nhanh hội tụ.
- **LeakyReLU(0,2):** hàm kích hoạt; số dương giữ nguyên, số âm chỉ giữ 20%. Cho phép mạng biểu diễn quan hệ phi tuyến (không chỉ là phép cộng nhân).
- **MaxPool(2):** gộp mỗi 2 bước thời gian liên tiếp lấy giá trị lớn nhất → chiều thời gian giảm một nửa (32 → 16 → 8 → 4). Giúp mạng nhìn dần **ở thang thời gian lớn hơn** và bớt nhạy với sai lệch vài frame. Vì qua 3 lần gộp nên `T` phải chia hết cho 8.
- **GlobalMaxPool:** với mỗi kênh, lấy giá trị lớn nhất trên toàn bộ thời gian → kết quả **không phụ thuộc cử chỉ xảy ra ở đoạn nào** trong 3,2 s.
- **Dropout:** khi huấn luyện, ngẫu nhiên "tắt" một phần nơ-ron để mạng không học vẹt (chống quá khớp). Bản `Dropout1d` tắt cả một kênh.
- **Fully-connected (fc):** mỗi đầu ra là tổ hợp có trọng số của mọi đầu vào; hai tầng 128 rồi một tầng cuối ra 8 số.

**Từ logit tới xác suất:**

```
softmax(z)_i = e^{z_i} / Σ_j e^{z_j}
```

Ví dụ (rút gọn còn 5 lớp): logit `[2,1; 0,3; −0,5; 0,0; −1,0]` cho xác suất `[0,711; 0,117; 0,053; 0,087; 0,032]` (cộng lại = 1). Lớp có logit lớn nhất có xác suất cao nhất, và chênh lệch càng lớn thì xác suất càng "chắc".

**Làm mượt theo thời gian:** xác suất của mỗi cửa sổ được trộn EMA với kết quả trước (`ema = 0,5`): `p̄ = 0,5·p_mới + 0,5·p̄_cũ`, tránh nhãn nhảy loạn giữa hai frame liền nhau.

> **Lớp `None`** (từ 17/12/2026) dạy cho mô hình biết "đứng yên, thả tay" không phải cử chỉ. Trước đó model đoán người đứng yên là `Start` với xác suất > 90%.
> Hành vi khác (đi lại, vẫy tay) chưa có nhiều dữ liệu, nên `CommandFilter` vẫn cần để chặn dự đoán yếu.

### 4.7 Huấn luyện DD-Net (offline, trong `Human Detection/Human Detection/training/`)

| Hạng mục | Nội dung |
|---|---|
| Dữ liệu | Video tự quay bằng camera robot (người S11–S17), **không dùng RoCoG** từ v7. 382 clip: train 179, val 80, test 123; **chia theo người**. Clip `Start`/`End` tập train được tua chậm, clip `None` ghép từ đoạn thả tay |
| Nhãn | 8 lớp theo thứ tự `MoveForward=0, Halt=1, MoveInReverse=2, Left=3, Right=4, Start=5, End=6, None=7` (chỉ số trong model, **khác** số trên `/gesture`) |
| Tiền xử lý | Chạy đúng pipeline YOLO → MediaPipe → SkeletonAdapter lên mỗi video, lưu khung xương `.npz`; lấp frame hỏng, **resample về 10 fps** |
| Cắt mẫu | Mỗi lần lấy một **cửa sổ ngẫu nhiên** 32 frame (bỏ 0,3 s đầu/cuối clip vì người có thể chưa làm cử chỉ); lúc đánh giá thì trượt cửa sổ đều rồi lấy trung bình xác suất cả video |
| Tăng cường (augment) | Xoay ±10°, phóng to/thu nhỏ 0,9–1,1, đổi tốc độ cử chỉ 0,8–1,2, nhiễu Gauss 0,02, che ngẫu nhiên một khớp (xác suất 0,3); **lật ngang tắt** vì Left/Right gắn với tay cụ thể |
| Hàm mất mát | Cross-entropy có **label smoothing = 0,1** (nhãn "mềm": đúng = 0,9 thay vì 1, giúp mô hình bớt quá tự tin) |
| Tối ưu | AdamW (`lr 1e-3`, `weight_decay 1e-4`), giảm lr một nửa khi val loss đứng yên 10 epoch (`ReduceLROnPlateau`), cắt gradient, dừng sớm sau 40 epoch không cải thiện |
| Khởi tạo | **Từ đầu (scratch)**; repo DD-Net gốc không kèm trọng số pretrain |
| Kết quả `v7_khong_rocog` | val 100% (80 clip), **test 99,2%, macro-F1 99,0%** (123 clip); test có thêm RoCoG đứng xa: 96,7%; chọn ở epoch 88 |

> **Cách đọc "test 99,2%":** test chỉ có 2 người (S16, S17) của nhóm, cử chỉ dàn dựng rõ ràng, đứng ~2 m.
> Nó chứng tỏ pipeline chạy đúng trên loại dữ liệu này, **chưa** chứng tỏ nhận đúng trong nhà máy hay khi người chỉ đi lại bình thường.

### 4.8 Bước 6: Bộ lọc lệnh (`CommandFilter`)

**Vấn đề:** mô hình đoán sai thoáng qua một vài lần là chuyện thường. Robot không được giật lệnh theo từng dự đoán. Kỹ thuật chung là
**debounce / hysteresis** (chống rung): chỉ đổi lệnh khi *bằng chứng đủ mạnh và đủ lâu*.

| | |
|---|---|
| **Vào** | `(label, prob, now)` mỗi lần dự đoán |
| **Ra** | Một trong `MoveForward, Halt, MoveInReverse, Left, Right, Start, End, None` |
| **Tham số** | `conf_threshold = 0,7`, `halt_conf_threshold = 0,6` (riêng `Halt`), `confirm_count = 3`, `hold_sec = 3,0`, `lost_sec = 1,0` |

Luật (đã đọc trong code và chạy thử):

1. Dự đoán có `prob` dưới ngưỡng (0,7; `Halt` 0,6) được **coi như `None`** và vẫn được **đếm** như một dự đoán `None`.
2. Muốn **đổi** sang lệnh mới: cùng một nhãn, đạt ngưỡng, **3 lần liên tiếp**. Riêng `Halt` chỉ cần **1 lần** (dừng là hướng an toàn nên không bắt chờ).
3. Vẫn đang làm đúng cử chỉ hiện tại và đạt ngưỡng → giữ lệnh và gia hạn.
4. Không có cử chỉ mới quá `hold_sec = 3 s` → về `None`.
5. Mất người/khung xương quá `lost_sec = 1 s` → về `None`.

**Chạy thử thật:**

| t (s) | Dự đoán | p | Lệnh | Giải thích |
|---|---|---|---|---|
| 0,0 | MoveForward | 0,95 | None | mới 1 lần |
| 0,1 | MoveForward | 0,96 | None | mới 2 lần |
| 0,2 | MoveForward | 0,97 | **MoveForward** | đủ 3 lần liên tiếp |
| 0,4 | MoveForward | 0,60 | MoveForward | thấp, nhưng mới 1 lần "None" |
| 0,5 | MoveForward | 0,55 | MoveForward | 2 lần |
| 0,6 | MoveForward | 0,50 | **None** | 3 lần thấp liên tiếp, coi là người đã hạ tay |
| 0,7 | Halt | 0,65 | **Halt** | Halt chỉ cần 1 lần, ngưỡng 0,6 |
| 0,8–0,9 | MoveForward | 0,95 | Halt | mới 2 lần |
| 1,0 | MoveForward | 0,95 | **MoveForward** | đủ 3 lần |
| 1,1 | (mất người) | — | MoveForward | vẫn trong `lost_sec` |
| 2,3 | (mất người) | — | **None** | quá 1 s |

Hệ quả thiết kế: giữ cử chỉ đúng 3 lần liên tiếp mới được nhận → độ trễ khoảng 3 chu kỳ xử lý.

### 4.9 Bước 7: Cổng người chủ và đầu ra

`gate_command(cmd)` trong `gesture_node`: nếu bật khoá người chủ mà chưa khoá ai (`SEARCHING`), **chỉ `Halt` được đi qua** (`halt_from_any`), mọi lệnh khác bị đổi thành `None`.
Khi người chủ làm `End`, số `7` được gửi **một lần** rồi mới nhả khoá.
Rồi publish:

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/gesture` | `Int32` | `0 MoveForward, 1 Halt, 2 MoveInReverse, 3 Left, 4 Right, 5 None, 6 Start, 7 End` |
| `/gesture/name` | `String` | Tên lệnh |
| `/gesture/raw` | `String` (JSON) | Dự đoán thô: `label, prob, probs` (8 lớp), `person`, `skeleton`, `reason`, `position`... |
| `/gesture/person` | `Detection2DArray` | Hộp người đang được nhận diện |
| `/gesture/position` | `String` | `OK / TOO_CLOSE / TOO_FAR / OFF_CENTER / NONE` |
| `/gesture/debug_image` | `Image` | Ảnh có hộp và `<cử chỉ> <xx>%` |

### 4.10 Kiểm tra vị trí đứng (`PositionChecker`)

Không phải AI, chỉ là luật trên hộp người và khớp, để nhắc người dùng đứng đúng chỗ:

| Trạng thái | Điều kiện |
|---|---|
| `TOO_CLOSE` | Hộp cao quá 95% ảnh, **hoặc** chạm mép trên/trái/phải ảnh (4 px), **hoặc** khớp mũi/vai/khuỷu/cổ tay nằm ngoài ảnh |
| `TOO_FAR` | Hộp cao dưới 45% ảnh |
| `OFF_CENTER` | Tâm hộp lệch giữa ảnh quá 30% bề rộng (chỉ xét khi khoảng cách đã ổn) |
| `OK` | Còn lại |

Trạng thái mới phải **giữ ổn định ≥ 0,7 s** mới được báo (tránh nhấp nháy) và nhắc lại sau 3 s nếu vẫn sai. Các ngưỡng `POS_*` là giá trị ban đầu, **chưa đo**.

---

## 5. Khối 4: Dự đoán quỹ đạo và nguy cơ va chạm

### 5.1 Bài toán

Biết ở mỗi frame có những người nào (hộp + ID), cần trả lời: *"mỗi người đang ở đâu so với robot (tính bằng mét), đang đi hướng nào, nhanh cỡ nào,
và 2 giây tới họ có thể ở đâu? Có ai sắp đâm vào robot không?"* Chia làm 4 bước:

```
 hộp (pixel) + depth ─► [DepthLocator] ─► (x,y) mét hệ robot ─► [odom] ─► (x,y) mét hệ thế giới + độ bất định
            ─► [IMM, mỗi người] ─► vị trí, vận tốc đã lọc
            ─► ngoại suy 2 s ─► 8 điểm tương lai (x,y,σ)
            ─► [collision_risk] ─► SAFE / WARN / DANGER
```

### 5.2 Bước 1: Từ pixel ra mét bằng camera depth (`DepthLocator`) và odometry (`OdomBuffer`)

| | |
|---|---|
| **Vào** | `TrackedPerson` (hộp pixel) + ảnh depth `/depth_front` (đã căn theo ảnh màu, cùng stamp) + `CameraInfo` (fx, fy, cx, cy) + pose robot từ `/odom` |
| **Ra** | `Observation(track_id, x, y, std, method="depth")`, toạ độ **hệ odom** (cố định với mặt đất), mét |
| **Tham số** (`trajectory_params.yaml`, `cam_x/y/z` đã đo; góc và `depth_std_*` **chưa đo**) | Vị trí lắp camera `cam_x, cam_y, cam_z, cam_yaw_deg, cam_pitch_deg`; `depth_std_base`, `depth_std_k` |

Camera RealSense đo **khoảng cách thật** cho từng pixel, nên không cần giả định mặt đất phẳng hay chiều cao người.

**(1) Lấy depth của người** (`tracking/depth_locator.py`): điểm giữa thân `u = giữa bbox`, `v = đỉnh + 0,4 × chiều cao bbox`
(tránh chân lẫn sàn, tránh đầu lẫn nền). Đọc depth trong ô 21×21 px quanh điểm đó, bỏ điểm 0 (không đo được) và ngoài [0,3; 8] m,
lấy **trung vị** → `Z`. Trung vị chống được lỗ và vài điểm rơi ra nền.

**Đọc depth bền hơn với dữ liệu thật:** bán kính ô tỉ lệ với **bề rộng bbox** (`depth_radius_ratio = 0,15`, kẹp trong 3 đến 10 pixel), vì người ở xa hoặc đứng nghiêng thì bbox hẹp, ô cố định 21 px sẽ có đa số điểm là nền và trung vị rơi vào nền (đã có test). Nếu các điểm tách thành nhiều bề mặt (khe depth > `depth_cluster_gap_m` = 0,35 m), node lấy bề mặt **gần nhất** chiếm ít nhất 20% số điểm hợp lệ, rồi lấy trung vị. Độ lệch chuẩn của bề mặt được đưa vào `std`: `std = sqrt((base + k·Z²)² + spread²)`.

**(2) Chiếu ngược pinhole** (hệ quang học: X phải, Y xuống, Z ra trước):
```
X = (u − cx) · Z / fx        Y = (v − cy) · Z / fy
```
`fx, fy, cx, cy` lấy từ `/image_front/camera_info` hoặc `/camera_info` (đọc từ firmware RealSense, chỉ nhận `frame_id` = `camera_front_link`).
Chưa nhận được thì dùng `intr_*` trong yaml: số đã đo của camera trước trên robot (fx 454,14; fy 453,86; cx 328,92; cy 186,52 ở 640×360).

**(3) Sang hệ robot `base_link`** (x trước, y trái, z lên): hệ thân camera là `(Z, −X, −Y)`; xoay theo góc cúi `cam_pitch_deg`, góc quay
`cam_yaw_deg`, rồi cộng vị trí lắp `(cam_x, cam_y, cam_z)`. Bỏ `z` → vị trí người trên mặt đất `(x_r, y_r)`.

**Ví dụ:** fx = 460, cx = 320; người ở cột `u = 366`, depth 2,0 m, camera lắp đúng tâm robot →
`X = 46 × 2/460 = 0,2 m` sang phải → `x_r = 2,0 m`, `y_r = −0,2 m` (âm = bên phải). (Có trong `test/test_depth_odom.py`.)

**(4) Sang hệ thế giới `odom`** (`tracking/odom.py`): lấy pose robot `(ox, oy, yaw)` **nội suy đúng stamp của ảnh** từ bộ đệm odom, rồi
```
x = ox + cos(yaw)·x_r − sin(yaw)·y_r
y = oy + sin(yaw)·x_r + cos(yaw)·y_r
```
Vì sao cần: camera gắn trên robot. Robot chạy/quay thì người đứng yên cũng "trôi" trong hệ robot và bộ lọc tưởng người đang đi.
Lọc trong hệ odom thì vận tốc ước lượng là **vận tốc thật của người** (có test: robot chạy 0,5 m/s tới người đứng yên → vận tốc người ≈ 0).
Phải nội suy theo stamp ảnh vì robot quay 30°/s thì lệch 0,1 s đã làm người ở 3 m lệch ~0,16 m.

**Độ bất định:** `std = depth_std_base + depth_std_k · Z²` (mặc định 0,05 + 0,01·Z²: 0,09 m ở 2 m, 0,21 m ở 4 m). Sai số depth stereo tăng
theo bình phương khoảng cách. Hai hằng số **chưa đo**.

**Khi bỏ qua frame:** chưa có `camera_info`; không có ảnh depth lệch < `depth_sync_tol_sec` (0,05 s) so với stamp tracks;
có `odom_topic` nhưng odom trễ hơn `odom_max_extrap_sec` (0,2 s). Đặt `odom_topic: ""` để chạy không odom (hệ thế giới = `base_link`, coi robot đứng yên).

### 5.3 Lý thuyết: Kalman filter và IMM

#### (a) Kalman filter: nền tảng

**Bài toán:** ta không bao giờ biết chính xác vị trí người. Có hai nguồn thông tin đều không hoàn hảo:

1. **Mô hình chuyển động** ("nếu họ đang đi 0,5 m/s thì 0,1 giây sau họ đã đi thêm 5 cm") → dự đoán, nhưng người có thể đổi ý.
2. **Phép đo** từ camera → nhiễu (do bbox rung, sai số pixel...).

**Kalman filter** kết hợp hai nguồn theo trọng số **tỉ lệ nghịch với độ không chắc chắn** của mỗi nguồn. Nếu phép đo rất nhiễu thì tin dự đoán nhiều hơn;
nếu dự đoán đã cũ và bất định thì tin phép đo nhiều hơn.

**Dạng đơn giản nhất** (vận tốc không đổi, dùng để hiểu ý tưởng): `s = [x, y, vx, vy]` (vị trí và vận tốc trên mặt đất). Bộ lọc luôn nhớ thêm **ma trận hiệp phương sai `P`**
= "mức độ không chắc chắn về `s`" (đường chéo là phương sai: `σ² `của từng thành phần).

**Hai bước lặp lại mỗi frame:**

```
DỰ ĐOÁN (sau dt giây):     s ← F·s                     F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
                                                       (vị trí += vận tốc·dt, vận tốc giữ nguyên)
                           P ← F·P·Fᵀ + Q              (bất định tăng thêm Q vì người có thể tăng/giảm tốc)

CẬP NHẬT (có phép đo z):   S = H·P·Hᵀ + R              H = [[1,0,0,0],[0,1,0,0]]  (ta chỉ đo vị trí)
                           K = P·Hᵀ·S⁻¹                (độ lợi Kalman K ∈ [0,1], quyết định tin ai hơn)
                           s ← s + K·(z − H·s)         (sửa dự đoán bằng một phần "sai khác giữa đo và dự đoán")
                           P ← (I−KH)·P·(I−KH)ᵀ + K·R·Kᵀ     (dạng Joseph, giữ P đối xứng, ổn định số)
```

- **`R = std²·I`**: độ nhiễu phép đo. `std` lấy từ `DepthLocator` (xa thì lớn).
- **`Q`**: độ "bất ngờ" của người (gia tốc ngẫu nhiên). Tham số `accel_std` (0,3 m/s^1,5): **lớn** → bám sát phép đo nhưng dự đoán tương lai "không chắc";
  **nhỏ** → mượt nhưng chậm đổi hướng.
- **Độ lợi `K`:** trực giác một chiều: `K = P/(P+R)`. Dự đoán rất chắc (`P ≪ R`) → `K ≈ 0`, gần như bỏ qua phép đo. Dự đoán không chắc (`P ≫ R`) → `K ≈ 1`, tin hẳn phép đo.

#### (b) IMM: ba mô hình chuyển động chạy song song (`tracking/imm_predictor.py`)

Người không chỉ đi đều: họ dừng, tăng tốc, rẽ. **IMM (Interacting Multiple Model)** chạy ba bộ lọc cùng lúc cho mỗi người, mỗi bộ một giả thuyết:

| Mô hình | Giả thuyết | Hợp với | Tham số nhiễu |
|---|---|---|---|
| **CV** | Vận tốc không đổi | Đi thẳng đều | `accel_std` 0,3 |
| **CA** | Gia tốc không đổi | Bắt đầu đi, dừng lại, đổi tốc độ | `imm_ca_jerk_std` 0,1 |
| **CT** | Tốc độ quay không đổi | Rẽ, đi vòng | `accel_std` 0,3; `imm_ct_turn_std` 0,2 |

Trạng thái chung có 7 số: `[x, y, vx, vy, ax, ay, ω]` (ω = tốc độ quay). CA và CT có công thức không tuyến tính nên dùng **EKF**: Kalman với ma trận `F` là đạo hàm
tại trạng thái hiện tại. Mỗi frame:

```
1. TRỘN      mỗi mô hình bắt đầu từ hỗn hợp của cả ba (người có thể vừa đổi kiểu đi)
2. DỰ ĐOÁN   mỗi mô hình tự đoán vị trí mới
3. CẬP NHẬT  mỗi mô hình so với phép đo; đoán trúng hơn → xác suất tăng
4. GỘP       vị trí, vận tốc, σ = trung bình theo xác suất của ba mô hình
```

`imm_mode_stay_prob` = 0,99: xác suất giữ nguyên kiểu đi sau 1/30 s. Khoảng thời gian dài hơn thì tính lại theo thời gian thật.

**Ví dụ chạy thật** (người đi ra xa ≈ 0,5 m/s, đo mỗi 0,1 s, `std` đo 0,1 m, vận tốc ban đầu **chưa biết**):

| Phép đo | Vị trí sau lọc | **Vận tốc ước lượng** | σ vị trí | **σ vận tốc** |
|---|---|---|---|---|
| 2,00 (khởi tạo) | 2,000 | 0,000 | 0,100 | 2,000 |
| 2,05 | 2,042 | +0,333 | 0,091 | 1,156 |
| 2,11 | 2,102 | +0,489 | 0,088 | 0,670 |
| 2,14 | 2,144 | +0,457 | 0,082 | 0,445 |
| 2,20 | 2,196 | +0,479 | 0,077 | 0,327 |
| 2,26 | 2,252 | +0,503 | 0,072 | 0,261 |
| 2,30 | 2,301 | **+0,500** | 0,069 | **0,222** |

Sau 6 phép đo, bộ lọc **tự suy ra** vận tốc ≈ 0,50 m/s dù không đo vận tốc trực tiếp. Dự đoán từ đó:

| Sau | Vị trí dự đoán | σ |
|---|---|---|
| 0,5 s | 2,55 m | 0,18 m |
| 1,0 s | 2,80 m | 0,36 m |
| 2,0 s | 3,30 m | **0,93 m** |

σ **tăng nhanh theo thời gian** vì sai lệch vận tốc cộng dồn thành sai lệch vị trí.

**Ví dụ đổi kiểu đi** (mô phỏng: đi thẳng 1 m/s trong 2 s, rẽ trái 1 rad/s trong 2 s, rồi đi thẳng tiếp):

| Thời điểm | CV | CA | CT |
|---|---|---|---|
| Cuối đoạn đi thẳng (2 s) | 0,08 | **0,84** | 0,08 |
| Rẽ được 1 s | 0,41 | 0,02 | **0,57** |
| Cuối đoạn rẽ (4 s) | 0,23 | 0,03 | **0,74** |
| Đi thẳng lại 2 s | 0,11 | **0,75** | 0,13 |

Khi đi thẳng đều, CA thắng CV vì được đặt nhiễu nhỏ hơn và gia tốc ước lượng ≈ 0; đây không phải là người đang tăng tốc.

**Tốt hơn Kalman CV bao nhiêu?** Trên `quy_dao.csv` (5.355 quan sát, camera đứng yên), sai số ở 2 s là 0,229 m so với 0,235 m của Kalman CV: chỉ hơn chút ít.
Dữ liệu này có ít đoạn rẽ/dừng gấp hay không thì chưa phân tích riêng.

### 5.4 Bước 2: Nhiều người (`IMMTrajectoryPredictor`)

> **Cổng loại phép đo sai (`gate_chi2 = 13,8`):** trước khi `update`, bộ dự đoán tính khoảng cách Mahalanobis giữa phép đo và vị trí đang dự đoán (có xét độ bất định `S = P + R`). Vượt ngưỡng (~99,9% với 2 bậc tự do) thì **bỏ phép đo đó** và giữ dự đoán, nên một lần đọc depth nhầm nền không làm vị trí và vận tốc nhảy. Sau `max_rejects = 3` phép đo liên tiếp bị loại thì nhận lại, vì khi đó người thật sự đã dịch chỗ. Tắt bằng `gate_chi2: 0`.

Mỗi `track_id` có **một IMM riêng**. Mỗi frame (kể cả khi không có ai):

| Tình huống | Hành vi |
|---|---|
| ID mới | Tạo IMM tại vị trí đo; vận tốc ban đầu 0, bất định `init_vel_std` (2 m/s); ba mô hình cùng xác suất |
| ID đã có, có phép đo | `predict(dt)` rồi `update` (dt tính từ **timestamp ảnh**, nên tốc độ xử lý không đều không làm sai vận tốc) |
| ID đã có, frame này không thấy | Chỉ `predict` → "**coasting**" (đi tiếp theo vận tốc cũ) |
| Không thấy quá `lost_sec = 1 s` | Xoá track |
| Cách hai lần gọi > `max_dt = 2 s` | Xoá tất cả (coi như mất luồng ảnh) |
| `hits < min_hits = 5` | Chưa xuất ra (vận tốc từ ít phép đo rất nhiễu, xem bảng trên: sau 1 phép đo σ vận tốc vẫn lớn) |

Với track đủ điều kiện, tạo `PersonTrajectory` gồm trạng thái hiện tại và **8 điểm tương lai** (t = 0,25; 0,5; …; 2,0 s), mỗi điểm `(x, y, σ)` từ `forecast`
(σ ở đây là `sqrt((P_xx + P_yy)/2)`, tức độ bất định gộp thành một số đẳng hướng).

> **ID mới = IMM mới**: McByte++ đổi ID giữa chừng thì lịch sử vận tốc mất, người đó cần 5 phép đo mới có quỹ đạo. Vắng quá 1 s rồi quay lại
> **đúng ID cũ** thì cũng vậy, vì IMM cũ đã bị xoá.

### 5.5 Bước 3: Đầu ra của `trajectory_node`

`/people/trajectories` (`std_msgs/String`, JSON) mỗi frame:

```json
{ "stamp": 1730800000.12, "status": "OK", "frame": "odom", "unit": "m", "detected": 1, "located": 1, "commander_id": 3,
  "robot": {"x": 1.2, "y": 0.4, "yaw_deg": 15.0, "vx": 0.3},
  "people": [ {
    "id": 7, "hits": 25, "coasting": false,
    "x": 3.183, "y": 0.0, "vx": 0.685, "vy": 0.0, "speed": 0.685, "heading_deg": 0.0,
    "feet_visible": true, "method": "depth", "is_commander": false,
    "rel": {"x": 2.1, "y": -0.3, "range": 2.121, "bearing_deg": -8.1},
    "future": [ {"t": 0.25, "x": 3.355, "y": 0.0, "sigma": 0.143}, "...", {"t": 2.0, "x": 4.554, "y": 0.0, "sigma": 2.069} ] } ] }
```

- `x, y, vx, vy, future`: **hệ odom** (cố định với mặt đất). `heading_deg = atan2(vy, vx)` cũng trong hệ odom.
- `rel`: vị trí hiện tại **so với robot** (x trước, y trái), `range` khoảng cách, `bearing_deg` góc (0° = thẳng trước, + = bên trái).
- `robot`: pose robot trong hệ odom tại stamp ảnh.
- `is_commander`: khớp `/people/target_id`.
- `/people/markers` (rviz): mỗi người một đường gấp khúc (hiện tại + các điểm tương lai); frame = hệ thế giới (`odom`).

### 5.6 Bước 4: Nguy cơ va chạm (`tracking/collision_risk.py`)

**Ý tưởng hình học:** robot là một **hình tròn** bán kính `robot_radius` (0,40 m), người cũng coi như hình tròn `person_radius` (0,30 m). Hai hình tròn **chạm nhau**
khi khoảng cách tâm < tổng bán kính = **0,70 m**. Với mỗi thời điểm `t` trong 2 giây tới:

```
d_eff(t) = khoảng_cách( vị_trí_người(t), vị_trí_robot(t) )  −  sigma_k · σ(t)
```

- `vị_trí_người(t)`, `σ(t)`: nội suy tuyến tính giữa các điểm dự đoán (bước 0,05 s). Nội suy là cần thiết: nếu chỉ xét 8 điểm cách nhau 0,25 s thì người chạy nhanh có thể lướt qua robot giữa hai điểm mà không bị phát hiện (đã có test cho trường hợp này).
- Quỹ đạo (hệ odom) được đổi về **hệ robot tại pose hiện tại** (`trajectory_to_base`), rồi `vị_trí_robot(t) = (robot_vx·t, 0)` với `robot_vx = twist.linear.x` của odom.
- Trừ `sigma_k·σ`: dự đoán càng xa càng kém chắc → coi người "gần hơn" để thận trọng. Mặc định `sigma_k = 0,5`.

Lấy `min` của `d_eff` theo `t`, rồi:

| Mức | Điều kiện | Mặc định |
|---|---|---|
| `DANGER` | `d_eff < robot_radius + person_radius` | < 0,70 m |
| `WARN` | thêm `risk_warn_margin` | < 1,30 m |
| `SAFE` | còn lại | |

Kết quả thử bằng code (`accel_std = 0,3`, `sigma_k = 0,5`, robot đứng yên, thử theo bước 0,25 m): người đi thẳng vào robot 1 m/s → `DANGER` từ 3,0 m, `WARN` từ 3,75 m;
đứng yên → `DANGER` ở 1,0 m, `WARN` ở 1,25–1,5 m, `SAFE` từ 1,75 m. Bảng đầy đủ: [KIEN_TRUC.md](KIEN_TRUC.md) mục C2.
Thiếu dữ liệu thì mức là `UNKNOWN` kèm `status`: nghĩa là **không biết**, không phải an toàn.
Topic: `/people/collision_risk` (JSON).

**Về chuyển động của robot:** IMM chạy trong hệ odom nên vận tốc người không lẫn chuyển động robot; khi tính nguy cơ, chuyển động robot
chỉ được cộng **một lần** qua `robot_vx`. Robot **đang quay** thì mô hình "robot đi thẳng" trong 2 s tới vẫn là gần đúng.

---

## 6. Bảng tổng hợp thuật toán và mô hình

| # | Tên | Loại | Làm gì | Lý thuyết gốc | Nơi trong code | Tham số hay chỉnh |
|---|---|---|---|---|---|---|
| 1 | YOLO (yolov5n, finetune) | Mạng nơ-ron tích chập (học) | Tìm hộp người | One-stage detector + NMS | `models/best.pt`, `tracking/person_tracker.py` | `conf` 0,1/0,4; `imgsz` 640 |
| 2 | McByte++ (ghép nhiều lượt) | Thuật toán (không học) | Gán và giữ ID | Tracking-by-detection; ghép cả hộp điểm thấp | `tracking/mcbytepp/tracker.py`, `config/mcbytepp_person.yaml` | `track_thresh`, `track_buffer` |
| 2b | EdgeTAM (mask) | Mạng nơ-ron (học, của Meta) | Tách người chồng nhau | Lan truyền mask qua video | `mcbytepp/mask_stream.py`, `models/edgetam.pt` | `mask_mode` |
| 2c | OSNet-AIN (ReID) | Mạng nơ-ron (học, có sẵn) | Nhận lại người quay lại | Đặc trưng ngoại hình + độ giống cosine | `mcbytepp/reid.py`, `osnet_ain.py` | `reid_sim_thresh`, `reid_new_max_len` |
| 2d | CMC (ORB) | Thuật toán | Bù chuyển động camera | Khớp điểm đặc trưng giữa hai ảnh | `mcbytepp/gmc.py` | `cmc_auto` |
| 3 | Kalman 8 chiều (trong McByte++) | Lọc | Dự đoán hộp frame kế | Kalman, vận tốc không đổi | `mcbytepp/kalman_filter.py` | (cố định) |
| 4 | Gán tối ưu (Hungarian / `lap`) | Thuật toán | Ghép track–hộp | Bài toán phân công | `mcbytepp/tracker.py` | `max_cost_1/2/unconfirmed` 0,9 / 0,5 / 0,7 |
| 5 | TargetSelector + HandActivity | Máy trạng thái | Chọn và khoá người chủ | FSM; ưu tiên người đang giơ tay | `tracking/target_selector.py`, `gesture/hand_activity.py` | `lock_gesture`, `unlock_gesture`, `*_sec` |
| 6 | MediaPipe PoseLandmarker lite | Mạng nơ-ron (học, của Google) | 33 điểm cơ thể | BlazePose, 2 giai đoạn | `gesture/pose_estimate.py` | (bản lite/full) |
| 7 | SkeletonAdapter | Biến đổi hình học | 33→15 khớp, chuẩn hoá | Bất biến dịch và co giãn | `gesture/skeleton_adapter.py` | `MIN_VISIBILITY` 0,5; `SCALE_SMOOTHING` 0,3 |
| 8 | Nội suy tuyến tính theo thời gian | Thuật toán | Đưa về 10 fps đều | Resampling | `gesture/gesture_recognizer.py` | `T` 32; `fps` 10 |
| 9 | DD-Net (lite) | Mạng nơ-ron 1D-CNN (học) | Phân loại 8 lớp | JCD + chuyển động 2 thang + Conv1D | `gesture/ddnet_model.py`, `models/ddnet_gesture.pt` | `filters` 16 |
| 10 | Softmax + EMA | Toán | Xác suất, làm mượt | | `gesture_recognizer.py` | `ema` 0,5 |
| 11 | CommandFilter | Bộ lọc luật | Chống rung, chọn lệnh | Debounce / hysteresis | `gesture/command_filter.py` | `conf_threshold`, `halt_conf_threshold`, `confirm_count`, `hold_sec`, `lost_sec` |
| 12 | PositionChecker | Luật | Nhắc đứng đúng chỗ | | `gesture/position_check.py` | `POS_*` |
| 13 | DepthLocator + OdomBuffer | Hình học | Pixel + depth → mét hệ odom | Chiếu ngược pinhole, đổi hệ toạ độ 2D, nội suy pose | `tracking/depth_locator.py`, `tracking/odom.py` | `cam_*`, `depth_std_*`, `odom_topic` |
| 14 | IMM (CV + CA + CT, EKF) trên mặt đất | Lọc | Vị trí, vận tốc, quỹ đạo | Kalman 1960; IMM (Blom & Bar-Shalom 1988) | `tracking/imm_predictor.py` | `accel_std`, `imm_*`, `horizon_sec` |
| 15 | collision_risk | Hình học | SAFE/WARN/DANGER | Khoảng cách hai hình tròn theo thời gian | `tracking/collision_risk.py` | `robot_radius`, `risk_sigma_k` |

---

## 7. Các chỉ số đánh giá nghĩa là gì

| Chỉ số | Nghĩa | Dùng cho |
|---|---|---|
| **Precision** | Trong các hộp YOLO đưa ra, bao nhiêu % đúng là người | YOLO |
| **Recall** | Trong số người thật, YOLO bắt được bao nhiêu % | YOLO |
| **mAP50** | Độ chính xác trung bình, tính một hộp là đúng khi IoU với hộp thật ≥ 0,5 | YOLO |
| **mAP50-95** | Như trên nhưng lấy trung bình cho ngưỡng IoU từ 0,5 tới 0,95 (khắt khe về độ khít hộp) | YOLO |
| **Accuracy** | Tỉ lệ dự đoán đúng | DD-Net |
| **Macro-F1** | Trung bình F1 của từng lớp (F1 = trung bình điều hoà của precision và recall); không bị lớp đông mẫu lấn át | DD-Net |
| **Ma trận nhầm lẫn** | Bảng "thật là gì → đoán ra gì" | DD-Net |
| **ADE** | Sai số vị trí trung bình trên các mốc dự đoán (mét) | Quỹ đạo |
| **FDE** | Sai số tại mốc xa nhất (2 s) | Quỹ đạo |
| **Độ phủ 95%** | Tỉ lệ vị trí thật nằm trong vòng bán kính 2,448σ quanh điểm dự đoán. Với sai số Gauss 2 chiều thì lý thuyết phải ≈ 95% | Quỹ đạo, kiểm tra σ có đúng không |
| **ID switch** | Số lần cùng một người bị đổi ID | Tracking |

Công cụ trong gói: `tools/live_mcbytepp_test.py` (ID, ReID; webcam hoặc D435i), `tools/live_trajectory_test.py` (quỹ đạo, D435i), `tools/eval_trajectory.py` (ADE/FDE/độ phủ trên dữ liệu `log_csv_path`).
**Độ phủ 95% thấp hơn nhiều** nghĩa là σ bị đánh giá thấp, nguy hiểm vì `collision_risk` tin vào σ đó; **cao hơn nhiều** nghĩa là quá thận trọng, dễ báo động giả.

---

## 8. Tài liệu tham khảo

(Ghi tên và năm để bạn tự tra; tôi không dán đường dẫn để tránh sai.)

- Redmon và cộng sự, *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016. Ultralytics YOLOv5/YOLOv8 (thư viện đang dùng).
- Zhang và cộng sự, *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022 (cách ghép mà McByte++ kế thừa).
- Stanczyk, Yoon, Bremond, *Training-Free Long-Term Multi-Object Tracking for Sports Video Analytics* (McByte++), arXiv 2608.15688; mã nguồn github.com/tstanczyk95/McBytePlusPlus (Apache-2.0).
- Eliassen, Dobkowski, Collicott, *Pedestrian Motion Tracking with IMM*, github.com/gravlaks/IMM-Pedestrian-Tracking.
- Blom, Bar-Shalom, *The Interacting Multiple Model algorithm for systems with Markovian switching coefficients*, 1988.
- Bewley và cộng sự, *Simple Online and Realtime Tracking (SORT)*, ICIP 2016. Tiền thân của tracker dùng Kalman + Hungarian.
- Kuhn, *The Hungarian method for the assignment problem*, 1955.
- Kalman, *A New Approach to Linear Filtering and Prediction Problems*, 1960.
- Bazarevsky và cộng sự, *BlazePose: On-device Real-time Body Pose tracking*, 2020 (MediaPipe Pose).
- Yang và cộng sự, *Make Skeleton-based Action Recognition Model Smaller, Faster and Better (DD-Net)*, 2019.
- Reddy và cộng sự, bộ dữ liệu **RoCoG-v2** (cử chỉ điều khiển robot).
- Jhuang và cộng sự, bộ dữ liệu **JHMDB** (bố cục 15 khớp mà DD-Net gốc dùng).
