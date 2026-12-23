# Giải thích chi tiết: cử chỉ, tracking và dự đoán quỹ đạo

> **Lưu ý (23/12/2026):** code nay chỉ còn tracking **McByte++** (`tracking/mcbytepp/`) và dự đoán quỹ đạo **IMM** (`tracking/imm_predictor.py`). Các phần nói về ByteTrack (ultralytics), `kalman_cv.py`, `trajectory_predictor.py`, `tracking_demo` bên dưới là của bản cũ.

Tài liệu này giải thích **từng khối** của gói `human_detection`: nó nhận gì, trả gì, dùng thuật toán/mô hình nào,
**lý thuyết đằng sau** thuật toán/mô hình đó, và tham số nào trong code điều khiển nó. Viết cho người chưa quen với các
thuật toán này, nên có nhiều ví dụ bằng số.

- **Mọi ví dụ bằng số trong tài liệu được tính bằng chính code của gói** (`DDNet`, `CommandFilter`, `TargetSelector`,
  `DepthLocator`, `ConstantVelocityKalman`, ByteTrack của ultralytics 8.4.183), không phải số bịa. Chỗ nào là số của
  riêng tôi tự giả định thì có ghi rõ.
- Phần "thế nào là tốt/xấu, còn thiếu gì" nằm ở [KIEN_TRUC.md](KIEN_TRUC.md). Tài liệu này tập trung vào **cách hoạt động**.
- Topic cho web/backend: [INTERFACE.md](INTERFACE.md).

## Mục lục

0. [Từ điển thuật ngữ](#0-từ-điển-thuật-ngữ)
1. [Bức tranh tổng thể và "kho" mô hình](#1-bức-tranh-tổng-thể-và-kho-mô-hình)
2. [Khối 1: Nhận ra người (YOLO)](#2-khối-1-nhận-ra-người-yolo)
3. [Khối 2: Tracking (ByteTrack) và người chủ](#3-khối-2-tracking-bytetrack-và-người-chủ)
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
| **Odometry (`odom`)** | Phép đo robot tự đi/quay bao nhiêu (từ bánh xe, IMU). Gói này **chưa dùng**. |
| **Hệ toạ độ robot** | x = phía trước, y = bên **trái**, đơn vị mét, gốc ở camera trên mặt đất. |

---

## 1. Bức tranh tổng thể và "kho" mô hình

```
                         ┌────────────────────── gesture_node ──────────────────────┐
 /image_front ──ảnh──►   │ [YOLO] tìm người ─► [ByteTrack] gán ID ─┬─► /people/tracks  ──┐
 (màu, 640×360)          │                                         │                    │
                         │      [TargetSelector] chọn 1 người ◄────┘                    │
                         │              │                                               │
                         │   crop ─► [MediaPipe Pose] 33 điểm ─► [SkeletonAdapter] 15 khớp
                         │              ─► gom 32 frame ─► [DD-Net] ─► xác suất 5 cử chỉ │
                         │              ─► [CommandFilter] ─► lệnh ─► /gesture           │
                         └──────────────────────────────────────────────────────────────┘
                                                                                         │
                         ┌──────────────── trajectory_node ───────────────────────────────┘
                         │ [DepthLocator] bbox+depth → mét ─► [odom] hệ thế giới ─► [Kalman] ─► quỹ đạo 2 s
                         │ ─► /people/trajectories ; [collision_risk] ─► /people/collision_risk
                         └──────────────────────────────────────────────────────────────┘
```

Hệ thống có **hai loại thành phần**. Phân biệt chúng giúp hiểu cái nào cần dữ liệu để huấn luyện, cái nào chỉ cần chỉnh tham số:

| Loại | Thành phần | Có trọng số học từ dữ liệu? | Ai huấn luyện |
|---|---|---|---|
| **Mô hình học sâu** | YOLO (`models/best.pt`, 2,5 triệu tham số) | Có | Nhóm, finetune từ `yolov5n.pt` |
| | MediaPipe PoseLandmarker lite (`pose_landmarker_lite.task`) | Có | Google, nhóm **không** huấn luyện |
| | DD-Net (`models/ddnet_gesture.pt`, 145.701 tham số) | Có | Nhóm, từ đầu (scratch) |
| **Thuật toán cổ điển** (không học) | ByteTrack: Kalman + IoU + ghép tối ưu | Không, chỉ có tham số | — |
| | TargetSelector (máy trạng thái), CommandFilter (bộ lọc lệnh) | Không | — |
| | SkeletonAdapter, PositionChecker | Không | — |
| | DepthLocator (hình học + depth), đổi hệ odom, Kalman vận tốc không đổi, collision_risk | Không | — |

Hiểu như vậy: **"mắt" là ba mô hình học sâu** (thấy người, thấy khung xương, hiểu cử chỉ); **"trí nhớ và lý lẽ"** là các thuật toán cổ điển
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
YOLO chạy với conf = 0.1  ──►  last_tracks  (MỌI người, kể cả hộp yếu)  ──►  /people/tracks, ByteTrack
                          └─►  lọc conf ≥ 0.4 ─► boxes  ──►  nhánh cử chỉ (crop, pose)
```

Lý do: ByteTrack **cần** các hộp điểm thấp để giữ ID khi người bị che một phần (xem phần 3). Còn nhánh cử chỉ chỉ nên nhận hộp chắc chắn,
nếu không sẽ cắt ảnh sai và đưa vào MediaPipe một "người" không có thật.

---

## 3. Khối 2: Tracking (ByteTrack) và người chủ

### 3.1 Bài toán

YOLO chỉ cho biết *"trong ảnh này có mấy người, ở đâu"*. Nó **không nhớ** gì giữa hai ảnh. Nếu hai người ở frame này, thì ai là ai ở frame sau?
Đó là bài toán **theo dõi nhiều đối tượng (Multi-Object Tracking)**. Cách làm phổ biến, và cách ByteTrack dùng, là
**tracking-by-detection**: ở mỗi frame, lấy các hộp YOLO rồi **ghép** chúng với các "track" (người đang theo dõi) đã có từ frame trước.

### 3.2 Vào / ra

| | Nội dung |
|---|---|
| **Vào** | Ảnh liên tiếp **của cùng một luồng** (tracker có trạng thái; trộn hai luồng ảnh sẽ phá ID). |
| **Ra** | `TrackedPerson(track_id, bbox, conf)` cho mỗi người đã được xác nhận. Publish thành `/people/tracks`. |
| **File** | `tracking/person_tracker.py` (gọi), thuật toán thật nằm trong ultralytics (`trackers/byte_tracker.py`) |
| **Cấu hình** | `config/bytetrack_person.yaml` |

### 3.3 Lý thuyết: ByteTrack hoạt động thế nào

ByteTrack gồm 3 ý tưởng ghép lại. Ta đi từng ý.

#### (a) Dự đoán vị trí hộp bằng Kalman filter

Mỗi track có một bộ lọc Kalman riêng mô tả hộp bằng **8 số**: tâm `(x, y)`, tỉ lệ khung `a = rộng/cao`, chiều cao `h`, và **vận tốc** của cả 4 số đó
(`vx, vy, va, vh`). Giả định đơn giản: người **chuyển động với vận tốc không đổi** giữa hai frame. Trước khi ghép ở frame mới, mỗi track dùng
vận tốc đó để **đoán hộp sẽ nằm đâu** ở frame này. Chi tiết toán Kalman ở [mục 5.3](#53-lý-thuyết-kalman-filter). (Đây là Kalman *trong ảnh*, do ultralytics cài;
bộ Kalman thứ hai trên *mặt đất* của gói là ở phần 5.)

#### (b) Đo "hộp dự đoán" và "hộp YOLO" có khớp nhau không: IoU

Để quyết định hộp YOLO nào thuộc track nào, ta cần một thước đo "giống nhau". ByteTrack dùng **IoU**:

```
IoU = diện tích phần chung / diện tích phần hợp          khoảng cách = 1 − IoU
```

Ví dụ thật (hộp A = (100,100,200,300)):

| So với | Giao | Hợp | IoU | Khoảng cách (1−IoU) |
|---|---|---|---|---|
| B = (110,105,210,310), người nhích nhẹ | 17.550 | 22.950 | **0,76** | 0,24 (rất giống) |
| C = (150,100,250,300), người dịch nửa thân | 10.000 | 30.000 | **0,33** | 0,67 (kém giống) |

Với `fuse_score: true`, mức giống còn được **nhân với conf** của hộp YOLO, nên hộp yếu khó chen vào track của hộp mạnh.

#### (c) Ghép tối ưu: bài toán gán (Hungarian)

Giả sử có 3 track và 3 hộp YOLO, ta lập **ma trận chi phí** 3×3 (mỗi ô là khoảng cách `1 − IoU`). Cần chọn mỗi track đúng một hộp sao cho
**tổng chi phí nhỏ nhất**. Đây là *bài toán phân công (assignment problem)*, có thuật toán giải chính xác nhanh (Hungarian, trong code là `lap.lapjv`).
Lý do không ghép "tham lam" (mỗi track lấy hộp gần nhất): hai track có thể cùng "thèm" một hộp, ghép tối ưu giải quyết xung đột đó.
Cặp nào có chi phí vượt **ngưỡng** thì bị bỏ (xem bên dưới).

#### (d) Ý tưởng riêng của ByteTrack: dùng cả hộp điểm thấp

Các tracker cũ **vứt** hộp conf thấp vì cho là nhiễu. Nhưng khi một người bị che một phần (ví dụ bị bàn che nửa người), YOLO vẫn thấy họ,
chỉ là conf tụt xuống. Vứt hộp đó thì track bị mất → ID đổi. ByteTrack ghép **hai lượt**:

```
Mỗi frame:
 1. Chia hộp YOLO:  CAO  (conf ≥ track_high_thresh = 0.4)     THẤP  (0.1 < conf < 0.4)
 2. Mọi track (đang theo dõi + đang "lost") dự đoán vị trí mới bằng Kalman.
 3. LƯỢT 1: ghép track ↔ hộp CAO     (chi phí = 1−IoU, có nhân conf, chấp nhận nếu ≤ match_thresh = 0.8)
 4. LƯỢT 2: các track CHƯA ghép (đang tracked) ↔ hộp THẤP   (chỉ IoU, chấp nhận nếu ≤ 0.5, tức IoU ≥ 0.5)
            → người bị che một phần vẫn giữ ID; hộp THẤP không khớp track nào bị bỏ (coi là nền).
 5. Track nào vẫn không ghép được → đánh dấu LOST (mất).
 6. Hộp CAO còn thừa, conf ≥ new_track_thresh (0.4) → tạo track MỚI (ID mới).
 7. Track LOST quá lâu (> track_buffer = 20 frame) → xoá hẳn. ID đó không dùng lại.
```

(Các con số 0,5 ở lượt 2 và các bước khớp là **hằng số cứng trong ultralytics**, đã đọc trong mã nguồn; còn `0.4`, `0.8`, `20` là của file yaml nhóm.)

**Vòng đời một track:**

```
 (hộp CAO chưa ghép được)           (ghép lại ở frame sau)        (mất người, còn ≤ track_buffer)
   tạo track TẠM  ───────────────►   ĐÃ XÁC NHẬN (tracked) ◄─────────►  LOST  ──(quá track_buffer)──►  XOÁ
   (chưa có ID xuất ra)                    ▲                               │
                                           └───── ghép lại được ───────────┘
```

Hệ quả thực tế (đã đọc trong mã nguồn ultralytics, `STrack.activate` và `_format_output`):

- Track mới được cấp một **số ID ngay lúc tạo**, nhưng chỉ được **xuất ra** (và xuất hiện trong `/people/tracks`) khi đã "kích hoạt": ở frame đầu tiên của video thì kích hoạt luôn, còn sau đó phải **ghép thành công ở frame kế tiếp**.
  Vì vậy người mới xuất hiện **chậm 1 frame** so với YOLO thuần (nhật ký dự án cũng ghi điều này).
- Track tạm không được ghép lại ở frame sau (ví dụ chỉ là một hộp nhiễu) bị xoá, nhưng **số ID của nó đã bị dùng**. Nên dãy ID mà bạn thấy có thể **nhảy cóc** (1, 2, 5, 9...). Điều đó bình thường, không phải lỗi.

### 3.4 Các tham số của nhóm và ý nghĩa

| Tham số (`bytetrack_person.yaml`) | Giá trị | Nếu tăng thì... |
|---|---|---|
| `track_high_thresh` | 0,4 | Ít hộp "cao" hơn, tracking sạch hơn nhưng dễ bỏ sót |
| `track_low_thresh` | 0,1 | Nhận thêm hộp rất yếu ở lượt 2, giữ ID tốt hơn nhưng dễ bám nhiễu |
| `new_track_thresh` | 0,4 | Khó tạo track mới hơn. **Nếu cao hơn `YOLO_CONF` (0,4)** thì người có conf 0,4–0,5 không có ID và biến mất khỏi nhánh cử chỉ |
| `track_buffer` | 20 | Giữ ID lâu hơn khi mất người, nhưng tăng nguy cơ gán nhầm ID cho người khác. **Đơn vị là frame đã xử lý**, không phải frame camera |
| `match_thresh` | 0,8 | Ghép dễ hơn; nhưng dễ nhảy ID |
| `fuse_score` | true | Nhân conf vào độ giống |

### 3.5 Giới hạn lý thuyết của ByteTrack

ByteTrack **chỉ dùng vị trí/hình dạng hộp**, không nhìn mặt hay quần áo ("ngoại hình"). Vì vậy:

- Hai người đi chéo nhau (hộp chồng lên nhau rồi tách ra) có thể bị **hoán ID**.
- Người ra khỏi khung quá `track_buffer` rồi quay lại sẽ nhận ID mới, hệ thống không biết đó là ai.

Đây là lý do gói có thêm `TargetSelector` (3.6) để nối người chủ lại bằng vị trí.

### 3.6 TargetSelector: khoá "người chủ" (`tracking/target_selector.py`)

**Mục đích:** có nhiều người trong khung nhưng chỉ **một** người được ra lệnh cho robot. Python thuần, là một **máy trạng thái hữu hạn**
(finite-state machine: tại mỗi thời điểm ở đúng một trạng thái; sự kiện làm chuyển trạng thái).

| | |
|---|---|
| **Vào** | Danh sách `TrackedPerson` mỗi frame + thời gian; và lệnh đã lọc của frame trước (`observe_command`). |
| **Ra** | `track_id` (chỉ xử lý cử chỉ người này) / `NO_TARGET = −1` (không xử lý ai) / `None` (không còn ai). Cộng thêm `state`, `commander_id`. |

```
              có người                       ứng viên làm đúng lock_gesture
  IDLE  ────────────────►  SEARCHING  ──────────────────────────────────────►  LOCKED
   ▲                         ▲   │ (≥2 người: mỗi 5 s đổi ứng viên)             │  ▲
   │ hết người               │   │                                               │  │ tìm lại đúng ID cũ,
   │                         │   └──── hết lost_grace_sec (1.5 s) ◄── LOST ◄─────┘  │ hoặc nối sang ID mới gần chỗ cũ
   └─────────────────────────┘                   (chủ mất > miss_tolerance_sec 0.3 s) ┘
```

- **Chọn ứng viên:** người có bbox **to nhất** (coi là gần nhất). Có ≥ 2 người thì cứ `candidate_dwell_sec = 5 s` đổi sang người kế
  tiếp, để người đứng xa cũng có lượt. (Lý do: cửa sổ cử chỉ dài 3,2 s nên mỗi ứng viên phải ở lại đủ lâu.)
- **Khoá:** ứng viên làm cử chỉ `lock_gesture` (mặc định `Right`) và `CommandFilter` đã xác nhận → thành người chủ.
- **Nối lại sau khi ByteTrack đổi ID:** khi chủ mất, một track **mới** (id lớn hơn mọi id đã thấy trước lúc mất) lệch ngang
  ≤ 1,5× bề rộng bbox cũ và cao bằng 1/1,6–1,6× bbox cũ thì được coi là cùng người; chọn track có `score = lệch_ngang + |ln(tỉ_lệ_cao)|` nhỏ nhất.

**Chạy thử thật (hai người, ứng viên luân phiên rồi khoá):**

| t (s) | Người trong khung | Trả về | Trạng thái | Khoá |
|---|---|---|---|---|
| 0,0 | 1, 2 | 1 | SEARCHING | — |
| 2,0 | 1, 2 | 1 | SEARCHING | — |
| 5,1 | 1, 2 | **2** (đã quá 5 s, đổi ứng viên) | SEARCHING | — |
| 5,2 | 1, 2 + người 2 làm `Right` | 2 | **LOCKED** | 2 |
| 6,5 | chỉ còn 2 | 2 | LOCKED | 2 |

**Chủ mất, ByteTrack cấp ID mới gần chỗ cũ → nối lại:**

| t (s) | Người trong khung | Trả về | Trạng thái | Khoá |
|---|---|---|---|---|
| 0,0 | 2 (làm `Right`) | 2 | LOCKED | 2 |
| 1,0 | (không ai) | 2 (còn dung sai 0,3 s) | LOCKED | 2 |
| 1,5 | **5** (hộp gần chỗ cũ) | 5 | LOCKED | **5** (kế thừa khoá) |

**Chủ mất, người mới xuất hiện quá xa → không nối:** `LOST` (trả `−1`) cho tới khi hết `lost_grace_sec = 1,5 s`, rồi về `SEARCHING` (ở t = 3,0 s).

**Cách `TargetSelector` tác động vào cử chỉ:** `PersonCropper.process(frame, target_fn)` gọi `target_fn(last_tracks)` sau mỗi lần YOLO.
Nếu trả `track_id` thì cropper chọn **đúng** hộp của track đó (không chuyển sang người khác); nếu `NO_TARGET` thì bỏ qua frame. Nhờ vậy cửa sổ cử chỉ
không bao giờ trộn khung xương của hai người (đổi người thì `GestureRecognizer._new_person()` xoá bộ đệm).

> Mặc định `gesture_params.yaml` đặt `enable_target_lock: false` (ai cũng điều khiển được), nên các trạng thái ở trên chỉ chạy khi bật khoá.

---

## 4. Khối 3: Nhận diện cử chỉ

### 4.1 Bài toán và vì sao dùng khung xương

Cần nhận ra **5 cử chỉ tay**: `MoveForward, Halt, MoveInReverse, Left, Right` từ video. Có hai hướng:

1. Đưa thẳng ảnh vào mạng (CNN 3D...). Nặng, và dễ bị đánh lừa bởi màu áo, nền, ánh sáng.
2. **Nhận dạng hành động từ khung xương (skeleton-based action recognition)**: trước hết tìm các khớp người, rồi chỉ phân tích *chuyển động của các khớp*.
   Đây là hướng của gói: nhẹ (mô hình cuối chỉ ~146 nghìn tham số), ít phụ thuộc bề ngoài.

Chuỗi xử lý (mỗi bước có vào/ra riêng):

```
 ảnh ─► crop người ─► 33 điểm (MediaPipe) ─► 15 khớp chuẩn hoá (SkeletonAdapter)
     ─► gom theo thời gian thành cửa sổ 32 frame ─► DD-Net ─► 5 xác suất ─► làm mượt (EMA)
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
 fc1 (128) → fc2 (128) → classifier    (1, 5)             ← 5 logit, mỗi lớp một số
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
- **Fully-connected (fc):** mỗi đầu ra là tổ hợp có trọng số của mọi đầu vào; hai tầng 128 rồi một tầng cuối ra 5 số.

**Từ logit tới xác suất:**

```
softmax(z)_i = e^{z_i} / Σ_j e^{z_j}
```

Ví dụ: logit `[2,1; 0,3; −0,5; 0,0; −1,0]` cho xác suất `[0,711; 0,117; 0,053; 0,087; 0,032]` (cộng lại = 1). Lớp có logit lớn nhất có xác suất cao nhất, và chênh lệch càng lớn thì xác suất càng "chắc".

**Làm mượt theo thời gian:** xác suất của mỗi cửa sổ được trộn EMA với kết quả trước (`ema = 0,5`): `p̄ = 0,5·p_mới + 0,5·p̄_cũ`, tránh nhãn nhảy loạn giữa hai frame liền nhau.

> **Mô hình không có lớp "không phải cử chỉ".** Nó luôn buộc chọn 1 trong 5 lớp. "Không có lệnh" được suy ra ở `CommandFilter` khi xác suất thấp.

### 4.7 Huấn luyện DD-Net (offline, trong `Human Detection/Human Detection/training/`)

| Hạng mục | Nội dung |
|---|---|
| Dữ liệu | RoCoG-v2 (video người ra cử chỉ cho robot) + video tự quay bằng camera robot (người S11–S17). 316 video: train 158, val 53, test 105; **chia theo người** |
| Nhãn | 5 lớp theo thứ tự `MoveForward=0, Halt=1, MoveInReverse=2, Left=3, Right=4` |
| Tiền xử lý | Chạy đúng pipeline YOLO → MediaPipe → SkeletonAdapter lên mỗi video, lưu khung xương `.npz`; lấp frame hỏng, **resample về 10 fps** |
| Cắt mẫu | Mỗi lần lấy một **cửa sổ ngẫu nhiên** 32 frame (bỏ 0,3 s đầu/cuối clip vì người có thể chưa làm cử chỉ); lúc đánh giá thì trượt cửa sổ đều rồi lấy trung bình xác suất cả video |
| Tăng cường (augment) | Xoay ±10°, phóng to/thu nhỏ 0,9–1,1, đổi tốc độ cử chỉ 0,8–1,2, nhiễu Gauss 0,02, che ngẫu nhiên một khớp (xác suất 0,3); **lật ngang tắt** vì Left/Right gắn với tay cụ thể |
| Hàm mất mát | Cross-entropy có **label smoothing = 0,1** (nhãn "mềm": đúng = 0,9 thay vì 1, giúp mô hình bớt quá tự tin) |
| Tối ưu | AdamW (`lr 1e-3`, `weight_decay 1e-4`), giảm lr một nửa khi val loss đứng yên 10 epoch (`ReduceLROnPlateau`), cắt gradient, dừng sớm sau 40 epoch không cải thiện |
| Khởi tạo | **Từ đầu (scratch)**; repo DD-Net gốc không kèm trọng số pretrain |
| Kết quả `v3_5cls` | val 98,1%, **test 100% theo video** (105 clip), 98,7% theo cửa sổ; tốt nhất ở epoch 5 |

> **Cách đọc "test 100%":** đây là tập test do chính nhóm chia, cử chỉ được dàn dựng rõ ràng, 77/105 clip test thuộc 2 người tự quay, Left/Right chỉ có 15 và 11 clip.
> Nó chứng tỏ pipeline chạy đúng trên loại dữ liệu này, **chưa** chứng tỏ nhận đúng trong nhà máy hay khi người chỉ đi lại bình thường.

### 4.8 Bước 6: Bộ lọc lệnh (`CommandFilter`)

**Vấn đề:** mô hình đoán sai thoáng qua một vài lần là chuyện thường. Robot không được giật lệnh theo từng dự đoán. Kỹ thuật chung là
**debounce / hysteresis** (chống rung): chỉ đổi lệnh khi *bằng chứng đủ mạnh và đủ lâu*.

| | |
|---|---|
| **Vào** | `(label, prob, now)` mỗi lần dự đoán |
| **Ra** | Một trong `MoveForward, Halt, MoveInReverse, Left, Right, None` |
| **Tham số** | `conf_threshold = 0,8`, `confirm_count = 3`, `hold_sec = 3,0`, `lost_sec = 1,0` |

Luật (đã đọc trong code và chạy thử):

1. Dự đoán có `prob < 0,8` được **coi như `None`** và vẫn được **đếm** như một dự đoán `None`.
2. Muốn **đổi** sang lệnh mới: cùng một nhãn, `prob ≥ 0,8`, **3 lần liên tiếp**. Riêng `Halt` chỉ cần **1 lần** (dừng là hướng an toàn nên không bắt chờ).
3. Vẫn đang làm đúng cử chỉ hiện tại với `prob ≥ 0,8` → giữ lệnh và gia hạn.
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
| 0,7 | Halt | 0,90 | **Halt** | Halt chỉ cần 1 lần |
| 0,8–0,9 | MoveForward | 0,95 | Halt | mới 2 lần |
| 1,0 | MoveForward | 0,95 | **MoveForward** | đủ 3 lần |
| 1,1 | (mất người) | — | MoveForward | vẫn trong `lost_sec` |
| 2,3 | (mất người) | — | **None** | quá 1 s |

Hệ quả thiết kế: giữ cử chỉ đúng 3 lần liên tiếp mới được nhận → độ trễ khoảng 3 chu kỳ xử lý.

### 4.9 Bước 7: Cổng người chủ và đầu ra

`gate_command(cmd)` trong `gesture_node`: nếu bật khoá người chủ mà chưa khoá ai (`SEARCHING`), **chỉ `Halt` được đi qua** (`halt_from_any`), mọi lệnh khác bị đổi thành `None`.
Rồi publish:

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/gesture` | `Int32` | `0 MoveForward, 1 Halt, 2 MoveInReverse, 3 Left, 4 Right, 5 None, 6 Start, 7 End` |
| `/gesture/name` | `String` | Tên lệnh |
| `/gesture/raw` | `String` (JSON) | Dự đoán thô: `label, prob, probs` (5 lớp), `person`, `skeleton`, `reason`, `position`... |
| `/gesture/person` | `Detection2DArray` | Hộp người đang được nhận diện |
| `/gesture/position` | `String` | `OK / TOO_CLOSE / TOO_FAR / OFF_CENTER / NONE` |
| `/gesture/debug_image` | `Image` | Ảnh có hộp và `<cử chỉ> <xx>%` |
| `/cmd_vel` | `Twist` | **Chỉ khi `enable_cmd_vel`** (mặc định tắt). `MoveForward` +0,20 m/s, `MoveInReverse` −0,15 m/s, còn lại 0 |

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
            ─► [Kalman, mỗi người] ─► vị trí, vận tốc đã lọc
            ─► ngoại suy 2 s ─► 8 điểm tương lai (x,y,σ)
            ─► [collision_risk] ─► SAFE / WARN / DANGER
```

### 5.2 Bước 1: Từ pixel ra mét bằng camera depth (`DepthLocator`) và odometry (`OdomBuffer`)

| | |
|---|---|
| **Vào** | `TrackedPerson` (hộp pixel) + ảnh depth `/depth_front` (đã căn theo ảnh màu, cùng stamp) + `CameraInfo` (fx, fy, cx, cy) + pose robot từ `/odom` |
| **Ra** | `Observation(track_id, x, y, std, method="depth")`, toạ độ **hệ odom** (cố định với mặt đất), mét |
| **Tham số** (`trajectory_params.yaml`, **chưa đo**) | Vị trí lắp camera `cam_x, cam_y, cam_z, cam_yaw_deg, cam_pitch_deg`; `depth_std_base`, `depth_std_k` |

Camera RealSense đo **khoảng cách thật** cho từng pixel, nên không cần giả định mặt đất phẳng hay chiều cao người.

**(1) Lấy depth của người** (`tracking/depth_locator.py`): điểm giữa thân `u = giữa bbox`, `v = đỉnh + 0,4 × chiều cao bbox`
(tránh chân lẫn sàn, tránh đầu lẫn nền). Đọc depth trong ô 21×21 px quanh điểm đó, bỏ điểm 0 (không đo được) và ngoài [0,3; 8] m,
lấy **trung vị** → `Z`. Trung vị chống được lỗ và vài điểm rơi ra nền.

**Đọc depth bền hơn với dữ liệu thật:** bán kính ô tỉ lệ với **bề rộng bbox** (`depth_radius_ratio = 0,15`, kẹp trong 3 đến 10 pixel), vì người ở xa hoặc đứng nghiêng thì bbox hẹp, ô cố định 21 px sẽ có đa số điểm là nền và trung vị rơi vào nền (đã có test). Nếu các điểm tách thành nhiều bề mặt (khe depth > `depth_cluster_gap_m` = 0,35 m), node lấy bề mặt **gần nhất** chiếm ít nhất 20% số điểm hợp lệ, rồi lấy trung vị. Độ lệch chuẩn của bề mặt được đưa vào `std`: `std = sqrt((base + k·Z²)² + spread²)`.

**(2) Chiếu ngược pinhole** (hệ quang học: X phải, Y xuống, Z ra trước):
```
X = (u − cx) · Z / fx        Y = (v − cy) · Z / fy
```
`fx, fy, cx, cy` lấy từ `/image_front/camera_info` (node camera đọc từ firmware RealSense, không phải đoán từ FOV).

**(3) Sang hệ robot `base_link`** (x trước, y trái, z lên): hệ thân camera là `(Z, −X, −Y)`; xoay theo góc cúi `cam_pitch_deg`, góc quay
`cam_yaw_deg`, rồi cộng vị trí lắp `(cam_x, cam_y, cam_z)`. Bỏ `z` → vị trí người trên mặt đất `(x_r, y_r)`.

**Ví dụ:** fx = 460, cx = 320; người ở cột `u = 366`, depth 2,0 m, camera lắp đúng tâm robot →
`X = 46 × 2/460 = 0,2 m` sang phải → `x_r = 2,0 m`, `y_r = −0,2 m` (âm = bên phải). (Có trong `test/test_depth_odom.py`.)

**(4) Sang hệ thế giới `odom`** (`tracking/odom.py`): lấy pose robot `(ox, oy, yaw)` **nội suy đúng stamp của ảnh** từ bộ đệm odom, rồi
```
x = ox + cos(yaw)·x_r − sin(yaw)·y_r
y = oy + sin(yaw)·x_r + cos(yaw)·y_r
```
Vì sao cần: camera gắn trên robot. Robot chạy/quay thì người đứng yên cũng "trôi" trong hệ robot và Kalman tưởng người đang đi.
Lọc trong hệ odom thì vận tốc ước lượng là **vận tốc thật của người** (có test: robot chạy 0,5 m/s tới người đứng yên → vận tốc người ≈ 0).
Phải nội suy theo stamp ảnh vì robot quay 30°/s thì lệch 0,1 s đã làm người ở 3 m lệch ~0,16 m.

**Độ bất định:** `std = depth_std_base + depth_std_k · Z²` (mặc định 0,05 + 0,01·Z²: 0,09 m ở 2 m, 0,21 m ở 4 m). Sai số depth stereo tăng
theo bình phương khoảng cách. Hai hằng số **chưa đo**.

**Khi bỏ qua frame:** chưa có `camera_info`; không có ảnh depth lệch < `depth_sync_tol_sec` (0,05 s) so với stamp tracks;
có `odom_topic` nhưng odom trễ hơn `odom_max_extrap_sec` (0,2 s). Đặt `odom_topic: ""` để chạy không odom (hệ thế giới = `base_link`, coi robot đứng yên).

### 5.3 Lý thuyết: Kalman filter

**Bài toán:** ta không bao giờ biết chính xác vị trí người. Có hai nguồn thông tin đều không hoàn hảo:

1. **Mô hình chuyển động** ("nếu họ đang đi 0,5 m/s thì 0,1 giây sau họ đã đi thêm 5 cm") → dự đoán, nhưng người có thể đổi ý.
2. **Phép đo** từ camera → nhiễu (do bbox rung, sai số pixel...).

**Kalman filter** kết hợp hai nguồn theo trọng số **tỉ lệ nghịch với độ không chắc chắn** của mỗi nguồn. Nếu phép đo rất nhiễu thì tin dự đoán nhiều hơn;
nếu dự đoán đã cũ và bất định thì tin phép đo nhiều hơn.

**Trạng thái** (cái ta muốn biết): `s = [x, y, vx, vy]` (vị trí và vận tốc trên mặt đất). Bộ lọc luôn nhớ thêm **ma trận hiệp phương sai `P`**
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
- **`Q`**: độ "bất ngờ" của người. Code dùng mô hình **gia tốc ngẫu nhiên**: giả sử người có gia tốc ngẫu nhiên độ lệch chuẩn `accel_std`
  (1,0 m/s² ở chế độ mét), thì
  `Q = accel_std² · [[dt⁴/4, dt³/2], [dt³/2, dt²]]` cho mỗi trục (vị trí–vận tốc).
  `accel_std` **lớn** → bộ lọc bám sát phép đo, nhưng dự đoán tương lai "không chắc"; **nhỏ** → mượt, nhưng chậm đổi hướng.
- **Độ lợi `K`:** trực giác một chiều: `K = P/(P+R)`. Dự đoán rất chắc (`P ≪ R`) → `K ≈ 0`, gần như bỏ qua phép đo. Dự đoán không chắc (`P ≫ R`) → `K ≈ 1`, tin hẳn phép đo.

**Ví dụ chạy thật** (người đi ra xa ≈ 0,5 m/s, đo mỗi 0,1 s, `std` đo 0,1 m, `accel_std` 1,0, vận tốc ban đầu **chưa biết**, bất định 2 m/s):

| Phép đo `z` | Dự đoán trước | Sau cập nhật: vị trí | **Vận tốc ước lượng** | σ vị trí | **σ vận tốc** |
|---|---|---|---|---|---|
| (khởi tạo) | — | 2,000 | 0,000 | 0,100 | 2,000 |
| 2,05 | 2,000 | 2,042 | +0,334 | 0,091 | 1,157 |
| 2,11 | 2,075 | 2,102 | +0,490 | 0,088 | 0,672 |
| 2,14 | 2,151 | 2,144 | +0,457 | 0,082 | 0,448 |
| 2,20 | 2,189 | 2,196 | +0,479 | 0,077 | 0,334 |
| 2,26 | 2,244 | 2,252 | +0,503 | 0,073 | 0,271 |
| 2,30 | 2,303 | 2,301 | **+0,500** | 0,069 | **0,237** |

Cách đọc: (1) ban đầu hoàn toàn không biết vận tốc (σ = 2 m/s); (2) chỉ sau 6 phép đo, bộ lọc **tự suy ra** vận tốc ≈ 0,50 m/s dù ta không đo vận tốc trực tiếp,
và σ vận tốc giảm từ 2,0 xuống 0,24; (3) vị trí lọc (2,301) mượt hơn dãy đo thô.

**Dự đoán xa (`predict_ahead`), không đổi trạng thái bên trong:**

| Sau | Vị trí dự đoán | σ |
|---|---|---|
| 0,5 s | 2,55 m | 0,22 m |
| 1,0 s | 2,80 m | 0,58 m |
| 2,0 s | 3,30 m | **2,07 m** |

σ **tăng rất nhanh theo thời gian** (xấp xỉ theo bình phương, vì sai lệch vận tốc cộng dồn thành sai lệch vị trí). Đây là hệ quả toán học của việc "mỗi lúc người có thể đổi vận tốc một chút".
Nó cũng giải thích vì sao dự đoán xa quá ~1,5 s hầu như không đáng tin, và vì sao nguy cơ va chạm phải thận trọng với `σ` (5.5).

### 5.4 Bước 2: Nhiều người (`TrajectoryPredictor`)

> **Cổng loại phép đo sai (`gate_chi2 = 13,8`):** trước khi `update`, bộ dự đoán tính khoảng cách Mahalanobis giữa phép đo và vị trí đang dự đoán (có xét độ bất định `S = P + R`). Vượt ngưỡng (~99,9% với 2 bậc tự do) thì **bỏ phép đo đó** và giữ dự đoán, nên một lần đọc depth nhầm nền không làm vị trí và vận tốc nhảy. Sau `max_rejects = 3` phép đo liên tiếp bị loại thì nhận lại, vì khi đó người thật sự đã dịch chỗ. Tắt bằng `gate_chi2: 0`.

Mỗi `track_id` có **một Kalman riêng**. Mỗi frame (kể cả khi không có ai):

| Tình huống | Hành vi |
|---|---|
| ID mới | Tạo Kalman tại vị trí đo; vận tốc ban đầu 0, bất định `init_vel_std` (2 m/s hoặc 200 px/s) |
| ID đã có, có phép đo | `predict(dt)` rồi `update` (dt tính từ **timestamp ảnh**, nên tốc độ xử lý không đều không làm sai vận tốc) |
| ID đã có, frame này không thấy | Chỉ `predict` → "**coasting**" (đi tiếp theo vận tốc cũ) |
| Không thấy quá `lost_sec = 1 s` | Xoá track |
| Cách hai lần gọi > `max_dt = 2 s` | Xoá tất cả (coi như mất luồng ảnh) |
| `hits < min_hits = 5` | Chưa xuất ra (vận tốc từ ít phép đo rất nhiễu, xem bảng trên: sau 1 phép đo σ vận tốc vẫn lớn) |

Với track đủ điều kiện, tạo `PersonTrajectory` gồm trạng thái hiện tại và **8 điểm tương lai** (t = 0,25; 0,5; …; 2,0 s), mỗi điểm `(x, y, σ)` từ `predict_ahead`
(σ ở đây là `sqrt((P_xx + P_yy)/2)`, tức độ bất định gộp thành một số đẳng hướng).

> **ID mới = Kalman mới**: ByteTrack đổi ID giữa chừng thì lịch sử vận tốc mất, người đó phải đi thêm 5 phép đo mới có quỹ đạo.

### 5.5 Bước 3: Đầu ra của `trajectory_node`

`/people/trajectories` (`std_msgs/String`, JSON) mỗi frame:

```json
{ "stamp": 1730800000.12, "frame": "odom", "unit": "m", "commander_id": 3,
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

Kết quả thử bằng code (robot đứng yên, `accel_std = 1`): người đi thẳng vào robot từ 3,5 m với 1 m/s → `DANGER`; đứng yên 2,0 m → `WARN`; đứng yên ≥ 2,5 m → `SAFE`; đi ngang xa → `SAFE`; đi ra xa → `SAFE`.
Topic: `/people/collision_risk` (JSON).

**Về chuyển động của robot:** Kalman chạy trong hệ odom nên vận tốc người không lẫn chuyển động robot; khi tính nguy cơ, chuyển động robot
chỉ được cộng **một lần** qua `robot_vx`. Robot **đang quay** thì mô hình "robot đi thẳng" trong 2 s tới vẫn là gần đúng.

---

## 6. Bảng tổng hợp thuật toán và mô hình

| # | Tên | Loại | Làm gì | Lý thuyết gốc | Nơi trong code | Tham số hay chỉnh |
|---|---|---|---|---|---|---|
| 1 | YOLO (yolov5n, finetune) | Mạng nơ-ron tích chập (học) | Tìm hộp người | One-stage detector + NMS | `models/best.pt`, `tracking/person_tracker.py` | `conf` 0,1/0,4; `imgsz` 640 |
| 2 | ByteTrack | Thuật toán (không học) | Gán và giữ ID | Tracking-by-detection; 2 lượt ghép | ultralytics, `config/bytetrack_person.yaml` | `track_buffer`, `*_thresh`, `match_thresh` |
| 3 | Kalman 8 chiều (trong ByteTrack) | Lọc | Dự đoán hộp frame kế | Kalman, vận tốc không đổi | ultralytics | (cố định) |
| 4 | Gán tối ưu (Hungarian / `lap`) | Thuật toán | Ghép track–hộp | Bài toán phân công | ultralytics | ngưỡng 0,8 / 0,5 / 0,7 |
| 5 | TargetSelector | Máy trạng thái | Chọn và khoá người chủ | FSM + heuristic nối lại | `tracking/target_selector.py` | `lock_gesture`, `*_sec`, `reassoc_*` |
| 6 | MediaPipe PoseLandmarker lite | Mạng nơ-ron (học, của Google) | 33 điểm cơ thể | BlazePose, 2 giai đoạn | `gesture/pose_estimate.py` | (bản lite/full) |
| 7 | SkeletonAdapter | Biến đổi hình học | 33→15 khớp, chuẩn hoá | Bất biến dịch và co giãn | `gesture/skeleton_adapter.py` | `MIN_VISIBILITY` 0,5; `SCALE_SMOOTHING` 0,3 |
| 8 | Nội suy tuyến tính theo thời gian | Thuật toán | Đưa về 10 fps đều | Resampling | `gesture/gesture_recognizer.py` | `T` 32; `fps` 10 |
| 9 | DD-Net (lite) | Mạng nơ-ron 1D-CNN (học) | Phân loại 5 cử chỉ | JCD + chuyển động 2 thang + Conv1D | `gesture/ddnet_model.py`, `models/ddnet_gesture.pt` | `filters` 16 |
| 10 | Softmax + EMA | Toán | Xác suất, làm mượt | | `gesture_recognizer.py` | `ema` 0,5 |
| 11 | CommandFilter | Bộ lọc luật | Chống rung, chọn lệnh | Debounce / hysteresis | `gesture/command_filter.py` | `conf_threshold`, `confirm_count`, `hold_sec`, `lost_sec` |
| 12 | PositionChecker | Luật | Nhắc đứng đúng chỗ | | `gesture/position_check.py` | `POS_*` |
| 13 | DepthLocator + OdomBuffer | Hình học | Pixel + depth → mét hệ odom | Chiếu ngược pinhole, đổi hệ toạ độ 2D, nội suy pose | `tracking/depth_locator.py`, `tracking/odom.py` | `cam_*`, `depth_std_*`, `odom_topic` |
| 14 | Kalman vận tốc không đổi (trên mặt đất) | Lọc | Vị trí, vận tốc, quỹ đạo | Kalman 1960; gia tốc ngẫu nhiên | `tracking/kalman_cv.py`, `trajectory_predictor.py` | `accel_std`, `init_vel_std`, `horizon_sec` |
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

Công cụ trong gói: `tools/tracking_demo.py` (tracking và sai số trên video), `tools/eval_trajectory.py` (ADE/FDE/độ phủ trên dữ liệu `log_csv_path`).
**Độ phủ 95% thấp hơn nhiều** nghĩa là σ bị đánh giá thấp, nguy hiểm vì `collision_risk` tin vào σ đó; **cao hơn nhiều** nghĩa là quá thận trọng, dễ báo động giả.

---

## 8. Tài liệu tham khảo

(Ghi tên và năm để bạn tự tra; tôi không dán đường dẫn để tránh sai.)

- Redmon và cộng sự, *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016. Ultralytics YOLOv5/YOLOv8 (thư viện đang dùng).
- Zhang và cộng sự, *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- Bewley và cộng sự, *Simple Online and Realtime Tracking (SORT)*, ICIP 2016. Tiền thân của tracker dùng Kalman + Hungarian.
- Kuhn, *The Hungarian method for the assignment problem*, 1955.
- Kalman, *A New Approach to Linear Filtering and Prediction Problems*, 1960.
- Bazarevsky và cộng sự, *BlazePose: On-device Real-time Body Pose tracking*, 2020 (MediaPipe Pose).
- Yang và cộng sự, *Make Skeleton-based Action Recognition Model Smaller, Faster and Better (DD-Net)*, 2019.
- Reddy và cộng sự, bộ dữ liệu **RoCoG-v2** (cử chỉ điều khiển robot).
- Jhuang và cộng sự, bộ dữ liệu **JHMDB** (bố cục 15 khớp mà DD-Net gốc dùng).
