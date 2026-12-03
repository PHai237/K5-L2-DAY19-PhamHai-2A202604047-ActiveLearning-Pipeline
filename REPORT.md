# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO). Cả bốn phase dùng Ultralytics `8.4.215`, PyTorch `2.14.1+cu130` theo metrics.
- **Bộ test:** 30 ảnh thuộc R04, R05, R06, có 88 car, 7 truck và 11 pedestrian; không dùng để train.
- **Chọn round0:** em dùng seed 42 theo hướng dẫn, không đổi danh sách, để dễ tái lập và tránh thiên vị khi chọn ảnh. Danh sách trải trên 7 đoạn ghi, các ảnh cùng đoạn cách nhau ít nhất 3 giây.
- **Quy ước gán nhãn:** em không bổ sung quy ước riêng, chủ yếu tuân thủ guideline của bài.

Em đã gán và duyệt đủ 80 ảnh: 30 test và 50 train. Các vòng không trùng ID với nhau hoặc với test.

| Vòng | Ảnh mới | car | truck | pedestrian |
|---|---:|---:|---:|---:|
| round0 | 20 | 37 | 5 | 4 |
| round1 | 15 | 61 | 7 | 3 |
| round2 | 15 | 41 | 5 | 4 |
| Tổng | 50 | 139 | 17 | 11 |

SHA-256 test: `acf2bcb5c2c16dc02bf9f9021ebefe71b2613f6b9bbd438550ce3ec68cf930b1`. Test giữ nguyên từ commit chốt `c03b2e8` (14:47 ngày 03/12/2026, UTC+7), trước commit kết quả baseline/round0 `c959dae` (15:22). Cả bốn metrics cùng mã băm test.

## 2. Kết quả từng phase

Bảng từ `python tools/al.py summary`:

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.547 | 0.765 | 0.708 | 0.735 | 0.804 | 0.199 | 0.636 |
| round0 | 20 | 0.591 | 0.806 | 0.745 | 0.775 | 0.875 | 0.265 | 0.634 |
| round1 | 35 | 0.594 | 0.840 | 0.792 | 0.816 | 0.884 | 0.252 | 0.648 |
| round2 | 50 | 0.583 | 0.824 | 0.792 | 0.808 | 0.880 | 0.254 | 0.615 |

AP50 dùng IoU 0,50; Precision, Recall và F1 dùng confidence từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Ba vòng giữ cùng cấu hình mặc định: epochs=50, imgsz=640, batch=8, freeze=23, optimizer=AdamW, lr0=0.001, lrf=0.1, warmup_epochs=2, nbs=8, mosaic=0.5, close_mosaic=10, scale=0.3, fliplr=0.5, seed=19, deterministic=True, workers=2, val=False, plots=False. Mỗi vòng train lại từ COCO trên toàn bộ nhãn đã có, lần lượt 20, 35 và 50 ảnh.

`models/final.pt` là bản sao đúng byte của model round2, SHA-256 `a386b29fddec4a2078ee8c3d5b7e5bdddb93593ba3bf1dbcddbe1daff60fcc1c`. Mã băm nhãn train và model đều khớp metrics từng vòng. Kết quả, selections và prelabels khớp ba ZIP Colab.

## 3. Từng vòng active learning

Số liệu chỉnh sửa lấy từ `labels/roundN.edits.json`; điểm bất định lấy từ scores vòng trước.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 35 / 23 / 3 / 10 / 6 | `d19_271.jpg`, điểm 0,9617: xe đỗ trong bóng râm và sát mép ảnh. Pre-label có 4 car, nhãn sau soát có 5 car và chỉnh cạnh trên một box. Bóng râm, che khuất có thể làm model kém chắc chắn. |
| round2 | 15/15 | 27 / 18 / 0 / 5 / 7 | `d19_230.jpg`, điểm 0,7892: pre-label car/truck gần trùng trên xe giữa đường (IoU khoảng 0,88). Sau soát giữ truck, xóa car trùng và thêm pedestrian bên trái. Model có thể phân vân giữa hai lớp xe và bỏ sót người nhỏ. |

Pre-label giúp em tiết kiệm công sức vì không phải vẽ lại toàn bộ box. Phần sửa nhiều nhất là kích thước và vị trí box; em cũng bổ sung vật bị sót và xóa box thừa.

Giữ `selections/round3.txt` và `prelabels/round3.xml` gồm 15 ảnh do round2 sinh ra, chưa gán hoặc train round3.

## 4. Phân tích

- **So với baseline:** round2 tăng mAP50 từ 0,5465 lên 0,5829 (+3,64 điểm phần trăm). AP50 car tăng 0,8043 → 0,8798; truck tăng 0,1990 → 0,2536; pedestrian giảm 0,6364 → 0,6153.
- **Theo lớp:** car cải thiện AP50 nhiều nhất (+0,0756); truck có AP50 cuối thấp nhất (0,2536). Pedestrian giảm có thể do số lượng và độ đa dạng dữ liệu còn hạn chế: tập train chỉ có 11 box pedestrian, so với 139 car. Đây là giả thuyết, chưa chứng minh nguyên nhân.
- **Qua các vòng:** round1 có mAP50 cao nhất (0,5944), round2 giảm khoảng 0,0115 dù tăng số ảnh train. Em thấy thêm dữ liệu không đảm bảo model luôn tốt hơn; bộ test nhỏ cũng khiến kết quả dễ dao động. Model cuối vẫn lấy round2 theo vòng cuối đã train.
- **Ảnh model chọn:** round0 trải trên 7 đoạn ghi, round1 trên 4 đoạn và round2 trên 6 đoạn. Các ví dụ ở mục 3 có bóng râm, xe sát mép và nhầm lớp. Chưa có thống kê độ khó toàn bộ tập nên em không kết luận mọi ảnh model chọn đều khó hơn.

**Lỗi theo ID ảnh:** đối chiếu CSV round2 với test theo cùng lớp và IoU ≥ 0,50 cho TP/FP/FN khớp metrics: car 76/12/12, truck 3/5/4, pedestrian 5/1/6; tổng TP=84, FP=18, FN=22.

- **FN — `d19_035.jpg`:** test có car tại (184,149)–(205,165), CSV không có dự đoán ở confidence từ 0,25. Ảnh gốc có xe trắng phía xa, box cao đúng 16 px. Kích thước nhỏ và độ tương phản có thể gây bỏ sót; chưa biết dự đoán dưới 0,25.
- **FP — `d19_253.jpg`:** dự đoán pedestrian confidence 0,4151 tại (439,4;124,0)–(466,1;180,8), IoU bằng 0 với các pedestrian test. Vùng này có người và xe đạp, có thể là người đang đi xe đạp thuộc nhóm phải bỏ. Tư thế còn chưa chắc từ ảnh đơn; đây là FP so với test đã chốt.
- **Nghi vấn nhãn test:** `d19_168.jpg` có truck trên xe trắng trông giống SUV và car trên xe tải phía sau. `d19_042.jpg` có pedestrian trên vùng xe bên trái, car trên vùng người bên phải. Em giữ nguyên nhãn test và số liệu; không quy mọi FP/FN ở các trường hợp này thành lỗi model.

CSV làm tròn tọa độ, confidence và chỉ giữ dự đoán từ 0,25, nên không đủ tính lại AP50 đầy đủ. Các giải thích từ ảnh là giả thuyết có bằng chứng quan sát, chưa được kiểm chứng nguyên nhân.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi, ít truck/pedestrian và các frame có thể tương quan. Kết quả chưa đại diện mọi điều kiện giao thông, còn chịu ảnh hưởng của các nghi vấn sai lớp trong test. Bài chỉ có một chuỗi chạy với seed cố định, chưa có nhiều lần lặp hoặc đối chứng chọn ngẫu nhiên cùng ngân sách.
- Em dừng ở round2 vì đã hoàn thành đủ yêu cầu bắt buộc. Nếu có thêm hai giờ, em sẽ phân tích lỗi car/truck, pedestrian bị bỏ sót và thực hiện round3 để đánh giá thêm.

Giữ nguyên nguồn và giấy phép trong `data/ATTRIBUTION.md`, `data/LICENSE-UDACITY.txt`. Attribution của đề ghi bản Kaggle cụ thể chưa được xác minh; em không bổ sung nguồn chưa có bằng chứng.
