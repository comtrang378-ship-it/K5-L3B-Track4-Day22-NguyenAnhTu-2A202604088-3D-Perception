# Báo cáo Day 22 · Nhánh AV · Nguyen Anh Tu · 2A202604088

Môi trường: Python 3.12.10, NumPy 2.5.4, Windows. Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability`.

## 1. Giai đoạn gây nhiều lỗi nhất

Số liệu cộng trên seed 0–4:

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---:|---:|---:|---:|---:|---:|
| easy | 0 | 2 | 0 | 40 | 105 | 2710 |
| hard | 0 | 4 | 20 | 125 | 215 | 4351 |

`box_or_merge` gây nhiều FN nhất; phần lớn FP là clutter (cột, tường, cây không có nhãn), nên số phát hiện dương tính giả lớn hơn TP rất nhiều. Vì thế recall có thể cao trong khi precision thấp: pipeline tìm được nhiều vật có nhãn nhưng cũng tạo nhiều hộp trên vật nền không được chấm.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Trung bình seed 0–4, easy, DBSCAN, ground distance 0,15 m: eps 0,3 m cho P=0,0449, R=0,8517, mIoU=0,4151; eps 0,5 m cho P=0,0751, R=0,8229, mIoU=0,6737; eps 0,8 m cho P=0,0874, R=0,7909, mIoU=0,8232. Ở eps 0,8 m, đổi ground distance từ 0,08 sang 0,15 m gần như giữ nguyên kết quả (P/R/mIoU lần lượt 0,0868/0,7835/0,8236 và 0,0874/0,7909/0,8232).

Khoảng cách gom cụm ảnh hưởng rõ hơn ngưỡng mặt đường trong các dòng này. Ngưỡng gom quá nhỏ dễ chia một vật thành nhiều mảnh, làm tăng hộp thừa và giảm IoU; ngưỡng lớn có thể ghép vật gần nhau hoặc vật với clutter, làm mất đối tượng riêng và giảm recall. Với bộ dữ liệu này, eps lớn tăng IoU và precision nhưng giảm recall. Thay ground distance trong khoảng đã quét thường làm thay đổi ít hơn.

## 3. Grid và DBSCAN

Trung bình seed 0–4, cùng khoảng cách 0,5 m và ground distance 0,15 m:

| Mức | Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---:|---:|---:|---:|---:|
| easy | grid | 0,5 | 0,0850 | 0,7604 | 0,8253 | 214,7 |
| easy | DBSCAN | 0,5 | 0,0751 | 0,8229 | 0,6737 | 428,6 |
| hard | grid | 0,5 | 0,0784 | 0,5721 | 0,6887 | 480,2 |
| hard | DBSCAN | 0,5 | 0,0754 | 0,6986 | 0,5249 | 833,0 |

Ở khoảng cách gần nhau này, grid nhanh hơn và có IoU cao hơn; DBSCAN đạt recall cao hơn nhưng chạy chậm hơn. Đây là đánh đổi trên dữ liệu tổng hợp và cấu hình cụ thể, không đảm bảo thứ hạng trên dữ liệu xe thật.

## 4. L-shape và AABB

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---:|---:|
| easy | 0,6295 | 0,6075 |
| hard | 0,4838 | 0,4839 |

L-shape cải thiện IoU ở easy, nhưng ở hard hai cách gần như ngang nhau (AABB nhỉnh hơn khoảng 0,00003). Khi cụm nhiễu, thưa hoặc hình học không thể hiện rõ hướng xe, ước lượng hướng L-shape không đem lại lợi ích đáng kể.

## 5. Lỗi cảm biến

Recall baseline (không lỗi) là 0,8333. Recall theo điều kiện: noise 0,05/0,1/0,2 lần lượt 0,8214/0,7976/0,6230; dropout 0,25/0,5/0,75 lần lượt 0,8294/0,7381/0,4246; mất sector 90° là 0,6071. Dropout 75% làm recall giảm mạnh nhất, 0,4087 so với baseline; mất một sector 90° giảm 0,2262 và noise 0,2 giảm 0,2103. Mất nhiều điểm làm cụm vật thiếu điểm, khiến vật bị tách hoặc bị bộ lọc loại.

Q5b (Bonus C): Ngưỡng chọn trên seed 0–2: point_retention degraded/unreliable=0,7515/0,6000; ground_inlier_ratio=0,2825/0,2311; fusion_match_rate=0,5580/0,5580. Trên seed 3–4, tỉ lệ bị gắn cờ là noise 0,05/0,1/0,2: 0,1667/0,4167/1,0000; dropout 0,25/0,5/0,75: 0,5000/1,0000/1,0000; mất sector 90°: 0,5833. Lệch hiệu chuẩn 0,1 m/2° và 0,2 m/5° bị gắn cờ 0,5833 và 0,9167. Báo động giả trên dữ liệu sạch held-out: easy 0,1667; hard 0,2500. Heuristic có báo động giả nên không phải chứng nhận an toàn.

## 6. Cấu hình đề xuất và rủi ro

- Tiêu chí: F1 cao nhất trên seed 0–2, theo kết quả `select`.
- Cấu hình easy: DBSCAN, eps=0,8 m, ground distance=0,15 m. Held-out seed 3–4: P=0,0941, R=0,8154, F1=0,1687, mIoU=0,8220.
- Cấu hình hard: grid, cell size=0,5 m, ground distance=0,30 m. Held-out seed 3–4: P=0,0713, R=0,5000, F1=0,1247, mIoU=0,6813.
- Rủi ro: dữ liệu tổng hợp không bao quát mọi hình dạng đường, thời tiết, vật cản và lỗi hiệu chuẩn; clutter vẫn làm precision thấp, nên cần đánh giá thêm trên dữ liệu có nhãn từ xe thật.

## 7. Lệch ngoại tham số camera

Kết quả tính tay (m): 1,047 m (`30·tan(2°)`, xấp xỉ 1,05 m).

Số đo thực nghiệm: Trong `extrinsic.csv`, easy với dt=0,1 m/yaw=2° có lệch pixel trung vị 39,865 px, IoU 2D=0,4392, recall=0,5285, precision=0,7831. Với dt=0,2 m/yaw=5°: 97,085 px, IoU=0,1650, recall=0,2683, precision=0,4177.

Phép tính 1,05 m là độ lệch vị trí ngang tại 30 m; phép đo pixel là trung vị trên hộp chiếu của cả tập, không chỉ một điểm ở 30 m. Sai yaw làm lệch hướng chiếu tăng theo cự ly và ảnh hưởng nhiều vật cùng lúc; tịnh tiến 0,1–0,2 m có ảnh hưởng nhỏ hơn trong các cấu hình đo này.

## 8. Hợp nhất camera và LiDAR

Trong FOV, easy: precision 0,0872 → 0,9231, recall 0,8455 → 0,7805. Hard: precision 0,0963 → 0,9167, recall 0,7431 → 0,6087. Camera mô phỏng được tạo từ nhãn thật cộng nhiễu và bỏ sót, không có false positive, nên mức tăng precision là lạc quan; mức giảm recall phản ánh cả các phát hiện LiDAR bị loại khi camera bỏ sót.

Độ trễ trên máy này (ms/frame): easy grid p50/p95=436,78/495,62; easy DBSCAN=494,36/1073,14; hard grid=615,98/691,82; hard DBSCAN=894,60/2344,63. Đây là số đo wall-clock, chỉ nên so trong cùng máy và lượt chạy.

## Bonus

Bonus C: đã cài `reliability_flag`; số ngưỡng chọn trên seed 0–2, tỉ lệ phát hiện lỗi trên seed 3–4 và báo động giả trên dữ liệu sạch được ghi ở Q5b và `src/av/results/reliability.csv`.

## Ghi nhận hỗ trợ

Có dùng ChatGPT hỗ trợ tổng hợp và diễn đạt báo cáo; số liệu thực nghiệm được lấy từ các tệp kết quả do mã trong repo sinh ra.
