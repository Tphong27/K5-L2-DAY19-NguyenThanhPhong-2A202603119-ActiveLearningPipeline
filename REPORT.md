# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` cho baseline và mọi vòng train.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh; `car`: 82, `truck`: 7, `pedestrian`: 8 (tổng 97 box). Mỗi đoạn R04, R05, R06 đóng góp 10 ảnh. R06 chỉ có 13 box `car`, không có `truck` hoặc `pedestrian`. Có 3 ảnh được duyệt với 0 box: `d19_035.jpg`, `d19_139.jpg`, `d19_267.jpg`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `tools/al.py init --seed 42`; công cụ trải ảnh trên các đoạn ghi, tránh hai ảnh trong cùng đoạn cách nhau dưới 3 giây. Giữ nguyên danh sách 20 ảnh được gợi ý. Tập này có cảnh đông xe, xe chuyên dụng, người đi bộ, bóng râm, ngược sáng và ảnh không có vật hợp lệ, giúp vòng đầu bao phủ nhiều tình huống.
- **Quy ước tôi tự thêm khi gán nhãn:** Không thêm quy ước ngoài `docs/GUIDELINE.md`; ảnh khó được xử lý theo ngưỡng chiều cao 16 px và chỉ gán phần nhìn thấy.
- **Quy trình gán nhãn:** Đã lập và rà bản nhãn theo ảnh gốc, ảnh phóng to và `docs/GUIDELINE.md`. Đã review bộ test và bản vòng 0 đầu tiên trước khi commit. Khi soát ảnh vòng 1 bằng trợ lý AI, đã phát hiện rơ-moóc lưới ở `d19_007.jpg` và `d19_047.jpg` bị gán nhầm `truck`, đã xóa hai box và huấn luyện lại vòng 0; mọi kết quả dưới đây dùng nhãn vòng 0 đã sửa.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | --------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |         0 | 0.617 |     0.704 |  0.711 | 0.708 |    0.716 |      0.385 |           0.749 |
| round0   |        20 | 0.697 |     0.761 |  0.722 | 0.741 |    0.790 |      0.761 |           0.539 |
| round1   |        35 | 0.786 |     0.757 |  0.804 | 0.780 |    0.857 |      0.703 |           0.796 |
| round2   |        50 | 0.777 |     0.745 |  0.814 | 0.778 |    0.853 |      0.711 |           0.766 |

Bảng trên được sinh từ `results/summary.md` trên cùng bộ test đã chốt. Mô hình huấn luyện luôn bắt đầu từ `yolo26n.pt` với 50 epoch, ảnh 640 px, batch 8, đóng băng 23 lớp và AdamW. Điểm validation nội bộ trên ảnh train không được dùng để so sánh với test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng   | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                                 |
| ------ | ---------------------------------: | ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                            15 / 15 | 56 / 0 / 0 / 10 / 3                       | `d19_243.jpg` (uncertainty 0,9292): nhiều xe giao cắt, có xe sát mép; `d19_239.jpg` (0,9269): xe cắt mép và người đi bộ ở rìa ảnh. |
| round2 |                            15 / 15 | 41 / 0 / 0 / 3 / 7                        | `d19_271.jpg` (0,8804): dãy xe đỗ trong bóng râm chồng lấp; `d19_012.jpg` (0,8586): nhiều xe đỗ một phần bị che và lóa sáng.       |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,617 lên 0,697 sau vòng 0 và 0,786 sau vòng 1. Vòng 2 giảm nhẹ còn 0,777 (−0,009 so với vòng 1), vẫn cao hơn baseline 0,160. AP50 `car` tăng 0,716 → 0,853; `truck` 0,385 → 0,711; `pedestrian` 0,749 → 0,766. Precision toàn bộ 0,704 → 0,745 và recall 0,711 → 0,814. Model có mAP50 test cao nhất là vòng 1; `models/final.pt` lưu model vòng 2 theo phase cuối của lab.
- **Lớp cải thiện và lớp kém:** `truck` tăng AP50 nhiều nhất (+0,326), chủ yếu đi kèm FP tại ngưỡng 0,25 giảm từ 10 ở baseline xuống 2 ở vòng 2. Tuy vậy test chỉ có 7 truck nên một vài dự đoán đổi hạng có thể làm AP biến động mạnh. `pedestrian` tăng ít nhất (+0,017), cuối cùng còn 4 TP, 4 FN và 3 FP trên 8 người; đối tượng nhỏ hoặc bị che vẫn khó. AP50 `car` tăng đều đến vòng 1 rồi giảm 0,004 ở vòng 2.
- **Lỗi theo ID ảnh:** Ở `d19_042.jpg`, vòng 2 bỏ sót 5 vật thể tại ngưỡng confidence 0,25 (3 `car`, 1 `truck`, 1 `pedestrian`); ảnh có nhiều vật nhỏ trên đoạn đường cong, xen vùng sáng và bóng cây, có thể làm confidence thấp. Ở `d19_214.jpg`, model gợi `pedestrian` confidence 0,28 trên một vùng tối thẳng đứng không có nhãn người; giả thuyết là thân cây hoặc mảng tối giống dáng người. Đây là giả thuyết từ ảnh, không phải nguyên nhân đã được chứng minh.
- **Ảnh model chọn so với vòng 0:** Vòng 0 dùng seed 42 và quy tắc giãn thời gian để trải các đoạn ghi, không dựa vào độ khó của model. Vòng 1 và 2 chọn theo uncertainty từ dự đoán của model: các ảnh được chọn tập trung vào xe đỗ chồng lấp, vật ở mép, bóng râm, lóa sáng và rơ-moóc gây nhầm lớp. Vì vậy vòng 1 phải thêm 10 và xóa 3 box; vòng 2 thêm 3 và xóa 7 box. Đây là bằng chứng pre-label cần được kiểm chứ không tự coi là nhãn đúng.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Giới hạn bộ test:** 30 ảnh từ ba đoạn ghi là mẫu nhỏ, có các khung gần nhau và chỉ 7 `truck`, 8 `pedestrian`; đoạn R06 không có hai lớp này. AP50/mAP50 có thể biến động mạnh khi vài box nhỏ bị bỏ sót hoặc lệch. Sau khi test đã khóa và có kết quả, kiểm lỗi cho thấy `d19_035.jpg` được duyệt 0 box nhưng model phát hiện một vật trắng ở xa (confidence 0,55) trông giống xe; đây có thể là vật dưới ngưỡng 16 px hoặc nhãn test sót. Không sửa test sau khi đã đo. Vì thế chỉ diễn giải kết quả trên bộ test cố định này, không suy rộng sang camera, thời tiết và đường phố khác.
- **Điểm dừng và thời gian thêm:** Dừng ở vòng 2 vì đây là phase cuối được chấm trong rubric; vòng 3 là tùy chọn. Nếu có thêm hai giờ, tôi sẽ ưu tiên tự review lại bản sửa vòng 0 và nhãn vòng 1–2, kiểm từng lỗi theo ảnh, rồi thử vòng 3 nếu kịp. Test vẫn giữ nguyên để bảo toàn phép so sánh.
