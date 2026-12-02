# Báo cáo Day 18

Mã số: 2A202603080
Link fork GitHub: https://github.com/Nguyen-Quang-Tung-VN/K5-L23-DAY18-NguyenQuangTung-2A202603080-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU Tesla T4)

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn từ lệnh `python scripts/lab.py labels` cho thấy sự khác biệt rõ so với nhãn gán sẵn của YOLO26x:

- Tập so cấu hình `test_real` (24 ảnh, `results/test_labels.xml`): thu được `107 car` và `42 person`; so với nhãn gán sẵn đã **giữ nguyên 120, chỉnh 16, thêm 13, xóa 7**.
- Tập huấn luyện `real_train` (30 ảnh, `results/train_labels.xml`): thu được `140 car` và `16 person`; so với nhãn gán sẵn đã **giữ nguyên 139, chỉnh 3, thêm 14, xóa 35**.

Các lỗi phổ biến của nhãn gán sẵn gồm: bỏ sót người đi bộ hoặc xe ở xa/trong bóng râm, gán thừa nhiều xe rất nhỏ dưới ngưỡng `12x12` pixel, gán nhầm lớp và vẽ khung chưa sát phần nhìn thấy. Cụ thể, ở ảnh `r015.jpg` (tập `test_real`), mô hình gán sẵn nhận nhầm một `person` thành `car` và bỏ sót thêm một `person` nên đã sửa lại lớp thành `person` và vẽ bổ sung; ở ảnh `r058.jpg` (tập `real_train`), nhãn gán sẵn bỏ sót tới 3 `person` gần vỉa hè đồng thời gán thừa 3 box `car` quá nhỏ ở xa nên đã thêm 3 `person` và xóa 3 box thừa; ở ảnh `r059.jpg` (`real_train`) đã bổ sung 3 xe ở xa gần đường chân trời.

Trường hợp khó quyết định nhất khi rà nhãn là các xe đỗ nối đuôi nhau bị che khuất phần lớn thân xe hoặc nằm rất xa với kích thước mấp mé ngưỡng `12x12` pixel, ví dụ ở `r028.jpg` (`test_real`) và `r056.jpg` (`real_train`). Với các trường hợp này, mình bám chặt quy tắc chỉ kéo khung sát phần nhìn thấy và loại bỏ các vật thể có diện tích nhỏ hơn ngưỡng `12x12` pixel để giữ tiêu chuẩn nhất quán giữa tập train và tập test. Ngoài ra, tập `real_train` bị mất cân bằng lớp rất mạnh (`140 car` nhưng chỉ có `16 person`), báo hiệu lớp `person` sẽ yếu nếu chỉ train bằng ảnh thật.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 67.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.1 | 59.5 | 36.7 | 78.2 |
| synth_only | 28.4 | 37.7 | 19.1 | 95.5 |

Mô hình `synth_only` đạt tới `95.5` AP50 trên tập mô phỏng `test_synth`, nhưng khi đánh giá trên ảnh đường thật `test_real` lại giảm mạnh xuống chỉ còn `28.4` AP50 (Recall chỉ `22.1%`, `person` chỉ `19.1`), tạo ra khoảng cách miền (domain gap) rất lớn là `67.1` điểm AP50. Trong khi đó, `real_only` chỉ dùng 30 ảnh thật đã đạt `48.1` AP50, nhưng lớp `person` mới đạt `36.7` do số mẫu người trong `real_train` quá ít.

Quan sát trực tiếp ảnh `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình `synth_only` bỏ sót toàn bộ các xe và người đi bộ trong khung hình, kể cả chiếc xe bán tải màu trắng rất lớn ở tiền cảnh bên phải; tương tự ở ảnh `r019.jpg`, mô hình bỏ sót xe bán tải chạy phía trước, xe trắng sát mép phải và nhóm người đi bộ dưới bóng cây bên trái; còn ở `r020.jpg` mô hình bỏ sót người đứng chờ sang đường bên phải và dãy xe hai bên ngã tư. Nguyên nhân đến từ khác biệt lớn giữa ảnh thật và ảnh mô phỏng CARLA: trong 448 ảnh synthetic có tới 336 ảnh (75%) là ban đêm, mưa hoặc sương mù, trong khi toàn bộ ảnh thật đều là ban ngày nắng gắt với tương phản bóng râm mạnh, phản chiếu kính lái ở mép dưới và mật độ xe đỗ chồng lấp dày đặc, khác hẳn bề mặt 3D trơn sáng và ít che khuất của ảnh mô phỏng.

## 3. Quá trình thử nghiệm

Toàn bộ 12 thử nghiệm (`thu1` đến `thu12`) đều cố định `seed=0`, thay đổi từng yếu tố một từ mốc `real_only` (`48.1` AP50) và dựa trên bảng `compare` cùng ảnh soát sau mỗi lượt để quyết định bước tiếp theo:

- **Giai đoạn 1 — Chọn lọc và trộn dữ liệu synthetic (`thu1` -> `thu2` -> `thu3`):**
  - `thu1` (`real=1`, `synth.count=200` chưa lọc): giả thuyết rằng thêm 200 ảnh synthetic sẽ bổ sung mẫu `person` và `car`. Kết quả AP50 thật tăng lên `54.8` (`+6.7` so với `real_only`), `car` đạt `67.4`, `person` đạt `42.1`. Tuy nhiên vì lấy lẫn cả ảnh đêm/mưa/sương mù nên lượt sau mình thử lọc điều kiện cho sát ảnh thật.
  - `thu2` (`real=1`, `synth.count=100`, lọc `night=0, rain=0, fog=0` từ 112 ảnh ban ngày trời quang trong `data/synth.csv`): giả thuyết rằng bỏ ảnh đêm/mưa/sương và giảm synthetic xuống 100 sẽ giảm domain gap. Kết quả AP50 thật đạt `53.3` (Precision tăng từ `78.5` lên `80.4`, Recall tăng từ `49.0` lên `52.3`), thấp hơn nhẹ so với `thu1` do tỉ lệ ảnh thật vẫn ít (30 so với 100).
  - `thu3` (`real=3`, `synth.count=100`, `night=0, rain=0, fog=0`): giả thuyết rằng lặp ảnh thật 3 lần (`90` lượt ảnh thật + `100` ảnh synthetic ban ngày trời quang, tỉ lệ gần 1:1) sẽ giúp ảnh mô phỏng không lấn át đặc trưng ảnh thật. Kết quả AP50 thật tăng rõ lên `56.5` (`+8.4` so với `real_only`), riêng `person` nhảy vọt từ `36.7` lên `48.6`. Mình chốt nền dữ liệu `90` thật + `100` synth ban ngày trời quang cho giai đoạn augmentation.

- **Giai đoạn 2 — Augmentation từ đơn giản đến nâng cao (`thu4` -> `thu5` và `thu6`):**
  - `thu4` (chỉ augmentation đơn giản online: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `translate=0.1`, `scale=0.4`): giả thuyết rằng biến đổi màu sắc, ánh sáng và hình học nhẹ sẽ tăng độ đa dạng cho 30 ảnh thật ít ỏi. Kết quả AP50 thật tăng vọt lên `61.9` (`+5.4` so với `thu3`), `car` lên `68.6`, `person` lên `55.3`, Precision đạt `83.7%`. Soát ảnh `results/thu4_batch.jpg` cho thấy ảnh giữ nguyên độ tự nhiên, vật thể rõ nét và box bám chính xác vào cả xe lẫn người.
  - `thu5` (từ `thu4`, thêm augmentation nâng cao online `mosaic=0.8`, `mixup=0.1`): giả thuyết rằng ghép ảnh sẽ tăng mật độ vật thể cỡ nhỏ và đa dạng bối cảnh. Kết quả AP50 thật tăng tiếp lên `62.1` (`car` lên `69.2`, Recall lên `57.7%`).
  - `thu6` (từ `thu4`, thử nhánh augmentation nâng cao offline áp lên `synth`: `copies=1`, `style="fda"`, `paste_car=3`, `paste_person=2`): giả thuyết rằng chuyển tông màu bằng FDA theo `real_train` và dán thêm vật nhỏ sẽ thu hẹp domain gap. Tuy nhiên kết quả giảm từ `61.9` xuống `59.7` (`person` tụt về `51.4`). Soát ảnh đối chiếu `results/thu6_augmented.jpg` thấy rõ nguyên nhân: thuật toán FDA sinh các vệt quầng loang màu xanh và vàng rất giả trên bầu trời và mặt đường, còn `paste_car` dán nhiều xe con đè thẳng lên thân và bánh xe buýt CARLA sai phối cảnh. Do đó mình quyết định loại bỏ hoàn toàn nhánh offline FDA và dán vật thể.

- **Giai đoạn 3 — Tối ưu độ phân giải, số bước và đóng băng tầng (`thu7` -> `thu8` -> `thu9`):**
  - `thu7` (từ `thu5`, tăng `imgsz` từ `480` lên `640`): giả thuyết rằng ảnh đường phố chứa nhiều `car` ở xa và `person` nhỏ nên độ phân giải cao hơn sẽ giữ chi tiết tốt hơn. Kết quả AP50 thật nhảy vọt thêm `+5.9` điểm lên `68.0` (`car` lên `78.1`, `person` lên `58.0`, Precision đạt `87.1%`).
  - `thu8` (từ `thu7`, tăng `iterations` từ `400` lên `800` bước): giả thuyết rằng với augmentation mạnh, 800 bước giúp mô hình hội tụ sâu hơn. Kết quả AP50 thật đi ngang ở `67.9` (Recall tăng lên `64.4%` và `person` nhích lên `58.9`, nhưng Precision giảm từ `87.1%` xuống `80.7%` và `car` giảm nhẹ còn `76.9`), cho thấy 800 bước bắt đầu có dấu hiệu hơi overfit trên 30 ảnh thật.
  - `thu9` (từ `thu8`, mở khóa toàn bộ backbone `freeze=0` thay vì `10`): giả thuyết rằng fine-tune toàn mạng giúp các tầng đặc trưng thích nghi sâu hơn với miền ảnh thật. Tuy nhiên kết quả giảm xuống `65.8` (`-2.1` so với `thu8`; cả `car` `74.9` và `person` `56.6` đều giảm), chứng tỏ với tập ảnh thật nhỏ, mở khóa toàn bộ backbone làm suy giảm đặc trưng pretrained từ COCO. Vì vậy mình giữ `freeze=10`.

- **Giai đoạn 4 — Tinh chỉnh lượng synthetic ban ngày và số bước tối ưu (`thu10` -> `thu11` -> `thu12`):**
  - `thu10` (từ `thu7`, mở rộng lên `synth.count=200` với `night=0`, gồm cả ban ngày trời quang và ban ngày có mưa ở 400 bước): giả thuyết rằng thêm ảnh ban ngày sẽ bổ sung thêm nhiều `car`, `person` và độ đa dạng ánh sáng. Kết quả tăng mạnh lên `70.0` (`person` nhảy vọt lên `64.3`, Precision đạt `87.4%`).
  - `thu11` (từ `thu7`, giữ 100 ảnh synth ban ngày trời quang và đặt `iterations=600` — điểm giữa 400 của `thu7` và 800 của `thu8`): giả thuyết rằng 600 bước sẽ cân bằng tốt giữa Recall và Precision mà chưa overfit. Kết quả đạt đỉnh **`70.1` AP50 thật** (`+22.0` so với `real_only`), `car` đạt `76.0`, `person` đạt `64.2`, Recall `63.1%`, Precision `83.9%`. Soát `results/thu11_batch.jpg` cho thấy ảnh ghép mosaic và mixup giữa ảnh thật với ảnh CARLA giữ đúng vị trí box và vật thể vẫn dễ nhận diện; đối chiếu `results/thu11_misses.jpg` với `results/synth_only_misses.jpg`, phần lớn xe và người ở `r028.jpg`, `r019.jpg`, `r020.jpg` đã chuyển sang khung xanh (nhận diện đúng), chỉ còn sót một vài đối tượng rất nhỏ ở xa hoặc nằm trong bóng râm bị che khuất.
  - `thu12` (kết hợp `thu10` và `thu11`: 200 ảnh synth ban ngày `night=0` với `iterations=600`): kết quả đạt `67.7` (`car` cao nhất `79.2`, nhưng `person` tụt xuống `56.1`), cho thấy train 600 bước trên tập có thêm 100 ảnh mưa ban ngày làm giảm độ chính xác lớp `person` trên ảnh trời nắng. Vì vậy mình chốt chọn `thu11`.

## 4. Kết quả và kết luận

Bảng tổng hợp từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.1 | 59.5 | 36.7 | 51.7 | 74.8 | 78.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 28.4 | 37.7 | 19.1 | 22.1 | 78.6 | 95.5 |
| thu11 | 90+100+0 | 600 | 640 | 10 | 70.1 | 76.0 | 64.2 | 63.1 | 83.9 | 99.6 |
| thu10 | 90+200+0 | 400 | 640 | 10 | 70.0 | 75.8 | 64.3 | 60.4 | 87.4 | 100.0 |
| thu7 | 90+100+0 | 400 | 640 | 10 | 68.0 | 78.1 | 58.0 | 59.1 | 87.1 | 99.7 |
| thu8 | 90+100+0 | 800 | 640 | 10 | 67.9 | 76.9 | 58.9 | 64.4 | 80.7 | 97.8 |
| thu12 | 90+200+0 | 600 | 640 | 10 | 67.7 | 79.2 | 56.1 | 58.4 | 82.1 | 100.0 |
| thu9 | 90+100+0 | 800 | 640 | 0 | 65.8 | 74.9 | 56.6 | 62.4 | 78.2 | 95.7 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 62.1 | 69.2 | 55.0 | 57.7 | 78.2 | 100.0 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 61.9 | 68.6 | 55.3 | 55.0 | 83.7 | 100.0 |
| thu6 | 90+100+100 | 400 | 480 | 10 | 59.7 | 68.0 | 51.4 | 54.4 | 76.4 | 99.8 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 56.5 | 64.4 | 48.6 | 51.0 | 78.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.8 | 67.4 | 42.1 | 49.0 | 78.5 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.3 | 65.8 | 40.8 | 52.3 | 80.4 | 100.0 |

Cấu hình đã chọn là **`thu11`** (`real=3`, 100 ảnh synthetic ban ngày trời quang `night=0, rain=0, fog=0`, augmentation online gồm `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `translate=0.1`, `scale=0.4`, `mosaic=0.8`, `mixup=0.1`, `iterations=600`, `imgsz=640`, `freeze=10`). So với baseline `real_only` (`48.1`), `thu11` đạt **`70.1` AP50 trên ảnh thật**, tức cải thiện **`+22.0` điểm AP50** (riêng `car` tăng `+16.5` điểm từ `59.5` lên `76.0`, còn `person` tăng mạnh `+27.5` điểm từ `36.7` lên `64.2`). Kết quả cho thấy việc lọc đúng ảnh synthetic cùng điều kiện ánh sáng, cân bằng tỉ lệ trộn với ảnh thật, kết hợp augmentation online hợp lý, giữ `freeze=10` và nâng `imgsz=640` giúp vượt qua domain gap rất hiệu quả, trong khi các biến đổi offline quá gắt như FDA hay dán đè vật thể không tự nhiên lại làm giảm chất lượng mô hình.

Tuy nhiên, bằng chứng đánh giá này có những giới hạn quan trọng cần lưu ý: tất cả 14 lượt (2 baseline và 12 thử nghiệm) đều được so sánh và chọn lọc trên cùng một tập `test_real` rất nhỏ chỉ gồm 24 ảnh (`107 car`, `42 person`) và chỉ chạy với một `seed=0`. Do đó tồn tại rủi ro thiên lệch lựa chọn (overfitting vào 24 ảnh đánh giá) cũng như sai số ngẫu nhiên vài điểm AP50 khi đổi seed hoặc lấy mẫu tập con synthetic khác (chênh lệch nhỏ `70.1` so với `70.0` giữa `thu11` và `thu10` chưa đủ ý nghĩa thống kê). Bên cạnh đó, vì toàn bộ `real_train` và `test_real` đều là ảnh ban ngày trời quang, việc loại bỏ ảnh đêm và mưa giúp đạt điểm cao trên điều kiện hiện tại nhưng có thể làm mô hình kém bền vững hơn nếu tập chấm riêng chứa nhiều bối cảnh ban đêm, ngược sáng mạnh hoặc thời tiết xấu.
