# Bài 1.2 — Quy trình tiền xử lý ảnh

Ba biến thể muối tiêu, tối và sọc sinus minh họa các vấn đề chất lượng ảnh. `preprocess.py` nhận một ảnh hoặc một thư mục ảnh và xuất ảnh xám 8 bit đã tăng tương phản với nền. Đếm hạt là bước phía sau để kiểm tra chất lượng đầu ra.

Chuỗi cũ dùng chung cấu hình cho bốn ảnh nhưng luôn ước lượng nền theo cột, giả định sọc dọc. Chuỗi hiện tại lấy hướng và chu kỳ từ phổ hai chiều khi ảnh có một đỉnh tuần hoàn đủ rõ. Thuật toán chỉ dùng dữ liệu pixel. Tên ảnh, mốc 100 hạt và nhãn kiểm tra chỉ xuất hiện ở phần đánh giá.

## Chạy chương trình

Chạy từ thư mục gốc của dự án.

```powershell
python -m pip install -r Topic_1/requirements.txt
python Topic_1/preprocess.py Topic_1/data/1_wIXlvBeAFtNVgJd49VObgQ.png processed
python Topic_1/preprocess.py Topic_1/data processed
python Topic_1/count_rice.py Topic_1/data/1_wIXlvBeAFtNVgJd49VObgQ.png
python Topic_1/evaluate.py
```

Cả hai lệnh tiền xử lý ghi PNG vào thư mục đầu ra và giữ kích thước ảnh. Mặc định vật thể sáng hơn nền. Với một bộ ảnh có vật thể tối, dùng `--foreground dark` cho cả bộ. Từ Python, `preprocess(gray).enhanced` là ảnh đầu ra và `segment(enhanced)` chạy bộ đếm trên ảnh đã xử lý. [Notebook thực hành](count_rice.ipynb)

## Các bước tiền xử lý

| Bước | Cách thực hiện |
|---|---|
| Chuẩn hóa đầu vào | Đổi sang mức xám. Nếu cần, giảm cạnh dài về tối đa 768 px trong lúc xử lý. |
| Lọc nhiễu xung | Trung vị 3 × 3. |
| Ước lượng thành phần tuần hoàn | FFT 2D với cửa sổ Hann. Xét dải 4–40 chu kỳ trên cạnh ngắn, chấp nhận đỉnh có biên độ ít nhất 3 mức xám và cường độ gấp 6 lần phân vị 98% trong dải. Ước lượng sin/cos với giảm trọng số điểm ngoại lệ, rồi trừ thành phần vừa ước lượng. |
| Bù nền và tương phản | Trừ nền ước lượng bằng phép mở mức xám hai chiều. Trừ phân vị 70 của phần dư rồi chia cho cực đại cục bộ đã làm trơn, với sàn mẫu số 4. Kích thước vùng lấy theo cạnh ngắn. |
| Xuất ảnh | Giới hạn về [0, 255], chuyển về `uint8` và phục hồi kích thước đầu vào. |

Trong bước đếm, Otsu tạo mặt nạ. Bộ đếm mở hình thái, lọc vùng liên thông và tách vùng tiếp xúc theo lõi. Các ngưỡng hình học của bộ đếm vẫn tính theo pixel trên ảnh đầu vào. Ảnh có hạt rất nhỏ, nền kết cấu mạnh hoặc họa tiết thật tuần hoàn cần đánh giá riêng.

## Kết quả

### Bộ ảnh của đề

Mốc ước lượng là 100 vùng dương có diện tích từ 20 px² trên ảnh tối. Bốn ảnh cùng bố cục. Đánh giá ghép từng tâm trong bán kính 12 px để nhận ra trường hợp đếm thừa bù đếm sót. [CSV từng ảnh](results/counts.csv)

| Ảnh | Số đếm | Ghép đúng | Thừa | Sót |
|---|---:|---:|---:|---:|
| Gốc | 100 | 99 | 1 | 1 |
| Muối tiêu | 100 | 99 | 1 | 1 |
| Tối | 98 | 98 | 0 | 2 |
| Sinus | 100 | 99 | 1 | 1 |

![Các bước trên ảnh sinus](results/sinus.png)

### Bố cục tự sinh độc lập

Bốn bố cục mới có mặt nạ thật. Ba ca nhiễu gồm sọc ngang, sọc chéo và sọc chéo ngược, trong đó hai ca chéo có thêm nhiễu xung và Gaussian. Cùng một cấu hình được áp dụng cho cả bốn bố cục. IoU đo phần giao trên phần hợp với mặt nạ thật. [CSV kiểm thử tự sinh](results/synthetic_counts.csv)

| Ca | IoU Otsu trực tiếp | IoU Otsu sau tiền xử lý | Ghép đúng |
|---|---:|---:|---:|
| Sạch | 100,00% | 99,61% | 30/30 |
| Sọc ngang | 8,08% | 99,55% | 30/30 |
| Sọc chéo và nhiễu hỗn hợp | 8,73% | 80,96% | 30/30 |
| Sọc chéo ngược và nhiễu hỗn hợp | 8,56% | 76,62% | 30/30 |

### Ảnh ngoài miền GinJinn2 Seeds

[GinJinn2 Seeds v1](https://data.bgbm.org/dataset/gfbio/0035/1) cung cấp ảnh hiển vi hạt và hộp bao COCO. Bộ đánh giá chọn cùng 24 ảnh theo số hộp, chia thành ba nhóm và lấy 8 ảnh mỗi nhóm với seed 1202. Toàn bộ tập dùng cực tính tối. Số dự đoán vẫn quá cao, từ 259 đến 744 so với mốc 8–52 hạt/ảnh. MAE là 410,42 hạt/ảnh ở cực tính tối và 591,92 nếu chạy cùng chuỗi với cực tính sáng. Nền kết cấu mạnh và kích thước hạt khác biệt vẫn là giới hạn khi dùng bộ đếm này trên ảnh hiển vi. [CSV GinJinn2](results/ginjinn2_counts.csv)

```powershell
$ginjinnZip = Join-Path $env:TEMP 'gfbio0035.zip'
$ginjinnData = Join-Path $env:TEMP 'ginjinn2-seeds-v1'
curl.exe --fail --location --output $ginjinnZip 'https://data.bgbm.org/dataset/gfbio/0035/gfbio0035.zip'
Expand-Archive -LiteralPath $ginjinnZip -DestinationPath $ginjinnData
python Topic_1/evaluate_ginjinn2.py $ginjinnData --foreground dark
python -m unittest discover -s Topic_1 -v
```
