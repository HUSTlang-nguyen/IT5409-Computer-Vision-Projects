# Bài 1.2 — Đếm hạt gạo bằng OpenCV

Chương trình nhận đúng một đường dẫn ảnh và in số hạt gạo. Thử nghiệm dùng bốn ảnh 461 × 461 px trong `data/`.

## Chạy chương trình

Chạy từ thư mục `Topic_1` trong PowerShell.

```powershell
python -m pip install -r requirements.txt
python count_rice.py data/1_wIXlvBeAFtNVgJd49VObgQ.png
python evaluate.py
```

`evaluate.py` đọc các ảnh từ `data/` và tái tạo bảng kết quả cùng hình minh họa.
[Notebook thực hành Bài 1](count_rice.ipynb) có mã từng bước, hình trung gian và thí nghiệm bỏ từng bước.

## Chuỗi xử lý

| Bước | Phương pháp và tham số cố định | Tác động lên kết quả |
|---|---|---|
| 1. Giảm nhiễu xung | Chuyển sang ảnh xám, lọc trung vị 3 × 3. | Cửa sổ nhỏ giảm các chấm sáng/tối của nhiễu muối tiêu, đồng thời giữ phần lớn mép hạt. Cửa sổ lớn làm mòn các hạt bị cắt ở rìa. |
| 2. Khử nhiễu sọc | Lấy phân vị 35% theo từng cột, làm trơn theo phương ngang bằng Gaussian với σ = 2 px, rồi trừ tín hiệu theo cột. | Phân vị thấp giúp ước lượng nền dưới các hạt sáng. Sọc sinus giảm rõ rệt ở ô 03. Nhiễu biến thiên theo cả hai trục có thể còn sót. |
| 3. Bù nền và tương phản | Lấy ảnh đã khử sọc trừ ảnh mở hình thái bằng elip 29 × 29. Lấy cực đại cục bộ bằng phép giãn elip 25 × 25, làm trơn với σ = 12,5 px, chặn mẫu số ở 4 và dùng để chuẩn hóa phần dư về [0, 255]. | Phép mở ước lượng nền biến thiên chậm. Chuẩn hóa giúp các hạt ở vùng tối nổi lên đủ rõ để phân đoạn. Nền có cấu trúc hoặc quá tối vẫn có thể tạo chấm giả hoặc làm mất hạt nhỏ. |
| 4. Phân đoạn | Otsu trên ảnh đã chuẩn hóa, sau đó mở hình thái elip 3 × 3 và gán nhãn liên thông 8. | Otsu tự chọn ngưỡng cho mỗi phân bố độ sáng. Phép mở xóa chấm lẻ và cầu nối mảnh, nhưng có thể xóa phần hạt rất hẹp. |
| 5. Lọc và đếm | Giữ vùng có cạnh hộp bao lớn nhất ≥ 7 px, diện tích ≥ 115 px² trong ảnh hoặc ≥ 30 px² khi chạm mép. Với vùng > 740 px², co bằng elip 9 × 9. Nếu còn ít nhất hai lõi, mỗi lõi ≥ 16 px², gán mỗi pixel của vùng cho lõi gần nhất. | Ngưỡng mép thấp hơn giúp giữ hạt bị cắt. Bước tách theo lõi phục hồi 2 vùng hạt ở ảnh gốc và ảnh muối tiêu, 3 vùng ở ảnh sinus. Hạt dính quá rộng có thể còn chung lõi, còn hạt quá dài hoặc bị khuyết có thể tách nhầm. |

## Đánh giá

Bốn ảnh có cùng bố cục. Ảnh tối có nền bằng 0 và các hạt tách nhau, nên dùng làm **mốc tham chiếu ước lượng**. Liên thông trên pixel dương và giữ vùng từ 20 px² cho 100 vùng. Quy ước này tính phần hạt bị cắt nếu còn đủ diện tích và bỏ qua vệt 1 px ở cạnh dưới. Các tâm vùng được ghép một–một theo khoảng cách gần nhất trong phạm vi 12 px. Việc đếm từng ảnh chạy độc lập với mốc tham chiếu.

| Ảnh | Ngưỡng Otsu | Trước tách lõi | Số đếm | Ghép đúng | Thừa | Sót |
|---|---:|---:|---:|---:|---:|---:|
| Gốc | 127 | 98 | 100 | 99 | 1 | 1 |
| Muối tiêu | 127 | 98 | 100 | 99 | 1 | 1 |
| Tối | 123 | 98 | 98 | 98 | 0 | 2 |
| Sinus | 127 | 97 | 100 | 99 | 1 | 1 |

Sai số tuyệt đối trung bình là 0,5 hạt/ảnh. Ba ảnh trả về đúng tổng tham chiếu, mỗi ảnh thừa một vệt ở cạnh dưới và sót một phần hạt ở cạnh trái. Ở ảnh tối, hai vùng nhỏ sát cạnh trên mất sau khi lọc và phân ngưỡng. Các sai lệch tập trung ở mép ảnh. Thử nghiệm chỉ đo độ ổn định với nhiễu trên một bố cục hạt và một độ phân giải.

![Sáu bước trên ảnh sinus](results/sinus.png)

Đường viền xanh là vùng ghép được, vàng là vùng thừa, dấu hồng là vị trí sót. Xem thêm [ảnh gốc](results/original.png), [ảnh muối tiêu](results/salt_pepper.png), [ảnh tối](results/dark.png) và [bảng kết quả](results/counts.csv).

## Đánh giá phụ trên GinJinn2 Seeds

[GinJinn2 Seeds v1](https://data.bgbm.org/dataset/gfbio/0035/1) gồm 285 ảnh hiển vi và nhãn hộp bao COCO cho hai chi hạt. Dữ liệu có giấy phép CC0. Gói tải khoảng 755 MiB. Chạy các lệnh sau từ `Topic_1` sau khi cài phụ thuộc ở trên. ZIP và ảnh giải nén nằm trong thư mục tạm bên ngoài repo.

```powershell
$ginjinnZip = Join-Path $env:TEMP 'gfbio0035.zip'
$ginjinnData = Join-Path $env:TEMP 'ginjinn2-seeds-v1'
curl.exe --fail --location --output $ginjinnZip 'https://data.bgbm.org/dataset/gfbio/0035/gfbio0035.zip'
Expand-Archive -LiteralPath $ginjinnZip -DestinationPath $ginjinnData
python evaluate_ginjinn2.py $ginjinnData
```

Nếu đã giải nén, chỉ cần chạy lệnh cuối và truyền đường dẫn chứa `annotations.json` và `images/`.

Số hạt tham chiếu của mỗi ảnh là số hộp không thuộc nhóm `iscrowd` của hai chi hạt trong tệp nhãn. Ảnh có nhãn được sắp theo số hạt, rồi theo mã ảnh khi bằng nhau. Chia danh sách thành ba phần gần bằng nhau và chọn 8 ảnh mỗi phần với seed 1202 trước khi chạy bộ đếm. [CSV kết quả](results/ginjinn2_counts.csv) lưu mã ảnh, tên tệp, số tham chiếu, số dự đoán và sai số tuyệt đối.

Ảnh GinJinn2 được chạy ở độ phân giải gốc **2464 × 2056 px** với cấu hình OpenCV của bài đếm gạo. Trên 24 ảnh, số tham chiếu nằm trong khoảng **8–52 hạt/ảnh** còn số dự đoán là **2.880–3.961**. Bộ đếm đếm thừa trên cả 24 ảnh.

| Nhóm ảnh theo số hạt | Số ảnh | Sai số tuyệt đối trung bình |
|---|---:|---:|
| Thấp | 8 | 3.705,38 |
| Trung bình | 8 | 3.634,50 |
| Cao | 8 | 3.699,75 |
| Toàn bộ | 24 | **3.679,88 hạt/ảnh** |

Ảnh **236** có 18 hộp hạt nhưng bộ đếm trả 3.961 vùng. Ảnh **207** có 8 hộp hạt và trả 2.880 vùng. Kiểm tra vị trí các vùng cho thấy nhiều điểm đếm nằm rải trên nền sáng có kết cấu. Hạt thật trong các ca này thường tối hơn nền, còn chuỗi xử lý được xây dựng để tách hạt sáng trên ảnh gạo 461 × 461 px. Kết quả đo cho thấy cấu hình hiện tại đếm quá nhiều vùng khi chuyển sang tập ảnh hiển vi này.

Hai sửa lỗi trong bộ đếm giữ ID nhãn vượt 255 và giới hạn vùng tính khoảng cách quanh các lõi để tránh cấp phát bộ nhớ theo số lõi. Bốn ảnh của cô vẫn cho số đếm **100, 100, 98, 100** và các tệp kết quả chính tái tạo giống bản đã lưu.

```powershell
python -m unittest test_evaluate_ginjinn2 -v
```
