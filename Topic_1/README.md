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
