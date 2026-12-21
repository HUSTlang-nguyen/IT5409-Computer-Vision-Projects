# IT5409 · Thị giác máy tính

[Đề bài](Projects.xlsx) · [Báo cáo PDF](Reports/Report/Bao_cao_IT5409.pdf) · [Slide PDF](Reports/Slide/Slide_IT5409.pdf)

| Bài | Chủ đề | Thực hành |
|---|---|---|
| 1.2 | Tiền xử lý ảnh và đếm hạt gạo bằng OpenCV | [Notebook](Topic_1/count_rice.ipynb) · [Cách chạy và kết quả](Topic_1/README.md) |
| 2.8 | Truy vấn ảnh nhiều vật thể bằng DINOv2 trên COCO | [Notebook](Topic_2/deep_cbir.ipynb) · [Cách chạy và kết quả](Topic_2/README.md) |

Bốn ảnh Bài 1.2 nằm trong `Topic_1/data/`. Tập con COCO gồm 384 ảnh kho, 96 ảnh truy vấn và tệp chú thích nằm trong `Topic_2/data/`. Bài 2.8 tải trọng số DINOv2 vào thư mục này khi cần.

## Notebook demo

Cài các gói cho notebook từ thư mục gốc của dự án.

```powershell
python -m pip install -r Topic_2/requirements.txt ipykernel ipywidgets==8.1.9
```

Mở [Demo_IT5409.ipynb](Demo_IT5409.ipynb) trong VS Code có hỗ trợ Jupyter hoặc trong JupyterLab. Chọn kernel Python vừa cài các gói rồi bấm **Run All** để nạp mô hình và hiện hai ví dụ mặc định. Để cài và mở JupyterLab từ trình duyệt, chạy `python -m pip install jupyterlab` rồi chạy `jupyter lab` từ thư mục gốc.

- **Bài 1.2** Chọn ảnh của đề, ảnh tự sinh hoặc tải ảnh lên. Chọn cực tính của hạt và bấm **Đếm hạt**. Dùng **Bước xem** để đối chiếu ảnh đầu vào với ảnh ở từng bước. Các ảnh tự sinh có trong [thư mục ảnh mẫu](Topic_1/data/synthetic/).
- **Bài 2.8** Chọn ảnh COCO hoặc tải ảnh lên, đặt **Top K** từ 1 đến 20 rồi bấm **Truy vấn**. Notebook dùng DINOv2-Base và hiển thị cosine, cùng Jaccard khi truy vấn có nhãn COCO.

## Demo web local

Cài các gói và khởi động web từ thư mục gốc.

```powershell
python -m pip install -r demo/requirements.txt
python demo/app.py
```

Mở [demo IT5409](http://127.0.0.1:8765/). Tab **Đếm hạt gạo** có ảnh của đề, ảnh tự sinh và nút tải ảnh lên để xem các bước xử lý và đếm. Tab **Truy vấn ảnh** cho phép duyệt 480 ảnh COCO theo ID hoặc nhãn, tải hoặc kéo thả ảnh lên và chọn số lượng kết quả từ 1 đến 20. Bấm vào một ảnh kết quả để đối chiếu hai ảnh, hoặc dùng ảnh đó làm truy vấn tiếp theo.

Nhấn `Ctrl+C` ở cửa sổ chạy demo để dừng web.

Cả hai demo dùng chung dữ liệu COCO và chỉ mục trong `Topic_2/data/`. Lần chạy đầu có thể cần kết nối Internet để tải trọng số và tạo chỉ mục. Khi chuẩn bị thuyết trình, chạy thử một truy vấn trước để nạp mô hình và kiểm tra dữ liệu.
