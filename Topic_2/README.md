# Bài 2.8 — Truy vấn ảnh nhiều vật thể bằng DINOv2

## Dữ liệu

COCO 2017 validation cung cấp ảnh cảnh thực và nhãn theo từng vật thể. Từ 5.000 ảnh, chương trình giữ các ảnh có ít nhất hai **loại** vật thể được gán nhãn, bỏ các chú thích `iscrowd`. Danh sách được sắp theo ID rồi xáo trộn với seed 28. Kho lấy 384 ảnh đầu. Tập truy vấn gồm 96 ảnh từ phần còn lại, mỗi ảnh có ít nhất hai kết quả phù hợp trong kho. Hai tập không trùng ID. Cách chia này đánh giá truy vấn có đáp án trong kho và ưu tiên các nhóm vật thể xuất hiện đủ thường xuyên. [Nguồn COCO 2017](https://cocodataset.org/#download)

## Cách chạy

Chạy từ thư mục `Topic_2`. Thư mục `data/` có 480 ảnh trong `val2017/` và chú thích gốc trong `instances_val2017.json`. Bản chú thích giữ thông tin nguồn và giấy phép của từng ảnh. Lần chạy đầu tải trọng số DINOv2 vào `data/`.

```powershell
python -m pip install -r requirements.txt
python cbir.py build
python cbir.py query 000000144706.jpg -k 5
python cbir.py evaluate
```

`query` nhận tên ảnh trong tập con COCO hoặc đường dẫn ảnh riêng. Lệnh in top K cùng điểm cosine và lưu hình vào `results/query.png`. Các lệnh trên dùng DINOv2-Base bỏ patch đệm. Để đánh giá DINOv2-Small gốc, chạy `python cbir.py --model dinov2-small evaluate`. Kết quả Small được ghi vào `results/`.

## Mô hình và xếp hạng

1. Đưa ảnh RGB về 224 × 224 bằng cách giữ tỉ lệ và đệm đen, rồi chuẩn hóa theo mean và độ lệch chuẩn ImageNet. Cách đệm giữ các vật thể ở rìa ảnh.
2. Đưa ảnh qua DINOv2-Base (ViT-B/14) tiền huấn luyện tự giám sát. Mạng dùng self-attention trên lưới 256 mảnh ảnh 14 × 14. Token CLS cuối biểu diễn toàn cảnh và các token patch cung cấp đặc trưng theo vùng. Chương trình dùng trọng số cố định của bản ONNX float32.
3. Tính trung bình các token patch có tâm nằm trong phần ảnh thật. Chuẩn hóa L2 riêng CLS và vector trung bình patch, rồi ghép hai vector 768 chiều sau khi nhân lần lượt với √0,65 và √0,35. Cosine của vector 1.536 chiều là tổng cosine có trọng số 0,65 cho CLS và 0,35 cho patch.
4. Lưu vector ảnh kho và ID vào `data/index-dinov2-base.npz`. Khi truy vấn, lấy vector bằng cùng mô hình, tính tích vô hướng với từng vector trong kho và trả về K điểm cao nhất. Các nhãn COCO được dùng để chọn tập đánh giá và chấm kết quả.

DINOv2 cung cấp đặc trưng ở cả mức ảnh và mức patch, phù hợp khi cần tìm cảnh dựa trên tổ hợp nhiều vật thể. ONNX Runtime thực hiện suy luận trên CPU. [Bài báo DINOv2](https://arxiv.org/abs/2304.07193) · [Trọng số Base](https://huggingface.co/Xenova/dinov2-base) · [Bài báo về đặc trưng sâu được đề gợi ý](https://arxiv.org/abs/1610.07940)

## Đánh giá

Jaccard là số nhãn chung chia cho số nhãn trong hợp của hai ảnh. Kết quả được tính đúng khi có ít nhất hai nhãn chung và Jaccard ≥ 0,50. Precision@K đo tỷ lệ đúng trong K vị trí đầu. AP@K cộng Precision tại các vị trí đúng rồi chia cho `min(K, số ảnh đúng trong kho)`. mAP@K lấy trung bình AP@K trên tập truy vấn. nDCG@K dùng Jaccard liên tục, chiết khấu theo `1/log2(hạng + 1)` và chuẩn hóa bằng thứ hạng lý tưởng.

| K | Precision@K | mAP@K | nDCG@K |
|---:|---:|---:|---:|
| 1 | 57,29% | 57,29% | 67,24% |
| 5 | 47,92% | 46,16% | 69,40% |
| 10 | 39,38% | 43,83% | 71,24% |

Xếp hạng ngẫu nhiên cho precision kỳ vọng 2,31% trên cùng phân hoạch. Base xếp được một kết quả đúng lên đầu ở 55/96 truy vấn. Thời gian từ ảnh đã giải mã đến top 10 trung bình 242,68 ms, p95 282,95 ms trên Intel Core i7-10750H với ONNX Runtime dùng 4 luồng nội bộ. Phép đo loại trừ tải dữ liệu, dựng chỉ mục, đọc ảnh và xuất hình.

Ảnh `000000051976.jpg` có người và ván lướt sóng. Cả 10 kết quả đầu đạt tiêu chí liên quan. Ảnh `000000377239.jpg` có 0/10 kết quả đạt tiêu chí. Điểm tham chiếu đo tổ hợp loại vật thể. Bố cục, hành động, số lượng và bối cảnh có thể khác nhau giữa các ảnh đạt ngưỡng.

![Mười kết quả đạt ngưỡng cho ảnh lướt sóng](results/dinov2-base/best_k10.png)

![Ví dụ truy vấn không có kết quả đạt ngưỡng trong top 10](results/dinov2-base/worst_k10.png)

[Số liệu tổng hợp](results/dinov2-base/metrics.csv) · [Số liệu từng truy vấn](results/dinov2-base/per_query.csv)

## Tái lập thực nghiệm Small và Base

Thử nghiệm dùng cùng 384 ảnh kho, 96 truy vấn và tiêu chí Jaccard ở trên. Hoán vị 96 truy vấn bằng `np.random.default_rng(2026)`. Dùng 48 truy vấn đầu để chọn tham số xếp hạng lại cho Small và 48 truy vấn còn lại để đánh giá cấu hình đã chọn.

Trong thư mục `Topic_2`, cài môi trường notebook:

```powershell
python -m pip install -r requirements.txt ipykernel
```

Mở [notebook Bài 2](deep_cbir.ipynb) và chọn **Run All**. Mục 12 chọn tham số xếp hạng lại cho Small, tính hai cách gộp patch từ cùng lượt suy luận Base, rồi hiển thị trực tiếp kết quả của bốn cấu hình. Bảng trong notebook còn có Precision@1 và Precision@10 trên toàn bộ 96 truy vấn.

| Cấu hình | Precision@5 trên 48 truy vấn giữ lại | Precision@5 trên toàn bộ 96 ảnh |
|---|---:|---:|
| DINOv2-Small gốc | 44,58% | 42,92% |
| DINOv2-Small xếp hạng lại theo láng giềng | 45,83% | 43,96% |
| DINOv2-Base, trung bình mọi patch | 47,50% | 47,29% |
| DINOv2-Base, bỏ patch có tâm nằm trong vùng đệm | **48,33%** | **47,92%** |

Base với mặt nạ patch tăng **3,75 điểm phần trăm** so với Small trên nhóm giữ lại. Khoảng bootstrap 95% theo cặp truy vấn là **−1,25 đến +9,17 điểm phần trăm**. Kết quả là tín hiệu có lợi trên tập này. Trên 96 ảnh, cấu hình Base này đạt Precision@1 **57,29%** và Precision@10 **39,38%**.

Trên cùng 12 ảnh truy vấn đã giải mã và với chỉ mục đã nạp vào RAM, thời gian trung bình để trích đặc trưng và trả top 5 là **69,6 ms** với Small và **236,8 ms** với Base.

[Báo cáo PDF](../Reports/Report/Bao_cao_IT5409.pdf) · [Kết quả đánh giá Base](results/dinov2-base/metrics.csv) · [Checkpoint Base](https://huggingface.co/Xenova/dinov2-base) · [Checkpoint Small](https://huggingface.co/Xenova/dinov2-small)
