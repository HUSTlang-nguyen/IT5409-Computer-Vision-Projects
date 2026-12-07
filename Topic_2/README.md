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

`query` nhận tên ảnh trong tập con COCO hoặc đường dẫn ảnh riêng. Lệnh in top K cùng điểm cosine và lưu hình vào `results/query.png`. [Notebook thực hành Bài 2](deep_cbir.ipynb) minh họa từng bước và so sánh HOG, CLS, patch và vector ghép trên cùng phân hoạch COCO.

## Mô hình và xếp hạng

1. Đưa ảnh RGB về 224 × 224 bằng cách giữ tỉ lệ và đệm đen, rồi chuẩn hóa theo mean và độ lệch chuẩn ImageNet. Cách đệm giữ các vật thể ở rìa ảnh.
2. Đưa ảnh qua DINOv2-S/14 tiền huấn luyện tự giám sát. Mạng dùng self-attention giữa 256 patch 14 × 14. Token CLS cuối biểu diễn toàn cảnh và các token patch cung cấp đặc trưng theo vùng. Chương trình dùng trọng số cố định của bản ONNX float32.
3. Chuẩn hóa L2 riêng token CLS và vector trung bình các patch. Ghép hai vector 384 chiều sau khi nhân lần lượt với √0,65 và √0,35. Cosine của vector 768 chiều là tổng cosine có trọng số 0,65 cho CLS và 0,35 cho patch.
4. Lưu vector ảnh kho và ID vào `data/index.npz`. Khi truy vấn, lấy vector bằng cùng mô hình, tính tích vô hướng với từng vector trong kho và trả về K điểm cao nhất. Các nhãn COCO được dùng để chọn tập đánh giá và chấm kết quả.

DINOv2 cung cấp đặc trưng ở cả mức ảnh và mức patch, phù hợp khi cần tìm cảnh dựa trên tổ hợp nhiều vật thể. Bản ViT-S chạy được bằng ONNX Runtime trên CPU. [Bài báo DINOv2](https://arxiv.org/abs/2304.07193) · [Trọng số ONNX](https://huggingface.co/Xenova/dinov2-small/blob/main/onnx/model.onnx) · [Bài báo về đặc trưng sâu được đề gợi ý](https://arxiv.org/abs/1610.07940)

## Đánh giá

Jaccard là số nhãn chung chia cho số nhãn trong hợp của hai ảnh. Kết quả được tính đúng khi có ít nhất hai nhãn chung và Jaccard ≥ 0,50. Precision@K đo tỷ lệ đúng trong K vị trí đầu. AP@K cộng Precision tại các vị trí đúng rồi chia cho `min(K, số ảnh đúng trong kho)`. mAP@K lấy trung bình AP@K trên tập truy vấn. nDCG@K dùng Jaccard liên tục, chiết khấu theo `1/log2(hạng + 1)` và chuẩn hóa bằng thứ hạng lý tưởng.

| K | Precision@K | mAP@K | nDCG@K |
|---:|---:|---:|---:|
| 1 | 50,00% | 50,00% | 61,99% |
| 5 | 42,92% | 40,49% | 65,36% |
| 10 | 33,96% | 36,98% | 65,95% |

Xếp hạng ngẫu nhiên cho precision kỳ vọng 2,31% trên cùng phân hoạch. DINOv2 xếp được một kết quả đúng lên đầu ở 48/96 truy vấn. Có 11 truy vấn không có ảnh đạt ngưỡng trong top 10. Thời gian từ ảnh đã giải mã đến top 10 trung bình 80,28 ms, p95 89,29 ms trên Intel Core i7-10750H với ONNX Runtime dùng 4 luồng nội bộ. Phép đo loại trừ tải dữ liệu, dựng chỉ mục, đọc ảnh và xuất hình.

Ảnh `000000051976.jpg` có người và ván lướt sóng. Cả 10 kết quả đầu có chung hai nhãn đó. Ảnh `000000492284.jpg` có người, mèo và ba lô. Nhiều ảnh trả về cũng có người ở ngoài trời, nhưng không đạt mức trùng nhãn yêu cầu. Điểm tham chiếu hiện đo tổ hợp loại vật thể, còn bố cục, hành động, số lượng và bối cảnh có thể khác nhau giữa các ảnh đạt ngưỡng.

![Mười kết quả đạt ngưỡng cho ảnh lướt sóng](results/best_k10.png)

![Ví dụ truy vấn không có kết quả đạt ngưỡng trong top 10](results/worst_k10.png)

[Số liệu tổng hợp](results/metrics.csv) · [Số liệu từng truy vấn](results/per_query.csv)
