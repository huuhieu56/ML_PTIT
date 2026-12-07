# Phân tích cảm xúc và dự đoán số sao của đánh giá sản phẩm

Dự án phân loại **sentiment** thành tiêu cực, trung tính và tích cực, đồng thời dự đoán **rating** từ 1 đến 5 sao. Phạm vi gồm các mô hình Machine Learning và Deep Learning huấn luyện trên tập Train của dự án. Word2Vec, FastText và Transformer nhỏ đều được huấn luyện từ đầu trên dữ liệu thực nghiệm.

## Dữ liệu và cách đánh giá

Dữ liệu tiếng Việt gốc gồm [Vietnamese Sentiment Analysis](https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis) với 10.010 dòng và [Vietnamese Product Reviews, tệp TGDD](https://huggingface.co/datasets/Naut1507/Vietnamese-product-reviewss) với 12.243 dòng. Nhãn sentiment được suy từ rating theo các nhóm 1–2, 3 và 4–5 sao.

Sau khi cách ly văn bản xung đột nhãn và lọc trùng, còn 18.868 review. Pipeline chia theo tầng nguồn và số sao với seed 42.

| Tập chuẩn | Số review |
| --- | ---: |
| Train | 13.207 |
| Validation | 2.830 |
| Test | 2.831 |

[Manifest và checksum](data/prepared/split_manifest.json) lưu thông tin phân tập. [Notebook](report.ipynb) trình bày EDA, tiền xử lý, đặc trưng và phân tích lỗi. Các đối chứng bổ sung dùng [UIT-ViSFD](https://huggingface.co/datasets/visolex/ViSFD) cho Train hoặc đánh giá độc lập trên [Shopee VI](https://www.kaggle.com/datasets/dduongdev/shopee-vietnamese-product-reviews-sentiment) và [Amazon Reviews Multi EN](https://www.amazon.science/publications/the-multilingual-amazon-reviews-corpus).

Dùng **Macro-F1** để chọn cấu hình trên Validation, với mỗi lớp có trọng số ngang nhau trong chỉ số. Benchmark chính học lại cấu hình đã chọn trên Train + Validation rồi chấm Test. Thực nghiệm bổ sung ghi riêng kết quả và sử dụng tập Train của từng kịch bản. Accuracy, Weighted-F1 và MAE của rating có trong các CSV. Ngưỡng mục tiêu là 70% Macro-F1.

## Kết quả trên bộ gốc

Cấu hình benchmark đạt **67,74% Macro-F1 Test cho sentiment** và **50,44% cho rating**. Cả hai tác vụ còn dưới mục tiêu 70%.

| Tác vụ | Cấu hình benchmark và đối chứng dữ liệu | Macro-F1 Test | Accuracy | MAE |
| --- | --- | --- | --- | --- |
| sentiment | Điểm LR + SVM ngoài fold + LR (C=0.1) | 67.74% | 74.07% | — |
| sentiment | Baseline lớp đa số | 24.86% | 59.45% | — |
| rating | Điểm LR + SVM ngoài fold + LR (C=0.1) | 50.44% | 57.86% | 0.563 |
| rating | Baseline lớp đa số | 12.06% | 43.16% | 1.381 |
| sentiment | TF-IDF từ/ký tự, chuẩn hóa nhẹ + LR C=0.5 (fixed) | 66.66% | 74.18% | — |
| rating | TF-IDF từ/ký tự, chuẩn hóa nhẹ + LR C=0.5 (purged) | 48.62% | 57.08% | 0.606 |

Nguồn số liệu cho bảng trên gồm [benchmark chính](reports/notebook/test_scores.csv) và [đối chứng dữ liệu](reports/notebook/followup_classical_test.csv). Xem thêm kết quả rating theo mô hình bên dưới.

| Rating bổ sung | Macro-F1 Test | Accuracy | MAE | Số lượt |
| --- | --- | --- | --- | --- |
| TF-IDF + LR cặp sao | 47.75% | 58.64% | 0.605 | 1 seed |
| TF-IDF từ + ký tự, LR C=0.5, toàn bộ Train | 48.06% | 56.87% | 0.620 | 1 seed |
| Tuyến tính + TF-IDF + chọn 6144 đặc trưng | 47.95% | 57.82% | 0.605 | 1 seed |
| MLP + TF-IDF + chọn 6144 đặc trưng | 48.87% | 57.34% | 0.590 | 3 seed |
| MLP + Word2Vec gộp | 46.88% | 56.76% | 0.625 | 1 seed |
| TextCNN + chuỗi Word2Vec đóng băng | 48.96% | 58.11% | 0.603 | 2 seed |
| BiGRU + chuỗi Word2Vec đóng băng | 48.70% | 57.45% | 0.607 | 2 seed |
| Transformer + chuỗi Word2Vec đóng băng | 46.67% | 55.88% | 0.647 | 2 seed |

## Tất cả cấu hình có kết quả Validation

Điểm trong các bảng là Macro-F1. Dấu — chỉ tác vụ chưa chạy ở cấu hình đó. Các bảng chi tiết liệt kê cả đối chứng và các lượt lặp seed. Với hồi quy logistic thứ bậc hoặc theo cặp, tham số trong bảng là cấu hình đã ghi điểm sau bước chọn nội bộ trên Validation.

<details>
<summary>Benchmark chính · sentiment và rating</summary>

| Đặc trưng | Mô hình | Sentiment | Rating |
| --- | --- | --- | --- |
| BoW | LR | 63.72% | 44.42% |
| BoW | SVM | 60.80% | 40.10% |
| TF-IDF | LR | 67.30% | 47.72% |
| TF-IDF | SVM | 64.55% | 43.77% |
| Word2Vec | Gaussian NB | 49.25% | 32.24% |
| Word2Vec | LR | 63.90% | 44.98% |
| Word2Vec | Random Forest | 57.41% | 37.82% |
| Word2Vec | LightGBM | 65.46% | 46.17% |
| TF-IDF từ + ký tự | LR | 67.58% | 48.66% |
| TF-IDF từ + ký tự | LR (C=4) | 66.84% | 46.55% |
| TF-IDF từ + ký tự | SVM (C=0.25) | 66.32% | 46.36% |
| TF-IDF từ + ký tự | KNN | 55.21% | 38.34% |
| TF-IDF từ + ký tự | SVM tỷ số lớp | 68.48% | 47.04% |
| TF-IDF + Word2Vec | LR (C=0.5) | 67.88% | 48.18% |
| TF-IDF + Word2Vec | LR thứ bậc | — | 49.25% |
| Điểm LR ngoài fold | LR | 68.34% | 50.18% |
| Điểm LR + SVM ngoài fold | LR (C=0.1) | 68.87% | 51.18% |
| Điểm LR + SVM ngoài fold | LR | 68.80% | 50.93% |

[CSV đầy đủ](reports/notebook/validation_scores.csv)

</details>

<details>
<summary>Tiền xử lý, lọc gần trùng và thêm UIT-ViSFD · sentiment và rating</summary>

| Train | Đặc trưng | Mô hình | Sentiment | Rating |
| --- | --- | --- | --- | --- |
| fixed | TF-IDF từ/ký tự, chuẩn hóa nhẹ | LR C=0.5 | 68.66% | 49.21% |
| fixed | TF-IDF từ/ký tự, chuẩn hóa nhẹ | SVM tỷ số lớp | 67.42% | 46.28% |
| fixed | TF-IDF từ/ký tự, tách từ | LR C=0.5 | 68.09% | 48.67% |
| fixed | TF-IDF từ/ký tự, tách từ | SVM tỷ số lớp | 68.14% | 46.72% |
| purged | TF-IDF từ/ký tự, chuẩn hóa nhẹ | LR C=0.5 | 68.62% | 49.23% |
| purged | TF-IDF từ/ký tự, chuẩn hóa nhẹ | SVM tỷ số lớp | 67.49% | 46.36% |
| purged+ViSFD | TF-IDF từ/ký tự, chuẩn hóa nhẹ | LR C=0.5 | 68.16% | 48.89% |
| purged+ViSFD | TF-IDF từ/ký tự, chuẩn hóa nhẹ | SVM tỷ số lớp | 67.12% | 47.13% |

[CSV đầy đủ](reports/notebook/followup_classical_validation.csv)

</details>

<details>
<summary>Tên sản phẩm TGDD · rating</summary>

| Đặc trưng | Mô hình | Rating |
| --- | --- | --- |
| TF-IDF đối chứng cho tên sản phẩm | LR C=0,55 · p=0,9 | 48.07% |
| TF-IDF + tên sản phẩm TGDD | LR C=0,55 · p=0,9 | 49.65% |

[CSV đầy đủ](reports/notebook/rating_classical_validation.csv)

</details>

<details>
<summary>Logistic Regression theo cặp · rating</summary>

Lưới hiệu chỉnh gồm hệ số ghép cặp 0, 0,15, 0,4, 1 và 4, hệ số prior 0, 0,25 và 0,5, cùng hai cách dùng trọng số độ tin cậy.

| Đặc trưng | Mô hình | Hệ số ghép cặp | Hệ số hiệu chỉnh prior | Rating |
| --- | --- | --- | --- | --- |
| TF-IDF | LR đa lớp | 0 | 0.5 | 47.77% |
| TF-IDF | LR cặp sao | 0.15 | 0.5 | 48.36% |

[CSV đầy đủ](reports/notebook/rating_pair_classical_validation.csv)

</details>

<details>
<summary>Đặc trưng và giảm mẫu 5 sao · rating</summary>

| Giai đoạn | Đặc trưng | Mô hình | C | Trọng số p | Mẫu 5 sao | Seed | Rating |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Đặc trưng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 5701 | 42 | 49.21% |
| Đặc trưng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 5701 | 42 | 47.95% |
| Đặc trưng | TF-IDF từ + ký tự | Linear SVM | 0.25 | 1 | 5701 | 42 | 46.40% |
| Đặc trưng | TF-IDF từ | LR | 0.5 | 1 | 5701 | 42 | 49.18% |
| Đặc trưng | TF-IDF từ | LR | 0.5 | 0.6 | 5701 | 42 | 47.17% |
| Đặc trưng | TF-IDF từ | Linear SVM | 0.25 | 1 | 5701 | 42 | 45.90% |
| Đặc trưng | TF-IDF ký tự trong từ | LR | 0.5 | 1 | 5701 | 42 | 47.40% |
| Đặc trưng | TF-IDF ký tự trong từ | LR | 0.5 | 0.6 | 5701 | 42 | 47.27% |
| Đặc trưng | TF-IDF ký tự trong từ | Linear SVM | 0.25 | 1 | 5701 | 42 | 45.62% |
| Đặc trưng | TF-IDF từ + ký tự trong từ | LR | 0.5 | 1 | 5701 | 42 | 48.63% |
| Đặc trưng | TF-IDF từ + ký tự trong từ | LR | 0.5 | 0.6 | 5701 | 42 | 48.00% |
| Đặc trưng | TF-IDF từ + ký tự trong từ | Linear SVM | 0.25 | 1 | 5701 | 42 | 46.69% |
| Đặc trưng | TF-IDF từ + ký tự + cặp từ cách một token/phủ định | LR | 0.5 | 1 | 5701 | 42 | 48.95% |
| Đặc trưng | TF-IDF từ + ký tự + cặp từ cách một token/phủ định | LR | 0.5 | 0.6 | 5701 | 42 | 46.93% |
| Đặc trưng | TF-IDF từ + ký tự + cặp từ cách một token/phủ định | Linear SVM | 0.25 | 1 | 5701 | 42 | 46.02% |
| Đặc trưng | TF-IDF từ + ký tự + vế cuối/cấu trúc câu | LR | 0.5 | 1 | 5701 | 42 | 48.29% |
| Đặc trưng | TF-IDF từ + ký tự + vế cuối/cấu trúc câu | LR | 0.5 | 0.6 | 5701 | 42 | 47.94% |
| Đặc trưng | TF-IDF từ + ký tự + vế cuối/cấu trúc câu | Linear SVM | 0.25 | 1 | 5701 | 42 | 46.73% |
| Đặc trưng | TF-IDF từ + ký tự + FastText | LR | 0.5 | 1 | 5701 | 42 | 48.56% |
| Đặc trưng | TF-IDF từ + ký tự + FastText | LR | 0.5 | 0.6 | 5701 | 42 | 48.31% |
| Đặc trưng | TF-IDF từ + ký tự + FastText | Linear SVM | 0.25 | 1 | 5701 | 42 | 46.98% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 5701 | 42 | 44.03% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 5701 | 42 | 47.95% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 5701 | 42 | 49.21% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 4000 | 42 | 45.51% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 4000 | 42 | 48.48% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 4000 | 42 | 49.34% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 4000 | 137 | 45.37% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 4000 | 137 | 48.46% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 4000 | 137 | 46.81% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 4000 | 314 | 45.51% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 4000 | 314 | 47.96% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 4000 | 314 | 49.58% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 3000 | 42 | 46.48% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 3000 | 42 | 48.62% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 3000 | 42 | 49.45% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 3000 | 137 | 46.82% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 3000 | 137 | 48.69% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 3000 | 137 | 49.34% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 3000 | 314 | 45.88% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 3000 | 314 | 48.71% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 3000 | 314 | 46.96% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 2100 | 42 | 46.28% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 2100 | 42 | 47.90% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 2100 | 42 | 48.73% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 2100 | 137 | 46.66% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 2100 | 137 | 48.46% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 2100 | 137 | 49.18% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0 | 2100 | 314 | 46.63% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 0.6 | 2100 | 314 | 48.50% |
| Cân bằng | TF-IDF từ + ký tự | LR | 0.5 | 1 | 2100 | 314 | 49.56% |

[CSV đầy đủ](reports/notebook/rating_features_validation.csv)

</details>

<details>
<summary>Mạng fully connected · rating</summary>

| Đặc trưng | Lớp ẩn | Trọng số p | Learning rate | Seed | Epoch | Rating |
| --- | --- | --- | --- | --- | --- | --- |
| Word2Vec | 0 | 0.6 | 0.001 | 42 | 8 | 46.68% |
| Word2Vec | 0 | 1 | 0.001 | 42 | 19 | 46.68% |
| Word2Vec | 128 | 0.6 | 0.001 | 42 | 5 | 47.56% |
| Word2Vec | 128 | 1 | 0.001 | 42 | 7 | 47.30% |
| Word2Vec | 256-64 | 0.6 | 0.001 | 42 | 8 | 47.95% |
| Word2Vec | 256-64 | 1 | 0.001 | 42 | 6 | 47.82% |
| TF-IDF + chọn 6144 đặc trưng | 0 | 0.6 | 0.001 | 42 | 4 | 48.77% |
| TF-IDF + chọn 6144 đặc trưng | 0 | 1 | 0.001 | 42 | 5 | 48.65% |
| TF-IDF + chọn 6144 đặc trưng | 128 | 0.6 | 0.001 | 42 | 1 | 48.21% |
| TF-IDF + chọn 6144 đặc trưng | 128 | 1 | 0.001 | 42 | 1 | 49.33% |
| TF-IDF + chọn 6144 đặc trưng | 256-64 | 0.6 | 0.001 | 42 | 1 | 50.11% |
| TF-IDF + chọn 6144 đặc trưng | 256-64 | 1 | 0.001 | 42 | 1 | 48.87% |
| TF-IDF + chọn 6144 đặc trưng | 256-64 | 0.6 | 0.001 | 137 | 1 | 48.35% |
| TF-IDF + chọn 6144 đặc trưng | 256-64 | 0.6 | 0.001 | 314 | 1 | 48.99% |

[CSV đầy đủ](reports/notebook/rating_fully_connected_validation.csv)

</details>

<details>
<summary>Mạng đọc chuỗi · rating</summary>

| Mạng | Embedding | Trọng số thứ bậc | Seed | Epoch | Rating |
| --- | --- | --- | --- | --- | --- |
| MLP | Word2Vec gộp | 0 | 42 | 4 | 46.58% |
| TextCNN | Ngẫu nhiên | 0 | 42 | 7 | 48.06% |
| TextCNN | Word2Vec đóng băng | 0 | 42 | 6 | 49.87% |
| TextCNN | Word2Vec tinh chỉnh | 0 | 42 | 6 | 49.71% |
| TextCNN | Word2Vec tinh chỉnh | 0.3 | 42 | 6 | 49.65% |
| TextCNN | Word2Vec đóng băng | 0 | 137 | 7 | 49.51% |
| BiGRU | Ngẫu nhiên | 0 | 42 | 4 | 48.19% |
| BiGRU | Word2Vec đóng băng | 0 | 42 | 6 | 49.22% |
| BiGRU | Word2Vec tinh chỉnh | 0 | 42 | 5 | 49.17% |
| BiGRU | Word2Vec tinh chỉnh | 0.3 | 42 | 5 | 49.18% |
| BiGRU | Word2Vec đóng băng | 0 | 137 | 16 | 50.45% |
| Transformer | Ngẫu nhiên | 0 | 42 | 9 | 46.94% |
| Transformer | Word2Vec đóng băng | 0 | 42 | 8 | 48.34% |
| Transformer | Word2Vec tinh chỉnh | 0 | 42 | 2 | 47.43% |
| Transformer | Word2Vec tinh chỉnh | 0.3 | 42 | 2 | 47.30% |
| Transformer | Word2Vec đóng băng | 0 | 137 | 3 | 47.67% |

[CSV đầy đủ](reports/notebook/rating_sequence_validation.csv)

</details>

<details>
<summary>Đổi dữ liệu, đối chứng TF-IDF · rating</summary>

| Bộ dữ liệu và đầu vào | Mô hình | C | Rating |
| --- | --- | --- | --- |
| Shopee VI · nội dung | Majority | — | 10.75% |
| Shopee VI · nội dung | LR | 0.5 | 43.28% |
| Shopee VI · nội dung | LR | 2 | 43.35% |
| Shopee VI · nội dung | Linear SVM | 0.25 | 42.29% |
| Amazon EN · 6.706 Train · nội dung | Majority | — | 6.67% |
| Amazon EN · 6.706 Train · nội dung | LR | 0.5 | 49.02% |
| Amazon EN · 6.706 Train · nội dung | LR | 2 | 48.64% |
| Amazon EN · 6.706 Train · nội dung | Linear SVM | 0.25 | 47.47% |
| Amazon EN · 30.000 Train · nội dung | Majority | — | 6.67% |
| Amazon EN · 30.000 Train · nội dung | LR | 0.5 | 51.85% |
| Amazon EN · 30.000 Train · nội dung | LR | 2 | 51.30% |
| Amazon EN · 30.000 Train · nội dung | Linear SVM | 0.25 | 50.36% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung | Majority | — | 6.67% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung | LR | 0.5 | 58.85% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung | LR | 2 | 58.12% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung | Linear SVM | 0.25 | 57.19% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | Majority | — | 6.67% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | LR | 0.5 | 53.74% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | LR | 2 | 52.83% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | Linear SVM | 0.25 | 52.22% |

[CSV đầy đủ](reports/notebook/rating_datasets_validation.csv)

</details>

<details>
<summary>Đổi dữ liệu với Word2Vec · rating</summary>

| Bộ dữ liệu và đầu vào | Đặc trưng | Mô hình | C | Rating |
| --- | --- | --- | --- | --- |
| Shopee VI · nội dung | Word2Vec | LR | 0.5 | 41.18% |
| Shopee VI · nội dung | Word2Vec | LR | 2 | 41.37% |
| Shopee VI · nội dung | Word2Vec | Linear SVM | 0.25 | 41.98% |
| Shopee VI · nội dung | TF-IDF + Word2Vec | LR | 0.5 | 42.86% |
| Shopee VI · nội dung | TF-IDF + Word2Vec | LR | 2 | 43.40% |
| Shopee VI · nội dung | TF-IDF + Word2Vec | Linear SVM | 0.25 | 42.32% |
| Amazon EN · 6.706 Train · nội dung | Word2Vec | LR | 0.5 | 43.46% |
| Amazon EN · 6.706 Train · nội dung | Word2Vec | LR | 2 | 43.19% |
| Amazon EN · 6.706 Train · nội dung | Word2Vec | Linear SVM | 0.25 | 42.14% |
| Amazon EN · 6.706 Train · nội dung | TF-IDF + Word2Vec | LR | 0.5 | 49.02% |
| Amazon EN · 6.706 Train · nội dung | TF-IDF + Word2Vec | LR | 2 | 48.50% |
| Amazon EN · 6.706 Train · nội dung | TF-IDF + Word2Vec | Linear SVM | 0.25 | 47.44% |
| Amazon EN · 30.000 Train · nội dung | Word2Vec | LR | 0.5 | 46.89% |
| Amazon EN · 30.000 Train · nội dung | Word2Vec | LR | 2 | 47.03% |
| Amazon EN · 30.000 Train · nội dung | Word2Vec | Linear SVM | 0.25 | 45.46% |
| Amazon EN · 30.000 Train · nội dung | TF-IDF + Word2Vec | LR | 0.5 | 48.61% |
| Amazon EN · 30.000 Train · nội dung | TF-IDF + Word2Vec | LR | 2 | 51.51% |
| Amazon EN · 30.000 Train · nội dung | TF-IDF + Word2Vec | Linear SVM | 0.25 | 50.43% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | Word2Vec | LR | 0.5 | 50.73% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | Word2Vec | LR | 2 | 50.62% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | Word2Vec | Linear SVM | 0.25 | 48.24% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | TF-IDF + Word2Vec | LR | 0.5 | 53.68% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | TF-IDF + Word2Vec | LR | 2 | 53.09% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | TF-IDF + Word2Vec | Linear SVM | 0.25 | 52.45% |

[CSV đầy đủ](reports/notebook/rating_datasets_word2vec_validation.csv)

</details>

## Kết quả rating trên các bộ khác

Các tập Test bên dưới có nguồn và phân bố nhãn riêng. Amazon dùng cả tiêu đề gốc và một đối chứng đã che cụm ghi trực tiếp số sao để đo tác động của tiêu đề.

| Bộ dữ liệu và đầu vào | Đặc trưng | Mô hình | Mẫu Test | Macro-F1 Test |
| --- | --- | --- | --- | --- |
| Shopee VI · nội dung | TF-IDF | LR | 1,437 | 44.58% |
| Amazon EN · 6.706 Train · nội dung | TF-IDF | LR | 5,000 | 48.71% |
| Amazon EN · 30.000 Train · nội dung | TF-IDF | LR | 5,000 | 51.17% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung | TF-IDF | LR | 5,000 | 59.04% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | TF-IDF | LR | 5,000 | 53.41% |
| Shopee VI · nội dung | Word2Vec | Linear SVM | 1,437 | 41.15% |
| Shopee VI · nội dung | TF-IDF + Word2Vec | LR | 1,437 | 44.67% |
| Amazon EN · 6.706 Train · nội dung | Word2Vec | LR | 5,000 | 42.43% |
| Amazon EN · 6.706 Train · nội dung | TF-IDF + Word2Vec | LR | 5,000 | 48.67% |
| Amazon EN · 30.000 Train · nội dung | Word2Vec | LR | 5,000 | 46.31% |
| Amazon EN · 30.000 Train · nội dung | TF-IDF + Word2Vec | LR | 5,000 | 50.48% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | Word2Vec | LR | 5,000 | 49.12% |
| Amazon EN · 30.000 Train · tiêu đề + nội dung đã che sao | TF-IDF + Word2Vec | LR | 5,000 | 53.90% |

[CSV TF-IDF](reports/notebook/rating_datasets_test.csv) · [CSV Word2Vec](reports/notebook/rating_datasets_word2vec_test.csv) · [Phân bố nhãn](reports/notebook/rating_datasets_audit.json)

## Chạy lại và mở demo

Dùng Python 3.10, chạy từ thư mục gốc của dự án.

```bash
python -m pip install -r requirements.txt
python -m src.demo_models
streamlit run app.py
```

App có ba tab Dự đoán, So sánh Validation và Kết quả Test. Tối đa năm cấu hình demo được chọn theo trung bình Macro-F1 Validation của hai tác vụ. Exporter huấn luyện lại trên Train + Validation và lưu artifact cục bộ trong `models/demo/`. Weight và cache trong `models/` được Git bỏ qua. Mở [report.ipynb](report.ipynb) bằng Jupyter hoặc VS Code với thư mục làm việc là gốc dự án.

```bash
python -m src.data_loader
python train_ml.py
python evaluate_all.py
python -m src.review_experiments
python -m src.review_experiments --test-selected
python -m src.rating_classical
python -m src.rating_pair_classical
python -m src.rating_features
python -m src.rating_datasets
python -m src.rating_dataset_word2vec
```

Cài PyTorch để chạy hai lượt Deep Learning bổ sung. Có thể dùng CPU hoặc CUDA. Chạy đối chứng gần trùng trước nếu muốn báo thêm điểm trên phần Test không giao nhóm.

```bash
python -m pip install -r requirements-experiments.txt
python -m src.rating_fully_connected
python -m src.rating_sequence
```

Sau khi xuất mô hình demo, chạy kiểm thử với `python -m unittest discover -s tests -v`. Thư mục `docs/` chứa slide tham khảo cục bộ và được Git bỏ qua.
