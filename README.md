# Dự đoán số sao từ bình luận tiếng Anh

Mỗi mô hình học một bài toán 5 lớp. Từ số sao dự đoán, **1 và 2 sao là tiêu cực, 3 đến 5 sao là tích cực**. Đây là quy ước của bài, nên câu 3 sao có lời chê vẫn được tính là tích cực.

| Notebook | Đầu vào và mô hình | Phiên Google Colab |
|---|---|---|
| [ML.ipynb](ML.ipynb) | Từ đơn và bigram, TF-IDF, Logistic Regression | CPU |
| [DL.ipynb](DL.ipynb) | Word2Vec 100 chiều, trung bình vector từ, MLP có dropout | CPU |
| [LLM.ipynb](LLM.ipynb) | Qwen3-4B-Instruct-2507, Unsloth Dynamic 4-bit, QLoRA | Tesla T4 |

## Chạy lại trên Colab

1. Tải một notebook lên [Google Colab](https://colab.research.google.com/). Với Qwen, chọn **Runtime → Change runtime type → T4 GPU**. Nếu chưa được cấp T4, notebook dừng trước khi tải mô hình.
2. Trong mục **Chọn nguồn dữ liệu và dòng minh họa**, giữ `source = 'yelp'` hoặc đổi thành `'amazon'`. Chọn **Runtime → Run all**. Ô đầu tiên cài thư viện. Notebook tự tải [dữ liệu cố định](data/raw_reviews.csv.gz) từ GitHub. Qwen tự tải [trọng số 4-bit](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit) từ Hugging Face. Không cần khóa API hay tải lên gói dữ liệu.
3. Ô cuối tải ZIP chứa kết quả và trọng số. Nếu trình duyệt chặn tải xuống, lấy tệp trong **Files** của Colab trước khi ngắt phiên. Giải nén vào thư mục chứa `app.py`. Ví dụ với Yelp, dùng `ml_yelp.zip`, `dl_yelp.zip` và `llm_yelp.zip`. Gói mới thay kết quả của đúng mô hình và nguồn tương ứng.

Khi thuyết trình, mở các notebook đã lưu kết quả và theo dõi dòng `row = 164` của Yelp từ văn bản gốc đến dự đoán. Dòng này khen món ăn lúc đầu và phàn nàn ở cuối. Thử `row = 3530` trên Amazon để xem bước làm sạch văn bản.

## Theo dõi Qwen theo epoch

Qwen chạy tối đa 8 epoch. Sau mỗi epoch, notebook chấm toàn bộ tập validation. Nếu Macro F1 số sao không vượt mức tốt nhất trong 2 epoch liên tiếp, vòng lặp dừng. Notebook khôi phục LoRA và lớp phân loại của epoch tốt nhất trước khi chấm test.

Loss và accuracy của train dùng dự đoán của từng batch trước khi cập nhật trọng số. Validation dùng mô hình ở cuối epoch. Loss của cả hai tập là cross-entropy với cùng trọng số lớp tính từ train. Xem log từng epoch của [Yelp](out/yelp/llm/validation.csv) và [Amazon](out/amazon/llm/validation.csv).

Ví dụ trên Yelp, từ epoch 3 đến 5, train loss giảm từ 0,7314 xuống 0,6227 trong khi validation loss tăng từ 0,7505 lên 0,7861. Macro F1 validation cũng giảm từ 67,87% xuống 66,91%. Đây là dấu hiệu học quá khớp.

## Kết quả test

Mỗi dòng tính trên đủ 3.562 bình luận của một nguồn. Macro F1 cho các lớp trọng số bằng nhau. MAE đo độ lệch trung bình theo số sao, càng nhỏ càng tốt.

| Nguồn | Mô hình | Macro F1 sao | Macro F1 cảm xúc | Accuracy sao | MAE |
|---|---|---:|---:|---:|---:|
| Yelp | [Logistic Regression](out/yelp/ml/scores.json) | 56,13% | 85,52% | 56,26% | 0,542 |
| Yelp | [Word2Vec + MLP](out/yelp/dl/scores.json) | 55,76% | 84,95% | 55,95% | 0,555 |
| Yelp | [Qwen3-4B](out/yelp/llm/scores.json) | 66,62% | 90,33% | 66,59% | 0,357 |
| Amazon | [Logistic Regression](out/amazon/ml/scores.json) | 45,91% | 86,05% | 68,08% | 0,524 |
| Amazon | [Word2Vec + MLP](out/amazon/dl/scores.json) | 46,22% | 84,64% | 65,89% | 0,546 |
| Amazon | [Qwen3-4B](out/amazon/llm/scores.json) | 54,41% | 90,22% | 72,35% | 0,376 |

Trên Yelp, Qwen dừng sớm ở epoch 5 và chọn epoch 3 với Macro F1 số sao 67,87% trên validation. Lỗi phổ biến nhất trên test là đoán 4 sao cho bình luận 5 sao (256 câu).

Trên Amazon, Qwen dừng sớm ở epoch 5 và chọn epoch 3 với Macro F1 số sao 54,60% trên validation. Trên test, mô hình đoán đúng 1.607 trong 1.832 câu 5 sao và 64 trong 235 câu 2 sao. Accuracy đạt 72,35%, còn Macro F1 đạt 54,41%.

**Kiểm tra câu có nhắc số sao.** Chấm lại dự đoán Qwen trên các câu không khớp những cách viết như `five stars`, `4-star`, `3/5`, `2 out of 5` hoặc ký hiệu sao. Đây là phép dò gần đúng trên test, chỉ dùng để phân tích sau khi chốt mô hình. Yelp còn 3.240 câu, Macro F1 số sao là 65,78%. Amazon còn 3.456 câu, Macro F1 số sao là 53,06%.

## Thử bằng Streamlit

Dùng Python 3.11 đến 3.13 trong môi trường riêng. Trên Linux, chạy từ thư mục dự án.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

- **Kết quả test** đọc `out/<nguồn>/<mô hình>/`. Thư mục này có điểm tổng hợp, kết quả validation và dự đoán từng dòng. Bạn có thể xem hai ma trận nhầm lẫn, các lỗi và so sánh cùng một bình luận mà không nạp mô hình.
- Mở **Quá trình huấn luyện Qwen3-4B** dưới bảng điểm để xem đường loss, accuracy và các chỉ số từng epoch của nguồn đã chọn.
- **Thử bình luận mới** dùng `models/<nguồn>/<mô hình>/`. Chọn một hoặc nhiều mô hình rồi nhập văn bản tiếng Anh. Hai mô hình nhẹ chạy trên CPU. Chọn thêm Qwen3 khi có GPU NVIDIA hỗ trợ CUDA.
- Trọng số đã học nằm trong gói dự án đầy đủ và các tệp ZIP từ Colab. Nếu chỉ tải mã từ Git, cần giải nén các gói từ Colab để dự đoán câu mới.

Qwen tải khoảng 3,55 GB trọng số gốc ở lần suy luận đầu tiên, sau đó dùng bộ nhớ đệm Hugging Face. Streamlit nạp adapter LoRA, lớp phân loại và tokenizer đã lưu. Với bảng nhúng, ứng dụng chỉ đọc các hàng tương ứng với token của câu đang xét. Bình luận được xử lý tại nơi chạy ứng dụng, không gửi đến API LLM.

Ứng dụng đã được thử trên Tesla T4 với giới hạn bộ nhớ PyTorch bằng 24% VRAM. Khi chuyển từ Yelp sang Amazon rồi về Yelp, cả ba mô hình cho cùng số sao như notebook trong 33 lượt đối chiếu trên 22 bình luận khác nhau. Kết quả này chưa xác nhận khả năng chạy trên GTX 1650. Nếu thiếu VRAM, bỏ chọn Qwen3 để dùng hai mô hình nhẹ. Tab kết quả vẫn xem được trên CPU.

## Dữ liệu và huấn luyện

| Nguồn | Dữ liệu thô | Nhãn số sao | Tỷ lệ 5 sao trong train |
|---|---|---|---:|
| [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) | 40.000 câu train và 12.000 câu test lấy mẫu từ `text` | `label + 1` | 19,9% |
| [Amazon Cell Phones Reviews](https://www.kaggle.com/datasets/grikomsn/amazon-cell-phones-reviews) | 67.986 đánh giá điện thoại từ `body` | `rating` | 51,4% |

Mỗi nguồn dùng 12.468 câu train, 2.894 câu validation và 3.562 câu test. Các cột `english`, `split`, `position` lưu kết quả lọc tiếng Anh bằng py3langid, chia phân tầng với seed 42 và loại câu gần trùng bằng cosine trên trigram ở ngưỡng 0,90. Yelp giữ ranh giới train và test gốc. Xem [số lượng từng lớp và SHA-256 của mỗi tập](data/splits.csv).

Tất cả mô hình chỉ nhận nội dung bình luận. Từ vựng TF-IDF và Word2Vec được học trên train. Trọng số lớp là căn bậc hai của tỷ lệ giữa số mẫu trung bình và số mẫu của lớp. Dropout giúp hạn chế học quá khớp. [Thử nghiệm Word2Vec](out/word2vec_validation.csv) lưu riêng kết quả trên validation của 5 cấu hình với 3 seed.

Qwen giữ tối đa 224 token tính cả câu hỏi, lấy phần đầu và cuối nếu bình luận quá dài. Mô hình học LoRA hạng 16 ở bốn khối cuối và một lớp phân loại 5 sao. Việc chọn epoch cho MLP và Qwen dựa trên Macro F1 số sao ở validation. Điểm có thể dao động nhẹ khi chạy lại.

Trọng số gốc [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) và bản lượng tử hóa của Unsloth dùng [Apache License 2.0](data/Qwen3-LICENSE.txt). Phần tinh chỉnh của dự án dành cho phân loại số sao.
