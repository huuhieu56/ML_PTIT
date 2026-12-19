# Dự đoán cảm xúc và số sao từ bình luận tiếng Anh

Mở một notebook và cuộn từ trên xuống để trình bày. Các bảng, biểu đồ và kết quả từng bước đã có sẵn. Mỗi notebook chạy độc lập.

| Notebook | Phương pháp | Nội dung chính |
|---|---|---|
| [ML.ipynb](ML.ipynb) | Logistic Regression | Từ đơn, bigram, trọng số TF-IDF và đóng góp của từng cụm vào điểm số sao |
| [DL.ipynb](DL.ipynb) | MLP | Ma trận thưa, tensor, hai tầng ẩn 128 và 64 nút, xác suất từng lớp |
| [LLM.ipynb](LLM.ipynb) | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Token, ID, đệm, cắt câu, vector qua 36 khối, QLoRA và so sánh ba phương pháp |

Đầu vào duy nhất là nội dung bình luận. Mỗi mô hình dự đoán cảm xúc và số sao từ 1 đến 5. Nhãn cảm xúc được quy đổi từ số sao gốc, với 1 hoặc 2 sao là tiêu cực và 3 đến 5 sao là tích cực. Theo quy ước này, một đánh giá 3 sao có lời chê vẫn mang nhãn tích cực.

## Cách chạy

**Khi thuyết trình**, chỉ cần mở tệp `.ipynb`. Cả ba notebook đã lưu sẵn kết quả cho dòng 164 của Yelp. Bình luận này khen đồ ăn ở đầu câu rồi phàn nàn ở cuối. Bảng cuối trong LLM đối chiếu cả ba dự đoán trên câu này.

**Run all sẽ huấn luyện trên Google Colab.** Mỗi notebook có một luồng từ bình luận gốc đến dự đoán. Các bảng đối chiếu cuối bài dùng kết quả của lần huấn luyện gốc.

1. Tải một notebook lên [Google Colab](https://colab.research.google.com/). Chọn GPU T4 cho LLM. ML và DL chạy được trên CPU của Colab.
2. Ở ô đầu, chọn `source = 'yelp'` hoặc `source = 'amazon'` và đặt `row` từ 0 đến 3561. Thử dòng 3530 trên Amazon để xem văn bản thay đổi sau khi làm sạch. Chạy tất cả các ô và chọn `reviews_colab.zip` khi được hỏi.
3. Tải tệp ZIP từ bảng **Files** trước khi kết thúc phiên. Với Yelp, ba notebook lần lượt tạo `ml_yelp.zip`, `dl_yelp.zip` và `qwen_yelp.zip`. Trọng số nằm trong `models/`, bảng kết quả mới nằm trong `runs/`. Các bảng gốc trong `out/` được giữ nguyên.

## Kết quả test

**Qwen 3B đạt 64,55% Macro F1 số sao trên Yelp**, cao hơn MLP 7,39 điểm phần trăm. Mỗi dòng dưới đây được chấm trên toàn bộ 3.562 câu test của nguồn tương ứng.

| Nguồn | Mô hình | Macro F1 cảm xúc | Macro F1 sao | Accuracy sao | MAE |
|---|---|---:|---:|---:|---:|
| Yelp | Logistic Regression | 87,99% | 56,25% | 56,34% | 0,541 |
| Yelp | MLP | 86,34% | 57,17% | 57,83% | 0,517 |
| Yelp | Qwen 3B | **90,13%** | **64,55%** | 64,57% | 0,387 |
| Amazon | Logistic Regression | 86,62% | 45,99% | 68,08% | 0,523 |
| Amazon | MLP | 84,68% | 45,43% | 66,34% | 0,538 |
| Amazon | Qwen 3B | **89,23%** | **53,14%** | 72,80% | 0,378 |

Trên Amazon, Qwen dự đoán đúng 1.622 trong 1.832 câu 5 sao nhưng chỉ đúng 31 trong 235 câu 2 sao. Macro F1 tính đều các lớp nên cho thấy hạn chế này rõ hơn Accuracy. MAE là độ lệch trung bình theo sao, càng nhỏ càng tốt.

Mỗi notebook tính điểm từ dự đoán của mô hình vừa huấn luyện. [Bảng điểm gốc](out/scores.csv) và [từng dự đoán gốc](out/predictions.csv) được giữ riêng để so sánh. Huấn luyện lại trên phần cứng khác có thể làm điểm thay đổi nhẹ. Trong [LLM.ipynb](LLM.ipynb), Qwen đạt 64,06% Macro F1 số sao trên 3.247 câu Yelp không khớp mẫu dò các cụm như “five stars”.

## Dữ liệu

| Bộ dữ liệu | Đầu vào | Nhãn số sao | Tỷ lệ 5 sao trong train |
|---|---|---|---:|
| [Amazon Cell Phones Reviews](https://www.kaggle.com/datasets/grikomsn/amazon-cell-phones-reviews) | Nội dung đánh giá điện thoại trong cột `body` | `rating` | 51,4% |
| [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) | Đánh giá cơ sở kinh doanh trong cột `text` | `label + 1` | 19,9% |

[Dữ liệu đầu vào](data/raw_reviews.csv.gz) chứa 67.986 dòng Amazon và mẫu 40.000 dòng train, 12.000 dòng test từ Yelp. Yelp được lấy mẫu ngẫu nhiên theo vị trí với seed 42. Hai cột `raw_text` và `label` giữ văn bản và nhãn gốc. Các cột `origin` và `row_id` xác định dòng nguồn. Sau khi bỏ trùng, `english` cho biết dòng nào được giữ qua bước lọc tiếng Anh. Hai cột `split` và `position` ghi lại tập và thứ tự của dòng.

Mỗi nguồn dùng 12.468 mẫu train, 2.894 validation và 3.562 test. [ML.ipynb](ML.ipynb) nhận diện tiếng Anh, chia phân tầng với seed 42 và lọc câu gần trùng. Yelp giữ ranh giới train và test gốc. DL và LLM dùng cột `english`, `split` và `position` để lấy cùng các dòng theo cùng thứ tự.

ML và DL dùng chung [30.000 đặc trưng TF-IDF cho từng nguồn](data/vocabulary.csv) đã chọn từ train. Cố định danh sách này để các cụm bằng tần suất ở ngưỡng cắt luôn được chọn giống nhau. Mỗi lần huấn luyện đều tính IDF trên train. MLP chọn epoch theo Macro F1 validation của từng bài toán.

**Built with Qwen**. Qwen cập nhật LoRA ở bốn khối cuối và lớp phân loại chung trong hai epoch. Cả hai đầu ra dùng epoch có Macro F1 số sao tốt nhất trên validation. Lần huấn luyện gốc chạy trực tiếp trên Google Colab T4, không gọi API LLM. Xem [lịch sử học](out/history.csv), [epoch đã chọn](out/selection.csv) và [dự đoán validation](out/validation.csv).

Khi chạy, ML và DL tính TF-IDF trên văn bản đã làm sạch. LLM tách token và tính vector của dòng được chọn bằng Qwen. [Tokenizer](data/qwen/tokenizer.json.gz) đi kèm [giấy phép](data/qwen/LICENSE.txt) và [thông báo nguồn](data/qwen/Notice.txt).

### Khi chỉ có bản Git

Nếu thiếu gói tải lên Colab, tạo lại từ thư mục dự án.

```bash
python -m zipfile -c reviews_colab.zip data out
```

## Demo trên máy cá nhân

Dùng Python 3.11 đến 3.13 và chạy hai lệnh sau từ thư mục dự án.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Demo hiển thị dự đoán test đã lưu của cả ba mô hình. Tab thử câu mới dùng ML và MLP trên CPU. Trọng số trong `models/amazon/` và `models/yelp/` được lưu riêng khỏi Git. Nếu cần bổ sung trọng số, giải nén hai tệp ZIP của ML và DL cho cùng nguồn vào thư mục dự án.
