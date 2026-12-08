# Phân loại Cảm xúc Nhị phân từ Đánh giá Sản phẩm Tiếng Việt

Dự án xây dựng quy trình học máy có giám sát để phân loại cảm xúc nhị phân (**`negative`** / **`positive`**) từ bình luận đánh giá sản phẩm tiếng Việt (không dùng LLM), kèm báo cáo thực nghiệm trong notebook và ứng dụng web demo bằng Streamlit.

## 1. Dữ liệu và bài toán

- **Quy tắc gán nhãn**: Suy ra cố định từ số sao gốc (**1–2 sao → `negative`**, **3–5 sao → `positive`**).
- **Dữ liệu gốc** (`data/raw/`):
  - `tgdd_final.csv`: `product_name`, `stars`, `content`
  - `vietnamese_sentiment_analysis.csv`: `comment`, `label`, `split`

## 2. Quy trình thực hiện

1. **Khám phá & làm sạch dữ liệu (`src/data_loader.py`, `src/preprocess.py`, `src/data_audit.py`)**:
   - Chuẩn hóa văn bản (`Unicode NFC`, chữ thường, gộp khoảng trắng; giữ dấu tiếng Việt, số, dấu câu, emoji và từ phủ định).
   - Loại bỏ dòng thiếu nội dung/sai định dạng, nhóm xung đột cảm xúc và khử trùng lặp giữa hai nguồn.
2. **Chia tập & xử lý viết tắt (`src/splits.py`, `src/abbreviations.py`)**:
   - Chia tập phân tầng có tái lập (`SEED=42`): giữ VSA `test` gốc làm `test`, chia VSA `train` (80/20 thành `train`/`validation`) và TGDD (70/15/15 thành `train`/`validation`/`test`), lưu tại `data/prepared/split_manifest.json`.
   - Rà soát ứng viên từ viết tắt chỉ trên `train` và lưu từ điển đã duyệt tại `data/prepared/abbreviations.json`.
3. **Biểu diễn đặc trưng & chọn mô hình (`src/text_features.py`, `src/ml_models.py`)**:
   - Học bộ trích xuất đặc trưng chỉ trên `train`, lần lượt đối chiếu `BoW`, `TF-IDF` và `Word2Vec` với `LogisticRegression`, `LinearSVC`, `RandomForest` trên `validation` theo **macro-F1**.
   - Cấu hình được chọn: `TF-IDF` (`ngram_range=(1, 2)`, `min_df=2`, `smooth_idf=True`, `sublinear_tf=True`) kết hợp `LinearSVC(C=1.0)`.
4. **Đánh giá, phân tích lỗi & xuất mô hình (`src/evaluation.py`, `src/error_analysis.py`, `src/demo_models.py`)**:
   - Đánh giá một lần trên tập `test` (`3.589` mẫu): **Accuracy = 0.8576**, **Macro-F1 = 0.8080**.
   - Phân tích lỗi theo nguồn và số sao gốc (tỷ lệ nhầm tập trung ở nhóm 2–3 sao sát ngưỡng).
   - Xuất mô hình hoàn chỉnh tại `models/sentiment.joblib` để dùng cho demo Streamlit.

## 3. Cấu trúc chính

- `data/raw/`: Dữ liệu CSV gốc.
- `data/prepared/`: `split_manifest.json` và `abbreviations.json`.
- `src/`: Các mô-đun xử lý dữ liệu, trích xuất đặc trưng, huấn luyện, đánh giá, phân tích lỗi và nạp/xuất mô hình.
- `report.ipynb`: Notebook báo cáo toàn bộ quy trình từ EDA đến xuất mô hình.
- `app.py`: Ứng dụng demo dự đoán cảm xúc bằng Streamlit.
- `models/sentiment.joblib`: Artifact mô hình được tạo sau khi chạy `report.ipynb`.
- `requirements.txt`: Danh sách thư viện Python cần thiết.

## 4. Cài đặt môi trường

Yêu cầu **Python 3.10** (khuyến nghị dùng Conda):

```bash
conda create -n ml-ptit python=3.10 -y
conda activate ml-ptit
pip install -r requirements.txt
```

## 5. Hướng dẫn chạy Notebook

Chạy từ thư mục gốc của dự án sau khi kích hoạt môi trường `ml-ptit` (khuyến nghị đặt `PYTHONHASHSEED=42` để tái lập kết quả Word2Vec):

- **Cách 1 - Chạy trên IDE (VS Code / Cursor / Jupyter)**:
  1. Mở tệp `report.ipynb`.
  2. Chọn Python kernel thuộc môi trường `ml-ptit`.
  3. Nhấn **Run All** để chạy toàn bộ notebook và xuất `models/sentiment.joblib`.

- **Cách 2 - Chạy trực tiếp từ terminal**:
  ```bash
  PYTHONHASHSEED=42 python -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('report.ipynb', as_version=4); NotebookClient(nb).execute(); nbformat.write(nb, 'report.ipynb')"
  ```
  *(Nếu muốn mở giao diện Jupyter trên trình duyệt, cài thêm `pip install notebook` rồi chạy `PYTHONHASHSEED=42 jupyter notebook report.ipynb`.)*

## 6. Hướng dẫn chạy Demo Streamlit

Đảm bảo tệp `models/sentiment.joblib` đã được tạo (bằng cách chạy `report.ipynb`), sau đó khởi chạy từ thư mục gốc:

```bash
conda activate ml-ptit
streamlit run app.py
```

Mở đường dẫn hiển thị trên terminal (mặc định `http://localhost:8501`), nhập nội dung đánh giá sản phẩm và nhấn **Dự đoán**.
