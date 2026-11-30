# Product Review Sentiment & Rating

Bài tập Machine Learning: phân tích cảm xúc (tiêu cực, trung tính, tích cực) và dự đoán 1–5 sao từ đánh giá sản phẩm tiếng Việt.

## Cài đặt và chạy demo

Môi trường đã kiểm tra: **Python 3.10**.

```bash
conda create -n ml-ptit python=3.10 pip
conda activate ml-ptit
python -m pip install -r requirements.txt
python -m src.demo_models
streamlit run app.py
```

Mở `http://localhost:8501`. App có ba tab: **Dự đoán**, **So sánh Validation**, **Kết quả Test**; có thể tải bảng chỉ số CSV.

Lệnh exporter sử dụng kết quả Validation đã lưu trong `reports/notebook/validation_scores.csv`, kiểm tra lại điểm số, rồi học lại trên Train + Validation. Các artifact trong `models/` được tạo cục bộ và không đưa lên Git. Cần chạy exporter trước khi mở app hoặc chạy kiểm thử trên bản clone mới.

## Dữ liệu

Hai nguồn được lưu trong `data/raw/`:

- [Vietnamese Sentiment Analysis](https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis): 10.010 dòng.
- [Vietnamese Product Reviews](https://huggingface.co/datasets/Naut1507/Vietnamese-product-reviewss), tệp TGDD: 12.243 dòng.

Gộp dữ liệu, tách văn bản trùng nhưng khác nhãn vào `label_conflicts.csv`, lọc trùng rồi chia **70% Train / 15% Validation / 15% Test**. Phân tầng theo `source × rating`, `random_state=42`; không giữ phân tập cũ của nguồn.

| Tập | Số mẫu |
|---|---:|
| Train | 13.207 |
| Validation | 2.830 |
| Test | 2.831 |

Các CSV nằm trong `data/prepared/`; `split_manifest.json` lưu cấu hình, số mẫu bị lọc và checksum. Dữ liệu đã chuẩn bị được đưa lên Git để tái lập thực nghiệm.

```bash
python -m src.data_loader            # Đọc cache hợp lệ hoặc chuẩn bị dữ liệu
python -m src.data_loader --rebuild  # Tạo lại từ hai CSV gốc
```

Trình nạp chỉ tải nguồn khi thiếu CSV gốc. Sau khi đổi dữ liệu hoặc cách xử lý, chạy lại notebook trước khi xuất mô hình demo.

## Notebook và lựa chọn mô hình

`report.ipynb` trình bày EDA, tiền xử lý, BoW/TF-IDF, huấn luyện, đánh giá và kết luận. Có **7 thuật toán, 10 cấu hình mỗi tác vụ**; chọn cấu hình bằng Macro-F1 Validation trước khi đánh giá Test.

Mục 7 chọn 5 cấu hình demo theo **trung bình Macro-F1 Validation của hai tác vụ**:

1. TF-IDF + Logistic Regression — mặc định.
2. BoW + Naive Bayes.
3. TF-IDF + Soft Voting (LR + NB).
4. TF-IDF + LightGBM.
5. TF-IDF + Linear SVM.

Exporter tạo 10 pipeline (5 cấu hình × 2 tác vụ), gồm cả vectorizer và classifier, tại `models/demo/`. Linear SVM hiển thị decision scores; các cấu hình còn lại hiển thị class probabilities. Điểm Test không dùng để thay đổi danh sách đã chọn.

Để chạy lại báo cáo, mở `report.ipynb` bằng Jupyter/VS Code và chọn kernel `ml-ptit`, với thư mục làm việc là gốc dự án. Kết quả nằm trong `reports/notebook/`. Ô cuối xuất lại bộ mô hình cho app.

`docs/` là tài liệu môn học tham khảo cục bộ, được gitignore và không cần để chạy notebook hoặc demo.

## Các script thực nghiệm bổ sung

```bash
python train_ml.py
python evaluate_all.py
```

Hai script này chạy bộ **5 pipeline TF-IDF** riêng trong `src/ml_models.py`, gồm SVM đã calibration và Soft Voting LR + SVM + NB. Bộ này khác 5 cấu hình chọn từ notebook cho demo.

- `reports/benchmark_vi_*.csv`: kết quả Validation của thí nghiệm script.
- `reports/test_vi_*.csv`: Test của mô hình được chọn bằng Validation, sau khi refit Train + Validation.
- `reports/ml_results.json`, `reports/figures/`, `reports/vi_*_error_cases.json`: chỉ số, biểu đồ và mẫu lỗi của thí nghiệm script.

Các script tạo model cục bộ ở `models/`; app chỉ dùng bộ `models/demo/` do exporter tạo.

## Kiểm thử

Sau khi xuất mô hình demo:

```bash
python -m unittest discover -s tests -v
```

Kiểm tra chia tập, lọc trùng, khả năng tái lập, lựa chọn 5 cấu hình và dự đoán qua giao diện Streamlit với cả 5 cấu hình.
