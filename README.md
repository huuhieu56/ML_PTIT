# Phân tích cảm xúc tiếng Anh

Ba notebook dùng [Sp1786/multiclass-sentiment-analysis-dataset](https://huggingface.co/datasets/Sp1786/multiclass-sentiment-analysis-dataset/tree/a7ede749d4b3e7ef516603cad80bd6b39b0a1fca). Đầu vào là văn bản. Mô hình dự đoán trực tiếp một trong ba nhãn gốc.

## Chạy Streamlit trên máy mới

Nhánh `dev` có sẵn [trọng số đã học](models/sp1786/) và [kết quả test](out/sp1786/). Có thể thử dự đoán ngay sau khi cài thư viện, không cần chạy notebook.

```bash
git clone --depth 1 --branch dev https://github.com/huuhieu56/ML_PTIT.git
cd ML_PTIT
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Dùng Python 3.12. Trên Windows PowerShell, kích hoạt môi trường bằng `.\.venv\Scripts\Activate.ps1`.

- **Thử bình luận mới** mặc định chạy Linear SVM và TextCNN trên CPU. Nhập thử `I love this update! 😍` rồi nhấn **Dự đoán**.
- **Qwen3** cần GPU NVIDIA và PyTorch có CUDA. Repo chứa adapter LoRA, lớp phân loại và tokenizer. Lần dự đoán đầu tiên tự tải khoảng 3,55 GB trọng số nền từ Hugging Face. Mô hình chạy trên máy, không gọi API LLM.
- **Kết quả test** hiển thị điểm, ma trận nhầm lẫn và các câu sai của cả ba mô hình. Chọn dòng 2 để đối chiếu cùng câu ví dụ trong notebook.

## Dữ liệu

| Mã | Nhãn | Cảm xúc | Train | Validation | Test |
|---:|---|---|---:|---:|---:|
| 0 | negative | Tiêu cực | 9.098 | 1.516 | 1.546 |
| 1 | neutral | Trung tính | 11.634 | 1.926 | 1.929 |
| 2 | positive | Tích cực | 10.422 | 1.756 | 1.730 |
| | | **Tổng** | **31.154** | **5.198** | **5.205** |

## Kết quả

| Notebook | Mô hình | Nơi huấn luyện | Macro F1 validation | Macro F1 test | Accuracy test |
|---|---|---|---:|---:|---:|
| [ML](ML.ipynb) | Linear SVM, TF-IDF và VADER | CPU, `ai_env` | 70,93% | [71,57%](out/sp1786/ml/scores.json) | 71,39% |
| [DL](DL.ipynb) | TextCNN và GloVe Twitter | GTX 1650 4 GB, `ai_env` | 71,50% | [70,83%](out/sp1786/dl/scores.json) | 70,74% |
| [LLM](LLM.ipynb) | Qwen3-4B-Instruct-2507 và QLoRA 4-bit | Colab Tesla T4 | 77,25% | [76,91%](out/sp1786/llm/scores.json) | 76,46% |

Macro F1 là trung bình F1 của cả ba lớp. Cả ba mô hình đều khó nhận diện câu trung tính nhất.

| F1 trên test | Tiêu cực | Trung tính | Tích cực | Câu sai |
|---|---:|---:|---:|---:|
| Linear SVM | 72,74% | 64,54% | 77,43% | 1.489 |
| TextCNN | 70,26% | 64,89% | 77,34% | 1.523 |
| Qwen3 | 77,70% | 71,89% | 81,14% | 1.225 |

## Cách chọn mô hình

**ML.** [NRC Canada](https://aclanthology.org/S13-2053/) kết hợp n-gram với từ điển cảm xúc. Trên Sp1786, thêm bốn điểm [VADER](https://github.com/cjhutto/vaderSentiment) vào TF-IDF từ và ký tự giúp cùng một SVM tăng từ 70,10% lên 70,93% Macro F1 validation. [Bảng so sánh](out/sp1786/ml/validation.csv) ghi kết quả của SVM, Logistic Regression và Random Forest. Chỉ mô hình đứng đầu được lưu.

**DL.** [TextCNN](https://aclanthology.org/D14-1181/) dùng vector [GloVe Twitter](https://nlp.stanford.edu/projects/glove/) 100 chiều, nhận diện cụm 3, 4 và 5 token rồi lấy giá trị lớn nhất của từng bộ lọc. Theo cách [Stanford xử lý tweet](https://nlp.stanford.edu/projects/glove/preprocess-twitter.rb), `!!!` được biểu diễn bằng `! <repeat>`. Emoji được đổi thành từ tiếng Anh. Trên validation, TextCNN đạt 71,50%, so với 70,72% của MLP dùng TF-IDF và 67,59% của Word2Vec với MLP.

**LLM.** Unsloth tải [Qwen3 Dynamic 4-bit](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit) theo phiên bản cố định. QLoRA tinh chỉnh attention của bốn khối cuối. Lớp phân loại trả về ba điểm cảm xúc. Xem [giấy phép Qwen](data/Qwen3-LICENSE.txt).

[TextCNN](out/sp1786/dl/validation.csv) và [Qwen](out/sp1786/llm/validation.csv) chạy tối đa 8 epoch, dừng khi Macro F1 validation không tăng trong 2 epoch liên tiếp. Cả hai dừng ở epoch 6 và khôi phục trọng số epoch 4. Chỉ số train được ghi trong lúc học, validation được đo cuối mỗi epoch.

## Chuẩn bị dữ liệu

Giữ cách chia của ba file CSV gốc. Chuẩn hóa Unicode, dấu nháy và khoảng trắng. Giữ dấu câu, từ phủ định và emoji. Dùng nội dung viết thường để dò trùng vì ID có thể lặp.

- Test bỏ 1 câu trống trong 5.206 dòng.
- Validation bỏ 7 câu trùng với test.
- Train bỏ 78 câu trùng với validation hoặc test.

Trong 31.154 câu train, 286 câu chứa emoji và 2.489 câu có chuỗi dấu chấm than hoặc dấu hỏi. Từ vựng, IDF và trọng số lớp chỉ được tính từ train. Đầu vào không chứa ID hoặc nhãn. Validation dùng để chọn mô hình và epoch. Điểm test được báo riêng trên cùng 5.205 câu.

## Chạy notebook

1. Mở ML hoặc DL bằng kernel `ai_env` đã có PyTorch, hoặc dùng [Google Colab](https://colab.research.google.com/). Riêng LLM yêu cầu Colab với Tesla T4.
2. Chọn **Run all**. Ô đầu cài thư viện. Dữ liệu được tải tự động từ Hugging Face. Lần đầu chạy DL sẽ tải khoảng 406 MB vector GloVe.
3. Theo dõi `row = 2` từ câu gốc tới dự đoán. Mỗi notebook lưu một ZIP cạnh notebook khi chạy cục bộ hoặc tải ZIP xuống khi chạy trên Colab.
4. Nếu chạy trên Colab, giải nén `ml_sp1786.zip`, `dl_sp1786.zip` hoặc `llm_sp1786.zip` vào thư mục chứa `app.py`.
