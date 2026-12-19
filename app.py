"""Dự đoán số sao và xem kết quả đã lưu từ ba notebook Colab."""

import gc
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
NAMES = {"ml": "Logistic Regression", "dl": "Word2Vec + MLP", "llm": "Qwen3-4B"}
SENTIMENT = ["Tiêu cực", "Tích cực"]
CHECKPOINT = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace(r"\n", " ")
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_ml(path, modified):
    with np.load(path, allow_pickle=False) as saved:
        vectorizer = TfidfVectorizer(
            vocabulary=saved["vocabulary"].tolist(),
            token_pattern=saved["pattern"].item(),
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32,
        )
        vectorizer.idf_ = saved["idf"]
        return vectorizer, saved["weights"], saved["bias"]


@st.cache_resource
def load_dl(path, modified):
    import torch
    from torch import nn

    vocab = json.loads(path.with_name("vocab.json").read_text(encoding="utf-8"))
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.EmbeddingBag.from_pretrained(state["0.weight"], mode="mean", padding_idx=0),
        nn.Dropout(0.15),
        nn.Linear(100, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(64, 5),
    )
    net.load_state_dict(state)
    return vocab, net.eval()


@st.cache_resource(max_entries=1, show_spinner="Đang nạp Qwen3 và adapter 5 sao…")
def load_llm(path, modified):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    # Giải phóng các tham chiếu vòng của mô hình trước khi đổi bộ dữ liệu.
    gc.collect()
    torch.cuda.empty_cache()
    folder = path.parent
    spec = json.loads((folder / "review.json").read_text())
    if spec["checkpoint"] != CHECKPOINT:
        raise ValueError("Adapter không khớp với Qwen3-4B-Instruct-2507.")
    revision = spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config = AutoConfig.from_pretrained(CHECKPOINT, revision=revision, num_labels=5)
    weights = hf_hub_download(CHECKPOINT, "model.safetensors", revision=revision)
    # inputs_embeds nhận vector gốc trực tiếp. Bảng nhúng nội bộ chỉ giữ một hàng trống.
    config.vocab_size = 1
    config.pad_token_id = None
    config.use_cache = False
    # Giữ lớp 5 sao ở FP16 khi nạp checkpoint Dynamic 4-bit.
    config.quantization_config["llm_int8_skip_modules"].append("score")
    config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
    base = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT,
        config=config,
        revision=revision,
        dtype=torch.float16,
        device_map={"": 0},
        key_mapping={r"^model\.embed_tokens\.weight$": "external_embedding_table"},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, folder, is_trainable=False)
    return spec, tokenizer, model.eval(), weights


def predict(method, folder, text):
    if method == "ml":
        path = folder / "rating.npz"
        vec, weights, bias = load_ml(path, path.stat().st_mtime_ns)
        x = vec.transform([text])
        if x.nnz == 0:
            st.warning(
                "Logistic Regression không nhận ra từ nào. Dự đoán chỉ dựa trên hệ số chặn."
            )
        return softmax((x @ weights.T + bias)[0])

    import torch

    if method == "dl":
        path = folder / "word2vec_mlp.pt"
        vocab, net = load_dl(path, path.stat().st_mtime_ns)
        words = re.findall(vocab["pattern"], text.lower())
        ids = [vocab["ids"].get(word, 0) for word in words]
        if not any(ids):
            st.warning("Word2Vec không nhận ra từ nào. MLP nhận vector toàn số 0.")
        with torch.inference_mode():
            return net(torch.tensor([ids])).softmax(1)[0].numpy()

    path = folder / "adapter_model.safetensors"
    if not path.exists():
        raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU NVIDIA có CUDA để chạy Qwen3.")
    from safetensors import safe_open

    spec, tokenizer, model, weights = load_llm(path, path.stat().st_mtime_ns)
    prefix = tokenizer.encode(spec["prefix"], add_special_tokens=False)
    suffix = tokenizer.encode(spec["suffix"], add_special_tokens=False)
    room = spec["max_len"] - len(prefix) - len(suffix)
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) > room:
        half = room // 2
        tokens = tokens[:half] + tokens[-(room - half) :]
    ids = prefix + tokens + suffix
    with safe_open(weights, framework="pt", device=0) as f:
        vectors = f.get_slice("model.embed_tokens.weight")[ids].half().unsqueeze(0)
    mask = torch.tensor([ids], device="cuda:0").ne(tokenizer.pad_token_id)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        logits = model(inputs_embeds=vectors, attention_mask=mask).logits
    return logits[0].float().softmax(0).cpu().numpy()


@st.cache_data(show_spinner=False)
def load_results(path, modified):
    return pd.read_csv(path, keep_default_na=False)


def show_training(path):
    history = load_results(path, path.stat().st_mtime_ns).set_index("epoch")
    if "val_loss" not in history:  # Các gói cũ chỉ lưu Macro F1.
        return

    with st.expander("Quá trình huấn luyện Qwen3-4B"):
        best = history["macro_f1_rating"].idxmax()
        st.caption(
            f"Đã chạy {len(history)} epoch. Chọn epoch {best} với Macro F1 "
            f"validation cao nhất là {history.at[best, 'macro_f1_rating']:.2%}."
        )
        loss = history[["train_loss", "val_loss"]]
        accuracy = history[["train_accuracy", "val_accuracy"]] * 100
        loss.columns = accuracy.columns = ["Train", "Validation"]
        left, right = st.columns(2)
        colors = ["#216C93", "#B85B36"]
        left.line_chart(loss, x_label="Epoch", y_label="Loss", color=colors)
        right.line_chart(
            accuracy, x_label="Epoch", y_label="Accuracy (%)", color=colors
        )

        table = history.rename(columns={"macro_f1_rating": "val_macro_f1"})
        table.columns = table.columns.str.replace("_", " ").str.title()
        percentages = {
            "Train Accuracy": "{:.2%}",
            "Val Accuracy": "{:.2%}",
            "Val Macro F1": "{:.2%}",
        }
        st.table(table.style.format(percentages, precision=4))


def show_results(source):
    frames, rows = {}, []
    for method, name in NAMES.items():
        out = ROOT / "out" / source / method
        path = out / "predictions.csv.gz"
        if not path.exists() or not (out / "scores.json").exists():
            st.info(
                f"{name} chưa có kết quả. Giải nén {method}_{source}.zip vào thư mục dự án."
            )
            continue
        frame = load_results(path, path.stat().st_mtime_ns)
        keys = ["position", "row_id", "content", "rating"]
        if frames and not frame[keys].equals(next(iter(frames.values()))[keys]):
            st.error(f"{name} dùng tập test khác. Hãy kiểm tra lại gói kết quả.")
            continue
        frames[method] = frame
        score = json.loads((out / "scores.json").read_text())
        rows.append(
            {
                "Mô hình": name,
                "Macro F1 sao": score["macro_f1_rating"],
                "Macro F1 cảm xúc": score["macro_f1_sentiment"],
                "Accuracy sao": score["accuracy_rating"],
                "Accuracy cảm xúc": score["accuracy_sentiment"],
                "MAE": score["mae"],
            }
        )
    if not frames:
        return

    summary = pd.DataFrame(rows).set_index("Mô hình")
    st.caption(
        f"{len(next(iter(frames.values()))):,} bình luận test · MAE là độ lệch trung bình theo sao."
    )
    st.dataframe(summary.style.format("{:.2%}").format("{:.3f}", subset=["MAE"]))
    history = ROOT / "out" / source / "llm" / "validation.csv"
    if "llm" in frames and history.is_file():
        show_training(history)
    st.subheader("Phân tích lỗi")
    method = st.radio("Mô hình", list(frames), format_func=NAMES.get, horizontal=True)
    frame = frames[method]
    left, right = st.columns([3, 2])
    for col, field, labels, color in [
        (left, "rating", [1, 2, 3, 4, 5], "Blues"),
        (right, "sentiment", SENTIMENT, "Greens"),
    ]:
        matrix = confusion_matrix(frame[field], frame["pred_" + field])
        table = pd.DataFrame(matrix, index=labels, columns=labels)
        table.index.name = "Thực tế"
        col.caption("Số sao dự đoán" if field == "rating" else "Cảm xúc dự đoán")
        col.dataframe(table.style.background_gradient(cmap=color, axis=None))
    wrong = frame[frame.error > 0]
    st.caption(f"{len(wrong):,} câu sai số sao. Hàng là nhãn thật, cột là dự đoán.")
    st.dataframe(
        wrong[["position", "content", "rating", "pred_rating", "error"]].rename(
            columns={
                "position": "Dòng",
                "content": "Bình luận",
                "rating": "Thật",
                "pred_rating": "Đoán",
                "error": "Lệch",
            }
        ),
        hide_index=True,
        height=205,
    )
    st.subheader("Đối chiếu cùng một bình luận")
    pos = st.number_input("Dòng test", min_value=0, max_value=len(frame) - 1, value=164)
    row = frame.iloc[pos]
    st.text(row.content)
    st.caption(f"Thực tế {row.rating} sao · {SENTIMENT[row.sentiment]}")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Mô hình": NAMES[key],
                    "Số sao": df.at[pos, "pred_rating"],
                    "Cảm xúc": SENTIMENT[df.at[pos, "pred_sentiment"]],
                }
                for key, df in frames.items()
            ]
        ),
        hide_index=True,
    )


def show_demo(source):
    methods = st.multiselect(
        "Mô hình dự đoán", list(NAMES), default=["ml", "dl"], format_func=NAMES.get
    )
    if "llm" in methods:
        st.caption(
            "Qwen3 dùng GPU CUDA. Lần đầu ứng dụng tải khoảng 3,55 GB từ Hugging Face."
        )
    review = st.text_area(
        "Bình luận tiếng Anh", placeholder="Great camera, but the battery dies fast."
    )
    if not st.button("Dự đoán", type="primary"):
        return
    text = clean(review)
    if not text or not methods:
        st.warning("Chọn mô hình và nhập một bình luận tiếng Anh.")
        return

    rows = []
    for key in methods:
        try:
            proba = predict(key, ROOT / "models" / source / key, text)
            if not np.isfinite(proba).all():
                raise ValueError("Mô hình trả về xác suất không hợp lệ.")
            stars = int(proba.argmax()) + 1
            rows.append(
                {
                    "Mô hình": NAMES[key],
                    "Số sao": stars,
                    "Cảm xúc": SENTIMENT[int(stars >= 3)],
                    **{f"{i} ★": f"{p:.1%}" for i, p in enumerate(proba, 1)},
                }
            )
        except FileNotFoundError:
            st.warning(
                f"{NAMES[key]} thiếu trọng số. Giải nén {key}_{source}.zip cùng thư mục với app.py."
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.warning(f"{NAMES[key]} · {exc}")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Cảm xúc và số sao", layout="wide")
    st.title("Dự đoán số sao từ bình luận tiếng Anh")
    st.caption("1 và 2 sao là tiêu cực. Từ 3 đến 5 sao là tích cực.")
    source = st.radio(
        "Nguồn đánh giá", ["Yelp", "Amazon"], horizontal=True, on_change=load_llm.clear
    ).lower()
    test_tab, demo_tab = st.tabs(["Kết quả test", "Thử bình luận mới"])
    with test_tab:
        show_results(source)
    with demo_tab:
        show_demo(source)
