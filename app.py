"""Phân loại cảm xúc của văn bản tiếng Anh."""

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
SENTIMENT = ["Tiêu cực", "Trung tính", "Tích cực"]
OUT = ROOT / "out" / "sp1786"
MODELS = ROOT / "models" / "sp1786"
NAMES = {"ml": "ML", "dl": "TextCNN", "llm": "Qwen3-4B"}
ML_HISTORY = OUT / "ml" / "validation.csv"
if ML_HISTORY.is_file():
    NAMES["ml"] = pd.read_csv(ML_HISTORY, nrows=1).iloc[0].get("model", "ML")
CHECKPOINT = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("`", "'").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_ml(path, modified):
    import skops.io as sio
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    with np.load(path.with_name("tfidf.npz"), allow_pickle=False) as data:
        words = TfidfVectorizer(
            vocabulary=data["vocabulary"].tolist(),
            token_pattern=data["pattern"].item(),
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32,
        )
        words.idf_ = data["idf"]
        chars = TfidfVectorizer(
            vocabulary=data["char_vocabulary"].tolist(),
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            dtype=np.float32,
        )
        chars.idf_ = data["char_idf"]

    calibrated_svm_types = [
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
    ]
    model = sio.load(path, trusted=calibrated_svm_types)
    return words, chars, SentimentIntensityAnalyzer(), model


@st.cache_resource
def load_dl(path, modified):
    import torch
    from torch import nn

    spec = json.loads(path.with_name("tokens.json").read_text(encoding="utf-8"))
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = nn.ModuleDict(
        {
            "embed": nn.Embedding.from_pretrained(state["embed.weight"], padding_idx=0),
            "filters": nn.ModuleList(
                [nn.Conv1d(100, 100, width) for width in (3, 4, 5)]
            ),
            "head": nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 3)),
        }
    )
    net.load_state_dict(state)
    return spec, net.eval()


def encode_dl(text, spec):
    import emoji

    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text.lower())
    text = re.sub(r"@\w+", " <user> ", text)
    for group in ["faces", "rules"]:
        for expr, tag in spec[group].items():
            text = re.sub(expr, tag, text)
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ").lower()
    tokens = re.findall(spec["pattern"], text)[: spec["max_len"]]
    ids = [spec["ids"].get(w, 1) for w in tokens]
    return ids + [0] * (spec["max_len"] - len(ids))


@st.cache_resource(max_entries=1, show_spinner="Đang nạp Qwen3 và adapter cảm xúc…")
def load_llm(path, modified):
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    folder = path.parent
    spec = json.loads((folder / "review.json").read_text())
    if spec["checkpoint"] != CHECKPOINT:
        raise ValueError("Adapter không khớp với Qwen3-4B-Instruct-2507.")
    revision = spec["revision"]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config = AutoConfig.from_pretrained(
        CHECKPOINT, revision=revision, num_labels=len(SENTIMENT)
    )
    weights = hf_hub_download(CHECKPOINT, "model.safetensors", revision=revision)
    # inputs_embeds nhận vector gốc trực tiếp. Bảng nhúng nội bộ chỉ giữ một hàng trống.
    config.vocab_size = 1
    config.pad_token_id = None
    config.use_cache = False
    # Giữ lớp phân loại ở FP16 khi nạp checkpoint Dynamic 4-bit.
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
        path = folder / "classifier.skops"
        words, chars, vader, model = load_ml(path, path.stat().st_mtime_ns)
        scores = pd.DataFrame([vader.polarity_scores(text)], dtype=np.float32)
        x = hstack(
            [
                words.transform([text]),
                chars.transform([text]),
                csr_matrix(scores.values),
            ],
            format="csr",
        )
        return model.predict_proba(x)[0]

    import torch

    if method == "dl":
        path = folder / "textcnn.pt"
        spec, net = load_dl(path, path.stat().st_mtime_ns)
        ids = torch.tensor([encode_dl(text, spec)])
        with torch.inference_mode():
            emb = net["embed"](ids).transpose(1, 2)
            pooled = [conv(emb).relu().amax(2) for conv in net["filters"]]
            logits = net["head"](torch.cat(pooled, dim=1))
            return logits.softmax(1)[0].numpy()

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


def show_training(path, method):
    history = load_results(path, path.stat().st_mtime_ns).set_index("epoch")
    with st.expander(f"Quá trình huấn luyện {NAMES[method]}"):
        best = history["macro_f1"].idxmax()
        st.caption(
            f"Đã chạy {len(history)} epoch. Chọn epoch {best} với Macro F1 "
            f"validation cao nhất là {history.at[best, 'macro_f1']:.2%}."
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

        table = history.rename(columns={"macro_f1": "val_macro_f1"})
        table.columns = table.columns.str.replace("_", " ").str.title()
        percentages = {
            "Train Accuracy": "{:.2%}",
            "Val Accuracy": "{:.2%}",
            "Val Macro F1": "{:.2%}",
        }
        st.table(table.style.format(percentages, precision=4))


def show_results():
    frames, rows = {}, []
    for method, name in NAMES.items():
        folder = OUT / method
        path = folder / "predictions.csv.gz"
        if not path.is_file() or not (folder / "scores.json").is_file():
            continue
        frame = load_results(path, path.stat().st_mtime_ns)
        keys = ["id", "content", "label"]
        if frames and not frame[keys].equals(next(iter(frames.values()))[keys]):
            st.error(f"{name} dùng tập test khác. Hãy kiểm tra lại gói kết quả.")
            continue
        frames[method] = frame
        score = json.loads((folder / "scores.json").read_text())
        rows.append(
            {
                "Mô hình": name,
                "Macro F1": score["macro_f1"],
                "Accuracy": score["accuracy"],
            }
        )

    if not frames:
        st.info("Giải nén gói kết quả tải từ Colab vào thư mục chứa app.py.")
        return

    st.caption(
        f"{len(next(iter(frames.values()))):,} câu test · Macro F1 tính trung bình đều ba lớp."
    )
    st.dataframe(pd.DataFrame(rows).set_index("Mô hình").style.format("{:.2%}"))
    for method in frames:
        history = OUT / method / "validation.csv"
        if not history.is_file():
            continue
        if method == "ml":
            candidates = load_results(history, history.stat().st_mtime_ns)
            with st.expander("Chọn mô hình ML trên validation"):
                candidates.columns = ["Mô hình", "Accuracy", "Macro F1"]
                st.table(candidates.set_index("Mô hình").style.format("{:.2%}"))
        else:
            show_training(history, method)

    st.subheader("Phân tích lỗi")
    method = st.radio("Mô hình", list(frames), format_func=NAMES.get, horizontal=True)
    frame = frames[method]
    matrix = confusion_matrix(frame["label"], frame["prediction"], labels=[0, 1, 2])
    table = pd.DataFrame(matrix, index=SENTIMENT, columns=SENTIMENT)
    table.index.name = "Thực tế"
    wrong = frame[frame.label != frame.prediction]
    st.caption(f"{len(wrong):,} câu sai. Hàng là nhãn thật, cột là dự đoán.")
    st.dataframe(table.style.background_gradient(cmap="Blues", axis=None))

    errors = wrong[["content", "label", "prediction"]].copy()
    labels = dict(enumerate(SENTIMENT))
    errors["label"] = errors["label"].map(labels)
    errors["prediction"] = errors["prediction"].map(labels)
    errors.columns = ["Văn bản", "Thực tế", "Dự đoán"]
    errors.index.name = "Dòng"
    st.dataframe(errors, height=205)

    st.subheader("Đối chiếu cùng một câu")
    pos = st.number_input("Dòng test", min_value=0, max_value=len(frame) - 1, value=2)
    st.text(frame.at[pos, "content"])
    st.caption(f"Thực tế · {SENTIMENT[frame.at[pos, 'label']]}")
    comparison = [
        {"Mô hình": NAMES[key], "Cảm xúc": SENTIMENT[df.at[pos, "prediction"]]}
        for key, df in frames.items()
    ]
    st.dataframe(pd.DataFrame(comparison), hide_index=True)


def show_demo():
    available = [key for key in NAMES if (MODELS / key).is_dir()]
    if not available:
        st.info("Giải nén các gói trọng số từ Colab vào thư mục chứa app.py.")
        return
    methods = st.multiselect(
        "Mô hình dự đoán",
        available,
        default=[key for key in available if key != "llm"],
        format_func=NAMES.get,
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
            proba = predict(key, MODELS / key, text)
            if not np.isfinite(proba).all():
                raise ValueError("Mô hình trả về xác suất không hợp lệ.")
            rows.append(
                {
                    "Mô hình": NAMES[key],
                    "Cảm xúc": SENTIMENT[proba.argmax()],
                    **{label: f"{p:.1%}" for label, p in zip(SENTIMENT, proba)},
                }
            )
        except FileNotFoundError:
            st.warning(
                f"{NAMES[key]} thiếu trọng số. Giải nén {key}_sp1786.zip cùng thư mục với app.py."
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            st.warning(f"{NAMES[key]} · {exc}")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Phân tích cảm xúc", layout="wide")
    st.title("Phân tích cảm xúc tiếng Anh")
    st.caption("Sp1786 · Tiêu cực, trung tính và tích cực")
    test_tab, demo_tab = st.tabs(["Kết quả test", "Thử bình luận mới"])
    with test_tab:
        show_results()
    with demo_tab:
        show_demo()
