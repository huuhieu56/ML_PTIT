"""View English test predictions or try the two lightweight models."""

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cảm xúc và số sao")
st.title("Dự đoán cảm xúc và số sao")
source = st.radio("Nguồn đánh giá", ["Yelp", "Amazon"], horizontal=True).lower()
names = {"ml": "Logistic Regression", "dl": "MLP", "qwen": "Qwen 3B"}
sentiments = ["Tiêu cực", "Tích cực"]
st.caption(
    "1 và 2 sao là tiêu cực. Từ 3 đến 5 sao là tích cực. Hai đầu ra được học riêng."
)


def show_predictions(row, methods):
    table = []
    for method in methods:
        label = sentiments[int(row[f"{method}_sentiment"])]
        table.append([names[method], label, int(row[f"{method}_rating"])])
    frame = pd.DataFrame(table, columns=["Mô hình", "Cảm xúc", "Số sao"])
    st.dataframe(frame, hide_index=True)


def predict_baselines(folder, x):
    import joblib
    import torch
    from torch import nn

    result = {}
    batch = torch.from_numpy(x.toarray())
    for task, classes in [("sentiment", 2), ("rating", 5)]:
        ml = joblib.load(folder / f"ml_{task}.joblib")
        result[f"ml_{task}"] = ml.predict(x)[0] + int(task == "rating")
        net = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(x.shape[1], 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.50),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, classes),
        )
        state = torch.load(
            folder / f"dl_{task}.pt", map_location="cpu", weights_only=True
        )
        net.load_state_dict({k.removeprefix("net."): v for k, v in state.items()})
        net.eval()
        with torch.no_grad():
            logits = net(batch)
        result[f"dl_{task}"] = logits.argmax(1).item() + int(task == "rating")
    return result


out = Path("out")
test_tab, demo_tab = st.tabs(["Kết quả test", "Thử bình luận mới"])

with test_tab:
    scores = pd.read_csv(out / "scores.csv")
    scores = scores.loc[scores.dataset == source].set_index("model").rename(index=names)
    scores = scores[["macro_f1_sentiment", "macro_f1_rating", "mae"]]
    scores.columns = ["Macro F1 cảm xúc", "Macro F1 sao", "MAE"]
    st.dataframe(
        scores.style.format(
            {"Macro F1 cảm xúc": "{:.2%}", "Macro F1 sao": "{:.2%}", "MAE": "{:.3f}"}
        )
    )
    examples = pd.read_csv(out / "predictions.csv")
    examples = examples.loc[examples.dataset == source].reset_index(drop=True)
    index = st.number_input("Thứ tự bình luận trong test", 1, len(examples)) - 1
    row = examples.iloc[index]
    path = Path("data") / source / "test.csv"
    if path.exists():
        splits = pd.read_csv("data/splits.csv").set_index(["dataset", "split"])
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != splits.loc[(source, "test"), "sha256"]
        ):
            st.error("Tệp test đã thay đổi. Hãy khôi phục test.csv từ gói dự án.")
            st.stop()
        reviews = pd.read_csv(path, keep_default_na=False)
        if not reviews.rating.equals(examples.rating):
            st.error("Nhãn của tập test và tệp dự đoán không khớp.")
            st.stop()
        st.text(reviews.content.iloc[index])
    st.caption(f"Số sao thực tế là {row.rating} / 5")
    show_predictions(row, names)

with demo_tab:
    st.caption(
        "ML và MLP dự đoán trực tiếp trên CPU. Kết quả Qwen từ Colab nằm ở tab test."
    )
    text = st.text_area(
        "Bình luận tiếng Anh", placeholder="Great camera, but the battery dies fast."
    )
    if st.button("Dự đoán", type="primary"):
        folder = Path("models") / source
        files = [
            "tfidf.joblib",
            "ml_sentiment.joblib",
            "ml_rating.joblib",
            "dl_sentiment.pt",
            "dl_rating.pt",
        ]
        if not text.strip():
            st.warning("Nhập một bình luận tiếng Anh.")
        elif not all((folder / f).is_file() for f in files):
            st.warning(
                f"Giải nén ml_{source}.zip và dl_{source}.zip từ Colab vào thư mục dự án."
            )
        else:
            import joblib

            x = joblib.load(folder / "tfidf.joblib").transform([text.strip()])
            if x.nnz == 0:
                st.warning("Không tìm thấy từ nào trong từ vựng đã học.")
            else:
                show_predictions(predict_baselines(folder, x), ["ml", "dl"])
