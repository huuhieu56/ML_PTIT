"""Streamlit demo application for binary Vietnamese product review sentiment prediction."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

BUNDLE_PATH = Path("models/all_models.joblib")
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_LABEL_DISPLAY = {
    "negative": "Tiêu cực (1–2 sao)",
    "positive": "Tích cực (3–5 sao)",
}


def normalize_text(text: str) -> str:
    """Apply NFC normalization, lowercase, and collapse whitespace."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def expand_abbreviations(text: str, abbreviations: dict[str, str]) -> str:
    """Expand known Vietnamese abbreviations using word boundaries."""
    if not abbreviations:
        return text
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(abbreviations, key=len, reverse=True)) + r")(?!\w)"
    )
    return pattern.sub(lambda m: abbreviations[m.group(0)], text)


def predict_with_model(bundle: dict, model_name: str, raw_text: str) -> tuple[str, bool]:
    """Predict sentiment and whether the text produced a zero feature vector."""
    from scipy.sparse import csr_matrix, hstack

    clean_text = expand_abbreviations(normalize_text(raw_text), bundle["abbreviations"])
    tokens = TOKEN_RE.findall(clean_text)
    clean_joined = " ".join(tokens)
    info = bundle["models"][model_name]
    kind = info["kind"]
    kv = bundle["w2v_kv"]

    if kind == "sparse":
        vec = info["vectorizer"].transform([clean_joined])
        unrepresented = vec.nnz == 0
    elif kind == "w2v_avg":
        known = [kv[t] for t in tokens if t in kv]
        vec = np.mean(known, axis=0, dtype=np.float32)[None, :] if known else np.zeros((1, kv.vector_size), dtype=np.float32)
        unrepresented = len(known) == 0
    elif kind == "w2v_tfidf":
        idf_map = bundle.get("idf_map", {})
        pairs = [(kv[t], idf_map[t]) for t in tokens if t in kv and t in idf_map]
        if pairs:
            vecs, weights = zip(*pairs)
            vec = np.average(vecs, axis=0, weights=weights)[None, :].astype(np.float32)
        else:
            vec = np.zeros((1, kv.vector_size), dtype=np.float32)
        unrepresented = len(pairs) == 0
    else:  # hybrid
        sp_vec = info["vectorizer"].transform([clean_joined])
        idf_map = bundle.get("idf_map", {})
        pairs = [(kv[t], idf_map[t]) for t in tokens if t in kv and t in idf_map]
        w2v_vec = np.average([p[0] for p in pairs], axis=0, weights=[p[1] for p in pairs])[None, :].astype(np.float32) if pairs else np.zeros((1, kv.vector_size), dtype=np.float32)
        vec = hstack([sp_vec, csr_matrix(w2v_vec)]).tocsr()
        unrepresented = (sp_vec.nnz == 0) and (len(pairs) == 0)

    pred = str(info["estimator"].predict(vec)[0])
    return pred, unrepresented


@st.cache_resource(show_spinner=False)
def _load_bundle(path_str: str) -> dict:
    return joblib.load(Path(path_str))


def main() -> None:
    """Render the Streamlit sentiment prediction interface."""
    st.set_page_config(page_title="Dự đoán cảm xúc đánh giá sản phẩm", layout="centered")
    st.title("Dự đoán cảm xúc đánh giá sản phẩm")
    st.caption(
        "Mô hình phân loại cảm xúc nhị phân suy ra từ số sao gốc "
        "(1–2 sao: Tiêu cực; 3–5 sao: Tích cực)."
    )

    if not BUNDLE_PATH.exists():
        st.warning(
            f"Chưa tìm thấy tệp mô hình tại `{BUNDLE_PATH}`. "
            "Vui lòng chạy notebook `report.ipynb` để huấn luyện và xuất các mô hình."
        )
        return

    bundle = _load_bundle(str(BUNDLE_PATH))
    models_dict = bundle["models"]
    sorted_names = sorted(models_dict, key=lambda n: models_dict[n]["val_macro_f1"], reverse=True)

    selected_name = st.selectbox(
        "Chọn mô hình dự đoán",
        sorted_names,
        format_func=lambda n: f"{n}  (Macro-F1: {models_dict[n]['val_macro_f1']:.4f} | Acc: {models_dict[n]['val_accuracy']:.4f})",
    )

    comment = st.text_area(
        "Nhập bình luận đánh giá sản phẩm",
        placeholder="Ví dụ: Pin trâu, giao hàng nhanh, đóng gói cẩn thận...",
        height=120,
    )

    if st.button("Dự đoán", type="primary"):
        if not normalize_text(comment):
            st.warning("Vui lòng nhập nội dung bình luận trước khi dự đoán.")
            return

        sentiment, unrepresented = predict_with_model(bundle, selected_name, comment)
        display_label = _LABEL_DISPLAY[sentiment]
        if sentiment == "positive":
            st.success(f"Kết quả dự đoán ({selected_name}): **{display_label}**")
        else:
            st.error(f"Kết quả dự đoán ({selected_name}): **{display_label}**")

        if unrepresented:
            st.info(
                "Lưu ý: Bình luận không tạo được đặc trưng từ từ vựng đã học "
                "(vector 0, toàn bộ token nằm ngoài từ vựng hoặc chỉ gồm ký tự đặc biệt)."
            )


if __name__ == "__main__":
    main()
