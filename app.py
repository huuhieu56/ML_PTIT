"""Streamlit demo application for binary Vietnamese product review sentiment prediction."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.demo_models import load_model, predict_text
from src.ml_models import TrainedModel
from src.preprocess import normalize_text
from src.review_types import Sentiment

MODEL_PATH = Path("models/sentiment.joblib")

_LABEL_DISPLAY: dict[Sentiment, str] = {
    "negative": "Tiêu cực (1–2 sao)",
    "positive": "Tích cực (3–5 sao)",
}


@st.cache_resource(show_spinner=False)
def _load_cached_model(path_str: str) -> TrainedModel:
    return load_model(Path(path_str))


def main() -> None:
    """Render the Streamlit sentiment prediction interface."""
    st.set_page_config(page_title="Dự đoán cảm xúc đánh giá sản phẩm", layout="centered")
    st.title("Dự đoán cảm xúc đánh giá sản phẩm")
    st.caption(
        "Mô hình phân loại cảm xúc nhị phân suy ra từ số sao gốc "
        "(1–2 sao: Tiêu cực; 3–5 sao: Tích cực)."
    )

    if not MODEL_PATH.exists():
        st.warning(
            f"Chưa tìm thấy mô hình tại `{MODEL_PATH}`. "
            "Vui lòng chạy notebook để huấn luyện và xuất mô hình trước khi dự đoán."
        )
        return

    try:
        model = _load_cached_model(str(MODEL_PATH))
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Không thể nạp mô hình từ `{MODEL_PATH}`: {exc}")
        return

    comment = st.text_area(
        "Nhập bình luận đánh giá sản phẩm",
        placeholder="Ví dụ: Pin trâu, giao hàng nhanh, đóng gói cẩn thận...",
        height=120,
    )

    if st.button("Dự đoán", type="primary"):
        if not normalize_text(comment):
            st.warning("Vui lòng nhập nội dung bình luận trước khi dự đoán.")
            return

        sentiment, unrepresented = predict_text(model, comment)
        display_label = _LABEL_DISPLAY[sentiment]
        if sentiment == "positive":
            st.success(f"Kết quả dự đoán: **{display_label}**")
        else:
            st.error(f"Kết quả dự đoán: **{display_label}**")

        if unrepresented:
            st.info(
                "Lưu ý: Bình luận không tạo được đặc trưng từ từ vựng đã học "
                "(vector 0, toàn bộ token nằm ngoài từ vựng hoặc chỉ gồm ký tự đặc biệt)."
            )


if __name__ == "__main__":
    main()
