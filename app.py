"""Streamlit demo for the validation-selected notebook configurations."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from src.demo_models import DEMO_DIR, MAX_DEMO_CONFIGS, file_hash
from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent
SENTIMENT = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}
TASK_NAMES = {"sentiment": "Cảm xúc", "rating": "Số sao"}
EXAMPLES = {
    "Tích cực": "Điện thoại dùng mượt, pin lâu, chụp ảnh đẹp. Rất hài lòng!",
    "Tiêu cực": "Giao hàng quá chậm, máy bị trầy và shop không trả lời.",
    "Trung tính": "Máy dùng tạm ổn trong tầm giá, chưa có gì nổi bật.",
    "Cảm xúc hỗn hợp": "Máy đẹp, nhân viên nhiệt tình nhưng pin tụt nhanh và hay bị nóng.",
}

st.set_page_config(page_title="Review Lab · ML PTIT", page_icon="💬", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1180px; padding-top: 2.5rem;}
[data-testid="stMetric"] {background: var(--secondary-background-color); border-radius: 12px; padding: 16px;}
h1 {letter-spacing: -0.04em;}
[data-testid="stSidebar"] h3 {font-size: 1rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def load_model(filename, digest):
    path = DEMO_DIR / filename
    if file_hash(path) != digest:
        raise ValueError(f"Artifact đã thay đổi: {filename}. Hãy xuất lại mô hình demo.")
    return joblib.load(path)


def load_manifest():
    path = DEMO_DIR / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("Chưa có bộ mô hình demo. Chạy: python -m src.demo_models")
    bundle = json.loads(path.read_text())
    current = json.loads((ROOT / "data/prepared/split_manifest.json").read_text())
    if bundle["split_manifest"] != current:
        raise ValueError("Dữ liệu đã thay đổi. Chạy lại notebook và python -m src.demo_models.")
    if file_hash(ROOT / "reports/notebook/validation_scores.csv") != bundle["validation_scores_sha256"]:
        raise ValueError("Kết quả Validation đã thay đổi. Chạy lại python -m src.demo_models.")
    if not 1 <= len(bundle["configurations"]) <= MAX_DEMO_CONFIGS:
        raise ValueError("Số cấu hình demo không hợp lệ.")
    return bundle


def clear_prediction():
    st.session_state.pop("prediction", None)


def use_example():
    st.session_state["review_text"] = EXAMPLES[st.session_state["sample"]]
    clear_prediction()


def predict(config, text):
    cleaned = clean_text(text)
    if not cleaned or not any(char.isalnum() for char in cleaned):
        raise ValueError("Hãy nhập nội dung đánh giá có ý nghĩa.")
    result = {"configuration": config["label"], "raw_text": text, "clean_text": cleaned, "tasks": {}}
    with threadpool_limits(limits=2):
        for task, info in config["tasks"].items():
            model = load_model(info["artifact"], info["sha256"])
            value = int(model.predict([cleaned])[0])
            if hasattr(model, "predict_proba"):
                values = model.predict_proba([cleaned])[0].tolist()
                kind = "Xác suất"
            else:
                values = model.decision_function([cleaned])[0].tolist()
                kind = "Decision score"
            classes = [int(c) for c in model.classes_]
            labels = [SENTIMENT[c] if task == "sentiment" else f"{c} sao" for c in classes]
            result["tasks"][task] = {"value": value, "labels": labels, "values": values, "kind": kind}
    return result


def metric_table(bundle, task, split):
    rows = []
    for rank, config in enumerate(bundle["configurations"], 1):
        score = config["tasks"][task][split]
        row = {"Hạng Validation": rank, "Cấu hình": config["label"],
               "Accuracy": score["accuracy"], "Macro-F1": score["macro_f1"],
               "Weighted-F1": score["weighted_f1"]}
        if task == "rating":
            row["MAE (sao)"] = score["mae"]
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark_tab(bundle, split):
    task = st.radio("Tác vụ", list(TASK_NAMES), format_func=TASK_NAMES.get,
                    horizontal=True, key=f"task_{split}")
    table = metric_table(bundle, task, split)
    st.dataframe(table.style.format({col: "{:.4f}" for col in table if col not in ["Hạng Validation", "Cấu hình"]}),
                 hide_index=True, width="stretch")
    chart = table.set_index("Cấu hình")[["Accuracy", "Macro-F1"]]
    st.bar_chart(chart, horizontal=True, height=340)
    if task == "rating":
        st.caption("MAE đo độ lệch trung bình theo số sao; giá trị nhỏ hơn tốt hơn.")
    st.download_button("Tải bảng kết quả CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"demo_{split}_{task}.csv", mime="text/csv", key=f"download_{split}")


def main():
    try:
        bundle = load_manifest()
    except (OSError, ValueError, KeyError) as error:
        st.error(str(error))
        st.code("python -m src.demo_models", language="bash")
        st.stop()

    configs = {config["id"]: config for config in bundle["configurations"]}
    config_count = len(configs)
    sizes = bundle["split_manifest"]["sizes"]
    with st.sidebar:
        st.markdown("### ML PTIT · REVIEW LAB")
        st.caption("Phân tích đánh giá sản phẩm tiếng Việt")
        st.divider()
        st.markdown("**Dữ liệu thực nghiệm**")
        for name, label in [("train", "Train · 70%"), ("validation", "Validation · 15%"), ("test", "Test · 15%")]:
            st.write(f"{label}: **{sizes[name]:,}**")
        st.divider()
        st.markdown(f"**{config_count} cấu hình từ báo cáo**")
        for rank, config in enumerate(configs.values(), 1):
            st.caption(f"{rank}. {config['label']}")
        st.caption("Chọn theo trung bình Macro-F1 Validation của hai tác vụ.")

    st.caption("MACHINE LEARNING / PRODUCT REVIEWS")
    st.title("ML_PTIT")
    st.write("Khám phá cảm xúc và mức hài lòng qua nội dung đánh giá sản phẩm.")
    cols = st.columns(3)
    cols[0].metric("Cấu hình demo", config_count)
    cols[1].metric("Tác vụ dự đoán", "2")
    cols[2].metric("Đánh giá trong Test", f"{sizes['test']:,}")
    prediction_tab, validation_tab, test_tab = st.tabs(["Dự đoán", "So sánh Validation", "Kết quả Test"])

    with prediction_tab:
        st.subheader("Thử một đánh giá")
        selected = st.selectbox("Cấu hình", list(configs), format_func=lambda key: configs[key]["label"],
                                key="demo_model", on_change=clear_prediction)
        st.caption("Mặc định là cấu hình đứng đầu theo Validation. Mỗi cấu hình có hai mô hình riêng cho cảm xúc và số sao.")
        st.selectbox("Dùng ví dụ", list(EXAMPLES), key="sample", on_change=use_example)
        if "review_text" not in st.session_state:
            st.session_state["review_text"] = EXAMPLES[st.session_state["sample"]]
        with st.form("prediction_form"):
            text = st.text_area("Nội dung đánh giá", key="review_text", height=150, max_chars=5000,
                                placeholder="Nhập đánh giá sản phẩm bằng tiếng Việt…")
            submitted = st.form_submit_button("Phân tích đánh giá", type="primary")
        if submitted:
            clear_prediction()
            if not text.strip():
                st.warning("Bạn chưa nhập nội dung đánh giá.")
            else:
                try:
                    with st.spinner("Đang phân tích…"):
                        st.session_state["prediction"] = predict(configs[selected], text.strip())
                except (OSError, ValueError, KeyError) as error:
                    st.error(str(error))
        if "prediction" in st.session_state:
            result = st.session_state["prediction"]
            st.divider()
            st.subheader("Kết quả dự đoán")
            st.caption(result["configuration"])
            for column, task in zip(st.columns(2), ["sentiment", "rating"]):
                output = result["tasks"][task]
                with column:
                    label = SENTIMENT[output["value"]] if task == "sentiment" else f"{output['value']} / 5 sao"
                    st.metric(TASK_NAMES[task], label)
                    frame = pd.DataFrame({output["kind"]: output["values"]}, index=output["labels"])
                    st.bar_chart(frame, height=230)
                    if output["kind"] == "Decision score":
                        st.caption("Decision scores của SVM dùng để so sánh các lớp, không phải xác suất.")
                    else:
                        st.caption("Xác suất do mô hình ước lượng, không phải mức bảo đảm dự đoán đúng.")
            with st.expander("Xem văn bản sau tiền xử lý"):
                st.write(result["clean_text"])
            st.caption("Hai tác vụ học độc lập nên cảm xúc và số sao dự đoán có thể chưa nhất quán.")
        st.caption("Quy ước nhãn cảm xúc: 1–2 sao tiêu cực · 3 sao trung tính · 4–5 sao tích cực.")

    with validation_tab:
        st.subheader(f"{config_count} cấu hình được chọn từ báo cáo")
        st.write("Xếp hạng bằng trung bình Macro-F1 trên Validation của cảm xúc và số sao, với trọng số hai tác vụ bằng nhau.")
        ranking = pd.DataFrame([{"Hạng": i, "Cấu hình": c["label"],
                                 "Macro-F1 trung bình": c["mean_validation_macro_f1"]}
                                for i, c in enumerate(configs.values(), 1)])
        st.dataframe(ranking.style.format({"Macro-F1 trung bình": "{:.4f}"}), hide_index=True, width="stretch")
        st.caption("Kết quả Validation được đo khi các mô hình chỉ học trên Train.")
        benchmark_tab(bundle, "validation")

    with test_tab:
        st.subheader("Kết quả trên Test")
        st.write(f"Sau khi chốt {config_count} cấu hình bằng Validation, mỗi mô hình được học lại trên Train + Validation và đánh giá trên Test.")
        st.caption("Giữ nguyên thứ tự đã chọn bằng Validation. Các điểm Test dưới đây không được dùng để chọn lại mô hình.")
        benchmark_tab(bundle, "test")
        with st.expander("Đọc các chỉ số"):
            st.markdown("""- **Accuracy:** tỷ lệ dự đoán đúng.
- **Macro-F1:** trung bình F1 giữa các lớp, mỗi lớp có trọng số bằng nhau.
- **Weighted-F1:** trung bình F1 có trọng số theo số mẫu mỗi lớp.
- **MAE:** độ lệch trung bình giữa số sao dự đoán và số sao thật.""")


if __name__ == "__main__":
    main()
