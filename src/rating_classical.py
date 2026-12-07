"""Validation-only ablation for TF-IDF and optional TGDD product names."""
import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src.data_audit import light_text
from src.evaluation import evaluate
from src.review_experiments import OUT, ROOT, lexical_features


def product_names(frame):
    source = pd.read_csv(ROOT / "data/raw/tgdd_final.csv", usecols=["product_name", "content"]).dropna()
    name_count = source.groupby("content").product_name.transform("nunique")
    mapping = source[name_count.eq(1)].drop_duplicates("content").set_index("content").product_name
    return frame.raw_text.map(mapping).where(frame.source.eq("tgdd")).fillna("")


def main():
    train, validation = [pd.read_csv(ROOT / f"data/prepared/{split}.csv", keep_default_na=False)
                         for split in ("train", "validation")]
    counts = train.rating.value_counts()
    weights = (counts / counts.max()).pow(-0.9).to_dict()
    extractor = lexical_features()
    names = [product_names(part) for part in (train, validation)]
    products = OneHotEncoder(handle_unknown="ignore").fit(names[0].to_frame())
    present = names[1].ne("")
    rows = []
    with threadpool_limits(limits=2):
        text = [extractor.fit_transform(train.raw_text.map(light_text)),
                extractor.transform(validation.raw_text.map(light_text))]
        with_product = [hstack([matrix, 0.35 * products.transform(name.to_frame())], format="csr")
                        for matrix, name in zip(text, names)]
        for model, matrices, metadata in (
            ("TF-IDF đối chứng cho tên sản phẩm", text, False),
            ("TF-IDF + tên sản phẩm TGDD", with_product, True),
        ):
            estimator = LogisticRegression(C=0.55, max_iter=650, tol=1e-3,
                                           class_weight=weights, random_state=42)
            pred = estimator.fit(matrices[0], train.rating).predict(matrices[1])
            rows.append(dict(
                model=model, **evaluate(validation.rating, pred, "rating"), metadata=metadata,
                product_name_validation_rows=int(present.sum()),
                macro_f1_with_product_name_available=evaluate(
                    validation.rating[present], pred[present], "rating"
                )["macro_f1"],
            ))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "rating_classical_validation.csv", index=False)


if __name__ == "__main__":
    main()
