"""Follow-up experiments on the original splits, including near-duplicate controls."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

from src.data_audit import light_text, load_visfd, overlap_groups, overlap_key
from src.ml_models import TASKS, evaluate
from src.preprocess import rating_to_sentiment
from src.text_features import class_ratio_svm

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models" / "review_experiments"
OUT = ROOT / "reports" / "notebook"
SPLITS = ("train", "validation", "test")
TOKEN = re.compile(r"\w+|[^\w\s]")
SPELLINGS = {
    "ko": "không", "khg": "không", "k": "không", "hok": "không",
    "đc": "được", "dc": "được", "sp": "sản_phẩm", "đt": "điện_thoại",
    "dt": "điện_thoại", "oke": "ok", "okie": "ok", "xài": "dùng", "sài": "dùng",
    "sử_dụng": "dùng", "rùi": "rồi",
}


def words(text):
    return [SPELLINGS.get(token, token) for token in TOKEN.findall(text)]


def lexical_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(
            tokenizer=words, token_pattern=None, ngram_range=(1, 3), min_df=2,
            sublinear_tf=True, max_features=75000, dtype=np.float32,
        )),
        ("char", TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True,
            max_features=65000, dtype=np.float32,
        )),
    ], transformer_weights={"char": 0.8})


def audit_and_prepare(cache=CACHE):
    original = pd.concat([
        pd.read_csv(ROOT / "data" / "prepared" / f"{name}.csv").assign(part=name)
        for name in SPLITS
    ], ignore_index=True)
    original["key"] = original.raw_text.map(overlap_key)
    visfd = load_visfd(cache / "ViSFD.csv").rename(columns={"comment": "raw_text", "n_star": "rating"})
    visfd["key"] = visfd.raw_text.map(overlap_key)
    candidates = visfd.loc[~visfd.key.isin(original.key), ["raw_text", "rating", "key"]].copy()
    candidates = candidates.assign(part="augmentation", source="visfd_extra",
                                   sentiment=candidates.rating.map(rating_to_sentiment))
    combined = pd.concat([original, candidates], ignore_index=True)
    combined["group"] = overlap_groups(combined.raw_text)
    training, validation, test, external = [combined[combined.part.eq(name)].copy()
                                            for name in (*SPLITS, "augmentation")]
    all_original = combined[combined.part.ne("augmentation")]
    purged = training[~training.group.isin(pd.concat([validation, test]).group)]
    isolated_test = ~test.group.isin(pd.concat([training, validation]).group)
    pd.DataFrame({
        "text_sha256": test.raw_text.map(lambda text: hashlib.sha256(text.encode()).hexdigest()),
        "isolated": isolated_test,
    }).to_csv(cache / "test_overlap.csv", index=False)
    external = external[~external.group.isin(all_original.group)]
    extra = external[external.groupby("group").rating.transform("nunique").eq(1)].drop_duplicates("group")
    matches = original[original.source.eq("original")].merge(
        visfd[["key", "rating", "label"]].drop_duplicates("key"), on="key",
        suffixes=("", "_visfd"),
    )
    annotations = matches[matches.part.eq("train")].copy()
    positive = annotations.label.str.contains("#Positive", regex=False)
    negative = annotations.label.str.contains("#Negative", regex=False)
    annotations["aspect_pattern"] = np.select(
        [positive & negative, positive, negative],
        ["mixed", "positive_only", "negative_only"], default="neither",
    )
    aspect_counts = pd.crosstab(annotations.rating, annotations.aspect_pattern)
    audit = {
        "exact_normalized_cross_split_groups": int(original.groupby("key").part.nunique().gt(1).sum()),
        "near_duplicate_cross_split_groups": int(all_original.groupby("group").part.nunique().gt(1).sum()),
        "train_rows_purged": len(training) - len(purged),
        "validation_rows_grouped_with_test": int(validation.group.isin(test.group).sum()),
        "test_rows_grouped_with_train_or_validation": int((~isolated_test).sum()),
        "visfd_overlap_rows_original_source": len(matches),
        "visfd_conflicting_star_rows_original_source": int(matches.rating.ne(matches.rating_visfd).sum()),
        "visfd_missing_by_exact_key": len(candidates),
        "visfd_added_train_only": len(extra),
        "train_aspect_counts_by_star": {str(label): row for label, row in aspect_counts.to_dict("index").items()},
    }
    return training, purged, pd.concat([purged, extra], ignore_index=True), validation, test, audit


def score_row(stage, feature, model, train_count, task, frame, prediction):
    return {"data": stage, "feature": feature, "model": model, "train_rows": train_count,
            "task": task, **evaluate(frame[task], prediction, task)}


def logistic(C=0.5, class_weight="balanced"):
    return LogisticRegression(C=C, class_weight=class_weight, max_iter=500, tol=1e-3, random_state=42)


def classical_benchmark(training, purged, augmented, validation):
    rows = []
    with threadpool_limits(limits=2):
        for name, frame in [("fixed", training), ("purged", purged), ("purged+ViSFD", augmented)]:
            extract = lexical_features()
            train_features = extract.fit_transform(frame.raw_text.map(light_text))
            val_features = extract.transform(validation.raw_text.map(light_text))
            feature_views = [("TF-IDF từ/ký tự, chuẩn hóa nhẹ", train_features, val_features,
                              [("LR C=0.5", logistic()), ("SVM tỷ số lớp", class_ratio_svm())])]
            if name == "fixed":
                segmented = lexical_features()
                feature_views.append(("TF-IDF từ/ký tự, tách từ", segmented.fit_transform(frame.clean_text),
                                      segmented.transform(validation.clean_text),
                                      [("LR C=0.5", logistic()), ("SVM tỷ số lớp", class_ratio_svm())]))
            for feature, matrix, holdout, models in feature_views:
                for model_name, model in models:
                    for task in TASKS:
                        pred = model.fit(matrix, frame[task]).predict(holdout)
                        row = score_row(name, feature, model_name, len(frame), task, validation, pred)
                        print(task, name, feature, model_name, f"{row['macro_f1']:.4f}", flush=True)
                        rows.append(row)
    return pd.DataFrame(rows)


def test_classical_winners(scores, training, purged, augmented, test):
    datasets = {"fixed": training, "purged": purged, "purged+ViSFD": augmented}
    rows = []
    with threadpool_limits(limits=2):
        for task in TASKS:
            eligible = scores[scores.task.eq(task)]
            winner = eligible.loc[eligible.macro_f1.idxmax()]
            frame = datasets[winner.data]
            text, test_text = (frame.clean_text, test.clean_text) if winner.feature.endswith("tách từ") else (
                frame.raw_text.map(light_text), test.raw_text.map(light_text)
            )
            extract = lexical_features()
            matrix, holdout = extract.fit_transform(text), extract.transform(test_text)
            model = {
                "LR C=0.5": logistic(),
                "SVM tỷ số lớp": class_ratio_svm(),
            }[winner.model]
            pred = model.fit(matrix, frame[task]).predict(holdout)
            result = score_row(winner.data, winner.feature, winner.model, len(frame), task, test, pred)
            rows.append({"validation_macro_f1": winner.macro_f1, **result})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-selected", action="store_true", help="Evaluate winners from the saved Validation table")
    args = parser.parse_args()
    training, purged, augmented, validation, test, audit = audit_and_prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "followup_data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    if args.test_selected:
        scores = pd.read_csv(OUT / "followup_classical_validation.csv")
        results = test_classical_winners(scores, training, purged, augmented, test)
        print(results.to_string(index=False))
        results.to_csv(OUT / "followup_classical_test.csv", index=False)
        return
    scores = classical_benchmark(training, purged, augmented, validation)
    scores.to_csv(OUT / "followup_classical_validation.csv", index=False)


if __name__ == "__main__":
    main()
