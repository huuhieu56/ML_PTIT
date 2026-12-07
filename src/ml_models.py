"""Course classifiers and the benchmark shared by the CLI, notebook and demo."""
import time
from itertools import groupby

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.evaluation import evaluate
from src.ordinal import OrdinalLogisticRegression
from src.text_features import ReviewLogits, class_ratio_svm, hybrid_features, pooled_word2vec, word_char_tfidf

TASKS = ("sentiment", "rating")
TARGET_MACRO_F1 = 0.70
OOF_FEATURE = "Điểm LR ngoài fold"
OOF_MARGIN_FEATURE = "Điểm LR + SVM ngoài fold"
SUPERVISED_FEATURES = (OOF_FEATURE, OOF_MARGIN_FEATURE)

# The benchmark walks this order for each task until it reaches the target.
EXPERIMENTS = (
    ("BoW", "LR"), ("BoW", "SVM"),
    ("TF-IDF", "LR"), ("TF-IDF", "SVM"),
    ("Word2Vec", "Gaussian NB"), ("Word2Vec", "LR"),
    ("Word2Vec", "Random Forest"), ("Word2Vec", "LightGBM"),
    ("TF-IDF từ + ký tự", "LR"), ("TF-IDF từ + ký tự", "LR (C=4)"),
    ("TF-IDF từ + ký tự", "SVM (C=0.25)"), ("TF-IDF từ + ký tự", "KNN"),
    ("TF-IDF từ + ký tự", "SVM tỷ số lớp"),
    ("TF-IDF + Word2Vec", "LR (C=0.5)"), ("TF-IDF + Word2Vec", "LR thứ bậc"),
    (OOF_FEATURE, "LR"),
    (OOF_MARGIN_FEATURE, "LR (C=0.1)"), (OOF_MARGIN_FEATURE, "LR"),
)


def make_vectorizer(feature):
    options = dict(ngram_range=(1, 2), min_df=2, max_features=10000)
    if feature == "BoW":
        return CountVectorizer(**options)
    if feature == "TF-IDF":
        return TfidfVectorizer(**options, sublinear_tf=True)
    if feature == "Word2Vec":
        return pooled_word2vec()
    if feature == "TF-IDF từ + ký tự":
        return word_char_tfidf()
    if feature == "TF-IDF + Word2Vec":
        return hybrid_features()
    if feature in SUPERVISED_FEATURES:
        return Pipeline([
            ("review_logits", ReviewLogits(include_svm=feature == OOF_MARGIN_FEATURE)),
            ("scale", StandardScaler()),
        ])
    raise ValueError(f"Unknown feature: {feature}")


def make_classifier(model, feature):
    lr_strengths = {"LR": 1, "LR (C=0.1)": 0.1, "LR (C=0.5)": 0.5, "LR (C=4)": 4}
    if model in lr_strengths:
        return LogisticRegression(C=lr_strengths[model], max_iter=1000,
                                  tol=1e-4 if feature in SUPERVISED_FEATURES else 1e-3,
                                  class_weight="balanced", random_state=42)
    if model in ("SVM", "SVM (C=0.25)"):
        return LinearSVC(C=0.25 if model == "SVM (C=0.25)" else 1, dual="auto",
                         class_weight="balanced", random_state=42)
    if model == "SVM tỷ số lớp":
        return class_ratio_svm()
    if model == "Gaussian NB":
        return GaussianNB()
    if model == "Random Forest":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                      class_weight="balanced", random_state=42, n_jobs=2)
    if model == "LightGBM":
        return LGBMClassifier(n_estimators=250, learning_rate=0.05, class_weight="balanced",
                              random_state=42, verbosity=-1, n_jobs=2)
    if model == "KNN":
        return KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance", n_jobs=2)
    if model == "LR thứ bậc":
        return OrdinalLogisticRegression(C=0.5)
    raise ValueError(f"Unknown classifier: {model}")


def make_pipeline(feature, model):
    return Pipeline([("vectorizer", make_vectorizer(feature)), ("classifier", make_classifier(model, feature))])


def prepare_features(feature, train, validation, target=None):
    started = time.perf_counter()
    vectorizer = make_vectorizer(feature)
    X_train = vectorizer.fit_transform(train.clean_text, target)
    X_val = vectorizer.transform(validation.clean_text)
    return X_train, X_val, time.perf_counter() - started


def validation_benchmark(train, validation):
    rows = []
    pending = set(TASKS)
    with threadpool_limits(limits=2):
        for feature, group in groupby(EXPERIMENTS, key=lambda spec: spec[0]):
            if not pending:
                break
            by_task = {}
            if feature not in SUPERVISED_FEATURES:
                X_train, X_val, feature_seconds = prepare_features(feature, train, validation)
            for _, model in group:
                for task in TASKS:
                    if task not in pending or (model == "LR thứ bậc" and task != "rating"):
                        continue
                    if feature in SUPERVISED_FEATURES:
                        if task not in by_task:
                            by_task[task] = prepare_features(feature, train, validation, train[task])
                        X_train, X_val, feature_seconds = by_task[task]
                    classifier = make_classifier(model, feature)
                    started = time.perf_counter()
                    classifier.fit(X_train, train[task])
                    training_seconds = time.perf_counter() - started
                    score = evaluate(validation[task], classifier.predict(X_val), task)
                    rows.append({"Task": task, "Feature": feature, "Model": model,
                                 "Accuracy": score["accuracy"], "Macro F1": score["macro_f1"],
                                 "Weighted F1": score["weighted_f1"], "MAE": score.get("mae", np.nan),
                                 "Feature seconds": feature_seconds, "Train seconds": training_seconds})
                    print(f"{task} | {feature} + {model} | Macro-F1 Validation={score['macro_f1']:.4f}",
                          flush=True)
                    if score["macro_f1"] >= TARGET_MACRO_F1:
                        pending.remove(task)
    return pd.DataFrame(rows)


def select_winners(scores):
    selected = {}
    for task in TASKS:
        rows = scores[scores.Task.eq(task)]
        best = rows.loc[rows["Macro F1"].idxmax()]
        selected[task] = (best.Feature, best.Model)
    return selected
