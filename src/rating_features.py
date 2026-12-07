"""Compare lexical features and majority-class undersampling for five-star prediction."""
import re

import numpy as np
import pandas as pd
from gensim.models import FastText
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.data_audit import light_text
from src.evaluation import evaluate
from src.review_experiments import OUT, ROOT, lexical_features, words
from src.text_features import ReviewShape


SEEDS = (42, 137, 314)
CAPS = (4000, 3000, 2100)
STAR_LABELS = (1, 2, 3, 4, 5)
PUNCTUATION = re.compile(r"^[^\w\s]+$")
CLAUSE = re.compile(r"[.!?;,\n]+|\b(?:nhưng|tuy nhiên|mỗi tội|chỉ có điều)\b")
NEGATION = {"không", "chưa", "chẳng", "chả"}


def skip_and_negation(text):
    """Extract skip-bigrams and mark up to three words within a negation span."""
    output = []
    clause = []
    negation = 0
    for token in words(text):
        if PUNCTUATION.fullmatch(token) or token in {"nhưng", "mà"}:
            clause.clear()
            negation = 0
            continue
        if len(clause) >= 2:
            output.append(f"skip:{clause[-2]}_{token}")
        clause.append(token)
        if token in NEGATION:
            negation = 3
        elif negation:
            output.append(f"neg:{token}")
            negation -= 1
    return output


def last_clause(text):
    clauses = [part.strip() for part in CLAUSE.split(text) if part.strip()]
    return clauses[-1] if clauses else text


class FastTextPool(TransformerMixin, BaseEstimator):
    """Learn vectors on the current Train subset and weight pooling by Train IDF."""

    def fit(self, X, y=None):
        sentences = [words(text) for text in X]
        self.model_ = FastText(sentences, vector_size=64, window=5, min_count=3, sg=1,
                               min_n=3, max_n=5, bucket=30000, epochs=12, workers=1, seed=42)
        idf = TfidfVectorizer(tokenizer=words, token_pattern=None, lowercase=False).fit(X)
        self.weights_ = dict(zip(idf.get_feature_names_out(), idf.idf_))
        self.default_weight_ = float(np.median(idf.idf_))
        return self

    def transform(self, X):
        cache = {}
        rows = np.zeros((len(X), self.model_.vector_size), dtype=np.float32)
        for index, text in enumerate(X):
            tokens = [token for token in words(text) if not PUNCTUATION.fullmatch(token)]
            for token in set(tokens):
                if token not in cache:
                    cache[token] = self.model_.wv[token] * self.weights_.get(token, self.default_weight_)
            if tokens:
                rows[index] = np.mean([cache[token] for token in tokens], axis=0)
        return rows


def feature_union(name):
    if name == "word_char":
        return lexical_features()
    word = TfidfVectorizer(tokenizer=words, token_pattern=None, ngram_range=(1, 3),
                           min_df=2, sublinear_tf=True, max_features=75000, dtype=np.float32)
    boundary = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                               sublinear_tf=True, max_features=55000, dtype=np.float32)
    skip = TfidfVectorizer(analyzer=skip_and_negation, min_df=3, sublinear_tf=True,
                           max_features=25000, dtype=np.float32)
    ending = TfidfVectorizer(preprocessor=last_clause, tokenizer=words, token_pattern=None,
                             ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                             max_features=25000, dtype=np.float32)
    shape = make_pipeline(ReviewShape(), StandardScaler())
    fasttext = make_pipeline(FastTextPool(), Normalizer())
    options = {
        "word": ([("word", word)], {}),
        "char_boundary": ([("boundary", boundary)], {}),
        "word_boundary": ([("word", word), ("boundary", boundary)], {"boundary": 0.8}),
        "word_char_skip": ([("base", lexical_features()), ("skip", skip)], {"skip": 0.45}),
        "word_char_clause": ([("base", lexical_features()), ("end", ending), ("shape", shape)],
                             {"end": 0.45, "shape": 0.07}),
        "word_char_fasttext": ([("base", lexical_features()), ("fasttext", fasttext)], {"fasttext": 0.45}),
    }
    transformers, weights = options[name]
    return FeatureUnion(transformers, transformer_weights=weights)


def undersample(train, cap, seed):
    """Reduce only class 5, maintaining its proportions across sources."""
    majority = train[train.rating.eq(5)]
    if cap >= len(majority):
        return train
    proportions = majority.source.value_counts(sort=False) * (cap / len(majority))
    quotas = proportions.astype(int)
    remainder = cap - quotas.sum()
    largest = (proportions - quotas).nlargest(remainder).index
    quotas.loc[largest] += 1
    sampled = [group.sample(n=int(quotas[source]), random_state=seed)
               for source, group in majority.groupby("source", sort=False)]
    return pd.concat([train[train.rating.ne(5)], *sampled]).sort_index()


def classifier(kind, strength, power, labels):
    counts = labels.value_counts()
    weights = counts.astype(float).pow(-power)
    # Keep the average sample weight at one so C is comparable across caps.
    weights = (weights / (weights * counts).sum() * len(labels)).to_dict()
    if kind == "LR":
        return LogisticRegression(C=strength, tol=1e-3, max_iter=650,
                                  class_weight=weights, random_state=42)
    return LinearSVC(C=strength, tol=1e-4, dual="auto", class_weight=weights, random_state=42)


def scores(labels, predictions):
    result = evaluate(labels, predictions, "rating")
    per_class = f1_score(labels, predictions, labels=STAR_LABELS, average=None, zero_division=0)
    return {**result, **{f"f1_{star}": score for star, score in zip(STAR_LABELS, per_class)}}


def fit_and_score(matrix, labels, holdout, truth, kind, strength, power):
    estimator = classifier(kind, strength, power, labels)
    estimator.fit(matrix, labels)
    return scores(truth, estimator.predict(holdout))


def fit_features(name, fit, holdout):
    vectorizer = feature_union(name)
    X = vectorizer.fit_transform(fit.text)
    return vectorizer, X, vectorizer.transform(holdout.text)


def row(stage, feature, kind, strength, power, cap, seed, frame, metrics):
    return {"stage": stage, "feature": feature, "classifier": kind, "C": strength,
            "weight_power": power, "cap_5": cap, "seed": seed, "train_rows": len(frame),
            "train_5": int(frame.rating.eq(5).sum()), **metrics}


def run(train, validation):
    feature_names = ("word_char", "word", "char_boundary", "word_boundary", "word_char_skip",
                     "word_char_clause", "word_char_fasttext")
    model_grid = (("LR", 0.5, 1.0), ("LR", 0.5, 0.6), ("Linear SVM", 0.25, 1.0))
    rows = []
    for name in feature_names:
        _, X, V = fit_features(name, train, validation)
        for kind, C, power in model_grid:
            metrics = fit_and_score(X, train.rating, V, validation.rating, kind, C, power)
            rows.append(row("features", name, kind, C, power, 0, SEEDS[0], train, metrics))
        print(name, f"best Validation Macro-F1 {max(item['macro_f1'] for item in rows[-3:]):.4f}",
              flush=True)

    # Compare caps using the same feature map specification and classifier settings.
    best = max(rows, key=lambda item: item["macro_f1"])
    feature, kind, C = best["feature"], best["classifier"], best["C"]
    for cap in (0, *CAPS):
        for seed in (SEEDS if cap else SEEDS[:1]):
            fit = undersample(train, cap, seed) if cap else train
            _, X, V = fit_features(feature, fit, validation)
            for power in (0.0, 0.6, 1.0):
                metrics = fit_and_score(X, fit.rating, V, validation.rating, kind, C, power)
                rows.append(row("balance", feature, kind, C, power, cap, seed, fit, metrics))
            print(f"cap={cap} seed={seed} Validation Macro-F1",
                  ", ".join(f"{item['macro_f1']:.4f}" for item in rows[-3:]), flush=True)
    return pd.DataFrame(rows)


def main():
    prepared = ROOT / "data" / "prepared"
    train, validation, test = [
        pd.read_csv(prepared / f"{name}.csv", keep_default_na=False)
        for name in ("train", "validation", "test")
    ]
    for frame in (train, validation, test):
        frame["text"] = frame.raw_text.map(light_text)

    keys = ["feature", "classifier", "C", "weight_power", "cap_5"]
    with threadpool_limits(limits=2):
        results = run(train, validation)
        ranked = results.drop_duplicates([*keys, "seed"]).groupby(keys, sort=False).macro_f1.mean()
        selected = dict(zip(keys, ranked.idxmax()))
        cap = int(selected["cap_5"])
        # Seed 42 is fixed before looking at scores. Other seeds measure stability.
        fit = undersample(train, cap, SEEDS[0]) if cap else train
        vectorizer, X, T = fit_features(selected["feature"], fit, test)
        estimator = classifier(selected["classifier"], selected["C"], selected["weight_power"], fit.rating)
        estimator.fit(X, fit.rating)
        val_metrics = scores(validation.rating, estimator.predict(vectorizer.transform(validation.text)))
        test_metrics = scores(test.rating, estimator.predict(T))
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "rating_features_validation.csv", index=False)
    test_row = row("selected", selected["feature"], selected["classifier"], selected["C"],
                   selected["weight_power"], cap, SEEDS[0], fit, test_metrics)
    test_row.update(validation_macro_f1=val_metrics["macro_f1"],
                    validation_mean_macro_f1=float(ranked.max()), test_rows=len(test))
    pd.DataFrame([test_row]).to_csv(OUT / "rating_features_test.csv", index=False)
    print(test_row, flush=True)


if __name__ == "__main__":
    main()
