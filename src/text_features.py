"""Text representations fitted inside the training pipeline."""
import re

import numpy as np
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted


def tokenize(text):
    return text.split()


class Word2VecFeatures(TransformerMixin, BaseEstimator):
    """Pool in-vocabulary token embeddings into one vector per review."""

    def __init__(self, vector_size=100, window=5, epochs=20, pooling="mean"):
        self.vector_size = vector_size
        self.window = window
        self.epochs = epochs
        self.pooling = pooling

    def fit(self, X, y=None):
        model = Word2Vec(
            sentences=[tokenize(text) for text in X], vector_size=self.vector_size,
            window=self.window, min_count=2, sg=1, epochs=self.epochs, workers=1, seed=42,
        )
        self.vectors_ = model.wv
        return self

    def transform(self, X):
        check_is_fitted(self, "vectors_")
        rows = np.zeros((len(X), self.vector_size * (3 if self.pooling == "stats" else 1)),
                        dtype=np.float32)
        for index, text in enumerate(X):
            words = [word for word in tokenize(text) if word in self.vectors_]
            if words:
                vectors = self.vectors_[words]
                parts = [vectors.mean(axis=0)]
                if self.pooling == "stats":
                    parts.extend([vectors.min(axis=0), vectors.max(axis=0)])
                rows[index] = np.concatenate(parts)
        return rows


class ReviewShape(TransformerMixin, BaseEstimator):
    """Capture length, punctuation and the structure of contrasting clauses."""

    CONTRAST = re.compile(r"\b(?:nhưng|tuy_nhiên|tuy nhiên|chỉ có|mỗi tội|mặc_dù)\b")
    NEGATION = re.compile(r"\b(?:không|chưa|chẳng|chả)\b")

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([
            np.log1p([len(text), len(tokenize(text)), text.count("."), text.count(","),
                      text.count("?"), text.count("!"), sum(char.isdigit() for char in text),
                      len(self.CONTRAST.findall(text)), len(self.NEGATION.findall(text))])
            for text in X
        ])


def word_tfidf():
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                           min_df=2, sublinear_tf=True, dtype=np.float32)


def char_tfidf():
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=85000, sublinear_tf=True, dtype=np.float32)


def word_char_tfidf():
    return FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())],
                        transformer_weights={"char": 0.8})


def pooled_word2vec():
    return make_pipeline(Word2VecFeatures(pooling="stats"), StandardScaler())


class ClassLogRatio(TransformerMixin, BaseEstimator):
    """Weight nonnegative n-grams by the smoothed binary class prevalence ratio."""

    def fit(self, X, y):
        y = np.asarray(y)
        positive = X[y == 1].sign()
        negative = X[y == 0].sign()
        pos_rate = (np.asarray(positive.sum(axis=0)).ravel() + 1) / (positive.shape[0] + 1)
        neg_rate = (np.asarray(negative.sum(axis=0)).ravel() + 1) / (negative.shape[0] + 1)
        self.log_ratio_ = np.log(pos_rate / neg_rate)
        return self

    def transform(self, X):
        check_is_fitted(self, "log_ratio_")
        return X.multiply(self.log_ratio_).tocsr()


def class_ratio_svm():
    return OneVsRestClassifier(make_pipeline(
        ClassLogRatio(), LinearSVC(C=0.15, class_weight="balanced", tol=1e-3, random_state=42),
    ))


def hybrid_features():
    return FeatureUnion([
        ("word_char", word_char_tfidf()),
        ("w2v", make_pipeline(Word2VecFeatures(epochs=15), Normalizer())),
        ("shape", make_pipeline(ReviewShape(), StandardScaler())),
    ], transformer_weights={"w2v": 0.05, "shape": 0.12})


class ReviewLogits(TransformerMixin, BaseEstimator):
    """Extract out-of-fold classifier scores for a review and its halves."""

    def __init__(self, include_svm=False):
        self.include_svm = include_svm

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.vectorizer_ = word_char_tfidf()
        # The vocabulary has no label information. Each logit excludes its own label.
        full = self.vectorizer_.fit_transform(X)
        start, end = self._halves(X)
        self.models_ = []
        self.svm_models_ = []
        y = np.asarray(y)
        n_classes = len(np.unique(y))
        columns_per_model = 3 * (1 if n_classes == 2 else n_classes)
        scores = np.empty((len(X), columns_per_model * (2 if self.include_svm else 1)))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for training, holdout in folds.split(full, y):
            model = LogisticRegression(C=2, max_iter=500, tol=1e-3, random_state=42)
            model.fit(full[training], y[training])
            parts = (full[holdout], start[holdout], end[holdout])
            scores[holdout, :columns_per_model] = self._scores(model, *parts)
            self.models_.append(model)
            if self.include_svm:
                margin_model = class_ratio_svm().fit(full[training], y[training])
                scores[holdout, columns_per_model:] = self._scores(margin_model, *parts)
                self.svm_models_.append(margin_model)
        return np.column_stack([scores, ReviewShape().transform(X)])

    def transform(self, X):
        check_is_fitted(self, "models_")
        full = self.vectorizer_.transform(X)
        start, end = self._halves(X)
        scores = [np.mean([self._scores(model, full, start, end) for model in self.models_], axis=0)]
        if getattr(self, "svm_models_", []):
            scores.append(np.mean([self._scores(model, full, start, end) for model in self.svm_models_], axis=0))
        return np.column_stack([*scores, ReviewShape().transform(X)])

    def _halves(self, X):
        tokens = [tokenize(text) for text in X]
        start = [" ".join(words[: (len(words) + 1) // 2]) for words in tokens]
        end = [" ".join(words[len(words) // 2 :]) for words in tokens]
        return self.vectorizer_.transform(start), self.vectorizer_.transform(end)

    @staticmethod
    def _scores(model, full, start, end):
        return np.column_stack([model.decision_function(part) for part in (full, start, end)])
