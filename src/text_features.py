"""Text tokenization and feature extraction for BoW, TF-IDF, and Word2Vec."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from gensim.models import KeyedVectors, Word2Vec  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import (  # type: ignore[import-untyped]
    CountVectorizer,
    TfidfVectorizer,
)

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)

FeatureKind = Literal["bow", "tfidf", "word2vec"]


@dataclass(frozen=True)
class BowConfig:
    """Configuration for Bag-of-Words count vectors."""

    ngram_range: tuple[int, int] = (1, 1)
    min_df: int = 2


@dataclass(frozen=True)
class TfidfConfig:
    """Configuration for TF-IDF weighted sparse vectors."""

    ngram_range: tuple[int, int] = (1, 1)
    min_df: int = 2
    smooth_idf: bool = False
    sublinear_tf: bool = False


@dataclass(frozen=True)
class Word2VecConfig:
    """Configuration for Skip-gram Word2Vec averaged document embeddings."""

    vector_size: int = 100
    window: int = 5
    min_count: int = 2
    epochs: int = 20
    seed: int = 42


FeatureConfig: TypeAlias = BowConfig | TfidfConfig | Word2VecConfig


@dataclass(frozen=True)
class FittedFeatures:
    """Fitted text vectorizer or word embeddings bound to a feature config."""

    kind: FeatureKind
    config: FeatureConfig
    encoder: CountVectorizer | TfidfVectorizer | KeyedVectors
    n_features: int


FeatureMatrix: TypeAlias = csr_matrix | NDArray[np.float32]


@dataclass(frozen=True)
class FeatureBatch:
    """Transformed feature matrix and per-row out-of-vocabulary indicators."""

    matrix: FeatureMatrix
    unrepresented: tuple[bool, ...]


def tokenize(text: str) -> tuple[str, ...]:
    """Split normalized text into contiguous Unicode alphanumeric tokens."""
    if not text:
        return ()
    return tuple(TOKEN_PATTERN.findall(text))


def _validate_ngram_range(ngram_range: tuple[int, int], kind: FeatureKind) -> None:
    if len(ngram_range) != 2:
        raise ValueError(f"{kind}: ngram_range must have 2 elements, got {ngram_range!r}")
    min_n, max_n = ngram_range
    if min_n < 1 or max_n < min_n:
        raise ValueError(
            f"{kind}: invalid ngram_range {ngram_range!r}; expected 1 <= min_n <= max_n"
        )


def _fit_sparse_vectorizer(
    train_texts: Sequence[str],
    config: BowConfig | TfidfConfig,
    kind: FeatureKind,
) -> FittedFeatures:
    _validate_ngram_range(config.ngram_range, kind)
    if config.min_df < 1:
        raise ValueError(f"{kind}: min_df must be >= 1, got {config.min_df}")
    if not train_texts:
        raise ValueError(
            f"Empty training texts for feature kind {kind!r} with min_df={config.min_df}"
        )

    if isinstance(config, BowConfig):
        vectorizer: CountVectorizer | TfidfVectorizer = CountVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
        )
    else:
        vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
            smooth_idf=config.smooth_idf,
            sublinear_tf=config.sublinear_tf,
        )

    try:
        vectorizer.fit(train_texts)
    except ValueError as exc:
        raise ValueError(
            f"Empty vocabulary for feature kind {kind!r} with min_df={config.min_df}: {exc}"
        ) from exc

    vocab_size = len(vectorizer.vocabulary_)
    if vocab_size == 0:
        raise ValueError(
            f"Empty vocabulary for feature kind {kind!r} with min_df={config.min_df}"
        )

    return FittedFeatures(
        kind=kind,
        config=config,
        encoder=vectorizer,
        n_features=vocab_size,
    )


def _fit_word2vec(train_texts: Sequence[str], config: Word2VecConfig) -> FittedFeatures:
    if config.vector_size < 1:
        raise ValueError(f"word2vec: vector_size must be >= 1, got {config.vector_size}")
    if config.window < 1:
        raise ValueError(f"word2vec: window must be >= 1, got {config.window}")
    if config.min_count < 1:
        raise ValueError(f"word2vec: min_count must be >= 1, got {config.min_count}")
    if config.epochs < 1:
        raise ValueError(f"word2vec: epochs must be >= 1, got {config.epochs}")
    if not train_texts:
        raise ValueError(
            f"Empty training texts for feature kind 'word2vec' with min_count={config.min_count}"
        )

    tokenized = [list(tokenize(text)) for text in train_texts]
    model = Word2Vec(
        vector_size=config.vector_size,
        window=config.window,
        min_count=config.min_count,
        sg=1,
        workers=1,
        epochs=config.epochs,
        seed=config.seed,
    )
    model.build_vocab(tokenized)
    if len(model.wv) == 0:
        raise ValueError(
            f"Empty vocabulary for feature kind 'word2vec' with min_count={config.min_count}"
        )
    model.train(tokenized, total_examples=model.corpus_count, epochs=config.epochs)

    keyed_vectors: KeyedVectors = model.wv
    if not np.isfinite(keyed_vectors.vectors).all():
        raise ValueError("word2vec: trained word vectors contain non-finite values")

    return FittedFeatures(
        kind="word2vec",
        config=config,
        encoder=keyed_vectors,
        n_features=int(keyed_vectors.vector_size),
    )


def fit_features(train_texts: Sequence[str], config: FeatureConfig) -> FittedFeatures:
    """Fit a BoW, TF-IDF, or Word2Vec feature extractor on preprocessed train texts."""
    if isinstance(config, BowConfig):
        return _fit_sparse_vectorizer(train_texts, config, "bow")
    if isinstance(config, TfidfConfig):
        return _fit_sparse_vectorizer(train_texts, config, "tfidf")
    if isinstance(config, Word2VecConfig):
        return _fit_word2vec(train_texts, config)
    raise TypeError(f"Unsupported feature config: {config!r}")


def transform_features(features: FittedFeatures, texts: Sequence[str]) -> FeatureBatch:
    """Transform preprocessed texts into a sparse or dense feature matrix."""
    n_rows = len(texts)
    if features.kind in ("bow", "tfidf"):
        if not isinstance(features.encoder, (CountVectorizer, TfidfVectorizer)):
            raise TypeError(
                f"Expected CountVectorizer or TfidfVectorizer for {features.kind!r}, "
                f"got {type(features.encoder).__name__}"
            )
        if n_rows == 0:
            dtype = np.float64 if features.kind == "tfidf" else np.int64
            empty_csr = csr_matrix((0, features.n_features), dtype=dtype)
            return FeatureBatch(matrix=empty_csr, unrepresented=())

        transformed = features.encoder.transform(texts)
        matrix = transformed if isinstance(transformed, csr_matrix) else csr_matrix(transformed)
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"{features.kind}: feature matrix contains non-finite values")

        indptr = matrix.indptr
        unrepresented = tuple(bool(indptr[i] == indptr[i + 1]) for i in range(n_rows))
        return FeatureBatch(matrix=matrix, unrepresented=unrepresented)

    if features.kind == "word2vec":
        if not isinstance(features.encoder, KeyedVectors):
            raise TypeError(
                f"Expected KeyedVectors for 'word2vec', got {type(features.encoder).__name__}"
            )
        kv = features.encoder
        dense = np.zeros((n_rows, features.n_features), dtype=np.float32)
        if n_rows == 0:
            return FeatureBatch(matrix=dense, unrepresented=())

        flags: list[bool] = []
        for idx, text in enumerate(texts):
            vecs = [kv[token] for token in tokenize(text) if token in kv]
            if not vecs:
                flags.append(True)
                continue
            mean_vec = np.mean(vecs, axis=0, dtype=np.float32)
            if not np.isfinite(mean_vec).all():
                raise ValueError(f"word2vec: non-finite vector computed for row {idx}")
            dense[idx] = mean_vec
            flags.append(False)

        return FeatureBatch(matrix=dense, unrepresented=tuple(flags))

    raise ValueError(f"Unsupported feature kind: {features.kind!r}")
