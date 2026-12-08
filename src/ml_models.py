"""Model configuration, training, prediction, and validation-based selection."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from scipy.sparse import issparse  # type: ignore[import-untyped]
from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-untyped]
from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from sklearn.svm import LinearSVC  # type: ignore[import-untyped]

from src.abbreviations import expand_abbreviations, validate_abbreviation_entries
from src.review_types import PreparedReview, Sentiment, Source
from src.text_features import (
    BowConfig,
    FeatureConfig,
    FeatureKind,
    FeatureMatrix,
    FittedFeatures,
    TfidfConfig,
    Word2VecConfig,
    fit_features,
    transform_features,
)

ModelFamily = Literal["logistic_regression", "svm_linear", "random_forest"]

_SENTIMENTS: tuple[Sentiment, ...] = ("negative", "positive")
_REQUIRED_FEATURE_KINDS: frozenset[FeatureKind] = frozenset({"bow", "tfidf", "word2vec"})


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameter and feature configuration for one candidate classifier."""

    candidate_id: str
    features: FeatureConfig
    family: ModelFamily
    c: float | None
    seed: int


@dataclass(frozen=True)
class TrainedModel:
    """Trained pipeline bound to its feature extractor and abbreviation table."""

    config: ModelConfig
    features: FittedFeatures
    estimator: Pipeline
    abbreviations: dict[str, str]


@dataclass(frozen=True)
class Prediction:
    """Single-record model prediction with ground truth and coverage flag."""

    review_id: str
    source: Source
    expected: Sentiment
    predicted: Sentiment
    unrepresented: bool


def candidate_configs(*, seed: int = 42) -> tuple[ModelConfig, ...]:
    """Return the seven round-one candidate configurations in fixed order."""
    return (
        ModelConfig(
            candidate_id="bow_logistic",
            features=BowConfig(),
            family="logistic_regression",
            c=1.0,
            seed=seed,
        ),
        ModelConfig(
            candidate_id="bow_linear_svm",
            features=BowConfig(),
            family="svm_linear",
            c=1.0,
            seed=seed,
        ),
        ModelConfig(
            candidate_id="tfidf_logistic",
            features=TfidfConfig(),
            family="logistic_regression",
            c=1.0,
            seed=seed,
        ),
        ModelConfig(
            candidate_id="tfidf_linear_svm",
            features=TfidfConfig(),
            family="svm_linear",
            c=1.0,
            seed=seed,
        ),
        ModelConfig(
            candidate_id="word2vec_logistic",
            features=Word2VecConfig(seed=seed),
            family="logistic_regression",
            c=1.0,
            seed=seed,
        ),
        ModelConfig(
            candidate_id="word2vec_linear_svm",
            features=Word2VecConfig(seed=seed),
            family="svm_linear",
            c=1.0,
            seed=seed,
        ),
        ModelConfig(
            candidate_id="word2vec_random_forest",
            features=Word2VecConfig(seed=seed),
            family="random_forest",
            c=None,
            seed=seed,
        ),
    )


def _assert_finite_matrix(matrix: FeatureMatrix, context: str) -> None:
    values = matrix.data if issparse(matrix) else matrix
    if not np.isfinite(values).all():
        raise ValueError(f"{context}: feature matrix contains non-finite values")


def _validate_model_config(config: ModelConfig) -> None:
    if not config.candidate_id or not config.candidate_id.strip():
        raise ValueError("ModelConfig.candidate_id must be a non-empty string")
    if config.family in ("logistic_regression", "svm_linear"):
        if config.c is None or not np.isfinite(config.c) or config.c <= 0:
            raise ValueError(
                f"{config.candidate_id}: positive finite C is required for {config.family!r}, "
                f"got {config.c!r}"
            )
    elif config.family == "random_forest":
        if config.c is not None:
            raise ValueError(
                f"{config.candidate_id}: c must be None for 'random_forest', got {config.c!r}"
            )
    else:
        raise ValueError(f"{config.candidate_id}: unsupported model family {config.family!r}")


def _build_pipeline(config: ModelConfig, feature_kind: FeatureKind) -> Pipeline:
    steps: list[tuple[str, object]] = []
    if feature_kind == "word2vec" and config.family in ("logistic_regression", "svm_linear"):
        steps.append(("scaler", StandardScaler()))

    if config.family == "logistic_regression":
        assert config.c is not None
        classifier: object = LogisticRegression(
            C=float(config.c),
            max_iter=2000,
            random_state=config.seed,
        )
    elif config.family == "svm_linear":
        assert config.c is not None
        classifier = LinearSVC(
            C=float(config.c),
            random_state=config.seed,
        )
    else:
        classifier = RandomForestClassifier(
            n_estimators=200,
            random_state=config.seed,
        )

    steps.append(("classifier", classifier))
    return Pipeline(steps)


def majority_label(train: Sequence[PreparedReview]) -> Sentiment:
    """Return the most frequent training sentiment, breaking ties toward 'negative'."""
    if not train:
        raise ValueError("Cannot compute majority label from empty training set")
    counts: Counter[Sentiment] = Counter()
    for item in train:
        sentiment = item.review.sentiment
        if sentiment not in _SENTIMENTS:
            raise ValueError(f"Unsupported sentiment label: {sentiment!r}")
        counts[sentiment] += 1
    if counts["negative"] >= counts["positive"]:
        return "negative"
    return "positive"


def predict_majority(
    label: Sentiment,
    rows: Sequence[PreparedReview],
) -> tuple[Prediction, ...]:
    """Predict a constant majority sentiment for each review in input order."""
    if label not in _SENTIMENTS:
        raise ValueError(f"Unsupported majority sentiment label: {label!r}")
    if not rows:
        return ()

    seen_ids: set[str] = set()
    predictions: list[Prediction] = []
    for item in rows:
        rid = item.review.review_id
        if rid in seen_ids:
            raise ValueError(f"Duplicate review_id in rows: {rid}")
        seen_ids.add(rid)
        if item.review.sentiment not in _SENTIMENTS:
            raise ValueError(f"Unsupported expected sentiment for {rid}: {item.review.sentiment!r}")
        predictions.append(
            Prediction(
                review_id=rid,
                source=item.review.source,
                expected=item.review.sentiment,
                predicted=label,
                unrepresented=False,
            )
        )
    return tuple(predictions)


def fit_model(
    train: Sequence[PreparedReview],
    config: ModelConfig,
    *,
    abbreviations: Mapping[str, str],
) -> TrainedModel:
    """Fit feature extractor and classifier strictly on training reviews."""
    _validate_model_config(config)
    if not train:
        raise ValueError(f"{config.candidate_id}: training set cannot be empty")

    seen_ids: set[str] = set()
    labels: list[Sentiment] = []
    for item in train:
        rid = item.review.review_id
        if rid in seen_ids:
            raise ValueError(f"{config.candidate_id}: duplicate review_id in training set: {rid}")
        seen_ids.add(rid)
        sentiment = item.review.sentiment
        if sentiment not in _SENTIMENTS:
            raise ValueError(
                f"{config.candidate_id}: invalid sentiment {sentiment!r} for {rid}"
            )
        labels.append(sentiment)

    if set(labels) != set(_SENTIMENTS):
        raise ValueError(
            f"{config.candidate_id}: training set must contain both 'negative' and 'positive' classes"
        )

    copied_abbr = validate_abbreviation_entries(
        dict(abbreviations),
        context=config.candidate_id,
    )
    expanded_texts = [expand_abbreviations(item.text, copied_abbr) for item in train]

    try:
        fitted_features = fit_features(expanded_texts, config.features)
        train_batch = transform_features(fitted_features, expanded_texts)
        _assert_finite_matrix(train_batch.matrix, config.candidate_id)
    except ValueError as exc:
        if config.candidate_id in str(exc):
            raise
        raise ValueError(f"{config.candidate_id}: {exc}") from exc

    pipeline = _build_pipeline(config, fitted_features.kind)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            pipeline.fit(train_batch.matrix, labels)
        except ConvergenceWarning as exc:
            raise ValueError(
                f"{config.candidate_id}: estimator failed to converge: {exc}"
            ) from exc
        except Exception as exc:
            raise ValueError(f"{config.candidate_id}: estimator fit failed: {exc}") from exc

    return TrainedModel(
        config=config,
        features=fitted_features,
        estimator=pipeline,
        abbreviations=copied_abbr,
    )


def predict_texts(
    model: TrainedModel,
    texts: Sequence[str],
) -> tuple[tuple[Sentiment, bool], ...]:
    """Expand normalized texts, transform features, and return (label, unrepresented) pairs."""
    if not texts:
        return ()

    expanded_texts = [expand_abbreviations(text, model.abbreviations) for text in texts]
    batch = transform_features(model.features, expanded_texts)
    _assert_finite_matrix(batch.matrix, model.config.candidate_id)
    raw_preds = model.estimator.predict(batch.matrix)

    results: list[tuple[Sentiment, bool]] = []
    for raw_label, unrep in zip(raw_preds, batch.unrepresented, strict=True):
        label_str = str(raw_label)
        if label_str == "negative":
            sentiment: Sentiment = "negative"
        elif label_str == "positive":
            sentiment = "positive"
        else:
            raise ValueError(
                f"{model.config.candidate_id}: predicted label out of domain: {raw_label!r}"
            )
        results.append((sentiment, bool(unrep)))
    return tuple(results)


def predict(model: TrainedModel, rows: Sequence[PreparedReview]) -> tuple[Prediction, ...]:
    """Predict sentiment for prepared reviews while preserving input order."""
    if not rows:
        return ()

    seen_ids: set[str] = set()
    texts: list[str] = []
    for item in rows:
        rid = item.review.review_id
        if rid in seen_ids:
            raise ValueError(f"Duplicate review_id in rows: {rid}")
        seen_ids.add(rid)
        if item.review.sentiment not in _SENTIMENTS:
            raise ValueError(
                f"Unsupported expected sentiment for {rid}: {item.review.sentiment!r}"
            )
        texts.append(item.text)

    pairs = predict_texts(model, texts)
    return tuple(
        Prediction(
            review_id=item.review.review_id,
            source=item.review.source,
            expected=item.review.sentiment,
            predicted=pred_label,
            unrepresented=unrep,
        )
        for item, (pred_label, unrep) in zip(rows, pairs, strict=True)
    )


def select_model(
    models: Sequence[TrainedModel],
    validation: Sequence[PreparedReview],
) -> tuple[TrainedModel, pd.DataFrame]:
    """Select the trained candidate with highest validation macro-F1 (ties keep first)."""
    from src.evaluation import evaluate

    if not models:
        raise ValueError("Candidate model list cannot be empty")
    if not validation:
        raise ValueError("Validation set cannot be empty")

    seen_ids: set[str] = set()
    feature_kinds: set[FeatureKind] = set()
    for model in models:
        cid = model.config.candidate_id
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate_id in models: {cid}")
        seen_ids.add(cid)
        feature_kinds.add(model.features.kind)

    missing_kinds = _REQUIRED_FEATURE_KINDS - feature_kinds
    if missing_kinds:
        raise ValueError(
            "Candidate models must include all feature kinds; missing: "
            f"{', '.join(sorted(missing_kinds))}"
        )

    rows: list[dict[str, object]] = []
    best_model: TrainedModel | None = None
    best_macro_f1 = -1.0

    for model in models:
        preds = predict(model, validation)
        metrics = evaluate(preds)
        unrep_rate = sum(1 for item in preds if item.unrepresented) / len(preds)
        rows.append(
            {
                "candidate_id": model.config.candidate_id,
                "feature_kind": model.features.kind,
                "macro_f1": metrics.macro_f1,
                "accuracy": metrics.accuracy,
                "unrepresented_rate": unrep_rate,
            }
        )
        if best_model is None or metrics.macro_f1 > best_macro_f1:
            best_macro_f1 = metrics.macro_f1
            best_model = model

    assert best_model is not None
    summary = pd.DataFrame(
        rows,
        columns=[
            "candidate_id",
            "feature_kind",
            "macro_f1",
            "accuracy",
            "unrepresented_rate",
        ],
    )
    return best_model, summary
