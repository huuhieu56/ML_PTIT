"""Evaluation metrics and confusion matrices for sentiment predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray

from src.ml_models import Prediction
from src.review_types import Sentiment, Source

_LABELS: tuple[Sentiment, ...] = ("negative", "positive")
_LABEL_INDEX: dict[Sentiment, int] = {"negative": 0, "positive": 1}
_SOURCES: tuple[Source, ...] = ("tgdd", "vsa")


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregated accuracy, macro-F1, per-class scores, and confusion matrix."""

    accuracy: float
    macro_f1: float
    per_class: pd.DataFrame
    confusion: NDArray[np.int64]


def evaluate(predictions: Sequence[Prediction]) -> EvaluationResult:
    """Compute accuracy, macro-F1, per-class metrics, and 2x2 confusion matrix."""
    if not predictions:
        raise ValueError("Cannot evaluate empty predictions")

    seen_ids: set[str] = set()
    confusion = np.zeros((2, 2), dtype=np.int64)

    for pred in predictions:
        if pred.review_id in seen_ids:
            raise ValueError(f"Duplicate review_id in predictions: {pred.review_id}")
        seen_ids.add(pred.review_id)
        if pred.expected not in _LABEL_INDEX:
            raise ValueError(
                f"Invalid expected sentiment {pred.expected!r} for {pred.review_id}"
            )
        if pred.predicted not in _LABEL_INDEX:
            raise ValueError(
                f"Invalid predicted sentiment {pred.predicted!r} for {pred.review_id}"
            )
        true_idx = _LABEL_INDEX[pred.expected]
        pred_idx = _LABEL_INDEX[pred.predicted]
        confusion[true_idx, pred_idx] += 1

    per_class_rows: list[dict[str, object]] = []
    f1_scores: list[float] = []
    total = int(confusion.sum())

    for idx, label in enumerate(_LABELS):
        tp = int(confusion[idx, idx])
        fp = int(confusion[:, idx].sum() - tp)
        fn = int(confusion[idx, :].sum() - tp)
        support = tp + fn
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / support) if support > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        f1_scores.append(f1)
        per_class_rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    accuracy = float((confusion[0, 0] + confusion[1, 1]) / total)
    macro_f1 = float(sum(f1_scores) / len(_LABELS))
    per_class = pd.DataFrame(
        per_class_rows,
        columns=["label", "precision", "recall", "f1", "support"],
    )
    return EvaluationResult(
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion=confusion,
    )


def evaluate_by_source(predictions: Sequence[Prediction]) -> Mapping[Source, EvaluationResult]:
    """Compute evaluation metrics separately for each present review source."""
    if not predictions:
        raise ValueError("Cannot evaluate empty predictions")

    seen_ids: set[str] = set()
    grouped: dict[Source, list[Prediction]] = {"tgdd": [], "vsa": []}
    for pred in predictions:
        if pred.review_id in seen_ids:
            raise ValueError(f"Duplicate review_id in predictions: {pred.review_id}")
        seen_ids.add(pred.review_id)
        if pred.source not in grouped:
            raise ValueError(f"Unsupported source {pred.source!r} for {pred.review_id}")
        grouped[pred.source].append(pred)

    return {source: evaluate(grouped[source]) for source in _SOURCES if grouped[source]}
