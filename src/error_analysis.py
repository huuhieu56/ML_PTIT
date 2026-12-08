"""Error frequency aggregation and traceable misclassified sample extraction."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

import pandas as pd  # type: ignore[import-untyped]

from src.ml_models import Prediction
from src.preprocess import review_id_sort_key
from src.review_types import PreparedReview, Sentiment, Source

_SENTIMENTS: frozenset[Sentiment] = frozenset({"negative", "positive"})
_SOURCES: frozenset[Source] = frozenset({"tgdd", "vsa"})


def error_pairs(predictions: Sequence[Prediction]) -> pd.DataFrame:
    """Count misclassified (source, expected, predicted) tuples sorted by descending count."""
    columns = ["source", "expected", "predicted", "n"]
    seen_ids: set[str] = set()
    counts: Counter[tuple[Source, Sentiment, Sentiment]] = Counter()

    for pred in predictions:
        if pred.review_id in seen_ids:
            raise ValueError(f"Duplicate review_id in predictions: {pred.review_id}")
        seen_ids.add(pred.review_id)
        if pred.source not in _SOURCES:
            raise ValueError(f"Unsupported source {pred.source!r} for {pred.review_id}")
        if pred.expected not in _SENTIMENTS or pred.predicted not in _SENTIMENTS:
            raise ValueError(
                f"Invalid sentiment label for {pred.review_id}: "
                f"expected={pred.expected!r}, predicted={pred.predicted!r}"
            )
        if pred.expected != pred.predicted:
            counts[(pred.source, pred.expected, pred.predicted)] += 1

    if not counts:
        return pd.DataFrame(columns=columns)

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1], item[0][2]))
    rows = [
        {
            "source": source,
            "expected": expected,
            "predicted": predicted,
            "n": count,
        }
        for (source, expected, predicted), count in ordered
    ]
    return pd.DataFrame(rows, columns=columns)


def sample_errors(
    predictions: Sequence[Prediction],
    rows: Sequence[PreparedReview],
    *,
    per_pair: int = 3,
) -> pd.DataFrame:
    """Join misclassified predictions with original text and sample up to per_pair per group."""
    if per_pair < 1:
        raise ValueError(f"per_pair must be >= 1, got {per_pair}")

    columns = ["review_id", "source", "raw_text", "expected", "predicted"]

    row_by_id: dict[str, PreparedReview] = {}
    for item in rows:
        rid = item.review.review_id
        if rid in row_by_id:
            raise ValueError(f"Duplicate review_id in rows: {rid}")
        row_by_id[rid] = item

    seen_pred_ids: set[str] = set()
    grouped: dict[tuple[Source, Sentiment, Sentiment], list[tuple[Prediction, PreparedReview]]] = (
        defaultdict(list)
    )

    for pred in predictions:
        rid = pred.review_id
        if rid in seen_pred_ids:
            raise ValueError(f"Duplicate review_id in predictions: {rid}")
        seen_pred_ids.add(rid)
        if rid not in row_by_id:
            raise ValueError(f"Missing review_id in rows: {rid}")
        row_item = row_by_id[rid]
        if row_item.review.source != pred.source:
            raise ValueError(
                f"Source mismatch for {rid}: prediction={pred.source!r}, "
                f"row={row_item.review.source!r}"
            )
        if pred.expected not in _SENTIMENTS or pred.predicted not in _SENTIMENTS:
            raise ValueError(
                f"Invalid sentiment label for {rid}: "
                f"expected={pred.expected!r}, predicted={pred.predicted!r}"
            )
        if pred.expected != pred.predicted:
            grouped[(pred.source, pred.expected, pred.predicted)].append((pred, row_item))

    if not grouped:
        return pd.DataFrame(columns=columns)

    sampled_rows: list[dict[str, object]] = []
    for key in sorted(grouped.keys(), key=lambda k: (-len(grouped[k]), k[0], k[1], k[2])):
        items = sorted(grouped[key], key=lambda pair: review_id_sort_key(pair[0].review_id))
        for pred, row_item in items[:per_pair]:
            sampled_rows.append(
                {
                    "review_id": pred.review_id,
                    "source": pred.source,
                    "raw_text": row_item.review.raw_text,
                    "expected": pred.expected,
                    "predicted": pred.predicted,
                }
            )

    return pd.DataFrame(sampled_rows, columns=columns)
