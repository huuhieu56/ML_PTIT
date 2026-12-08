"""Tabular audit summaries for raw reviews, exclusions, splits, and text lengths."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import pandas as pd  # type: ignore[import-untyped]

from src.review_types import (
    DatasetSplit,
    Issue,
    PreparedReview,
    Review,
    Sentiment,
    Source,
    Split,
)

_SOURCES: tuple[Source, ...] = ("tgdd", "vsa")
_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
_SENTIMENTS: tuple[Sentiment, ...] = ("negative", "positive")


def summarize_raw(reviews: Sequence[Review]) -> pd.DataFrame:
    """Summarize valid raw review counts by source, upstream split, and rating."""
    columns = ["source", "upstream_split", "rating", "n"]
    if not reviews:
        return pd.DataFrame(columns=columns)

    counts: Counter[tuple[str, str, int]] = Counter(
        (
            item.source,
            item.upstream_split if item.upstream_split is not None else "unassigned",
            int(item.rating),
        )
        for item in reviews
    )
    rows = [
        {"source": source, "upstream_split": upstream_split, "rating": rating, "n": n}
        for (source, upstream_split, rating), n in sorted(counts.items())
    ]
    return pd.DataFrame(rows, columns=columns)


def summarize_issues(issues: Sequence[Issue]) -> pd.DataFrame:
    """Summarize excluded records by source and exclusion reason."""
    columns = ["source", "reason", "n"]
    if not issues:
        return pd.DataFrame(columns=columns)

    counts: Counter[tuple[str, str]] = Counter(
        (item.review_id.partition(":")[0], item.reason) for item in issues
    )
    rows = [
        {"source": source, "reason": reason, "n": n}
        for (source, reason), n in sorted(counts.items())
    ]
    return pd.DataFrame(rows, columns=columns)


def summarize_splits(splits: DatasetSplit) -> pd.DataFrame:
    """Summarize split sizes across all (source, split, label) combinations."""
    counts: Counter[tuple[Source, Split, Sentiment]] = Counter()
    for split_name in _SPLITS:
        subset = getattr(splits, split_name)
        for item in subset:
            counts[(item.review.source, split_name, item.review.sentiment)] += 1

    rows = [
        {
            "source": source,
            "split": split_name,
            "label": label,
            "n": counts[(source, split_name, label)],
        }
        for source in _SOURCES
        for split_name in _SPLITS
        for label in _SENTIMENTS
    ]
    return pd.DataFrame(rows, columns=["source", "split", "label", "n"])


def text_lengths(reviews: Sequence[PreparedReview]) -> pd.DataFrame:
    """Compute normalized character length for each prepared review."""
    columns = ["review_id", "source", "rating", "char_count"]
    if not reviews:
        return pd.DataFrame(columns=columns)

    rows = [
        {
            "review_id": item.review.review_id,
            "source": item.review.source,
            "rating": int(item.review.rating),
            "char_count": len(item.text),
        }
        for item in reviews
    ]
    return pd.DataFrame(rows, columns=columns)
