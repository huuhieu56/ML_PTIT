"""Immutable domain types shared across the sentiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Source = Literal["tgdd", "vsa"]
Split = Literal["train", "validation", "test"]
UpstreamSplit = Literal["train", "test"]
Rating = Literal[1, 2, 3, 4, 5]
Sentiment = Literal["negative", "positive"]
IssueReason = Literal[
    "empty_text",
    "invalid_rating",
    "invalid_split",
    "conflicting_sentiment",
    "duplicate",
]


@dataclass(frozen=True)
class Review:
    """Validated raw review record loaded from a CSV source."""

    review_id: str
    source: Source
    raw_text: str
    rating: Rating
    sentiment: Sentiment
    product_name: str | None
    upstream_split: UpstreamSplit | None


@dataclass(frozen=True)
class PreparedReview:
    """Review after basic text normalization and deduplication."""

    review: Review
    text: str


@dataclass(frozen=True)
class Issue:
    """Audit record describing why a source record was excluded."""

    review_id: str
    reason: IssueReason
    kept_review_id: str | None


@dataclass(frozen=True)
class LoadResult:
    """Output of loading one raw CSV source."""

    reviews: tuple[Review, ...]
    issues: tuple[Issue, ...]


@dataclass(frozen=True)
class PreparationResult:
    """Output of text normalization, conflict removal, and deduplication."""

    reviews: tuple[PreparedReview, ...]
    issues: tuple[Issue, ...]


@dataclass(frozen=True)
class DatasetSplit:
    """Train, validation, and test partitions of prepared reviews."""

    train: tuple[PreparedReview, ...]
    validation: tuple[PreparedReview, ...]
    test: tuple[PreparedReview, ...]
