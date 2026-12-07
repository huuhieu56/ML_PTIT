"""Basic text normalization, conflict resolution, and deduplication."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Sequence

from src.review_types import Issue, PreparationResult, PreparedReview, Review

_SOURCE_ORDER: dict[str, int] = {"tgdd": 0, "vsa": 1}


def review_id_sort_key(review_id: str) -> tuple[int, str, int]:
    """Return a deterministic sort key ordering by source then numeric record id."""
    source, sep, num_str = review_id.partition(":")
    if not sep:
        raise ValueError(f"Invalid review_id format: {review_id!r}")
    try:
        record_number = int(num_str)
    except ValueError as exc:
        raise ValueError(f"Invalid record number in review_id: {review_id!r}") from exc
    return (_SOURCE_ORDER.get(source, 99), source, record_number)


def _keep_priority(review: Review) -> tuple[int, int]:
    """Return priority key (lower wins): VSA test < VSA train < TGDD, then min id."""
    if review.source == "vsa" and review.upstream_split == "test":
        tier = 0
    elif review.source == "vsa" and review.upstream_split == "train":
        tier = 1
    else:
        tier = 2
    _, _, record_number = review_id_sort_key(review.review_id)
    return (tier, record_number)


def normalize_text(text: str) -> str:
    """Apply NFC normalization, lowercase, and collapse whitespace."""
    normalized = unicodedata.normalize("NFC", text).lower()
    return " ".join(normalized.split())


def prepare_reviews(reviews: Sequence[Review]) -> PreparationResult:
    """Normalize text, drop empty/conflicting groups, and deduplicate by priority."""
    seen_ids: set[str] = set()
    grouped: dict[str, list[Review]] = defaultdict(list)
    issues: list[Issue] = []

    for item in reviews:
        if item.review_id in seen_ids:
            raise ValueError(f"Duplicate input review_id: {item.review_id}")
        seen_ids.add(item.review_id)

        norm = normalize_text(item.raw_text)
        if not norm:
            issues.append(Issue(item.review_id, "empty_text", None))
            continue
        grouped[norm].append(item)

    kept_reviews: list[PreparedReview] = []
    for text, group in grouped.items():
        sentiments = {item.sentiment for item in group}
        if len(sentiments) > 1:
            for item in group:
                issues.append(Issue(item.review_id, "conflicting_sentiment", None))
            continue

        kept = min(group, key=_keep_priority)
        kept_reviews.append(PreparedReview(review=kept, text=text))
        for item in group:
            if item.review_id != kept.review_id:
                issues.append(Issue(item.review_id, "duplicate", kept.review_id))

    kept_reviews.sort(key=lambda item: review_id_sort_key(item.review.review_id))
    issues.sort(key=lambda item: review_id_sort_key(item.review_id))

    return PreparationResult(reviews=tuple(kept_reviews), issues=tuple(issues))
