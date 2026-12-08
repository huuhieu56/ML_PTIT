"""CSV loading and raw record validation for TGDD and VSA review sources."""

from __future__ import annotations

import csv
from pathlib import Path

from src.review_types import (
    Issue,
    LoadResult,
    Rating,
    Review,
    Sentiment,
    Source,
    UpstreamSplit,
)

_RATING_MAP: dict[str, Rating] = {
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
}
_UPSTREAM_SPLITS: dict[str, UpstreamSplit] = {
    "train": "train",
    "test": "test",
}
_REQUIRED_COLUMNS: dict[Source, tuple[str, ...]] = {
    "tgdd": ("product_name", "stars", "content"),
    "vsa": ("comment", "label", "split"),
}


def rating_to_sentiment(rating: Rating) -> Sentiment:
    """Map a 1-5 star rating to binary sentiment (1-2 negative, 3-5 positive)."""
    if rating in (1, 2):
        return "negative"
    if rating in (3, 4, 5):
        return "positive"
    raise ValueError(f"Invalid rating: {rating!r}")


def _validate_header(header: list[str], path: Path, source: Source) -> dict[str, int]:
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column name in CSV header")
    required = _REQUIRED_COLUMNS[source]
    missing = [col for col in required if col not in header]
    if missing:
        raise ValueError(f"{path}: missing required CSV column(s): {', '.join(missing)}")
    return {name: index for index, name in enumerate(header)}


def load_reviews(path: Path, source: Source) -> LoadResult:
    """Load and validate raw reviews from a UTF-8 CSV file for a given source."""
    if source not in _REQUIRED_COLUMNS:
        raise ValueError(f"Unsupported source: {source!r}")

    reviews: list[Review] = []
    issues: list[Issue] = []
    record_number = 0

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"{path}: CSV file is missing a header row") from exc

            col_index = _validate_header(header, path, source)
            expected_width = len(header)

            while True:
                record_number += 1
                try:
                    row = next(reader)
                except StopIteration:
                    break

                if len(row) != expected_width:
                    raise ValueError(
                        f"{path} (record {record_number}): expected {expected_width} "
                        f"fields, got {len(row)}"
                    )

                review_id = f"{source}:{record_number}"
                if source == "tgdd":
                    raw_text = row[col_index["content"]]
                    rating_str = row[col_index["stars"]].strip()
                    product_raw = row[col_index["product_name"]].strip()
                    product_name: str | None = product_raw or None
                    upstream_split: UpstreamSplit | None = None
                    split_valid = True
                else:
                    raw_text = row[col_index["comment"]]
                    rating_str = row[col_index["label"]].strip()
                    split_str = row[col_index["split"]].strip()
                    product_name = None
                    upstream_split = _UPSTREAM_SPLITS.get(split_str)
                    split_valid = upstream_split is not None

                rating = _RATING_MAP.get(rating_str)
                if rating is None:
                    issues.append(Issue(review_id, "invalid_rating", None))
                    continue
                if not split_valid:
                    issues.append(Issue(review_id, "invalid_split", None))
                    continue
                if not raw_text.strip():
                    issues.append(Issue(review_id, "empty_text", None))
                    continue

                reviews.append(
                    Review(
                        review_id=review_id,
                        source=source,
                        raw_text=raw_text,
                        rating=rating,
                        sentiment=rating_to_sentiment(rating),
                        product_name=product_name,
                        upstream_split=upstream_split,
                    )
                )
    except (UnicodeDecodeError, csv.Error) as exc:
        location = f" (record {record_number})" if record_number > 0 else ""
        raise ValueError(f"{path}{location}: malformed CSV: {exc}") from exc

    return LoadResult(reviews=tuple(reviews), issues=tuple(issues))
