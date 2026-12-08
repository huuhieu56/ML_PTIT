"""Stratified dataset splitting, leakage validation, and manifest persistence."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.preprocess import review_id_sort_key
from src.review_types import DatasetSplit, PreparedReview, Sentiment, Source, Split

_SOURCES: tuple[Source, ...] = ("tgdd", "vsa")
_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
_SENTIMENTS: tuple[Sentiment, ...] = ("negative", "positive")


def validate_splits(splits: DatasetSplit) -> None:
    """Validate class coverage, uniqueness, and VSA upstream holdout isolation."""
    seen_ids: dict[str, Split] = {}
    seen_texts: dict[str, Split] = {}
    counts: Counter[tuple[Source, Split, Sentiment]] = Counter()

    for split_name in _SPLITS:
        subset: tuple[PreparedReview, ...] = getattr(splits, split_name)
        for item in subset:
            review = item.review
            if review.review_id in seen_ids:
                raise ValueError(
                    f"Duplicate review_id across/within splits: {review.review_id} "
                    f"({seen_ids[review.review_id]} and {split_name})"
                )
            seen_ids[review.review_id] = split_name

            if item.text in seen_texts:
                raise ValueError(
                    f"Duplicate normalized text across/within splits: {review.review_id} "
                    f"({seen_texts[item.text]} and {split_name})"
                )
            seen_texts[item.text] = split_name

            if review.source == "vsa":
                if split_name in ("train", "validation") and review.upstream_split != "train":
                    raise ValueError(
                        f"VSA record {review.review_id} with upstream_split="
                        f"{review.upstream_split!r} cannot appear in {split_name}"
                    )
                if split_name == "test" and review.upstream_split != "test":
                    raise ValueError(
                        f"VSA record {review.review_id} with upstream_split="
                        f"{review.upstream_split!r} cannot appear in test"
                    )
            elif review.upstream_split is not None:
                raise ValueError(
                    f"TGDD record {review.review_id} has unexpected upstream_split="
                    f"{review.upstream_split!r}"
                )

            counts[(review.source, split_name, review.sentiment)] += 1

    for source in _SOURCES:
        for split_name in _SPLITS:
            for label in _SENTIMENTS:
                if counts[(source, split_name, label)] == 0:
                    raise ValueError(
                        f"Missing sentiment class {label!r} for source={source!r}, "
                        f"split={split_name!r}"
                    )


def split_reviews(reviews: Sequence[PreparedReview], *, seed: int = 42) -> DatasetSplit:
    """Split prepared reviews deterministically while preserving VSA holdout."""
    input_ids: list[str] = []
    seen_input_ids: set[str] = set()
    tgdd_groups: dict[Sentiment, list[PreparedReview]] = {"negative": [], "positive": []}
    vsa_train_groups: dict[Sentiment, list[PreparedReview]] = {
        "negative": [],
        "positive": [],
    }
    test_rows: list[PreparedReview] = []

    for item in reviews:
        rid = item.review.review_id
        if rid in seen_input_ids:
            raise ValueError(f"Duplicate input review_id: {rid}")
        seen_input_ids.add(rid)
        input_ids.append(rid)

        if item.review.source == "tgdd":
            if item.review.upstream_split is not None:
                raise ValueError(
                    f"TGDD record {rid} has unexpected upstream_split={item.review.upstream_split!r}"
                )
            tgdd_groups[item.review.sentiment].append(item)
        elif item.review.source == "vsa":
            if item.review.upstream_split == "test":
                test_rows.append(item)
            elif item.review.upstream_split == "train":
                vsa_train_groups[item.review.sentiment].append(item)
            else:
                raise ValueError(
                    f"VSA record {rid} has invalid upstream_split={item.review.upstream_split!r}"
                )
        else:
            raise ValueError(f"Unsupported source: {item.review.source!r}")

    rng = random.Random(seed)
    train_rows: list[PreparedReview] = []
    val_rows: list[PreparedReview] = []

    for source in _SOURCES:
        groups = tgdd_groups if source == "tgdd" else vsa_train_groups
        for label in _SENTIMENTS:
            group = sorted(
                groups[label], key=lambda item: review_id_sort_key(item.review.review_id)
            )
            rng.shuffle(group)
            if source == "tgdd":
                n_val = (len(group) * 15) // 100
                n_test = (len(group) * 15) // 100
                val_rows.extend(group[:n_val])
                test_rows.extend(group[n_val : n_val + n_test])
                train_rows.extend(group[n_val + n_test :])
            else:
                n_val = (len(group) * 20) // 100
                val_rows.extend(group[:n_val])
                train_rows.extend(group[n_val:])

    train_rows.sort(key=lambda item: review_id_sort_key(item.review.review_id))
    val_rows.sort(key=lambda item: review_id_sort_key(item.review.review_id))
    test_rows.sort(key=lambda item: review_id_sort_key(item.review.review_id))

    result = DatasetSplit(
        train=tuple(train_rows),
        validation=tuple(val_rows),
        test=tuple(test_rows),
    )

    output_ids = {
        item.review.review_id
        for subset in (result.train, result.validation, result.test)
        for item in subset
    }
    if output_ids != set(input_ids):
        raise ValueError("Split output IDs do not match input IDs")

    validate_splits(result)
    return result


def write_split_manifest(
    path: Path,
    splits: DatasetSplit,
    *,
    seed: int,
    raw_sha256: Mapping[Source, str],
) -> None:
    """Atomically write the reproducible split manifest JSON file."""
    missing_hashes = [src for src in _SOURCES if src not in raw_sha256]
    if missing_hashes:
        raise ValueError(f"Missing raw_sha256 entries for: {', '.join(missing_hashes)}")

    payload = {
        "schema_version": 1,
        "seed": seed,
        "raw_sha256": {source: raw_sha256[source] for source in _SOURCES},
        "splits": {
            split_name: [item.review.review_id for item in getattr(splits, split_name)]
            for split_name in _SPLITS
        },
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
