"""Train-only abbreviation candidate scanning, validation, and expansion."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from src.preprocess import normalize_text, review_id_sort_key
from src.review_types import PreparedReview

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def _is_candidate_token(token: str) -> bool:
    return 1 <= len(token) <= 8 and any(ch.isalpha() for ch in token)


def scan_abbreviation_candidates(
    train: Sequence[PreparedReview],
    *,
    min_count: int = 5,
    examples_per_token: int = 3,
) -> pd.DataFrame:
    """Scan train reviews for frequent short alphanumeric tokens with letters."""
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")
    if examples_per_token < 0:
        raise ValueError(f"examples_per_token must be >= 0, got {examples_per_token}")

    columns = [
        "token",
        "occurrences",
        "review_count",
        "tgdd_review_count",
        "vsa_review_count",
        "example_ids",
    ]
    if not train:
        return pd.DataFrame(columns=columns)

    occurrences: Counter[str] = Counter()
    review_ids_by_token: dict[str, set[str]] = defaultdict(set)
    tgdd_ids_by_token: dict[str, set[str]] = defaultdict(set)
    vsa_ids_by_token: dict[str, set[str]] = defaultdict(set)

    for item in train:
        rid = item.review.review_id
        source = item.review.source
        for token in TOKEN_PATTERN.findall(item.text):
            if not _is_candidate_token(token):
                continue
            occurrences[token] += 1
            review_ids_by_token[token].add(rid)
            if source == "tgdd":
                tgdd_ids_by_token[token].add(rid)
            else:
                vsa_ids_by_token[token].add(rid)

    filtered = [
        (token, count)
        for token, count in occurrences.items()
        if count >= min_count
    ]
    if not filtered:
        return pd.DataFrame(columns=columns)

    filtered.sort(key=lambda pair: (-pair[1], pair[0]))

    rows = []
    for token, count in filtered:
        sorted_ids = sorted(review_ids_by_token[token], key=review_id_sort_key)
        rows.append(
            {
                "token": token,
                "occurrences": count,
                "review_count": len(review_ids_by_token[token]),
                "tgdd_review_count": len(tgdd_ids_by_token[token]),
                "vsa_review_count": len(vsa_ids_by_token[token]),
                "example_ids": tuple(sorted_ids[:examples_per_token]),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_abbreviations(path: Path, *, train_manifest_sha256: str) -> dict[str, str]:
    """Load and strictly validate a curated abbreviation dictionary against manifest hash."""
    raw_text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{path}: abbreviation manifest must be a JSON object")

    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(f"{path}: unsupported schema_version: {schema_version!r}")

    manifest_hash = payload.get("train_manifest_sha256")
    if not isinstance(manifest_hash, str) or manifest_hash != train_manifest_sha256:
        raise ValueError(
            f"{path}: train_manifest_sha256 mismatch "
            f"(expected {train_manifest_sha256!r}, got {manifest_hash!r})"
        )

    entries_raw = payload.get("entries")
    return validate_abbreviation_entries(entries_raw, context=str(path))


def validate_abbreviation_entries(
    entries_raw: object,
    *,
    context: str = "abbreviations",
) -> dict[str, str]:
    """Validate normalized, non-chaining abbreviation entries."""
    if not isinstance(entries_raw, Mapping):
        raise ValueError(f"{context}: 'entries' must be a mapping")

    validated: dict[str, str] = {}
    for key, value in entries_raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{context}: abbreviation key and value must be strings")
        if (
            key != normalize_text(key)
            or TOKEN_PATTERN.fullmatch(key) is None
            or not _is_candidate_token(key)
        ):
            raise ValueError(
                f"{context}: abbreviation key {key!r} must be a normalized 1-8 char token "
                "with a letter"
            )
        if not value or value != normalize_text(value):
            raise ValueError(
                f"{context}: expansion for {key!r} must be non-empty and normalized: {value!r}"
            )
        validated[key] = value

    all_keys = set(validated.keys())
    for key, value in validated.items():
        value_tokens = set(TOKEN_PATTERN.findall(value))
        chained = value_tokens & all_keys
        if chained:
            raise ValueError(
                f"{context}: expansion {value!r} for {key!r} contains dictionary key(s): "
                f"{', '.join(sorted(chained))}"
            )

    return validated


def expand_abbreviations(text: str, entries: Mapping[str, str]) -> str:
    """Replace whole Unicode alphanumeric tokens in normalized text in a single pass."""
    if not text or not entries:
        return text
    return TOKEN_PATTERN.sub(lambda match: entries.get(match.group(0), match.group(0)), text)
