"""Prepare one reproducible, deduplicated 70/15/15 split from both raw sources."""
import hashlib
import json
import unicodedata
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import clean_text, rating_to_sentiment

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
PREPARED_DIR = DATA_DIR / "prepared"
BASE_RAW_PATH = RAW_DIR / "vietnamese_sentiment_analysis.csv"
SUPPLEMENT_RAW_PATH = RAW_DIR / "tgdd_final.csv"
BASE_URL = (
    "https://huggingface.co/datasets/anotherpolarbear/vietnamese-sentiment-analysis/"
    "resolve/1f1c414a7f9777996dcf69c1487b9593bda80416"
)
SUPPLEMENT_URL = (
    "https://huggingface.co/datasets/Naut1507/Vietnamese-product-reviewss/"
    "resolve/fe1b7a4a4e33950948ae10b722a3b36ea7524fc8/raw/tgdd_final.csv"
)


SPLIT_VERSION = 2
SPLIT_NAMES = ("train", "validation", "test")


def text_key(text):
    return " ".join(unicodedata.normalize("NFC", str(text)).casefold().split())


def prepare_vietnamese_dataset(
    force_download=False, segment_words=True, *, rebuild=False, random_state=42
):
    """Return train, validation, test; ignore the raw source's historical split."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if force_download or not BASE_RAW_PATH.exists():
        parts = [pd.read_csv(f"{BASE_URL}/{split}.csv", keep_default_na=False).assign(split=split)
                 for split in ("train", "test")]
        pd.concat(parts, ignore_index=True).to_csv(BASE_RAW_PATH, index=False)
    if force_download or not SUPPLEMENT_RAW_PATH.exists():
        with urlopen(SUPPLEMENT_URL, timeout=30) as response:
            SUPPLEMENT_RAW_PATH.write_bytes(response.read())

    config = {"version": SPLIT_VERSION, "random_state": random_state,
              "segment_words": segment_words, "ratios": [0.7, 0.15, 0.15],
              "raw_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (BASE_RAW_PATH, SUPPLEMENT_RAW_PATH)},
              "preprocess_sha256": hashlib.sha256(Path(__file__).with_name("preprocess.py").read_bytes()).hexdigest()}
    paths = [PREPARED_DIR / f"{name}.csv" for name in SPLIT_NAMES]
    manifest_path = PREPARED_DIR / "split_manifest.json"
    if not (rebuild or force_download) and all(p.exists() for p in paths) and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("config") == config and manifest.get("split_sha256") == {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        }:
            return tuple(pd.read_csv(p) for p in paths)

    base = pd.read_csv(BASE_RAW_PATH).rename(columns={"comment": "raw_text", "label": "rating"})
    extra = pd.read_csv(SUPPLEMENT_RAW_PATH).rename(columns={"content": "raw_text", "stars": "rating"})
    frame = pd.concat([base[["raw_text", "rating"]].assign(source="original"),
                       extra[["raw_text", "rating"]].assign(source="tgdd")], ignore_index=True)
    input_rows = len(frame)
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    valid = frame.raw_text.notna() & frame.rating.isin(range(1, 6))
    invalid_rows = int((~valid).sum())
    frame = frame.loc[valid].copy()
    frame["rating"] = frame.rating.astype(int)
    frame["raw_key"] = frame.raw_text.map(text_key)
    print(f"[DataLoader] Preprocessing {len(frame)} reviews...", flush=True)
    # Identical raw text is normalized only once, without learning corpus statistics.
    clean_map = {text: clean_text(text, segment_words=segment_words)
                 for text in frame.raw_text.unique()}
    frame["clean_text"] = frame.raw_text.map(clean_map)
    empty = frame.raw_key.eq("") | frame.clean_text.eq("")
    empty_rows = int(empty.sum())
    frame = frame.loc[~empty].copy()

    # Quarantine conflicting labels before deduplication; never choose a label arbitrarily.
    conflicts = set(frame.groupby("raw_key").rating.nunique().loc[lambda x: x.gt(1)].index)
    clean_conflicts = set(frame.groupby("clean_text").rating.nunique().loc[lambda x: x.gt(1)].index)
    conflict_mask = frame.raw_key.isin(conflicts) | frame.clean_text.isin(clean_conflicts)
    quarantined = frame.loc[conflict_mask].copy()
    frame = frame.loc[~conflict_mask].copy()
    before_dedup = len(frame)
    # Stable source precedence: original first, then TGDD.
    frame = frame.drop_duplicates("raw_key").drop_duplicates("clean_text")
    duplicate_rows = before_dedup - len(frame)
    frame["sentiment"] = frame.rating.map(rating_to_sentiment)
    frame = frame[["raw_text", "rating", "sentiment", "clean_text", "source"]].reset_index(drop=True)
    strata = frame.source + "_" + frame.rating.astype(str)
    train, holdout = train_test_split(frame, test_size=0.30, random_state=random_state, stratify=strata)
    holdout_strata = holdout.source + "_" + holdout.rating.astype(str)
    validation, test = train_test_split(holdout, test_size=0.50, random_state=random_state,
                                       stratify=holdout_strata)
    splits = tuple(part.reset_index(drop=True) for part in (train, validation, test))
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    for path, part in zip(paths, splits):
        part.to_csv(path, index=False)
    quarantined.to_csv(PREPARED_DIR / "label_conflicts.csv", index=False)
    manifest = {"config": config, "input_rows": input_rows, "invalid_rows": invalid_rows,
                "empty_rows": empty_rows, "conflicting_rows": len(quarantined),
                "duplicate_rows_removed": duplicate_rows, "unique_rows": len(frame),
                "sizes": {name: len(part) for name, part in zip(SPLIT_NAMES, splits)},
                "split_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("[DataLoader] Saved:", manifest["sizes"], flush=True)
    return splits


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    prepare_vietnamese_dataset(rebuild=args.rebuild)
