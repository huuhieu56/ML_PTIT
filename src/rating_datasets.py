"""Test five-star text classifiers on independent Vietnamese and English corpora."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

from src.data_audit import light_text, overlap_groups, overlap_key
from src.rating_features import classifier, scores
from src.review_experiments import OUT, ROOT, SPLITS, lexical_features
from src.downloads import download_cached


CACHE = ROOT / "models/rating_datasets"
SHOPEE_URL = (
    "https://raw.githubusercontent.com/vilochaoqsqs-coder/AI-Shopee-Sentiment-Analysis/"
    "0402b8a67a92e0668ef71de474a7e843850e8971/data/raw/shopee_reviews_dataset.jsonl"
)
SHOPEE_SHA256 = "9e9c1c19b68c9d758ad5b006ae65777f97fce0f6b8ed8bbd75fe368321c11270"
AMAZON_URL = (
    "https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi/resolve/"
    "a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85/en"
)
SEED = 42
TARGET = 0.70
AMAZON_LARGE = 30000
MODELS = (("LR", 0.5), ("LR", 2.0), ("Linear SVM", 0.25))
ENGLISH_STAR_MENTION = re.compile(
    r"\b(?:[1-5]|one|two|three|four|five)\s*[-–]?\s*stars?\b|\b[1-5]\s*/\s*5\b",
    re.IGNORECASE,
)


def label_counts(frame):
    return {str(label): int(count) for label, count in frame.rating.value_counts().sort_index().items()}


def add_text_keys(frame):
    frame = frame.dropna(subset=["raw_text", "rating"]).copy()
    frame["key"] = frame.raw_text.map(overlap_key)
    return frame[frame.rating.isin(range(1, 6)) & frame.key.ne("")].reset_index(drop=True)


def shopee_splits():
    path = download_cached(SHOPEE_URL, CACHE / "shopee.jsonl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHOPEE_SHA256:
        raise ValueError("Shopee JSONL does not match the published original fingerprint")
    raw = pd.read_json(path, lines=True).rename(columns={"review": "raw_text"})
    frame = add_text_keys(raw)
    frame["group"] = overlap_groups(frame.raw_text)
    consistent = frame.groupby("group").rating.transform("nunique").eq(1)
    unique = frame[consistent].drop_duplicates("group")
    train, held = train_test_split(unique, test_size=0.30, stratify=unique.rating, random_state=SEED)
    validation, test = train_test_split(held, test_size=0.50, stratify=held.rating, random_state=SEED)
    audit = dict(raw_counts=label_counts(raw), valid_rows=len(frame), conflicting_rows=int((~consistent).sum()),
                 duplicate_rows=int(consistent.sum()) - len(unique),
                 splits={name: label_counts(part) for name, part in zip(SPLITS, (train, validation, test))})
    for part in (train, validation, test):
        assert not part.group.duplicated().any()
    assert len(set(train.group) | set(validation.group) | set(test.group)) == len(unique)
    return train, validation, test, audit


def amazon_splits():
    frames = []
    manifest = {}
    for split in SPLITS:
        filename = f"{split}.jsonl.gz"
        path = download_cached(f"{AMAZON_URL}/{filename}?download=true", CACHE / f"amazon_en_{filename}")
        raw = pd.read_json(path, lines=True, compression="gzip").rename(
            columns={"review_body": "raw_text", "review_title": "title", "stars": "rating"})
        if not raw.language.eq("en").all():
            raise ValueError(f"Amazon {split} contains non-English reviews")
        manifest[split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "raw_counts": label_counts(raw)}
        frames.append(add_text_keys(raw))
    train, validation, test = frames
    # Preserve eligible official Test rows. Remove their normalized bodies from earlier splits.
    validation = validation[~validation.key.isin(test.key)]
    heldout_keys = set(validation.key) | set(test.key)
    train = train[~train.key.isin(heldout_keys)]
    train = train[train.groupby("key").rating.transform("nunique").eq(1)].drop_duplicates("key")
    for name, part in zip(SPLITS, (train, validation, test)):
        manifest[name]["usable_counts"] = label_counts(part)
    return train, validation, test, manifest


def balanced_sample(frame, size):
    """Allocate training samples as evenly as possible across the five stars."""
    each, extra = divmod(size, 5)
    return pd.concat([
        group.sample(n=each + (int(star) <= extra), random_state=SEED)
        for star, group in frame.groupby("rating", sort=True)
    ]).sort_index()


def english_tokens(text):
    return re.findall(r"\w+(?:['’]\w+)?|[^\w\s]", text)


def english_features():
    params = dict(sublinear_tf=True, dtype=np.float32)
    return FeatureUnion([
        ("word", TfidfVectorizer(tokenizer=english_tokens, token_pattern=None, ngram_range=(1, 3),
                                 min_df=2, max_features=75000, **params)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, max_features=65000, **params)),
    ], transformer_weights={"char": 0.8})


def feature_text(part, with_title, redact=False):
    body = part.raw_text.map(light_text)
    if redact:
        body = body.str.replace(ENGLISH_STAR_MENTION, " ", regex=True)
    if with_title:
        title = part.title.fillna("").map(light_text)
        if redact:
            title = title.str.replace(ENGLISH_STAR_MENTION, " ", regex=True)
        return title + " . " + body
    return body


def benchmark(name, language, train, validation, test, with_title=False, redact=False):
    vectorizer = lexical_features() if language == "vi" else english_features()
    X = vectorizer.fit_transform(feature_text(train, with_title, redact))
    V = vectorizer.transform(feature_text(validation, with_title, redact))
    settings = [("Majority", 0.0, 0.0), *((kind, C, 1.0) for kind, C in MODELS)]
    rows = []
    fitted = []
    for kind, C, power in settings:
        model = (DummyClassifier(strategy="most_frequent") if kind == "Majority" else
                 classifier(kind, C, power, train.rating))
        model.fit(X, train.rating)
        meta = dict(scenario=name, language=language, with_title=with_title,
                    train_rows=len(train), model=kind, C=C)
        metrics = scores(validation.rating, model.predict(V))
        rows.append({**meta, "validation_rows": len(validation), **metrics})
        fitted.append(model)
        print(name, kind, C, f"Validation {metrics['macro_f1']:.2%}", flush=True)
    choice = max(range(1, len(rows)), key=lambda i: rows[i]["macro_f1"])
    T = vectorizer.transform(feature_text(test, with_title, redact))
    selected = rows[choice]
    predictions = fitted[choice].predict(T)
    columns = ["scenario", "language", "with_title", "train_rows", "model", "C"]
    test_row = {**{key: selected[key] for key in columns}, "validation_macro_f1": selected["macro_f1"],
                "test_rows": len(test), **scores(test.rating, predictions)}
    if with_title:
        explicit = (test.title.str.contains(ENGLISH_STAR_MENTION, na=False) |
                    test.raw_text.str.contains(ENGLISH_STAR_MENTION, na=False)).to_numpy()
        test_row.update(test_rows_without_explicit_star=int((~explicit).sum()),
                        macro_f1_without_explicit_star=scores(
                            test.rating[~explicit], predictions[~explicit])["macro_f1"])
    print(name, f"Test {test_row['macro_f1']:.2%}", flush=True)
    return rows, test_row


def main():
    with threadpool_limits(limits=2):
        train, val, test, shopee = shopee_splits()
        validation, shopee_result = benchmark("Shopee body", "vi", train, val, test)
        result = [shopee_result]
        audit = {"shopee": shopee}
        if shopee_result["macro_f1"] < TARGET:
            english, val_en, test_en, amazon = amazon_splits()
            matched = balanced_sample(english, len(train))
            expanded = balanced_sample(english, AMAZON_LARGE)
            audit["amazon_en"] = {**amazon, "matched_counts": label_counts(matched),
                                  "expanded_counts": label_counts(expanded)}
            for name, subset, title, redact in [
                ("Amazon EN matched body", matched, False, False),
                ("Amazon EN expanded body", expanded, False, False),
                ("Amazon EN expanded title + body", expanded, True, False),
                ("Amazon EN expanded title + body redacted", expanded, True, True),
            ]:
                metrics, selected = benchmark(name, "en", subset, val_en, test_en, title, redact)
                validation.extend(metrics)
                result.append(selected)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rating_datasets_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(validation).to_csv(OUT / "rating_datasets_validation.csv", index=False)
    pd.DataFrame(result).to_csv(OUT / "rating_datasets_test.csv", index=False)


if __name__ == "__main__":
    main()
