"""Audit review overlap without fitting a vocabulary or using holdout labels."""
import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import HashingVectorizer

from src.downloads import download_cached

VISFD_URL = "https://huggingface.co/datasets/visolex/ViSFD/resolve/7923cbb5dd0ae95d8016828accceb70e4a22daa5/ViSFD.csv"
VISFD_HASH = "ad199416688961e67c22542dd741171932d86f6c7ef067af4ae3a2d01908fc22"
HELPFUL_COUNT = re.compile(r"^\s*hữu ích\s*\(\s*\d+\s*\)\s*", re.IGNORECASE)


def load_visfd(path):
    local = download_cached(VISFD_URL, path)
    if hashlib.sha256(local.read_bytes()).hexdigest() != VISFD_HASH:
        raise ValueError(f"Checksum mismatch for {local}")
    return pd.read_csv(local)


def light_text(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    normalized = HELPFUL_COUNT.sub("", normalized)
    normalized = re.sub(r"https?://\S+|www\.\S+|<[^>]+>", " ", normalized)
    return " ".join(normalized.split())


def overlap_key(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", HELPFUL_COUNT.sub("", normalized)))


def overlap_groups(texts, similarity=0.92):
    """Group punctuation duplicates and long reviews with high character overlap."""
    keys = [overlap_key(text) for text in texts]
    exact, left, right = {}, [], []
    for index, key in enumerate(keys):
        if not key:
            continue
        if key in exact:
            left.append(index)
            right.append(exact[key])
        else:
            exact[key] = index

    long_ids = np.array([i for key, i in exact.items() if len(key.split()) >= 6], dtype=int)
    if len(long_ids):
        features = HashingVectorizer(
            analyzer="char", ngram_range=(3, 5), n_features=2 ** 19, alternate_sign=False,
            binary=True, dtype=np.float32,
        ).transform([keys[i] for i in long_ids])
        transposed = features.T.tocsr()
        for offset in range(0, len(long_ids), 192):
            matches = (features[offset:offset + 192] @ transposed).tocoo()
            rows = matches.row + offset
            keep = (matches.data >= similarity) & (rows < matches.col)
            left.extend(long_ids[rows[keep]])
            right.extend(long_ids[matches.col[keep]])
    graph = coo_matrix((np.ones(len(left), dtype=np.int8), (left, right)), shape=(len(keys), len(keys)))
    return connected_components(graph, directed=False)[1]
