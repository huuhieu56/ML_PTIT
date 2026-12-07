"""Compare Word2Vec and TF-IDF + Word2Vec on the alternate rating datasets."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from scipy.sparse import hstack
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits

from src.rating_datasets import (
    AMAZON_LARGE, MODELS, OUT, amazon_splits, balanced_sample, english_features,
    english_tokens, feature_text, shopee_splits,
)
from src.rating_features import classifier, scores
from src.review_experiments import lexical_features, words
from src.text_features import Word2VecFeatures


def compare(scenario, language, train, validation, test, with_title=False):
    with threadpool_limits(limits=2):
        tokenizer = words if language == "vi" else english_tokens
        texts = [feature_text(part, with_title, redact=with_title)
                 for part in (train, validation, test)]
        tokens = [part.map(lambda text: " ".join(tokenizer(text))) for part in texts]
        embedding = Word2VecFeatures(epochs=12, pooling="stats").fit(tokens[0])
        vectors = [embedding.transform(part) for part in tokens]
        scaler = StandardScaler().fit(vectors[0])
        word2vec = [scaler.transform(matrix) for matrix in vectors]

        lexical = lexical_features() if language == "vi" else english_features()
        sparse = [lexical.fit_transform(texts[0]), lexical.transform(texts[1]),
                  lexical.transform(texts[2])]
        normalize = Normalizer()
        hybrid = [hstack([text, 0.35 * normalize.transform(dense)], format="csr")
                  for text, dense in zip(sparse, vectors)]

        trials, results = [], []
        for feature, (X, V, T) in (("Word2Vec", word2vec), ("TF-IDF + Word2Vec", hybrid)):
            candidates = []
            for kind, C in MODELS:
                model = classifier(kind, C, 1.0, train.rating).fit(X, train.rating)
                metadata = dict(scenario=scenario, feature=feature, train_rows=len(train), model=kind, C=C)
                validation_scores = scores(validation.rating, model.predict(V))
                trials.append({**metadata, "validation_rows": len(validation), **validation_scores})
                candidates.append((validation_scores["macro_f1"], model, metadata))
            score, selected, metadata = max(candidates, key=lambda item: item[0])
            test_scores = scores(test.rating, selected.predict(T))
            results.append({**metadata, "test_rows": len(test), "validation_macro_f1": score, **test_scores})
            print(scenario, feature, f"Validation {score:.2%}, Test {test_scores['macro_f1']:.2%}", flush=True)
        return trials, results


def main():
    train, validation, test, _ = shopee_splits()
    amazon, val_en, test_en, _ = amazon_splits()
    matched = balanced_sample(amazon, len(train))
    expanded = balanced_sample(amazon, AMAZON_LARGE)
    arguments = [
        ("Shopee body", "vi", train, validation, test, False),
        ("Amazon EN matched body", "en", matched, val_en, test_en, False),
        ("Amazon EN expanded body", "en", expanded, val_en, test_en, False),
        ("Amazon EN expanded title + body redacted", "en", expanded, val_en, test_en, True),
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(compare, *args) for args in arguments]
        runs = [job.result() for job in jobs]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row for trial, _ in runs for row in trial]).to_csv(
        OUT / "rating_datasets_word2vec_validation.csv", index=False)
    pd.DataFrame([row for _, tests in runs for row in tests]).to_csv(
        OUT / "rating_datasets_word2vec_test.csv", index=False)


if __name__ == "__main__":
    main()
