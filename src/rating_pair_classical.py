"""Logistic experts for star pairs with TF-IDF."""
import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.data_audit import light_text
from src.evaluation import evaluate
from src.rating_pairwise import PAIRS, pair_probabilities, select_coupling
from src.review_experiments import OUT, ROOT, lexical_features

def logistic(C):
    return LogisticRegression(C=C, max_iter=550, tol=1e-3, random_state=42)


def pair_logits(matrix, y, holdout, C):
    pairs = []
    for left, right in PAIRS:
        relevant = (y == left) | (y == right)
        model = logistic(C).fit(matrix[relevant], y[relevant] == right)
        pairs.append(model.decision_function(holdout))
    return np.column_stack(pairs)


def score_probabilities(probability, true):
    return evaluate(true, probability.argmax(axis=1) + 1, "rating")


def main():
    train, val, test = [pd.read_csv(ROOT / "data" / "prepared" / f"{split}.csv", keep_default_na=False)
                        for split in ("train", "validation", "test")]
    lexical = lexical_features()
    with threadpool_limits(limits=2):
        matrices = [lexical.fit_transform(train.raw_text.map(light_text)),
                    lexical.transform(val.raw_text.map(light_text)),
                    lexical.transform(test.raw_text.map(light_text))]
        X, V, T = matrices
        feature = "TF-IDF"
        priors = (train.rating.value_counts(normalize=True).sort_index()).to_numpy()
        index = train.rating.to_numpy() - 1
        combined_close = len(val)
        rows, candidates = [], []
        both = vstack([V, T], format="csr")
        star_logits = logistic(0.7).fit(X, index).decision_function(both)
        pair_scores = pair_logits(X, index, both, 0.8)
        _, strength, power, confidence = select_coupling(
            star_logits[:combined_close], pair_scores[:combined_close], priors, val.rating,
        )
        global_probability = pair_probabilities(star_logits, pair_scores, priors, strength, power, confidence)
        global_plain = pair_probabilities(star_logits, pair_scores, priors, 0.0, power)
        for name, probs in [("LR đa lớp", global_plain), ("LR cặp sao", global_probability)]:
            row = {"feature": feature, "model": name, "pair_strength": strength if name == "LR cặp sao" else 0.0,
                   "prior_power": power, **score_probabilities(probs[:combined_close], val.rating)}
            rows.append(row)
            candidates.append((row, probs[combined_close:]))
            print(row, flush=True)
    selected, predictions = max(candidates, key=lambda entry: entry[0]["macro_f1"])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "rating_pair_classical_validation.csv", index=False)
    pd.DataFrame([{"feature": selected["feature"], "model": selected["model"],
                   "validation_macro_f1": selected["macro_f1"],
                   **score_probabilities(predictions, test.rating)}]).to_csv(
        OUT / "rating_pair_classical_test.csv", index=False,
    )


if __name__ == "__main__":
    main()
