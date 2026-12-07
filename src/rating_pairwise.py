"""Couple binary star comparisons to a five-class probability distribution."""
from itertools import combinations

import numpy as np
from sklearn.metrics import f1_score

STRENGTHS = (0.0, 0.15, 0.4, 1.0, 4.0)
PRIOR_POWERS = (0.0, 0.25, 0.5)
PAIRS = tuple(combinations(range(5), 2))
INCIDENCE = np.eye(5)[[right for _, right in PAIRS]] - np.eye(5)[[left for left, _ in PAIRS]]
LEFT = np.array([left for left, _ in PAIRS])
RIGHT = np.array([right for _, right in PAIRS])


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def pair_probabilities(stars, pairs, priors, strength=1.0, prior_power=0.0, weight_by_confidence=True):
    """Project pair log-odds onto consistent class scores, anchored to the multiclass head."""
    if strength:
        probabilities = softmax(stars)
        weights = np.sqrt(probabilities[:, LEFT] * probabilities[:, RIGHT])
        if weight_by_confidence:
            weights /= weights.mean(axis=1, keepdims=True).clip(min=1e-10)
        else:
            weights = np.ones_like(weights)
        residual = np.clip(pairs, -14, 14) - stars @ INCIDENCE.T
        weighted = INCIDENCE[None, :, :] * weights[:, :, None]
        system = np.eye(5)[None, :, :] + strength * (INCIDENCE.T @ weighted)
        rhs = strength * (weighted.transpose(0, 2, 1) @ residual[:, :, None])
        stars = stars + np.linalg.solve(system, rhs).squeeze(-1)
    return softmax(stars - prior_power * np.log(priors))


def select_coupling(stars, pairs, priors, labels):
    best = (-1.0, 0.0, 0.0, True)
    for power in PRIOR_POWERS:
        for strength in STRENGTHS:
            for weighted in (True, False) if strength else (True,):
                pred = pair_probabilities(stars, pairs, priors, strength, power, weighted).argmax(1) + 1
                score = f1_score(labels, pred, average="macro")
                if score > best[0]:
                    best = (float(score), strength, power, weighted)
    return best
