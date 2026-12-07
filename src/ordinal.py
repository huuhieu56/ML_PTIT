"""Ordinal probabilities from cumulative binary logistic regression."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


class OrdinalLogisticRegression(ClassifierMixin, BaseEstimator):
    """Fit P(y > k) at each cut and reweight the recovered class scores."""

    def __init__(self, C=1.0, balance=0.5):
        self.C = C
        self.balance = balance

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_weights_ = (counts / counts.max()) ** -self.balance
        self.models_ = [
            LogisticRegression(C=self.C, max_iter=500, tol=1e-3).fit(X, y > cut)
            for cut in self.classes_[:-1]
        ]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "models_")
        cumulative = np.column_stack([model.predict_proba(X)[:, 1] for model in self.models_])
        cumulative = np.minimum.accumulate(cumulative, axis=1)
        bounds = np.column_stack([np.ones(X.shape[0]), cumulative, np.zeros(X.shape[0])])
        probabilities = -np.diff(bounds, axis=1) * self.class_weights_
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
