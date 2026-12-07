"""Metrics shared by the classical and neural review experiments."""
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error


def evaluate(y, pred, task):
    result = {"accuracy": float(accuracy_score(y, pred)),
              "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
              "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0))}
    if task == "rating":
        result["mae"] = float(mean_absolute_error(y, pred))
    return result
