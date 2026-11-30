"""Select models on validation, refit the winner on train+validation, then test."""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix
from threadpoolctl import threadpool_limits

from src.data_loader import prepare_vietnamese_dataset, PREPARED_DIR
from src.ml_models import get_pipelines

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def metrics(y_true, prediction, task):
    labels = [0, 1, 2] if task == "sentiment" else [1, 2, 3, 4, 5]
    result = {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=labels).tolist(),
    }
    if task == "rating":
        result["mae"] = float(mean_absolute_error(y_true, prediction))
    return result


def train_and_eval(lang, task, splits):
    train, validation, test = splits
    pipelines = get_pipelines()
    scores = {}
    for name, pipeline in pipelines.items():
        started = time.perf_counter()
        pipeline.fit(train.clean_text, train[task])
        score = metrics(validation[task], pipeline.predict(validation.clean_text), task)
        score["train_time_sec"] = time.perf_counter() - started
        scores[name] = score
        joblib.dump(pipeline, MODELS_DIR / f"ml_{lang}_{task}_{name}.joblib")
        print(f"{task} | {name} | validation Macro-F1={score['macro_f1']:.4f}", flush=True)

    # Choose using full-precision validation scores, never test scores.
    selected = max(scores, key=lambda name: scores[name]["macro_f1"])
    combined = pd.concat([train, validation], ignore_index=True)
    final = clone(pipelines[selected])
    started = time.perf_counter()
    final.fit(combined.clean_text, combined[task])
    test_score = metrics(test[task], final.predict(test.clean_text), task)
    test_score["train_time_sec"] = time.perf_counter() - started
    joblib.dump(final, MODELS_DIR / f"ml_{lang}_{task}_{selected}.joblib")
    print(f"{task} | selected={selected} | test Macro-F1={test_score['macro_f1']:.4f}", flush=True)
    return {"selected_model": selected, "validation": scores, "test": {selected: test_score},
            "refit": "train+validation"}


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    splits = prepare_vietnamese_dataset()
    with threadpool_limits(limits=2):
        result = {f"vi_{task}": train_and_eval("vi", task, splits)
                  for task in ("sentiment", "rating")}
    result["split_manifest"] = json.loads((PREPARED_DIR / "split_manifest.json").read_text())
    (REPORTS_DIR / "ml_results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
