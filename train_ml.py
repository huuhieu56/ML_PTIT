"""Benchmark on Validation, refit each winner on Train + Validation and test it."""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from src.data_loader import PREPARED_DIR, prepare_vietnamese_dataset
from src.demo_models import configuration_id
from src.ml_models import (
    TARGET_MACRO_F1, evaluate, make_pipeline, select_winners, validation_benchmark,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def refit_and_save_results(scores, train, validation, test):
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    combined = pd.concat([train, validation], ignore_index=True)
    result = {
        "target_macro_f1": TARGET_MACRO_F1,
        "split_manifest": json.loads((PREPARED_DIR / "split_manifest.json").read_text()),
    }
    with threadpool_limits(limits=2):
        for task, (feature, model) in select_winners(scores).items():
            selected = configuration_id(feature, model)
            rows = scores[scores.Task.eq(task)].drop(columns="Task")
            validation_scores = {
                configuration_id(row["Feature"], row["Model"]): {
                    "feature": row["Feature"], "classifier": row["Model"],
                    "accuracy": row["Accuracy"], "macro_f1": row["Macro F1"],
                    "weighted_f1": row["Weighted F1"], "feature_time_sec": row["Feature seconds"],
                    "train_time_sec": row["Train seconds"],
                    **({"mae": row["MAE"]} if task == "rating" else {}),
                }
                for row in rows.to_dict("records")
            }
            started = time.perf_counter()
            pipeline = make_pipeline(feature, model).fit(combined.clean_text, combined[task])
            train_seconds = time.perf_counter() - started
            prediction = pipeline.predict(test.clean_text)
            test_score = evaluate(test[task], prediction, task)
            test_score["confusion_matrix"] = confusion_matrix(test[task], prediction).tolist()
            test_score["train_time_sec"] = train_seconds
            joblib.dump(pipeline, MODELS_DIR / f"ml_vi_{task}_{selected}.joblib")
            result[f"vi_{task}"] = {
                "selected_model": selected, "validation": validation_scores,
                "test": {selected: test_score}, "refit": "train+validation",
                "target_reached_on_validation": validation_scores[selected]["macro_f1"] >= TARGET_MACRO_F1,
                "target_reached_on_test": test_score["macro_f1"] >= TARGET_MACRO_F1,
            }
            print(f"{task} | {feature} + {model} | Test Macro-F1={test_score['macro_f1']:.4f}", flush=True)
    (REPORTS_DIR / "ml_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


def main():
    train, validation, test = prepare_vietnamese_dataset()
    scores = validation_benchmark(train, validation)
    refit_and_save_results(scores, train, validation, test)


if __name__ == "__main__":
    main()
