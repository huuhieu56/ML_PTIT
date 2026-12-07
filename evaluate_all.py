"""Export validation comparisons and test reports for the selected models."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data_loader import prepare_vietnamese_dataset, PREPARED_DIR
from src.error_analysis import plot_confusion_matrix, extract_error_cases

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"


def main():
    _, _, test = prepare_vietnamese_dataset()
    data = json.loads((REPORTS_DIR / "ml_results.json").read_text())
    manifest = json.loads((PREPARED_DIR / "split_manifest.json").read_text())
    if data.get("split_manifest") != manifest:
        raise ValueError("Data split changed: rerun train_ml.py before evaluation.")
    for task in ("sentiment", "rating"):
        results = data[f"vi_{task}"]
        for split in ("validation", "test"):
            rows = [{"Model": name, **score} for name, score in results[split].items()]
            table = pd.DataFrame(rows).drop(columns="confusion_matrix", errors="ignore")
            filename = f"benchmark_vi_{task}.csv" if split == "validation" else f"test_vi_{task}.csv"
            table.to_csv(REPORTS_DIR / filename, index=False)
        selected = results["selected_model"]
        model = joblib.load(ROOT / "models" / f"ml_vi_{task}_{selected}.joblib")
        pred = model.predict(test.clean_text)
        label_map = {0: "Negative", 1: "Neutral", 2: "Positive"} if task == "sentiment" else {i: f"{i} star" for i in range(1, 6)}
        labels = list(label_map)
        plot_confusion_matrix(confusion_matrix(test[task], pred, labels=labels),
                             list(label_map.values()), f"Test {task}: {selected}",
                             str(REPORTS_DIR / "figures" / f"cm_vi_{task}.png"))
        errors = extract_error_cases(test.raw_text, test[task], pred, label_map)
        (REPORTS_DIR / f"vi_{task}_error_cases.json").write_text(
            json.dumps(errors, ensure_ascii=False, indent=2) + "\n")
    print("Saved validation benchmarks and selected-model test reports.")


if __name__ == "__main__":
    main()
