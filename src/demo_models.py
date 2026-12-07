"""Export the top notebook configurations selected using validation scores only."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data_loader import PREPARED_DIR, prepare_vietnamese_dataset
from src.ml_models import SUPERVISED_FEATURES, TASKS, evaluate, make_classifier, make_vectorizer

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "models" / "demo"
MAX_DEMO_CONFIGS = 5
MODEL_NAMES = {
    "LR": "Logistic Regression",
    "LR (C=0.1)": "Logistic Regression (C=0.1)",
    "LR (C=0.5)": "Logistic Regression (C=0.5)",
    "LR (C=4)": "Logistic Regression (C=4)",
    "SVM": "Linear SVM",
    "SVM (C=0.25)": "Linear SVM (C=0.25)",
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration_id(feature, model):
    name = (feature + "_" + model).lower().replace("đ", "d")
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name).strip("_")


def select_configurations(scores):
    if scores.duplicated(["Feature", "Model", "Task"]).any():
        raise ValueError("Duplicate notebook validation results")
    if set(scores.Task) != set(TASKS):
        raise ValueError("Expected both notebook tasks")
    ranking = scores.pivot(index=["Feature", "Model"], columns="Task", values="Macro F1")
    ranking = ranking.dropna(subset=list(TASKS))
    if ranking.empty:
        raise ValueError("Expected at least one configuration evaluated on both tasks")
    ranking["mean_macro_f1"] = ranking[list(TASKS)].mean(axis=1)
    return ranking.reset_index().sort_values(
        ["mean_macro_f1", "Feature", "Model"], ascending=[False, True, True]
    ).head(MAX_DEMO_CONFIGS).reset_index(drop=True)


def _fit_split_features(feature, train, holdout, task):
    vectorizer = make_vectorizer(feature)
    target = train[task] if feature in SUPERVISED_FEATURES else None
    X_train = vectorizer.fit_transform(train.clean_text, target)
    X_holdout = vectorizer.transform(holdout.clean_text)
    return vectorizer, X_train, X_holdout


def export_demo_assets():
    train, validation, test = prepare_vietnamese_dataset()
    scores_path = ROOT / "reports" / "notebook" / "validation_scores.csv"
    scores = pd.read_csv(scores_path)
    ranking = select_configurations(scores)
    split_manifest = json.loads((PREPARED_DIR / "split_manifest.json").read_text())
    refit = pd.concat([train, validation], ignore_index=True)
    manifest = {"selection": "mean validation Macro-F1 across sentiment and rating (equal task weights)",
                "refit": "train+validation", "split_manifest": split_manifest,
                "validation_scores_sha256": file_hash(scores_path), "configurations": []}
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    validation_features, test_features = {}, {}
    with threadpool_limits(limits=2):
        for row in ranking.itertuples():
            feature, model = row.Feature, row.Model
            config_id = configuration_id(feature, model)
            entry = {"id": config_id, "feature": feature, "model": model,
                     "label": f"{feature} + {MODEL_NAMES.get(model, model)}",
                     "mean_validation_macro_f1": row.mean_macro_f1, "tasks": {}}
            for task in TASKS:
                key = (feature, task) if feature in SUPERVISED_FEATURES else feature
                if key not in validation_features:
                    validation_features[key] = _fit_split_features(feature, train, validation, task)
                _, X_train, X_val = validation_features[key]
                classifier = make_classifier(model, feature).fit(X_train, train[task])
                val_score = evaluate(validation[task], classifier.predict(X_val), task)
                expected = scores[(scores.Feature == feature) & (scores.Model == model) & (scores.Task == task)].iloc[0]
                for metric, column in [("macro_f1", "Macro F1"), ("accuracy", "Accuracy")]:
                    if not np.isclose(val_score[metric], expected[column], atol=1e-7, rtol=0):
                        raise ValueError(f"Notebook results do not match current data/config: {feature}, {model}, {task}")
                if key not in test_features:
                    test_features[key] = _fit_split_features(feature, refit, test, task)
                vectorizer, X_refit, X_test = test_features[key]
                classifier = make_classifier(model, feature).fit(X_refit, refit[task])
                test_score = evaluate(test[task], classifier.predict(X_test), task)
                final = Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])
                path = DEMO_DIR / f"{config_id}_{task}.joblib"
                joblib.dump(final, path)
                entry["tasks"][task] = {"validation": val_score, "test": test_score,
                                         "artifact": path.name, "sha256": file_hash(path)}
                print(f"Exported {entry['label']} | {task}", flush=True)
            manifest["configurations"].append(entry)
    # Publish the manifest only after every artifact has been verified and saved.
    path = DEMO_DIR / "manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
    return manifest


if __name__ == "__main__":
    export_demo_assets()
