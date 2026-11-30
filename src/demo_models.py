"""Export the five notebook configurations selected using validation scores only."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.data_loader import PREPARED_DIR, prepare_vietnamese_dataset

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "models" / "demo"
TASKS = ("sentiment", "rating")
MODEL_NAMES = {"LR": "Logistic Regression", "NB": "Naive Bayes", "SVM": "Linear SVM"}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration_id(feature, model):
    return (feature + "_" + model).lower().replace("-", "").replace(" ", "_")


def notebook_pipeline(feature, model):
    """Match the notebook estimators exactly, including raw SVM decision scores."""
    options = dict(ngram_range=(1, 2), min_df=2, max_features=10000)
    if feature == "BoW":
        vectorizer = CountVectorizer(**options)
    elif feature == "TF-IDF":
        vectorizer = TfidfVectorizer(**options, sublinear_tf=True)
    else:
        raise ValueError(f"Unknown feature: {feature}")
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    nb = MultinomialNB(alpha=0.5)
    models = {
        "NB": nb, "LR": lr,
        "SVM": LinearSVC(C=1.0, dual=False, class_weight="balanced", random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute", weights="distance", n_jobs=2),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=20, min_samples_leaf=2,
                                               class_weight="balanced", random_state=42, n_jobs=2),
        "LightGBM": LGBMClassifier(n_estimators=150, learning_rate=0.1, class_weight="balanced",
                                   random_state=42, verbosity=-1, n_jobs=2),
        "Soft Voting": VotingClassifier(estimators=[("lr", clone(lr)), ("nb", clone(nb))], voting="soft"),
    }
    return Pipeline([("vectorizer", vectorizer), ("classifier", models[model])])


def select_configurations(scores):
    if scores.duplicated(["Feature", "Model", "Task"]).any():
        raise ValueError("Duplicate notebook validation results")
    if set(scores.Task) != set(TASKS):
        raise ValueError("Expected both notebook tasks")
    ranking = scores.pivot(index=["Feature", "Model"], columns="Task", values="Macro F1")
    if ranking.isna().any().any() or len(ranking) < 5:
        raise ValueError("Expected at least five complete configurations")
    ranking["mean_macro_f1"] = ranking[list(TASKS)].mean(axis=1)
    return ranking.reset_index().sort_values(
        ["mean_macro_f1", "Feature", "Model"], ascending=[False, True, True]
    ).head(5).reset_index(drop=True)


def evaluate(y, pred, task):
    result = {"accuracy": float(accuracy_score(y, pred)),
              "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
              "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0))}
    if task == "rating":
        result["mae"] = float(mean_absolute_error(y, pred))
    return result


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
    with threadpool_limits(limits=2):
        for row in ranking.itertuples():
            feature, model = row.Feature, row.Model
            config_id = configuration_id(feature, model)
            entry = {"id": config_id, "feature": feature, "model": model,
                     "label": f"{feature} + {MODEL_NAMES.get(model, model)}",
                     "mean_validation_macro_f1": row.mean_macro_f1, "tasks": {}}
            for task in TASKS:
                pipeline = notebook_pipeline(feature, model)
                pipeline.fit(train.clean_text, train[task])
                val_score = evaluate(validation[task], pipeline.predict(validation.clean_text), task)
                expected = scores[(scores.Feature == feature) & (scores.Model == model) & (scores.Task == task)].iloc[0]
                for metric, column in [("macro_f1", "Macro F1"), ("accuracy", "Accuracy")]:
                    if not np.isclose(val_score[metric], expected[column], atol=1e-7, rtol=0):
                        raise ValueError(f"Notebook results do not match current data/config: {feature}, {model}, {task}")
                final = clone(pipeline).fit(refit.clean_text, refit[task])
                test_score = evaluate(test[task], final.predict(test.clean_text), task)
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
