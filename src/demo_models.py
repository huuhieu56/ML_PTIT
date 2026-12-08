"""Model artifact persistence and single-comment inference for the Streamlit demo."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]

from src.abbreviations import validate_abbreviation_entries
from src.ml_models import ModelConfig, TrainedModel, predict_texts
from src.preprocess import normalize_text
from src.review_types import Sentiment
from src.text_features import FittedFeatures

ARTIFACT_SCHEMA_VERSION = 1
_EXPECTED_LABELS: tuple[Sentiment, ...] = ("negative", "positive")


def save_model(model: TrainedModel, path: Path) -> None:
    """Atomically serialize a trained sentiment model artifact with schema metadata."""
    validated_abbr = validate_abbreviation_entries(
        model.abbreviations,
        context=model.config.candidate_id,
    )
    payload = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "labels": _EXPECTED_LABELS,
        "config": model.config,
        "features": model.features,
        "estimator": model.estimator,
        "abbreviations": validated_abbr,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        joblib.dump(payload, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_model(path: Path) -> TrainedModel:
    """Load and validate a serialized sentiment model artifact."""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    try:
        payload = joblib.load(path)
    except Exception as exc:
        raise ValueError(f"{path}: failed to load model artifact: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{path}: model artifact must be a dict")

    schema_version = payload.get("schema_version")
    if type(schema_version) is not int or schema_version != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported artifact schema_version: {schema_version!r}")

    labels = payload.get("labels")
    if tuple(labels) != _EXPECTED_LABELS if isinstance(labels, (list, tuple)) else True:
        raise ValueError(f"{path}: unexpected label domain {labels!r}")

    config = payload.get("config")
    if not isinstance(config, ModelConfig):
        raise ValueError(f"{path}: invalid model config in artifact")

    features = payload.get("features")
    if not isinstance(features, FittedFeatures):
        raise ValueError(f"{path}: invalid fitted features in artifact")

    estimator = payload.get("estimator")
    if not isinstance(estimator, Pipeline):
        raise ValueError(f"{path}: invalid estimator pipeline in artifact")

    classes = getattr(estimator, "classes_", None)
    if classes is None or tuple(str(cls) for cls in classes) != _EXPECTED_LABELS:
        raise ValueError(f"{path}: incompatible estimator classes {classes!r}")

    abbreviations = validate_abbreviation_entries(
        payload.get("abbreviations"),
        context=str(path),
    )

    return TrainedModel(
        config=config,
        features=features,
        estimator=estimator,
        abbreviations=abbreviations,
    )


def predict_text(model: TrainedModel, text: str) -> tuple[Sentiment, bool]:
    """Normalize a single comment and return its predicted sentiment and OOV flag."""
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError("Input text cannot be empty after normalization")
    return predict_texts(model, [normalized])[0]
