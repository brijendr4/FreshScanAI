"""CPU inference using the project's saved Keras models and manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODEL_DIR / "model_manifest.json"


def load_models(
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, dict[str, Any]]:
    import tensorflow as tf

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("models")
    if not isinstance(entries, list):
        raise ValueError(f"Model manifest has no models list: {manifest_path}")

    selected: dict[str, dict[str, Any]] = {}
    preferred = {
        "recognition": "recognition_mobilenetv2.keras",
        "freshness": "freshness_mobilenetv2.keras",
    }
    for task, model_file in preferred.items():
        matching = [
            entry
            for entry in entries
            if entry.get("task") == task and entry.get("model_file") == model_file
        ]
        if not matching:
            raise FileNotFoundError(
                f"Manifest has no configured {task} model ({model_file})."
            )
        entry = matching[0]
        path_name = entry.get("model_file")
        if not isinstance(path_name, str) or Path(path_name).name != path_name:
            raise ValueError(f"Invalid model file entry for {task}.")
        model_path = MODEL_DIR / path_name
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        model = tf.keras.models.load_model(model_path, compile=False)
        classes = entry.get("classes")
        input_config = entry.get("input")
        if not isinstance(classes, list) or not classes:
            raise ValueError(f"Model class labels are missing for {task}.")
        if not isinstance(input_config, dict):
            raise ValueError(f"Model input configuration is missing for {task}.")
        image_size = input_config.get("image_size")
        if (
            not isinstance(image_size, list)
            or len(image_size) != 2
            or not all(isinstance(dimension, int) for dimension in image_size)
        ):
            raise ValueError(f"Invalid model image size for {task}.")
        expected_shape = (None, image_size[0], image_size[1], 3)
        if tuple(model.input_shape) != expected_shape:
            raise ValueError(
                f"{task} model input shape {model.input_shape} "
                f"does not match manifest {expected_shape}."
            )
        if int(model.output_shape[-1]) != len(classes):
            raise ValueError(
                f"{task} model output count does not match manifest class labels."
            )
        selected[task] = {
            "model": model,
            "model_file": model_path.name,
            "classes": classes,
            "image_size": (image_size[0], image_size[1]),
        }
    return selected


def _predict_one(
    image: Image.Image,
    model_info: dict[str, Any],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    import tensorflow as tf

    width, height = model_info["image_size"]
    resized = image.convert("RGB").resize(
        (width, height),
        Image.Resampling.BILINEAR,
    )
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    with tf.device("/CPU:0"):
        probabilities = np.asarray(
            model_info["model"].predict(batch, verbose=0), dtype=np.float64
        )
    if probabilities.shape != (1, len(model_info["classes"])):
        raise ValueError(f"Unexpected model output shape: {probabilities.shape}")
    values = probabilities[0]
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Model returned invalid probabilities.")
    if not np.isclose(values.sum(), 1.0, atol=1e-3):
        raise ValueError("Model output is not a probability distribution.")
    indices = np.argsort(values)[::-1][: min(top_k, len(values))]
    return [
        {"label": model_info["classes"][int(index)], "confidence": float(values[index])}
        for index in indices
    ]


def predict_image(
    image: Image.Image, models: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    if "recognition" not in models or "freshness" not in models:
        raise ValueError("Both recognition and freshness models must be loaded.")
    recognition_predictions = _predict_one(image, models["recognition"])
    freshness_predictions = _predict_one(image, models["freshness"], top_k=2)
    return {
        "recognition": recognition_predictions[0],
        "recognition_top_predictions": recognition_predictions,
        "freshness": freshness_predictions[0],
        "freshness_predictions": freshness_predictions,
        "recognition_status": (
            "confident" if recognition_predictions[0]["confidence"] >= 0.70 else "low_confidence"
        ),
        "freshness_status": (
            "confident" if freshness_predictions[0]["confidence"] >= 0.65 else "low_confidence"
        ),
        "recognition_model": models["recognition"]["model_file"],
        "freshness_model": models["freshness"]["model_file"],
    }
