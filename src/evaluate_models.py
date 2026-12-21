"""Re-evaluate saved models on their recorded held-out test samples."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

SAVED_MODELS = (
    {
        "task": "recognition",
        "model_file": "recognition.keras",
        "metrics_file": "recognition_metrics.json",
    },
    {
        "task": "recognition",
        "model_file": "recognition_mobilenetv2.keras",
        "metrics_file": "recognition_mobilenetv2_metrics.json",
    },
    {
        "task": "recognition",
        "model_file": "recognition_mobilenetv2_augmented.keras",
        "metrics_file": "recognition_mobilenetv2_augmented_metrics.json",
    },
    {
        "task": "freshness",
        "model_file": "freshness.keras",
        "metrics_file": "freshness_metrics.json",
    },
    {
        "task": "freshness",
        "model_file": "freshness_mobilenetv2.keras",
        "metrics_file": "freshness_mobilenetv2_metrics.json",
    },
)


def evaluate_saved_model(spec: dict[str, str]) -> dict[str, Any]:
    import numpy as np
    import tensorflow as tf
    from PIL import Image

    from train_models import (
        calculate_metrics,
        calculate_metrics_by_dataset,
        load_manifest,
        sample_rows,
        target_for,
    )

    report_path = MODEL_DIR / spec["metrics_file"]
    model_path = MODEL_DIR / spec["model_file"]
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing evaluation metadata: {report_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing saved model: {model_path}")

    training_report = json.loads(report_path.read_text(encoding="utf-8"))
    if training_report["task"] != spec["task"]:
        raise ValueError(f"Task mismatch in {report_path}")

    task = spec["task"]
    rows = load_manifest(task, training_report.get("manifest_file"))
    sample_limit = int(
        training_report["sampling"]["max_per_class_per_split"]
    )
    seed = int(training_report["sampling"]["seed"]) + 2
    test_rows = sample_rows(rows, "test", sample_limit, seed)
    labels = training_report["classes"]
    label_to_id = {label: index for index, label in enumerate(labels)}
    unknown_targets = {
        target_for(task, row) for row in test_rows
    } - set(labels)
    if unknown_targets:
        raise ValueError(
            f"Test labels not present in the model class list: {sorted(unknown_targets)}"
        )

    image_width, image_height = training_report["input"]["image_size"]
    model = tf.keras.models.load_model(model_path, compile=False)
    all_predictions: list[int] = []
    all_targets: list[int] = []
    batch_size = 8
    for start in range(0, len(test_rows), batch_size):
        batch_rows = test_rows[start : start + batch_size]
        images = []
        for row in batch_rows:
            image_path = PROJECT_ROOT / row["relative_path"]
            with Image.open(image_path) as image:
                resized = image.convert("RGB").resize(
                    (image_width, image_height),
                    Image.Resampling.BILINEAR,
                )
                images.append(np.asarray(resized, dtype=np.float32))
        probabilities = model.predict(np.stack(images), verbose=0)
        if probabilities.shape != (len(batch_rows), len(labels)):
            raise ValueError(
                f"Unexpected output shape from {model_path}: {probabilities.shape}"
            )
        all_predictions.extend(np.argmax(probabilities, axis=1).tolist())
        all_targets.extend(
            label_to_id[target_for(task, row)] for row in batch_rows
        )

    metrics = calculate_metrics(
        np.asarray(all_targets, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
        len(labels),
    )
    metrics_by_dataset = calculate_metrics_by_dataset(
        test_rows,
        np.asarray(all_targets, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
    )
    domain_test_metrics = None
    if task == "recognition":
        domain_test_metrics = evaluate_rotten_banana_domain(
            model,
            labels,
            tuple(training_report["input"]["image_size"]),
        )
    saved_metrics_by_dataset = training_report.get("test_metrics_by_dataset", {})
    for dataset, saved_metrics in saved_metrics_by_dataset.items():
        if dataset not in metrics_by_dataset or not np.isclose(
            metrics_by_dataset[dataset]["accuracy"],
            saved_metrics["accuracy"],
            atol=1e-9,
        ):
            raise ValueError(
                f"Re-evaluated {dataset} accuracy does not match the saved "
                f"report for {model_path}"
            )
    saved_accuracy = float(training_report["test_metrics"]["accuracy"])
    if not np.isclose(metrics["accuracy"], saved_accuracy, atol=1e-9):
        raise ValueError(
            f"Re-evaluated accuracy {metrics['accuracy']:.6f} does not match "
            f"saved report {saved_accuracy:.6f} for {model_path}"
        )

    print(
        f"Evaluated {spec['model_file']}: {len(test_rows)} test images, "
        f"accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}",
        flush=True,
    )
    return {
        "task": task,
        "model_file": spec["model_file"],
        "backbone": training_report.get("backbone", "small_cnn"),
        "class_count": len(labels),
        "classes": labels,
        "test_sample_count": len(test_rows),
        "sampling_seed": seed,
        "metrics": metrics,
        "metrics_by_dataset": metrics_by_dataset,
        "rotten_banana_domain_test": domain_test_metrics,
        "training_metrics_match": True,
    }


def evaluate_rotten_banana_domain(
    model: Any,
    labels: list[str],
    image_size: tuple[int, int],
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    from train_models import load_manifest

    if "banana" not in labels:
        raise ValueError("The recognition model does not include the banana class.")
    banana_rows = [
        row
        for row in load_manifest("freshness")
        if row["split"] == "test"
        and row["food_name"].casefold() == "banana"
        and row["condition"].casefold() == "rotten"
    ]
    if not banana_rows:
        raise ValueError("No held-out rotten banana images are available.")

    predictions: list[int] = []
    for start in range(0, len(banana_rows), 16):
        batch_rows = banana_rows[start : start + 16]
        images = []
        for row in batch_rows:
            with Image.open(PROJECT_ROOT / row["relative_path"]) as image:
                resized = image.convert("RGB").resize(
                    image_size,
                    Image.Resampling.BILINEAR,
                )
                images.append(np.asarray(resized, dtype=np.float32))
        probabilities = model.predict(np.stack(images), verbose=0)
        predictions.extend(np.argmax(probabilities, axis=1).tolist())

    prediction_counts = Counter(labels[index] for index in predictions)
    return {
        "food_name": "Banana",
        "condition": "Rotten",
        "sample_count": len(banana_rows),
        "accuracy": prediction_counts["banana"] / len(banana_rows),
        "predicted_class_counts": dict(sorted(prediction_counts.items())),
    }


def main() -> None:
    results = [evaluate_saved_model(spec) for spec in SAVED_MODELS]
    recognition = {
        item["model_file"]: item
        for item in results
        if item["task"] == "recognition"
    }
    improvement = (
        recognition["recognition_mobilenetv2.keras"]["metrics"]["accuracy"]
        - recognition["recognition.keras"]["metrics"]["accuracy"]
    )
    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_method": (
            "Re-evaluated saved artifacts using the recorded deterministic "
            "held-out test samples; reports accuracy, macro-precision, "
            "macro-recall, macro-F1, and confusion matrices."
        ),
        "models": results,
        "comparison": {
            "recognition_accuracy_improvement_percentage_points": round(
                improvement * 100, 2
            ),
            "recognition_freshness_domain_test_metrics": recognition[
                "recognition_mobilenetv2_augmented.keras"
            ]["metrics_by_dataset"].get("freshness"),
            "rotten_banana_accuracy": {
                model_file: recognition[model_file][
                    "rotten_banana_domain_test"
                ]["accuracy"]
                for model_file in (
                    "recognition_mobilenetv2.keras",
                    "recognition_mobilenetv2_augmented.keras",
                )
            },
            "release_thresholds_defined": False,
        },
        "limitations": [
            "Held-out dataset accuracy does not guarantee real-world performance.",
            "Confidence scores have not been calibrated.",
            "The freshness dataset has Healthy and Rotten labels only.",
            "No freshness MobileNetV2 candidate model was saved.",
            "No release acceptance threshold has been defined.",
        ],
    }
    output_path = MODEL_DIR / "evaluation_summary.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Evaluation summary saved to: {output_path}", flush=True)


if __name__ == "__main__":
    main()
