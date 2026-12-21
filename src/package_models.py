"""Create a verifiable manifest for saved Keras models and their reports."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_FILES = (
    "recognition_metrics.json",
    "recognition_mobilenetv2_metrics.json",
    "recognition_mobilenetv2_augmented_metrics.json",
    "freshness_metrics.json",
    "freshness_mobilenetv2_metrics.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_model_entry(report_name: str) -> dict[str, Any]:
    report_path = MODEL_DIR / report_name
    if not report_path.is_file():
        raise FileNotFoundError(f"Model report not found: {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    model_name = report.get("model_file")
    if not isinstance(model_name, str) or Path(model_name).name != model_name:
        raise ValueError(f"Invalid model_file value in {report_path}")
    model_path = MODEL_DIR / model_name
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    classes = report.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"Model report has no classes: {report_path}")
    metrics = report.get("test_metrics")
    if not isinstance(metrics, dict) or "accuracy" not in metrics:
        raise ValueError(f"Model report has no test accuracy: {report_path}")
    input_config = report.get("input")
    if not isinstance(input_config, dict):
        raise ValueError(f"Model report has no input configuration: {report_path}")

    return {
        "task": report["task"],
        "model_file": model_name,
        "model_size_bytes": model_path.stat().st_size,
        "sha256": sha256_file(model_path),
        "report_file": report_name,
        "backbone": report.get("backbone", "small_cnn"),
        "pretrained_weights": report.get("pretrained_weights"),
        "input": input_config,
        "classes": classes,
        "manifest_file": report.get("manifest_file"),
        "test_metrics": {
            key: metrics[key]
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
            if key in metrics
        },
        "test_metrics_by_dataset": report.get("test_metrics_by_dataset", {}),
        "training": report.get("training", {}),
        "limitations": report.get("limitations", []),
    }


def main() -> None:
    entries = [read_model_entry(name) for name in REPORT_FILES]
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "storage_format": "Keras v3 .keras",
        "models": entries,
        "notes": [
            "This manifest describes the local saved models; it does not bundle datasets.",
            "Model confidence values are not calibrated.",
            "Freshness predicts Healthy or Rotten only, not food safety.",
        ],
    }
    output_path = MODEL_DIR / "model_manifest.json"
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Packaged metadata for {len(entries)} models: {output_path}")
    for entry in entries:
        print(
            f"  {entry['task']}: {entry['model_file']} "
            f"({entry['model_size_bytes']:,} bytes; "
            f"test accuracy={entry['test_metrics']['accuracy']:.4f})"
        )


if __name__ == "__main__":
    main()
