"""Train small CPU-friendly baseline classifiers from prepared manifests."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
MODEL_DIR = PROJECT_ROOT / "models"
TASKS = ("recognition", "freshness")


def load_manifest(
    task: str, manifest_file: str | None = None
) -> list[dict[str, str]]:
    manifest_name = manifest_file or f"{task}.csv"
    if Path(manifest_name).name != manifest_name:
        raise ValueError(f"Invalid manifest file name: {manifest_name}")
    manifest_path = MANIFEST_DIR / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run src\\prepare_data.py first."
        )
    with manifest_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    return rows


def sample_rows(
    rows: list[dict[str, str]],
    split: str,
    max_per_class: int,
    seed: int,
) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            grouped[(row["label"], row["dataset"])].append(row)
    if not grouped:
        raise ValueError(f"Manifest contains no rows for split {split!r}.")

    rng = random.Random(seed)
    sampled: list[dict[str, str]] = []
    for group in sorted(grouped):
        examples = grouped[group]
        rng.shuffle(examples)
        sampled.extend(examples[:max_per_class])
    rng.shuffle(sampled)
    return sampled


def target_for(task: str, row: dict[str, str]) -> str:
    return row["label"] if task == "recognition" else row["condition"]


def calculate_metrics(
    labels: Any, predictions: Any, class_count: int
) -> dict[str, Any]:
    import numpy as np

    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive,
        matrix.sum(axis=0),
        out=np.zeros(class_count, dtype=np.float64),
        where=matrix.sum(axis=0) != 0,
    )
    recall = np.divide(
        true_positive,
        matrix.sum(axis=1),
        out=np.zeros(class_count, dtype=np.float64),
        where=matrix.sum(axis=1) != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(class_count, dtype=np.float64),
        where=(precision + recall) != 0,
    )
    return {
        "accuracy": float(true_positive.sum() / max(1, matrix.sum())),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
    }


def calculate_metrics_by_dataset(
    rows: list[dict[str, str]],
    labels: Any,
    predictions: Any,
) -> dict[str, dict[str, Any]]:
    import numpy as np

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped_indices[row["dataset"]].append(index)
    target_values = np.asarray(labels)
    predicted_values = np.asarray(predictions)
    return {
        dataset: {
            "sample_count": len(indices),
            "accuracy": float(
                np.mean(target_values[indices] == predicted_values[indices])
            ),
        }
        for dataset, indices in sorted(grouped_indices.items())
    }


def build_model(
    tf: Any, image_size: int, class_count: int, backbone_name: str
) -> Any:
    layers: list[Any] = [
        tf.keras.layers.Input(shape=(image_size, image_size, 3)),
    ]

    if backbone_name == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(image_size, image_size, 3),
            include_top=False,
            weights="imagenet",
        )
        backbone.trainable = False
        layers.extend(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1),
                backbone,
                tf.keras.layers.GlobalAveragePooling2D(name="feature_pool"),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.Dense(class_count, activation="softmax"),
            ]
        )
    else:
        layers.extend(
            [
                tf.keras.layers.Rescaling(1.0 / 255.0),
                tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.Dense(class_count, activation="softmax"),
            ]
        )

    return tf.keras.Sequential(
        layers,
        name=f"{backbone_name}_{class_count}_class_classifier",
    )


def train(args: argparse.Namespace) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

    import numpy as np
    import tensorflow as tf
    from PIL import Image

    tf.config.threading.set_intra_op_parallelism_threads(args.cpu_threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(args.seed)

    manifest_file = (
        "recognition_augmented.csv"
        if args.include_freshness_domain
        else f"{args.task}.csv"
    )
    rows = load_manifest(args.task, manifest_file)
    labels = sorted(
        {
            target_for(args.task, row)
            for row in rows
            if row["split"] == "train"
        }
    )
    label_to_id = {label: index for index, label in enumerate(labels)}
    split_rows = {
        split: sample_rows(rows, split, args.max_per_class, args.seed + index)
        for index, split in enumerate(("train", "validation", "test"))
    }
    for split, examples in split_rows.items():
        missing_labels = set(labels) - {
            target_for(args.task, row) for row in examples
        }
        if missing_labels:
            raise ValueError(
                f"{split} split is missing classes: {sorted(missing_labels)}"
            )

    image_size = args.image_size

    def decode_resize(path_tensor: Any) -> Any:
        raw_path = (
            path_tensor.numpy()
            if hasattr(path_tensor, "numpy")
            else path_tensor
        )
        path = raw_path.decode("utf-8")
        with Image.open(PROJECT_ROOT / path) as image:
            image = image.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
            return np.asarray(image, dtype=np.uint8)

    def build_dataset(
        examples: list[dict[str, str]],
        *,
        training: bool,
        batch_size: int | None = None,
    ) -> Any:
        paths = [row["relative_path"] for row in examples]
        targets = np.asarray(
            [label_to_id[target_for(args.task, row)] for row in examples],
            dtype=np.int32,
        )
        dataset = tf.data.Dataset.from_tensor_slices((paths, targets))

        def load_image(path: Any, target: Any) -> tuple[Any, Any]:
            image = tf.numpy_function(decode_resize, [path], tf.uint8)
            image.set_shape((image_size, image_size, 3))
            return image, target

        dataset = dataset.map(load_image, num_parallel_calls=1)
        if training:
            dataset = dataset.shuffle(
                min(len(examples), 512), seed=args.seed, reshuffle_each_iteration=True
            )
        return dataset.batch(batch_size or args.batch_size).prefetch(1)

    model = build_model(tf, image_size, len(labels), args.backbone)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_suffix = "_augmented" if args.include_freshness_domain else ""
    model_path = MODEL_DIR / f"{args.task}_{args.backbone}{model_suffix}.keras"
    print(
        f"Training {args.task}: {len(labels)} classes; "
        f"samples train/validation/test="
        f"{len(split_rows['train'])}/{len(split_rows['validation'])}/"
        f"{len(split_rows['test'])}; image={image_size}x{image_size}; "
        f"backbone={args.backbone}; batch={args.batch_size}; "
        f"epochs<={args.epochs}; CPU threads={args.cpu_threads}",
        flush=True,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )
    if args.backbone == "mobilenetv2":
        model.build((None, image_size, image_size, 3))
        feature_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=model.get_layer("feature_pool").output,
        )

        def extract_features(
            examples: list[dict[str, str]], *, training: bool
        ) -> tuple[Any, Any]:
            feature_batches = []
            target_batches = []
            dataset = build_dataset(
                examples,
                training=training,
                batch_size=max(args.batch_size, 16),
            )
            for images, targets in dataset:
                feature_batches.append(
                    np.asarray(feature_model(images, training=training))
                )
                target_batches.append(np.asarray(targets))
            return np.concatenate(feature_batches), np.concatenate(target_batches)

        print(
            "Precomputing frozen MobileNetV2 features in memory "
            "(two augmented training views; no image copies).",
            flush=True,
        )
        training_features, training_targets = zip(
            *(
                extract_features(split_rows["train"], training=True)
                for _ in range(2)
            )
        )
        cached_train_features = np.concatenate(training_features)
        cached_train_targets = np.concatenate(training_targets)
        validation_features, validation_targets = extract_features(
            split_rows["validation"],
            training=False,
        )
        test_features, test_targets = extract_features(
            split_rows["test"],
            training=False,
        )

        classifier = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(cached_train_features.shape[1],)),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.Dense(len(labels), activation="softmax"),
            ],
            name=f"{args.backbone}_{len(labels)}_class_head",
        )
        classifier.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=args.learning_rate
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        history = classifier.fit(
            cached_train_features,
            cached_train_targets,
            validation_data=(validation_features, validation_targets),
            batch_size=max(args.batch_size, 16),
            epochs=args.epochs,
            callbacks=[early_stopping],
            shuffle=True,
            verbose=2,
        )
        model.layers[-1].set_weights(classifier.layers[-1].get_weights())
        predictions = classifier.predict(
            test_features,
            batch_size=max(args.batch_size, 16),
            verbose=0,
        )
    else:
        history = model.fit(
            build_dataset(split_rows["train"], training=True),
            validation_data=build_dataset(
                split_rows["validation"],
                training=False,
            ),
            epochs=args.epochs,
            callbacks=[early_stopping],
            shuffle=False,
            verbose=2,
        )
        test_targets = np.asarray(
            [label_to_id[target_for(args.task, row)] for row in split_rows["test"]],
            dtype=np.int32,
        )
        predictions = model.predict(
            build_dataset(split_rows["test"], training=False),
            verbose=0,
        )

    test_metrics = calculate_metrics(
        test_targets, np.argmax(predictions, axis=1), len(labels)
    )
    test_metrics_by_dataset = calculate_metrics_by_dataset(
        split_rows["test"],
        test_targets,
        np.argmax(predictions, axis=1),
    )
    model.save(model_path)

    report = {
        "task": args.task,
        "model": model.name,
        "model_file": model_path.name,
        "manifest_file": manifest_file,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": {
            "image_size": [image_size, image_size],
            "channels": 3,
            "color_mode": "RGB",
            "normalization": (
                "pixel values scaled to [-1, 1] in model"
                if args.backbone == "mobilenetv2"
                else "pixel values divided by 255 in model"
            ),
        },
        "classes": labels,
        "backbone": args.backbone,
        "pretrained_weights": (
            "ImageNet"
            if args.backbone == "mobilenetv2"
            else None
        ),
        "sampling": {
            "seed": args.seed,
            "max_per_class_per_split": args.max_per_class,
            "counts": {key: len(value) for key, value in split_rows.items()},
        },
        "training": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history.history["loss"]),
            "best_validation_accuracy": float(
                max(history.history.get("val_accuracy", [0.0]))
            ),
            "batch_size": args.batch_size,
            "optimizer": "Adam",
            "framework_version": tf.__version__,
            "device": "CPU",
        },
        "test_metrics": test_metrics,
        "test_metrics_by_dataset": test_metrics_by_dataset,
        "limitations": [
            (
                "Frozen ImageNet MobileNetV2 features with a project-specific "
                "classification head; not a production model."
                if args.backbone == "mobilenetv2"
                else "Small CNN trained from scratch; not a production model."
            ),
            "Confidence values are not calibrated and are not guarantees.",
            (
                "Freshness dataset labels are Healthy and Rotten only; "
                "no intermediate freshness class is represented."
                if args.task == "freshness"
                else "Recognition is limited to the listed dataset classes."
            ),
        ],
    }
    report_path = MODEL_DIR / f"{args.task}_{args.backbone}{model_suffix}_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}", flush=True)
    print(f"Saved evaluation report: {report_path}", flush=True)
    print(
        "Held-out test metrics: "
        + json.dumps(
            {
                key: value
                for key, value in test_metrics.items()
                if key != "confusion_matrix"
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train one small CPU-only image classification baseline."
    )
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument(
        "--backbone",
        choices=("mobilenetv2", "small_cnn"),
        default="mobilenetv2",
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-freshness-domain",
        action="store_true",
        help=(
            "For recognition only, train/evaluate with mapped fruit images "
            "from the freshness dataset using its existing splits."
        ),
    )
    args = parser.parse_args()

    if args.include_freshness_domain and args.task != "recognition":
        parser.error("--include-freshness-domain is only valid for recognition")
    if args.image_size < 32 or args.max_per_class < 1:
        parser.error("--image-size must be >=32 and --max-per-class must be >=1")
    if args.batch_size < 1 or args.epochs < 1 or args.cpu_threads < 1:
        parser.error("batch size, epochs, and CPU threads must be >=1")
    train(args)


if __name__ == "__main__":
    main()
