"""Validate image datasets and build lightweight CSV manifests."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_NAMES = ("train", "validation", "test")
MANIFEST_FIELDS = (
    "dataset",
    "split",
    "label",
    "food_name",
    "condition",
    "relative_path",
    "width",
    "height",
)
DEFAULT_IMAGE_SIZE = (224, 224)
FRESHNESS_LABEL_ALIASES = {"bellpepper": "bell pepper", "grape": "grapes"}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def inspect_image(path: Path) -> tuple[int, int] | None:
    """Return image dimensions, or None when the file cannot be decoded."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            image.convert("RGB").load()
        if width < 1 or height < 1:
            return None
        return width, height
    except (OSError, ValueError, UnidentifiedImageError):
        return None


def load_resized_image(
    path: Path, size: tuple[int, int] = DEFAULT_IMAGE_SIZE
) -> Image.Image:
    """Load an image as RGB and resize it in memory without saving a copy."""
    with Image.open(path) as image:
        return image.convert("RGB").resize(size, Image.Resampling.BILINEAR)


def make_record(
    *,
    dataset: str,
    split: str,
    label: str,
    path: Path,
    dimensions: tuple[int, int],
) -> dict[str, Any]:
    if "__" in label:
        food_name, condition = label.rsplit("__", maxsplit=1)
    else:
        food_name, condition = label, ""
    return {
        "dataset": dataset,
        "split": split,
        "label": label,
        "food_name": food_name,
        "condition": condition,
        "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
        "width": dimensions[0],
        "height": dimensions[1],
    }


def collect_class_records(
    class_dir: Path, *, dataset: str, split: str
) -> tuple[list[dict[str, Any]], list[Path]]:
    records: list[dict[str, Any]] = []
    rejected: list[Path] = []
    for path in sorted(class_dir.rglob("*")):
        if not is_image_file(path):
            continue
        dimensions = inspect_image(path)
        if dimensions is None:
            rejected.append(path)
            continue
        records.append(
            make_record(
                dataset=dataset,
                split=split,
                label=class_dir.name,
                path=path,
                dimensions=dimensions,
            )
        )
    return records, rejected


def prepare_recognition(root: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    records: list[dict[str, Any]] = []
    rejected: list[Path] = []
    split_classes: dict[str, set[str]] = {}

    for split in SPLIT_NAMES:
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Recognition split folder is missing: {split_dir}")
        class_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
        if not class_dirs:
            raise ValueError(f"No class folders found in: {split_dir}")
        split_classes[split] = {path.name for path in class_dirs}
        for class_dir in class_dirs:
            class_records, class_rejected = collect_class_records(
                class_dir, dataset="recognition", split=split
            )
            records.extend(class_records)
            rejected.extend(class_rejected)
            print(
                f"Validated recognition {split}/{class_dir.name}: "
                f"{len(class_records)} valid, {len(class_rejected)} unreadable",
                flush=True,
            )

    reference_classes = split_classes["train"]
    for split, classes in split_classes.items():
        if classes != reference_classes:
            missing = sorted(reference_classes - classes)
            unexpected = sorted(classes - reference_classes)
            raise ValueError(
                f"Recognition class folders differ in {split}: "
                f"missing={missing}, unexpected={unexpected}"
            )
    return records, rejected


def freshness_class_dirs(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_dir() and any(is_image_file(child) for child in path.iterdir())
    )


def split_freshness_records(
    records: list[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_label.setdefault(record["label"], []).append(record)

    rng = random.Random(seed)
    split_records: list[dict[str, Any]] = []
    for label in sorted(by_label):
        class_records = sorted(
            by_label[label], key=lambda record: record["relative_path"]
        )
        rng.shuffle(class_records)
        count = len(class_records)
        if count < 3:
            raise ValueError(
                f"Freshness class {label!r} has only {count} valid images; "
                "at least 3 are needed for train, validation, and test."
            )

        validation_count = max(1, round(count * 0.15))
        test_count = max(1, round(count * 0.15))
        while validation_count + test_count >= count:
            if validation_count >= test_count:
                validation_count -= 1
            else:
                test_count -= 1
        train_end = count - validation_count - test_count

        for split, selected in (
            ("train", class_records[:train_end]),
            ("validation", class_records[train_end : train_end + validation_count]),
            ("test", class_records[train_end + validation_count :]),
        ):
            for record in selected:
                split_records.append({**record, "split": split})
    return split_records


def augment_recognition_records(
    recognition_records: list[dict[str, Any]],
    freshness_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    recognition_labels = {record["label"] for record in recognition_records}
    augmented_records = list(recognition_records)
    for record in freshness_records:
        food_name = record["food_name"].strip().lower()
        label = FRESHNESS_LABEL_ALIASES.get(food_name, food_name)
        if label not in recognition_labels:
            continue
        augmented_records.append(
            {
                **record,
                "label": label,
                "food_name": label,
                "dataset": "freshness",
            }
        )
    return augmented_records


def write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def print_summary(name: str, records: list[dict[str, Any]]) -> None:
    print(f"\n{name}: {len(records):,} valid images")
    by_split: dict[str, Counter[str]] = {}
    for record in records:
        by_split.setdefault(record["split"], Counter())[record["label"]] += 1
    for split in SPLIT_NAMES:
        counts = by_split.get(split)
        if counts:
            print(
                f"  {split}: {sum(counts.values()):,} images, "
                f"{len(counts)} classes"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate image files and create CSV manifests without copying images."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "datasets",
        help="Directory containing recognition/ and freshness/ folders.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()

    recognition_records, recognition_rejected = prepare_recognition(
        data_dir / "recognition"
    )

    freshness_root = data_dir / "freshness"
    class_dirs = freshness_class_dirs(freshness_root)
    if not class_dirs:
        raise FileNotFoundError(f"No freshness class folders found under {freshness_root}")
    freshness_records: list[dict[str, Any]] = []
    freshness_rejected: list[Path] = []
    for class_dir in class_dirs:
        class_records, class_rejected = collect_class_records(
            class_dir, dataset="freshness", split=""
        )
        freshness_records.extend(class_records)
        freshness_rejected.extend(class_rejected)
        print(
            f"Validated freshness {class_dir.name}: "
            f"{len(class_records)} valid, {len(class_rejected)} unreadable",
            flush=True,
        )

    freshness_records = split_freshness_records(freshness_records, args.seed)
    augmented_recognition_records = augment_recognition_records(
        recognition_records, freshness_records
    )
    manifest_dir = PROJECT_ROOT / "data" / "manifests"
    write_manifest(manifest_dir / "recognition.csv", recognition_records)
    write_manifest(
        manifest_dir / "recognition_augmented.csv",
        augmented_recognition_records,
    )
    write_manifest(manifest_dir / "freshness.csv", freshness_records)

    print_summary("Recognition", recognition_records)
    print_summary("Recognition with freshness-domain images", augmented_recognition_records)
    print_summary("Freshness", freshness_records)
    print(
        f"\nRejected unreadable images (left unchanged on disk): "
        f"{len(recognition_rejected) + len(freshness_rejected)}"
    )
    print(f"Manifests written to: {manifest_dir}")
    print(
        "Resize policy: load_resized_image() resizes to 224x224 in memory; "
        "no image copies made."
    )


if __name__ == "__main__":
    main()
