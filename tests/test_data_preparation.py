import unittest

from src.prepare_data import augment_recognition_records
from src.train_models import calculate_metrics_by_dataset, sample_rows


class RecognitionAugmentationTests(unittest.TestCase):
    def test_maps_only_matching_freshness_foods_and_preserves_splits(self) -> None:
        recognition_rows = [
            {"label": "banana"},
            {"label": "bell pepper"},
            {"label": "grapes"},
        ]
        freshness_rows = [
            {
                "dataset": "freshness",
                "split": "train",
                "label": "Banana__Rotten",
                "food_name": "Banana",
                "condition": "Rotten",
                "relative_path": "data/banana-rotten.jpg",
            },
            {
                "dataset": "freshness",
                "split": "validation",
                "label": "Bellpepper__Healthy",
                "food_name": "Bellpepper",
                "condition": "Healthy",
                "relative_path": "data/pepper.jpg",
            },
            {
                "dataset": "freshness",
                "split": "test",
                "label": "Guava__Rotten",
                "food_name": "Guava",
                "condition": "Rotten",
                "relative_path": "data/guava.jpg",
            },
        ]

        result = augment_recognition_records(recognition_rows, freshness_rows)

        self.assertEqual(len(result), 5)
        self.assertEqual(result[0], recognition_rows[0])
        self.assertEqual(result[3]["label"], "banana")
        self.assertEqual(result[3]["split"], "train")
        self.assertEqual(result[3]["condition"], "Rotten")
        self.assertEqual(result[3]["dataset"], "freshness")
        self.assertEqual(result[4]["label"], "bell pepper")
        self.assertEqual(result[4]["split"], "validation")

    def test_sampling_balances_each_class_across_data_sources(self) -> None:
        rows = [
            {"split": "train", "label": "banana", "dataset": source, "id": str(index)}
            for source in ("recognition", "freshness")
            for index in range(5)
        ]

        sampled = sample_rows(rows, "train", max_per_class=2, seed=7)

        self.assertEqual(len(sampled), 4)
        self.assertEqual(
            {row["dataset"] for row in sampled},
            {"recognition", "freshness"},
        )
        self.assertEqual(
            [row["id"] for row in sampled],
            [row["id"] for row in sample_rows(rows, "train", 2, 7)],
        )

    def test_dataset_metrics_report_independent_source_accuracy(self) -> None:
        rows = [
            {"dataset": "recognition"},
            {"dataset": "freshness"},
            {"dataset": "freshness"},
        ]

        metrics = calculate_metrics_by_dataset(rows, [0, 1, 1], [0, 0, 1])

        self.assertEqual(metrics["recognition"], {"sample_count": 1, "accuracy": 1.0})
        self.assertEqual(metrics["freshness"], {"sample_count": 2, "accuracy": 0.5})


if __name__ == "__main__":
    unittest.main()
