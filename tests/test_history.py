import tempfile
import unittest
from pathlib import Path

from src.history import (
    clear_scans,
    delete_scan,
    get_scan,
    list_scans,
    save_scan,
    scan_count,
)


def sample_result(label: str = "apple") -> dict:
    return {
        "recognition": {"label": label, "confidence": 0.87},
        "recognition_top_predictions": [
            {"label": label, "confidence": 0.87},
            {"label": "pear", "confidence": 0.08},
        ],
        "freshness": {"label": "Healthy", "confidence": 0.76},
        "recognition_model": "recognition_mobilenetv2.keras",
        "freshness_model": "freshness.keras",
    }


class ScanHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "history.sqlite3"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_save_list_delete_and_clear(self) -> None:
        first_id = save_scan(sample_result(), self.database_path)
        second_id = save_scan(sample_result("banana"), self.database_path)

        self.assertEqual(scan_count(self.database_path), 2)
        records = list_scans(self.database_path)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["scan_id"], second_id)
        self.assertEqual(records[0]["recognition_label"], "banana")
        self.assertEqual(
            records[1]["recognition_top_predictions"][0]["label"], "apple"
        )
        self.assertEqual(get_scan(first_id, self.database_path)["freshness_label"], "Healthy")

        self.assertTrue(delete_scan(first_id, self.database_path))
        self.assertFalse(delete_scan(first_id, self.database_path))
        self.assertEqual(clear_scans(self.database_path), 1)
        self.assertEqual(scan_count(self.database_path), 0)

    def test_limit_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            list_scans(self.database_path, limit=0)


if __name__ == "__main__":
    unittest.main()
