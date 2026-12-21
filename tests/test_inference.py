import unittest
from pathlib import Path

from PIL import Image

from src.inference import load_models, predict_image


class SavedModelInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = load_models()

    def test_models_load_and_predict_valid_probabilities(self) -> None:
        result = predict_image(
            Image.new("RGB", (160, 120), color=(80, 140, 50)),
            self.models,
        )
        self.assertIn(result["recognition"]["label"], self.models["recognition"]["classes"])
        self.assertIn(result["freshness"]["label"], self.models["freshness"]["classes"])
        self.assertAlmostEqual(
            result["recognition"]["confidence"],
            result["recognition_top_predictions"][0]["confidence"],
        )
        self.assertLessEqual(
            sum(item["confidence"] for item in result["recognition_top_predictions"]),
            1.000001,
        )
        self.assertGreaterEqual(result["recognition"]["confidence"], 0)
        self.assertLessEqual(result["recognition"]["confidence"], 1)
        self.assertGreaterEqual(result["freshness"]["confidence"], 0)
        self.assertLessEqual(result["freshness"]["confidence"], 1)
        self.assertEqual(
            result["recognition_model"],
            "recognition_mobilenetv2.keras",
        )
        self.assertEqual(result["freshness_model"], "freshness_mobilenetv2.keras")
        self.assertIn(result["recognition_status"], {"confident", "low_confidence"})
        self.assertIn(result["freshness_status"], {"confident", "low_confidence"})

    def test_orange_recognition_model_does_not_default_to_mango(self) -> None:
        image_path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "datasets"
            / "recognition"
            / "test"
            / "orange"
            / "Image_1.png"
        )
        result = predict_image(Image.open(image_path), self.models)
        self.assertEqual(result["recognition"]["label"], "orange")


if __name__ == "__main__":
    unittest.main()
