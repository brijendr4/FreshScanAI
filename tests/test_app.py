import json
import unittest
from pathlib import Path

from app import build_ai_explanation


class AiExplanationTests(unittest.TestCase):
    def test_explanation_supports_every_active_recognition_class(self) -> None:
        manifest_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "model_manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recognition_model = next(
            entry
            for entry in manifest["models"]
            if entry["task"] == "recognition"
            and entry["model_file"] == "recognition_mobilenetv2_augmented.keras"
        )

        for label in recognition_model["classes"]:
            with self.subTest(label=label):
                explanation = build_ai_explanation(
                    {
                        "recognition": {"label": label, "confidence": 0.8},
                        "recognition_top_predictions": [
                            {"label": label, "confidence": 0.8},
                            {"label": "other", "confidence": 0.1},
                        ],
                        "freshness": {"label": "healthy", "confidence": 0.7},
                    }
                )
                self.assertIn(label.replace("_", " ").title(), explanation)

    def test_explanation_summarizes_food_ranking_and_freshness(self) -> None:
        explanation = build_ai_explanation(
            {
                "recognition": {"label": "bell pepper", "confidence": 0.81},
                "recognition_top_predictions": [
                    {"label": "bell pepper", "confidence": 0.81},
                    {"label": "capsicum", "confidence": 0.12},
                ],
                "freshness": {"label": "healthy", "confidence": 0.74},
            }
        )

        self.assertIn("Bell Pepper", explanation)
        self.assertIn("81.0% model score", explanation)
        self.assertIn("Capsicum", explanation)
        self.assertIn("Healthy", explanation)
        self.assertIn("not calibrated", explanation)
        self.assertIn("specific image details", explanation)

    def test_explanation_handles_a_single_food_suggestion(self) -> None:
        explanation = build_ai_explanation(
            {
                "recognition": {"label": "apple", "confidence": 0.91},
                "recognition_top_predictions": [
                    {"label": "apple", "confidence": 0.91},
                ],
                "freshness": {"label": "rotten", "confidence": 0.67},
            }
        )

        self.assertIn("Apple", explanation)
        self.assertIn("Rotten", explanation)
        self.assertNotIn("followed by", explanation)


if __name__ == "__main__":
    unittest.main()
