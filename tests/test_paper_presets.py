"""Regression tests for the configurations reported in the paper."""

import unittest

from src.concept_configs import CONCEPT_PRESETS, MODEL_IDS, PAPER_PRESETS


EXPECTED_PAPER_PRESETS = {
    "pixart": {
        "hands": ((3, 23, 8, 18), (1.00, 0.88, 0.73, 0.63), 2.00),
        "aesthetics": ((9, 20, 5), (1.00, 0.28, 0.12), 2.50),
    },
    "sd3": {
        "text": ((7, 11, 4), (1.00, 0.55, 0.45), 2.25),
        "hands": ((9, 6, 5, 10), (1.00, 0.48, 0.45, 0.21), 2.00),
        "aesthetics": ((6, 7, 8), (1.00, 0.71, 0.70), 2.50),
    },
    "sd35": {
        "text": ((15, 10), (1.00, 0.49), 2.50),
        "hands": ((7, 18), (1.00, 0.98), 2.25),
        "aesthetics": ((4,), (1.00,), 2.00),
    },
    "flux": {
        "text": ((11, 3, 9), (1.00, 0.85, 0.74), 2.25),
        "hands": ((9, 12, 15), (1.00, 0.81, 0.78), 1.75),
        "aesthetics": ((15, 14, 13), (1.00, 0.18, 0.09), 3.00),
    },
}


class PaperPresetTest(unittest.TestCase):
    def test_table_6_and_table_11_values(self) -> None:
        actual = {
            model: {
                concept: (preset.layers, preset.weights, preset.scale)
                for concept, preset in presets.items()
            }
            for model, presets in PAPER_PRESETS.items()
        }
        self.assertEqual(actual, EXPECTED_PAPER_PRESETS)

    def test_sd35_uses_large_checkpoint(self) -> None:
        self.assertEqual(
            MODEL_IDS["sd35"], "stabilityai/stable-diffusion-3.5-large"
        )

    def test_legacy_text_names_match_paper_text_presets(self) -> None:
        for model in ("sd3", "flux"):
            self.assertEqual(
                CONCEPT_PRESETS[model]["complex_text"],
                PAPER_PRESETS[model]["text"],
            )


if __name__ == "__main__":
    unittest.main()
