import csv
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from calibration_metrics import pinball_loss, rgb_pixel_rmse, upper_coverage


class CalibrationMetricsTest(unittest.TestCase):
    def test_quantized_threshold_at_a_tie(self):
        truth = np.sqrt(1.0 / 3.0)
        rounded = np.float32(truth)
        self.assertLess(float(rounded), truth)
        self.assertEqual(upper_coverage([truth], [truth]), 1.0)
        self.assertEqual(upper_coverage([truth], [rounded]), 0.0)
        self.assertEqual(
            upper_coverage([truth], [rounded], legacy_float32=True), 1.0
        )

    def test_rgb_rmse_avoids_integer_wraparound(self):
        reference = np.array([[[0, 10, 30], [20, 40, 60]]], dtype=np.uint8)
        reconstruction = np.array([[[3, 10, 30], [20, 40, 60]]], dtype=np.uint8)
        np.testing.assert_allclose(
            rgb_pixel_rmse(reference, reconstruction), [[np.sqrt(3), 0]]
        )

    def test_quantile_scoring_and_inclusive_coverage(self):
        observed = [0, 2, 4]
        quantile = np.array([2, 2, 2])
        self.assertAlmostEqual(upper_coverage(observed, quantile), 2 / 3)
        self.assertAlmostEqual(pinball_loss(observed, quantile, 0.9), 2 / 3)

    def test_archived_predictions_when_available(self):
        error_path = ROOT / "outputs/bootstrap/pixel_reconstruction_error.npy"
        prediction_dir = ROOT / "outputs/calibration"
        artifact_paths = [
            prediction_dir / f"{name}_heldout_predictions.npy"
            for name in ("M1_bootstrap", "M2_combined")
        ]
        if not error_path.exists() or not all(p.exists() for p in artifact_paths):
            self.skipTest("Optional historical calibration artifacts absent")
        error = np.load(error_path)
        with (ROOT / "metrics/interval_coverage.csv").open(newline="") as source:
            pooled = {
                row["model"]: row for row in csv.DictReader(source)
                if row["fold"] == "pooled"
            }
        for path in artifact_paths:
            model = path.name.removesuffix("_heldout_predictions.npy")
            predictions = np.load(path)
            interior = np.isfinite(predictions).all(axis=-1)
            self.assertEqual(interior.sum(), int(pooled[model]["pixels"]))
            for column, level in enumerate((90, 95), start=1):
                quantile = predictions[..., column][interior]
                coverage = upper_coverage(
                    error[interior], quantile,
                    legacy_float32=predictions.dtype == np.float32,
                )
                self.assertAlmostEqual(coverage, float(pooled[model][f"coverage_{level}"]))


if __name__ == "__main__":
    unittest.main()
