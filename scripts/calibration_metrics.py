"""Numerical conventions for controlled reconstruction error calibration."""

import numpy as np


def rgb_pixel_rmse(reference, reconstruction):
    """Per-pixel RGB RMSE in 8-bit intensity units, using float64 arithmetic."""
    reference = np.asarray(reference, dtype=np.float64)
    reconstruction = np.asarray(reconstruction, dtype=np.float64)
    return np.sqrt(np.mean((reference - reconstruction) ** 2, axis=-1))


def upper_coverage(observed, threshold, *, legacy_float32=False):
    """Fraction at or below the upper quantile, including ties.

    Use float64 for evaluation and new stored thresholds. Use shared float32
    only when verifying the archived Phase 10 float32 predictions.
    """
    dtype = np.float32 if legacy_float32 else np.float64
    observed = np.asarray(observed, dtype=dtype)
    threshold = np.asarray(threshold, dtype=dtype)
    return np.mean(observed <= threshold)


def pinball_loss(observed, threshold, quantile):
    """Mean quantile loss in the units of the response."""
    residual = np.asarray(observed, dtype=np.float64) - threshold
    return np.mean(np.maximum(quantile * residual, (quantile - 1) * residual))
