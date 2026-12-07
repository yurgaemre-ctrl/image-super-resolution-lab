from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from calibration_metrics import upper_coverage
from scipy.ndimage import uniform_filter, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
BOOT = ROOT / "outputs/bootstrap"
CONTROL = ROOT / "outputs/controlled_exact4x"
METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"
OUTPUT = ROOT / "outputs/calibration"

OUTPUT.mkdir(parents=True, exist_ok=True)

BLOCK = 128
BUFFER = 32
BORDER = 32
FOLDS = 5
BINS = 20

# Load verified reconstruction arrays

error = np.load(
    BOOT / "pixel_reconstruction_error.npy"
).astype(np.float64)

std = np.load(
    BOOT / "pixel_standard_deviation.npy"
).astype(np.float64)

h, w = error.shape

assert std.shape == (h, w, 3)

variability = np.sqrt(
    np.mean(std ** 2, axis=2)
)

summary = json.loads(
    (METRICS / "bootstrap_summary.json").read_text(
        encoding="utf-8-sig"
    )
)

assert np.isclose(
    np.corrcoef(
        variability.ravel(), error.ravel()
    )[0, 1],
    summary["error_variability_correlation"],
    atol=1e-5
)

# Construct predictors from degraded input

with Image.open(CONTROL / "degraded.png") as img:
    gray = np.asarray(
        img.convert("L"), dtype=np.float64
    )

assert gray.shape == (h // 4, w // 4)

gy, gx = np.gradient(gray)
gradient_lr = np.hypot(gx, gy)

variance_lr = np.maximum(
    uniform_filter(gray ** 2, size=4)
    - uniform_filter(gray, size=4) ** 2,
    0
)

def align(array):
    return np.asarray(
        Image.fromarray(
            array.astype(np.float32)
        ).resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float64
    )

gradient = align(gradient_lr)
variance = align(variance_lr)

yy, xx = np.indices((h, w))

interior = (
    (xx >= BORDER) &
    (xx < w - BORDER) &
    (yy >= BORDER) &
    (yy < h - BORDER)
)

block = (
    (yy // BLOCK) * ((w + BLOCK - 1) // BLOCK)
    + xx // BLOCK
)

# Deterministic spatial block assignment

rng = np.random.default_rng(42)

blocks = rng.permutation(
    np.unique(block[interior])
)

fold_map = {
    int(b): i % FOLDS
    for i, b in enumerate(blocks)
}

fold_grid = np.full((h, w), -1)

for b, fold in fold_map.items():
    fold_grid[block == b] = fold

X = np.stack(
    [gradient, variance, variability],
    axis=-1
)

# Fit combined predictive score

def fit_score(x, y):

    mean = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1

    design = np.column_stack([
        np.ones(len(x)),
        (x - mean) / sd
    ])

    beta = np.linalg.lstsq(
        design, y, rcond=None
    )[0]

    return beta, mean, sd

def predict_score(x, fitted):

    beta, mean, sd = fitted

    return beta[0] + (
        (x - mean) / sd
    ) @ beta[1:]

# Empirical conditional error distributions

def fit_calibrator(score, observed):

    edges = np.unique(
        np.quantile(
            score,
            np.linspace(0, 1, BINS + 1)
        )
    )

    cuts = edges[1:-1]

    groups = np.searchsorted(
        cuts, score, side="left"
    )

    rows = []

    for g in np.unique(groups):

        values = observed[groups == g]

        rows.append({
            "group": int(g),
            "pixels": len(values),
            "mean_score": score[groups == g].mean(),
            "mean_error": values.mean(),
            "q90": np.quantile(values, 0.90),
            "q95": np.quantile(values, 0.95)
        })

    table = pd.DataFrame(rows)

    return cuts, table

def calibrate(score, fitted):

    cuts, table = fitted

    groups = np.searchsorted(
        cuts, score, side="left"
    )

    result = np.column_stack([
        np.interp(
            groups,
            table.group,
            table[column]
        )
        for column in [
            "mean_error", "q90", "q95"
        ]
    ])

    return result

def evaluate(y, pred):

    residual = y - pred[:, 0]

    return {
        "pixels": len(y),
        "rmse": np.sqrt(np.mean(residual ** 2)),
        "mae": np.mean(np.abs(residual)),
        "r2": 1 - (
            np.sum(residual ** 2)
            / np.sum((y - y.mean()) ** 2)
        ),
        "coverage_90": upper_coverage(y, pred[:, 1]),
        "coverage_95": upper_coverage(y, pred[:, 2]),
        "mean_q90": pred[:, 1].mean(),
        "mean_q95": pred[:, 2].mean()
    }

models = [
    "M1_bootstrap",
    "M2_combined"
]

predictions = {
    name: np.full((h, w, 3), np.nan)
    for name in models
}

results = []
calibration_tables = []

# Buffered spatial cross-validation

for fold in range(FOLDS):

    test = interior & (fold_grid == fold)

    distance = distance_transform_edt(~test)

    train = interior & (distance > BUFFER)

    assert not np.any(train & test)

    fitted_score = fit_score(
        X[train], error[train]
    )

    scores = {
        "M1_bootstrap": (
            variability[train],
            variability[test]
        ),
        "M2_combined": (
            predict_score(X[train], fitted_score),
            predict_score(X[test], fitted_score)
        )
    }

    for name, (train_score, test_score) in scores.items():

        fitted = fit_calibrator(
            train_score, error[train]
        )

        pred = calibrate(
            test_score, fitted
        )

        predictions[name][test] = pred

        table = fitted[1].copy()
        table["model"] = name
        table["fold"] = fold + 1

        calibration_tables.append(table)

        results.append({
            "model": name,
            "fold": fold + 1,
            "train_pixels": int(train.sum()),
            **evaluate(error[test], pred)
        })

    print(
        f"Fold {fold + 1} completed:",
        f"train={train.sum():,}",
        f"test={test.sum():,}"
    )

# Pooled held-out performance

for name in models:

    pred = predictions[name][interior]

    assert np.isfinite(pred).all()

    results.append({
        "model": name,
        "fold": "pooled",
        "train_pixels": None,
        **evaluate(error[interior], pred)
    })

    np.save(
        OUTPUT / f"{name}_heldout_predictions.npy",
        predictions[name]
    )

results = pd.DataFrame(results)

results.to_csv(
    METRICS / "interval_coverage.csv",
    index=False
)

pd.concat(
    calibration_tables,
    ignore_index=True
).to_csv(
    METRICS / "uncertainty_calibration.csv",
    index=False
)

# Figure 11: observed versus predicted error

pred = predictions["M2_combined"]

observed = error[interior]
expected = pred[:, :, 0][interior]

rng = np.random.default_rng(42)

idx = rng.choice(
    len(observed),
    size=min(100000, len(observed)),
    replace=False
)

plt.figure(figsize=(8, 6))

plt.hexbin(
    expected[idx],
    observed[idx],
    gridsize=60,
    bins="log",
    mincnt=1
)

limit = max(
    expected[idx].max(),
    observed[idx].max()
)

plt.plot(
    [0, limit], [0, limit],
    linestyle="--",
    color="red",
    label="Perfect prediction"
)

plt.colorbar(label="Pixel count (log scale)")
plt.xlabel("Predicted mean reconstruction error")
plt.ylabel("Observed reconstruction error")
plt.title("Held-out spatial error predictions")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "11_observed_predicted_error.png",
    dpi=300
)

plt.close()

# Figure 12: empirical quantile coverage

pooled = results.loc[
    results.fold == "pooled"
]

plt.figure(figsize=(8, 6))

plt.plot(
    [0.85, 1], [0.85, 1],
    linestyle="--",
    color="gray",
    label="Ideal calibration"
)

for _, row in pooled.iterrows():

    plt.plot(
        [0.90, 0.95],
        [row.coverage_90, row.coverage_95],
        marker="o",
        label=row.model
    )

plt.xlabel("Nominal coverage")
plt.ylabel("Observed held-out coverage")
plt.title("Empirical error quantile calibration")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "12_quantile_calibration.png",
    dpi=300
)

plt.close()

# Figure 13: predicted upper error quantile

q95 = pred[:, :, 2]

plt.figure(figsize=(8, 10))

plt.imshow(
    q95,
    cmap="magma",
    vmin=0,
    vmax=np.nanpercentile(q95, 99)
)

plt.colorbar(
    label="Predicted q95 of controlled error (intensity units)"
)

plt.title("Predicted 95th percentile of controlled reconstruction error")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    FIGURES / "13_spatial_reliability_map.png",
    dpi=300
)

plt.close()

# Figure 14: locations exceeding predicted q95

exceedance = np.full((h, w), np.nan)

exceedance[interior] = (
    error[interior] > q95[interior]
).astype(float)

plt.figure(figsize=(8, 10))

plt.imshow(
    exceedance,
    cmap="Reds",
    vmin=0,
    vmax=1
)

plt.colorbar(
    ticks=[0, 1],
    label="Observed error exceeds predicted q95"
)

plt.title("Spatial distribution of coverage failures")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    FIGURES / "14_spatial_coverage_failures.png",
    dpi=300
)

plt.close()

print("\nPOOLED SPATIAL VALIDATION")
print(pooled.to_string(index=False))

print("\nPhase 10 calibration completed.")

