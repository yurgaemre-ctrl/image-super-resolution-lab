from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]

# Reuse Phase 10 definitions without executing its experiments.

source = (
    ROOT / "scripts/10_uncertainty_calibration.py"
).read_text(encoding="utf-8-sig")

marker = "\nmodels = ["

assert marker in source

namespace = {
    "__file__": str(
        ROOT / "scripts/10_uncertainty_calibration.py"
    )
}

exec(
    compile(
        source.split(marker, 1)[0],
        "phase10_definitions",
        "exec"
    ),
    namespace
)

error = namespace["error"]
variability = namespace["variability"]
gradient = namespace["gradient"]
variance = namespace["variance"]
interior = namespace["interior"]
X = namespace["X"]
yy = namespace["yy"]
xx = namespace["xx"]

fit_score = namespace["fit_score"]
predict_score = namespace["predict_score"]
fit_calibrator = namespace["fit_calibrator"]
calibrate = namespace["calibrate"]
evaluate = namespace["evaluate"]

METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"

h, w = error.shape

SEED = 42
FOLDS = 5

MODELS = [
    "M0_unconditional",
    "M1_bootstrap",
    "M2_combined",
    "M3_spatial",
    "M4_nonlinear"
]

# Quantile scoring

def pinball(y, q, tau):

    residual = y - q

    return np.mean(
        np.maximum(
            tau * residual,
            (tau - 1) * residual
        )
    )

def metrics(y, pred):

    return {
        **evaluate(y, pred),
        "pinball_90": pinball(y, pred[:, 1], 0.90),
        "pinball_95": pinball(y, pred[:, 2], 0.95)
    }

# Reproduce deterministic spatial folds

def make_folds(block_size):

    block = (
        (yy // block_size)
        * ((w + block_size - 1) // block_size)
        + xx // block_size
    )

    rng = np.random.default_rng(SEED)

    blocks = rng.permutation(
        np.unique(block[interior])
    )

    grid = np.full((h, w), -1)

    for i, b in enumerate(blocks):

        grid[block == b] = i % FOLDS

    return grid

# Model estimation

def predict_model(name, train, test):

    y = error[train]

    if name == "M0_unconditional":

        return np.tile(
            [
                y.mean(),
                np.quantile(y, 0.90),
                np.quantile(y, 0.95)
            ],
            (int(test.sum()), 1)
        )

    if name == "M1_bootstrap":

        train_score = variability[train]
        test_score = variability[test]

    elif name in ["M2_combined", "M3_spatial"]:

        features = (
            X if name == "M2_combined"
            else X[:, :, :2]
        )

        fitted = fit_score(
            features[train], y
        )

        train_score = predict_score(
            features[train], fitted
        )

        test_score = predict_score(
            features[test], fitted
        )

    elif name == "M4_nonlinear":

        predictions = []

        for loss, quantile in [
            ("squared_error", None),
            ("quantile", 0.90),
            ("quantile", 0.95)
        ]:

            options = {
                "loss": loss,
                "max_iter": 100,
                "max_leaf_nodes": 31,
                "learning_rate": 0.1,
                "min_samples_leaf": 100,
                "early_stopping": False,
                "random_state": SEED
            }

            if quantile is not None:
                options["quantile"] = quantile

            model = HistGradientBoostingRegressor(
                **options
            )

            model.fit(X[train], y)

            predictions.append(
                model.predict(X[test])
            )

        pred = np.maximum(
            np.column_stack(predictions), 0
        )

        # Prevent crossing upper quantiles

        pred[:, 2] = np.maximum(
            pred[:, 1], pred[:, 2]
        )

        return pred

    fitted = fit_calibrator(train_score, y)

    return calibrate(test_score, fitted)

# Spatial validation

def run_experiment(block_size, buffer, models):

    grid = make_folds(block_size)

    predictions = {
        name: np.full((h, w, 3), np.nan)
        for name in models
    }

    rows = []

    for fold in range(FOLDS):

        test = interior & (grid == fold)

        distance = distance_transform_edt(~test)

        train = interior & (distance > buffer)

        if train.sum() < 10000 or test.sum() == 0:

            print(
                "Skipping infeasible configuration:",
                block_size, buffer, fold + 1
            )

            return None, None

        assert not np.any(train & test)

        for name in models:

            pred = predict_model(name, train, test)

            predictions[name][test] = pred

            rows.append({
                "model": name,
                "block": block_size,
                "buffer": buffer,
                "fold": fold + 1,
                "train_pixels": int(train.sum()),
                **metrics(error[test], pred)
            })

        print(
            f"Block={block_size}, "
            f"buffer={buffer}, "
            f"fold={fold + 1} completed",
            flush=True
        )

    for name in models:

        pred = predictions[name][interior]

        assert np.isfinite(pred).all()

        rows.append({
            "model": name,
            "block": block_size,
            "buffer": buffer,
            "fold": "pooled",
            "train_pixels": None,
            **metrics(error[interior], pred)
        })

    return pd.DataFrame(rows), predictions

# Main model comparison

print("\nMAIN MODEL COMPARISON", flush=True)

comparison, predictions = run_experiment(
    128, 32, MODELS
)

assert comparison is not None

comparison.to_csv(
    METRICS / "robustness_model_comparison.csv",
    index=False
)

pooled = comparison.loc[
    comparison.fold == "pooled"
].copy()

# Verify reproduction of Phase 10

previous = pd.read_csv(
    METRICS / "interval_coverage.csv"
)

for name in ["M1_bootstrap", "M2_combined"]:

    old = previous.loc[
        (previous.model == name)
        & (previous.fold == "pooled")
    ].iloc[0]

    new = pooled.loc[
        pooled.model == name
    ].iloc[0]

    for metric in [
        "rmse", "mae", "r2",
        "coverage_90", "coverage_95"
    ]:

        assert np.isclose(
            old[metric],
            new[metric],
            atol=1e-6,
            rtol=0
        ), f"Phase 10 mismatch: {name}, {metric}"

print("Phase 10 reproduction verified.")

# Sensitivity to block and buffer dimensions

sensitivity = [comparison.copy()]
skipped = []

for block_size in [32, 64, 128]:

    for buffer in [16, 32, 64]:

        if (block_size, buffer) == (128, 32):
            continue

        result, _ = run_experiment(
            block_size,
            buffer,
            MODELS[:4]
        )

        if result is None:

            skipped.append({
                "block": block_size,
                "buffer": buffer
            })

        else:

            sensitivity.append(result)

sensitivity = pd.concat(
    sensitivity,
    ignore_index=True
)

sensitivity.to_csv(
    METRICS / "spatial_sensitivity.csv",
    index=False
)

pooled[
    [
        "model",
        "pinball_90",
        "pinball_95",
        "coverage_90",
        "coverage_95",
        "mean_q90",
        "mean_q95"
    ]
].to_csv(
    METRICS / "quantile_loss.csv",
    index=False
)

# Regional evaluation: 4 x 4 spatial grid

regions = []

for row in range(4):

    for col in range(4):

        region = (
            interior
            & (yy >= row * h // 4)
            & (yy < (row + 1) * h // 4)
            & (xx >= col * w // 4)
            & (xx < (col + 1) * w // 4)
        )

        for name in MODELS:

            pred = predictions[name][region]

            regions.append({
                "model": name,
                "region_row": row + 1,
                "region_col": col + 1,
                **metrics(error[region], pred)
            })

regional = pd.DataFrame(regions)

regional.to_csv(
    METRICS / "regional_coverage.csv",
    index=False
)

# Figure 15: predictive model comparison

plt.figure(figsize=(10, 6))

plt.bar(
    pooled.model,
    pooled.r2
)

plt.ylabel("Held-out R-squared")
plt.title("Predictive model ablation study")
plt.xticks(rotation=25, ha="right")
plt.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()

plt.savefig(
    FIGURES / "15_model_comparison.png",
    dpi=300
)

plt.close()

# Figure 16: quantile loss

pooled.set_index("model")[
    ["pinball_90", "pinball_95"]
].plot.bar(figsize=(10, 6))

plt.ylabel("Mean quantile loss")
plt.title("Upper error quantile performance")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURES / "16_quantile_loss.png",
    dpi=300
)

plt.close()

# Figure 17: coverage and sharpness

plt.figure(figsize=(9, 6))

for _, row in pooled.iterrows():

    plt.scatter(
        row.mean_q95,
        row.coverage_95,
        s=70,
        label=row.model
    )

plt.axhline(
    0.95,
    linestyle="--",
    color="gray"
)

plt.xlabel("Mean predicted upper error bound")
plt.ylabel("Observed 95% coverage")
plt.title("Coverage versus sharpness")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES / "17_coverage_sharpness.png",
    dpi=300
)

plt.close()

# Figure 18: spatial sensitivity

selected = sensitivity.loc[
    (sensitivity.fold == "pooled")
    & (sensitivity.model == "M2_combined")
]

matrix = selected.pivot(
    index="block",
    columns="buffer",
    values="r2"
).reindex(
    index=[32, 64, 128],
    columns=[16, 32, 64]
)

plt.figure(figsize=(8, 6))

plt.imshow(
    matrix.values,
    cmap="viridis",
    aspect="auto"
)

for i in range(len(matrix.index)):

    for j in range(len(matrix.columns)):

        value = matrix.iloc[i, j]

        label = (
            f"{value:.3f}"
            if np.isfinite(value)
            else "N/A"
        )

        plt.text(
            j, i, label,
            ha="center",
            va="center",
            color="white"
        )

plt.xticks(
    range(len(matrix.columns)),
    matrix.columns
)

plt.yticks(
    range(len(matrix.index)),
    matrix.index
)

plt.xlabel("Exclusion buffer (pixels)")
plt.ylabel("Spatial block size (pixels)")
plt.title("Sensitivity of predictive R-squared")
plt.colorbar(label="Held-out R-squared")
plt.tight_layout()

plt.savefig(
    FIGURES / "18_spatial_sensitivity.png",
    dpi=300
)

plt.close()

# Figure 19: regional calibration

selected = regional.loc[
    regional.model == "M2_combined"
]

matrix = selected.pivot(
    index="region_row",
    columns="region_col",
    values="coverage_95"
)

plt.figure(figsize=(8, 9))

plt.imshow(
    matrix.values,
    cmap="RdBu",
    vmin=0.85,
    vmax=1.0
)

for i in range(4):

    for j in range(4):

        plt.text(
            j, i,
            f"{matrix.iloc[i, j]:.1%}",
            ha="center",
            va="center"
        )

plt.xticks(range(4), range(1, 5))
plt.yticks(range(4), range(1, 5))
plt.xlabel("Image region column")
plt.ylabel("Image region row")
plt.title("Regional 95% upper error coverage")
plt.colorbar(label="Empirical coverage")
plt.tight_layout()

plt.savefig(
    FIGURES / "19_regional_calibration.png",
    dpi=300
)

plt.close()

# Summary

summary = {
    "seed": SEED,
    "folds": FOLDS,
    "interior_pixels": int(interior.sum()),
    "reference_block": 128,
    "reference_buffer": 32,
    "phase10_reproduction_verified": True,
    "skipped_configurations": skipped,
    "nonlinear_quantile_crossing_corrected": True,
    "models": json.loads(
        pooled.to_json(orient="records")
    )
}

(METRICS / "robustness_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nPOOLED MODEL COMPARISON")

print(
    pooled[
        [
            "model", "rmse", "mae", "r2",
            "coverage_90", "coverage_95",
            "pinball_90", "pinball_95",
            "mean_q95"
        ]
    ].to_string(index=False)
)

print("\nSPATIAL SENSITIVITY")

print(
    sensitivity.loc[
        sensitivity.fold == "pooled",
        [
            "model", "block", "buffer",
            "r2", "coverage_95", "pinball_95"
        ]
    ].to_string(index=False)
)

print("\nREGIONAL COVERAGE RANGE")

print(
    regional.groupby("model")[
        "coverage_95"
    ].agg(["min", "mean", "max"])
)

print("\nSKIPPED CONFIGURATIONS")
print(skipped)

print("\nPhase 11 robustness analysis completed.")
