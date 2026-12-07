from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from scipy.stats import pearsonr, spearmanr
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
BOOT = ROOT / "outputs/bootstrap"
CONTROL = ROOT / "outputs/controlled_exact4x"
METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"

# Load existing reconstruction arrays

error = np.load(
    BOOT / "pixel_reconstruction_error.npy"
).astype(np.float64)

std = np.load(
    BOOT / "pixel_standard_deviation.npy"
).astype(np.float64)

h, w = error.shape

assert std.shape == (h, w, 3)

variability = np.sqrt(np.mean(std ** 2, axis=2))

# Verify consistency with previous analysis

summary = json.loads(
    (METRICS / "bootstrap_summary.json").read_text(
        encoding="utf-8-sig"
    )
)

observed_r = np.corrcoef(
    variability.ravel(), error.ravel()
)[0, 1]

assert np.isclose(
    observed_r,
    summary["error_variability_correlation"],
    atol=1e-5
), "Variability definition differs from previous analysis."

# Construct predictors from observed input only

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

df = pd.DataFrame({
    "x": xx.ravel(),
    "y": yy.ravel(),
    "error": error.ravel(),
    "variability": variability.ravel(),
    "gradient": gradient.ravel(),
    "variance": variance.ravel()
})

# Define spatial validation blocks

BLOCK = 128
BUFFER = 32

df["block"] = (
    (df.y // BLOCK) * ((w + BLOCK - 1) // BLOCK)
    + df.x // BLOCK
)

# Border sensitivity:
# exclude 32 reference pixels from each edge

interior = (
    (df.x >= 32) &
    (df.x < w - 32) &
    (df.y >= 32) &
    (df.y < h - 32)
)

datasets = {
    "full": df,
    "interior": df.loc[interior].copy()
}

models = {
    "M1_complexity": ["gradient", "variance"],
    "M2_variability": ["variability"],
    "M3_combined": [
        "gradient", "variance", "variability"
    ]
}

def fit_model(train, features):

    x = train[features].to_numpy()
    y = train.error.to_numpy()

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

def predict(data, features, fitted):

    beta, mean, sd = fitted

    x = data[features].to_numpy()

    return beta[0] + (
        (x - mean) / sd
    ) @ beta[1:]

def scores(y, predicted):

    residual = y - predicted
    mse = np.mean(residual ** 2)

    r2 = 1 - (
        np.sum(residual ** 2)
        / np.sum((y - y.mean()) ** 2)
    )

    return {
        "r2": float(r2),
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual)))
    }

correlations = []
regression = []
validation = []
sensitivity = []
deciles = []

for region, data in datasets.items():

    print("\nAnalysing:", region)
    print("Pixels:", len(data))

    for variable in [
        "variability", "gradient", "variance"
    ]:

        correlations.append({
            "region": region,
            "variable": variable,
            "pearson_r": pearsonr(
                data[variable], data.error
            ).statistic,
            "spearman_rho": spearmanr(
                data[variable], data.error
            ).statistic
        })

    fitted_scores = {}

    for name, features in models.items():

        fitted = fit_model(data, features)
        predicted = predict(data, features, fitted)

        result = scores(
            data.error.to_numpy(), predicted
        )

        fitted_scores[name] = result["r2"]

        for term, coefficient in zip(
            ["intercept"] + features, fitted[0]
        ):

            regression.append({
                "region": region,
                "model": name,
                "term": term,
                "coefficient": coefficient,
                **result
            })

    # Five contiguous horizontal validation bands.
    # Exclude neighbouring training pixels.

    cv_predictions = {
        name: np.full(len(data), np.nan)
        for name in models
    }

    boundaries = np.linspace(
        0, h, 6, dtype=int
    )

    ycoords = data.y.to_numpy()

    for fold in range(5):

        low = boundaries[fold]
        high = boundaries[fold + 1]

        test_mask = (
            (ycoords >= low) &
            (ycoords < high)
        )

        train_mask = (
            (ycoords < low - BUFFER) |
            (ycoords >= high + BUFFER)
        )

        train = data.loc[train_mask]
        test = data.loc[test_mask]

        for name, features in models.items():

            fitted = fit_model(train, features)
            predicted = predict(
                test, features, fitted
            )

            cv_predictions[name][test_mask] = predicted

            validation.append({
                "region": region,
                "fold": fold + 1,
                "model": name,
                "train_pixels": len(train),
                "test_pixels": len(test),
                **scores(
                    test.error.to_numpy(),
                    predicted
                )
            })

    cv_scores = {}

    for name, predicted in cv_predictions.items():

        assert np.isfinite(predicted).all()

        result = scores(
            data.error.to_numpy(), predicted
        )

        cv_scores[name] = result["r2"]

        validation.append({
            "region": region,
            "fold": "pooled",
            "model": name,
            "train_pixels": None,
            "test_pixels": len(data),
            **result
        })

    sensitivity.append({
        "region": region,
        "pixels": len(data),
        "complexity_r2": fitted_scores[
            "M1_complexity"
        ],
        "variability_r2": fitted_scores[
            "M2_variability"
        ],
        "combined_r2": fitted_scores[
            "M3_combined"
        ],
        "incremental_r2": (
            fitted_scores["M3_combined"]
            - fitted_scores["M1_complexity"]
        ),
        "cv_complexity_r2": cv_scores[
            "M1_complexity"
        ],
        "cv_combined_r2": cv_scores[
            "M3_combined"
        ],
        "cv_incremental_r2": (
            cv_scores["M3_combined"]
            - cv_scores["M1_complexity"]
        )
    })

    bins = pd.qcut(
        data.variability, 10, duplicates="drop"
    )

    grouped = data.groupby(
        bins, observed=True
    ).agg(
        pixels=("error", "size"),
        mean_variability=("variability", "mean"),
        mean_error=("error", "mean"),
        median_error=("error", "median"),
        p90_error=(
            "error", lambda x: x.quantile(0.9)
        )
    ).reset_index(drop=True)

    grouped["decile"] = np.arange(
        1, len(grouped) + 1
    )

    grouped["region"] = region

    deciles.append(grouped)

# Save analytical tables

tables = {
    "spatial_correlations": pd.DataFrame(correlations),
    "spatial_regression": pd.DataFrame(regression),
    "spatial_block_validation": pd.DataFrame(validation),
    "border_sensitivity": pd.DataFrame(sensitivity),
    "variability_deciles": pd.concat(deciles)
}

for name, table in tables.items():

    table.to_csv(
        METRICS / f"{name}.csv", index=False
    )

# Figure 08: variability versus reconstruction error

sample = datasets["interior"].sample(
    n=min(100000, len(datasets["interior"])),
    random_state=42
)

plt.figure(figsize=(8, 6))

plt.hexbin(
    sample.variability,
    sample.error,
    gridsize=65,
    bins="log",
    mincnt=1
)

plt.colorbar(label="Pixel count (log scale)")
plt.xlabel("Bootstrap reconstruction variability")
plt.ylabel("Pixel reconstruction RMSE")
plt.title("Variability and reconstruction error")
plt.tight_layout()

plt.savefig(
    FIGURES / "08_variability_error_relationship.png",
    dpi=300
)

plt.close()

# Figure 09: empirical error by variability decile

plt.figure(figsize=(9, 5))

for region, group in tables[
    "variability_deciles"
].groupby("region"):

    plt.plot(
        group.decile,
        group.mean_error,
        marker="o",
        label=region
    )

plt.xlabel("Realized variability quantile group")
plt.ylabel("Mean pixel reconstruction RMSE")
plt.title("Controlled reconstruction error by variability group")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "09_error_by_decile.png",
    dpi=300
)

plt.close()

# Figure 10: training convergence

training = pd.read_csv(
    METRICS / "bootstrap_training.csv"
)

training["smoothed_loss"] = (
    training.groupby("replicate")["loss"]
    .transform(
        lambda x: x.rolling(
            100, min_periods=1
        ).mean()
    )
)

training.to_csv(
    METRICS / "bootstrap_convergence.csv",
    index=False
)

plt.figure(figsize=(10, 6))

for replicate, group in training.groupby(
    "replicate"
):

    plt.plot(
        group.step,
        group.smoothed_loss,
        alpha=0.75,
        label=f"Replicate {replicate}"
    )

plt.xlabel("Training step")
plt.ylabel("L1 loss (100-step moving average)")
plt.title("Training loss by bootstrap replicate")
plt.legend(ncol=2, fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "10_bootstrap_convergence.png",
    dpi=300
)

plt.close()

print("\nSPATIAL CORRELATIONS")
print(tables["spatial_correlations"].to_string(index=False))

print("\nREGRESSION AND BORDER SENSITIVITY")
print(tables["border_sensitivity"].to_string(index=False))

print("\nSPATIAL CROSS-VALIDATION")

validation_df = tables["spatial_block_validation"]

print(
    validation_df.loc[
        validation_df.fold == "pooled"
    ].to_string(index=False)
)

print("\nVARIABILITY DECILES")

print(
    tables["variability_deciles"].to_string(index=False)
)

print("\nSpatial error analysis completed.")

