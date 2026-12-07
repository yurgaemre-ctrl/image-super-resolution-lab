from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import sobel, uniform_filter
from skimage.measure import shannon_entropy

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "originals/cappadocia_original.jpeg"
METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"

METRICS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

expected_hash = (
    "69086e4521e80fddc740d577eef7cdde4"
    "bb64fcaa50c8c6130848d818c8afb3b"
)

assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == expected_hash

with Image.open(SOURCE) as img:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)

height, width, channels = rgb.shape

print("Image shape:", rgb.shape)
print("Total pixels:", height * width)

# 1. Descriptive statistics

records = []

for i, channel in enumerate(["Red", "Green", "Blue"]):
    values = rgb[:, :, i]

    records.append({
        "channel": channel,
        "mean": values.mean(),
        "std": values.std(),
        "min": values.min(),
        "max": values.max(),
        "median": np.median(values),
        "entropy_bits": shannon_entropy(values)
    })

stats = pd.DataFrame(records)

stats.to_csv(
    METRICS / "rgb_statistics.csv",
    index=False
)

print(stats.to_string(index=False))

# 2. RGB distributions

plt.figure(figsize=(10, 6))

for i, colour in enumerate(["red", "green", "blue"]):
    plt.hist(
        rgb[:, :, i].ravel(),
        bins=np.arange(257),
        color=colour,
        alpha=0.4,
        label=colour.capitalize()
    )

plt.xlabel("Pixel intensity")
plt.ylabel("Frequency")
plt.title("RGB intensity distributions")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "01_rgb_histograms.png", dpi=300)
plt.close()

# 3. Grayscale intensity

gray = (
    0.2126 * rgb[:, :, 0]
    + 0.7152 * rgb[:, :, 1]
    + 0.0722 * rgb[:, :, 2]
)

# 4. Spatial autocorrelation

lags = [1, 2, 4, 8, 16, 32, 64]
correlations = []

for lag in lags:
    horizontal = np.corrcoef(
        gray[:, :-lag].ravel(),
        gray[:, lag:].ravel()
    )[0, 1]

    vertical = np.corrcoef(
        gray[:-lag, :].ravel(),
        gray[lag:, :].ravel()
    )[0, 1]

    correlations.append({
        "lag_pixels": lag,
        "horizontal": horizontal,
        "vertical": vertical
    })

corr = pd.DataFrame(correlations)

corr.to_csv(
    METRICS / "spatial_autocorrelation.csv",
    index=False
)

print("\nSpatial autocorrelation:")
print(corr.to_string(index=False))

plt.figure(figsize=(9, 5))
plt.plot(lags, corr["horizontal"], "o-", label="Horizontal")
plt.plot(lags, corr["vertical"], "s-", label="Vertical")
plt.xscale("log", base=2)
plt.xticks(lags, lags)
plt.xlabel("Spatial lag (pixels)")
plt.ylabel("Pearson correlation")
plt.title("Spatial dependence by pixel distance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / "02_spatial_autocorrelation.png", dpi=300)
plt.close()

# 5. Gradient magnitude

gx = sobel(gray, axis=1) / 8
gy = sobel(gray, axis=0) / 8
gradient = np.hypot(gx, gy)

plt.figure(figsize=(8, 10))
plt.imshow(gradient, cmap="magma",
           vmax=np.percentile(gradient, 99))
plt.colorbar(label="Gradient magnitude")
plt.title("Spatial gradient magnitude")
plt.axis("off")
plt.tight_layout()
plt.savefig(FIGURES / "03_gradient_map.png", dpi=300)
plt.close()

# 6. Local patch variance

patch_size = 16

local_mean = uniform_filter(gray, size=patch_size)
local_mean_sq = uniform_filter(gray ** 2, size=patch_size)

local_variance = np.maximum(
    local_mean_sq - local_mean ** 2,
    0
)

plt.figure(figsize=(8, 10))
plt.imshow(
    local_variance,
    cmap="viridis",
    vmax=np.percentile(local_variance, 99)
)
plt.colorbar(label="Local intensity variance")
plt.title("Local variance: 16 x 16 pixel neighbourhood")
plt.axis("off")
plt.tight_layout()
plt.savefig(FIGURES / "04_local_variance.png", dpi=300)
plt.close()

# 7. Structural statistics

summary = pd.DataFrame([{
    "width": width,
    "height": height,
    "pixels": height * width,
    "grayscale_entropy_bits": shannon_entropy(
        np.rint(gray).astype(np.uint8)
    ),
    "mean_gradient": gradient.mean(),
    "median_gradient": np.median(gradient),
    "gradient_p95": np.percentile(gradient, 95),
    "mean_local_variance": local_variance.mean(),
    "patch_size": patch_size
}])

summary.to_csv(
    METRICS / "structural_statistics.csv",
    index=False
)

print("\nStructural statistics:")
print(summary.to_string(index=False))

print("\nExploratory analysis completed.")
