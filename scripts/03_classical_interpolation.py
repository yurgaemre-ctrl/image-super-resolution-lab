from pathlib import Path

from case_study_source import case_study_source
from time import perf_counter
import csv
import numpy as np
from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = case_study_source()
OUTPUT = ROOT / "outputs"
METRICS = ROOT / "metrics"


with Image.open(SOURCE) as img:
    icc = img.info.get("icc_profile")
    original = img.convert("RGB")

scale = 4
width, height = original.size
target_size = (width * scale, height * scale)

methods = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS
}

reference = np.asarray(original)

# Controlled degradation experiment
degraded = original.resize(
    (width // scale, height // scale),
    Image.Resampling.BICUBIC
)

degraded_dir = ROOT / "degraded"
degraded_dir.mkdir(exist_ok=True)

degraded.save(degraded_dir / "synthetic_lr.png")

records = []

for name, method in methods.items():

    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    enlarged = original.resize(target_size, method)
    elapsed = perf_counter() - start

    destination = folder / f"cappadocia_{name}_4x.png"

    save_options = {"dpi": (300, 300)}

    if icc:
        save_options["icc_profile"] = icc

    enlarged.save(destination, **save_options)

    # Controlled reconstruction against known reference
    reconstructed = degraded.resize(original.size, method)
    predicted = np.asarray(reconstructed)

    reconstructed.save(
        folder / f"controlled_{name}.png"
    )

    psnr = peak_signal_noise_ratio(
        reference,
        predicted,
        data_range=255
    )

    ssim = structural_similarity(
        reference,
        predicted,
        channel_axis=2,
        data_range=255
    )

    mse = np.mean(
        (reference.astype(float) -
         predicted.astype(float)) ** 2
    )

    records.append({
        "method": name,
        "scale": scale,
        "output_width": target_size[0],
        "output_height": target_size[1],
        "resize_seconds": elapsed,
        "controlled_mse": mse,
        "controlled_psnr_db": psnr,
        "controlled_ssim": ssim,
        "output_bytes": destination.stat().st_size
    })

    print(
        f"{name:10s} | "
        f"PSNR: {psnr:.4f} dB | "
        f"SSIM: {ssim:.6f} | "
        f"Time: {elapsed:.4f} s"
    )

with open(
    METRICS / "classical_interpolation.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)

print("\nOutput dimensions:", target_size)
print("Classical interpolation completed.")
