from pathlib import Path
from time import perf_counter
import ast
import csv
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "outputs/controlled_exact4x"
OUTPUT = ROOT / "outputs/bootstrap"
METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models/bootstrap"

for folder in [OUTPUT, METRICS, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

# Reuse existing ZSSR definitions without executing
# the original training experiments.

source_code = (
    ROOT / "scripts/07_zssr_internal_learning.py"
).read_text(encoding="utf-8-sig")

tree = ast.parse(source_code)

required = {
    "InternalSR",
    "to_tensor",
    "to_image",
    "reconstruct"
}

import torch.nn as nn

DEVICE = torch.device("cuda")
SCALE = 4
TILE = 128
PADDING = 16

for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        if node.name in required:
            module = ast.Module(
                body=[node], type_ignores=[]
            )
            exec(compile(module, "<zssr>", "exec"))

REPLICATES = 10
PATCH = 64
STRIDE = 32
BATCH = 16
STEPS = 3000
LR = 0.001
INIT_SEED = 42

degraded = Image.open(
    CONTROL / "degraded.png"
).convert("RGB")

source = to_tensor(degraded).to(DEVICE)

_, _, h, w = source.shape

def positions(length):

    starts = list(
        range(0, length - PATCH + 1, STRIDE)
    )

    if starts[-1] != length - PATCH:
        starts.append(length - PATCH)

    return starts

coordinates = [
    (y, x)
    for y in positions(h)
    for x in positions(w)
]

blocks = torch.cat([
    source[:, :, y:y+PATCH, x:x+PATCH]
    for y, x in coordinates
], dim=0)

N = len(blocks)

print("Source dimensions:", degraded.size)
print("Available spatial blocks:", N)
print("Bootstrap replicates:", REPLICATES)

records = []
histories = []
reconstructions = []
sampling_records = []

experiment_start = perf_counter()

for b in range(1, REPLICATES + 1):

    bootstrap_seed = 1000 + b

    rng = np.random.default_rng(bootstrap_seed)

    sampled_indices = rng.choice(
        N, size=N, replace=True
    )

    pool = blocks[
        torch.as_tensor(
            sampled_indices,
            device=DEVICE
        )
    ]

    for draw, index in enumerate(sampled_indices):

        y, x = coordinates[int(index)]

        sampling_records.append({
            "replicate": b,
            "draw": draw,
            "block_index": int(index),
            "source_y": y,
            "source_x": x
        })

    # Hold initialization and training random
    # sequences constant across replicates.

    random.seed(INIT_SEED)
    np.random.seed(INIT_SEED)
    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)

    model = InternalSR().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )

    scheduler = (
        torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[1500, 2500],
            gamma=0.5
        )
    )

    model.train()

    torch.cuda.synchronize()
    start = perf_counter()

    for step in range(1, STEPS + 1):

        indices = torch.randint(
            0, N, (BATCH,), device=DEVICE
        )

        target = pool[indices]

        if random.random() < 0.5:
            target = torch.flip(target, [3])

        if random.random() < 0.5:
            target = torch.flip(target, [2])

        target = torch.rot90(
            target,
            random.randint(0, 3),
            dims=[2, 3]
        )

        lr = F.interpolate(
            target,
            scale_factor=1 / SCALE,
            mode="bicubic",
            align_corners=False,
            antialias=True
        ).clamp(0, 1)

        optimizer.zero_grad(set_to_none=True)

        prediction = model(lr)

        loss = F.l1_loss(prediction, target)

        loss.backward()
        optimizer.step()
        scheduler.step()

        histories.append({
            "replicate": b,
            "step": step,
            "loss": loss.item()
        })

        if step % 500 == 0:

            print(
                f"Replicate {b}/{REPLICATES} | "
                f"Step {step}/{STEPS} | "
                f"Loss {loss.item():.6f}",
                flush=True
            )

    torch.cuda.synchronize()

    training_time = perf_counter() - start

    model.eval()

    reconstructed, inference_time = reconstruct(
        model, degraded
    )

    reconstructed.save(
        OUTPUT / f"replicate_{b:02d}.png"
    )

    torch.save(
        model.state_dict(),
        MODELS / f"replicate_{b:02d}.pth"
    )

    reconstructions.append(
        np.asarray(
            reconstructed,
            dtype=np.float32
        )
    )

    records.append({
        "replicate": b,
        "bootstrap_seed": bootstrap_seed,
        "initialization_seed": INIT_SEED,
        "available_blocks": N,
        "sampled_blocks": len(sampled_indices),
        "unique_blocks": len(
            np.unique(sampled_indices)
        ),
        "training_seconds": training_time,
        "inference_seconds": inference_time,
        "final_loss": loss.item()
    })

    print(
        f"Replicate {b} completed in "
        f"{training_time:.2f} seconds"
    )

    del model, optimizer, scheduler
    torch.cuda.empty_cache()

# Ground truth is accessed only after all
# bootstrap models have completed training.

reference = Image.open(
    CONTROL / "reference.png"
).convert("RGB")

ref = np.asarray(reference, dtype=np.float64)
observed = np.asarray(degraded, dtype=np.float64)

def evaluate(array):

    prediction = np.clip(
        np.rint(array), 0, 255
    ).astype(np.uint8)

    mse = np.mean(
        (ref - prediction.astype(np.float64)) ** 2
    )

    projected = np.asarray(
        Image.fromarray(prediction).resize(
            degraded.size,
            Image.Resampling.BICUBIC
        ),
        dtype=np.float64
    )

    return {
        "mse": float(mse),
        "psnr_db": float(
            peak_signal_noise_ratio(
                ref, prediction, data_range=255
            )
        ),
        "ssim": float(
            structural_similarity(
                ref, prediction,
                channel_axis=2,
                data_range=255
            )
        ),
        "downsampling_consistency_mse": float(
            np.mean((observed - projected) ** 2)
        )
    }

for record, array in zip(records, reconstructions):

    record.update(evaluate(array))

    print(
        f"Replicate {record['replicate']:02d} | "
        f"PSNR {record['psnr_db']:.4f} | "
        f"SSIM {record['ssim']:.6f}"
    )

stack = np.stack(reconstructions, axis=0)

ensemble_mean = stack.mean(axis=0)

ensemble_std = stack.std(axis=0, ddof=1)

variability = np.sqrt(
    np.mean(ensemble_std ** 2, axis=2)
)

ensemble_uint8 = np.clip(
    np.rint(ensemble_mean), 0, 255
).astype(np.uint8)

error = np.sqrt(
    np.mean(
        (ref - ensemble_uint8.astype(np.float64)) ** 2,
        axis=2
    )
)

Image.fromarray(ensemble_uint8).save(
    OUTPUT / "bootstrap_ensemble_mean.png"
)

np.save(
    OUTPUT / "pixel_standard_deviation.npy",
    ensemble_std
)

np.save(
    OUTPUT / "pixel_reconstruction_error.npy",
    error
)

error_variability_correlation = np.corrcoef(
    variability.ravel(),
    error.ravel()
)[0, 1]

ensemble_metrics = evaluate(ensemble_mean)

summary = {
    "replicates": REPLICATES,
    "block_size": PATCH,
    "block_stride": STRIDE,
    "available_blocks": N,
    "training_steps_per_replicate": STEPS,
    "initialization_seed": INIT_SEED,
    "ensemble_metrics": ensemble_metrics,
    "replicate_psnr_mean": float(
        np.mean([r["psnr_db"] for r in records])
    ),
    "replicate_psnr_sd": float(
        np.std(
            [r["psnr_db"] for r in records],
            ddof=1
        )
    ),
    "replicate_ssim_mean": float(
        np.mean([r["ssim"] for r in records])
    ),
    "replicate_ssim_sd": float(
        np.std(
            [r["ssim"] for r in records],
            ddof=1
        )
    ),
    "mean_pixel_variability": float(
        variability.mean()
    ),
    "median_pixel_variability": float(
        np.median(variability)
    ),
    "p95_pixel_variability": float(
        np.percentile(variability, 95)
    ),
    "error_variability_correlation": float(
        error_variability_correlation
    ),
    "total_seconds": (
        perf_counter() - experiment_start
    )
}

def write_csv(path, rows):

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

write_csv(
    METRICS / "bootstrap_replicates.csv",
    records
)

write_csv(
    METRICS / "bootstrap_training.csv",
    histories
)

write_csv(
    METRICS / "bootstrap_sampled_blocks.csv",
    sampling_records
)

with open(
    METRICS / "bootstrap_summary.json",
    "w", encoding="utf-8"
) as f:

    json.dump(summary, f, indent=2)

# Spatial variability map

plt.figure(figsize=(8, 10))

plt.imshow(
    variability,
    cmap="magma",
    vmax=np.percentile(variability, 99)
)

plt.colorbar(label="Pixel variability (RGB intensity)")
plt.title("Spatial bootstrap reconstruction variability")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    FIGURES / "05_bootstrap_variability.png",
    dpi=300
)

plt.close()

# Reconstruction error map

plt.figure(figsize=(8, 10))

plt.imshow(
    error,
    cmap="magma",
    vmax=np.percentile(error, 99)
)

plt.colorbar(label="Pixel reconstruction RMSE")
plt.title("Bootstrap ensemble reconstruction error")
plt.axis("off")
plt.tight_layout()

plt.savefig(
    FIGURES / "06_bootstrap_error.png",
    dpi=300
)

plt.close()

# Distribution of reconstruction performance

plt.figure(figsize=(9, 5))

plt.scatter(
    range(1, REPLICATES + 1),
    [r["psnr_db"] for r in records],
    label="Bootstrap replicates"
)

plt.axhline(
    26.36975740178181,
    linestyle="--",
    label="Original ZSSR"
)

plt.axhline(
    25.748017812021793,
    linestyle=":",
    label="Lanczos"
)

plt.axhline(
    ensemble_metrics["psnr_db"],
    linestyle="-.",
    label="Bootstrap ensemble"
)

plt.xlabel("Bootstrap replicate")
plt.ylabel("PSNR (dB)")
plt.title("Reconstruction fidelity across resampled datasets")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "07_bootstrap_performance.png",
    dpi=300
)

plt.close()

print("\nBootstrap summary:")
print(json.dumps(summary, indent=2))
print("\nSpatial bootstrap completed.")

