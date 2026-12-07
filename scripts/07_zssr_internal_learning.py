from pathlib import Path

from case_study_source import case_study_source
from time import perf_counter
import random
import json
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path(__file__).resolve().parents[1]

SOURCE = case_study_source()
CONTROL = ROOT / "outputs/controlled_exact4x"
OUTPUT = ROOT / "outputs/zssr"
METRICS = ROOT / "metrics"
MODELS = ROOT / "models"

OUTPUT.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

DEVICE = torch.device("cuda")

SEED = 42
SCALE = 4
PATCH = 64
BATCH = 16
STEPS = 3000
LR = 0.001
TILE = 128
PADDING = 16

def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

def to_tensor(image):
    return torch.from_numpy(
        np.array(image, dtype=np.float32) / 255
    ).permute(2, 0, 1).unsqueeze(0)

def to_image(tensor):
    array = (
        tensor.squeeze(0)
        .permute(1, 2, 0)
        .clamp(0, 1)
        .mul(255)
        .round()
        .byte()
        .cpu()
        .numpy()
    )
    return Image.fromarray(array)

class InternalSR(nn.Module):

    def __init__(self):
        super().__init__()

        layers = [
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        ]

        for _ in range(6):
            layers.extend([
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(inplace=True)
            ])

        layers.append(
            nn.Conv2d(64, 3, 3, padding=1)
        )

        self.residual = nn.Sequential(*layers)

        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)

    def forward(self, x):

        base = F.interpolate(
            x,
            scale_factor=SCALE,
            mode="bicubic",
            align_corners=False
        )

        return base + self.residual(base)

def sample_batch(source):

    _, _, h, w = source.shape
    patches = []

    for _ in range(BATCH):

        y = random.randint(0, h - PATCH)
        x = random.randint(0, w - PATCH)

        patch = source[
            :, :, y:y+PATCH, x:x+PATCH
        ]

        if random.random() < 0.5:
            patch = torch.flip(patch, dims=[3])

        if random.random() < 0.5:
            patch = torch.flip(patch, dims=[2])

        patch = torch.rot90(
            patch,
            random.randint(0, 3),
            dims=[2, 3]
        )

        patches.append(patch)

    target = torch.cat(patches, dim=0)

    degraded = F.interpolate(
        target,
        scale_factor=1 / SCALE,
        mode="bicubic",
        align_corners=False,
        antialias=True
    ).clamp(0, 1)

    return degraded, target

def train_model(image, name):

    reset_seed()

    source = to_tensor(image).to(DEVICE)

    model = InternalSR().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[1500, 2500],
        gamma=0.5
    )

    history = []

    torch.cuda.synchronize()
    start = perf_counter()

    model.train()

    for step in range(1, STEPS + 1):

        degraded, target = sample_batch(source)

        optimizer.zero_grad(set_to_none=True)

        prediction = model(degraded)

        loss = F.l1_loss(prediction, target)

        loss.backward()
        optimizer.step()
        scheduler.step()

        history.append({
            "step": step,
            "loss": loss.item(),
            "learning_rate":
                optimizer.param_groups[0]["lr"]
        })

        if step == 1 or step % 100 == 0:

            print(
                f"{name} | "
                f"Step {step}/{STEPS} | "
                f"Loss: {loss.item():.6f}",
                flush=True
            )

    torch.cuda.synchronize()

    elapsed = perf_counter() - start

    with open(
        METRICS / f"zssr_{name}_training.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    torch.save(
        model.state_dict(),
        MODELS / f"zssr_{name}.pth"
    )

    print(
        f"{name} training: {elapsed:.2f} seconds"
    )

    return model.eval(), elapsed

def reconstruct(model, image):

    source = to_tensor(image)

    _, _, h, w = source.shape

    result = torch.empty(
        (1, 3, h*SCALE, w*SCALE),
        dtype=torch.float32
    )

    torch.cuda.synchronize()
    start = perf_counter()

    with torch.inference_mode():

        for y in range(0, h, TILE):

            for x in range(0, w, TILE):

                y1 = min(y + TILE, h)
                x1 = min(x + TILE, w)

                py0 = max(y - PADDING, 0)
                px0 = max(x - PADDING, 0)

                py1 = min(y1 + PADDING, h)
                px1 = min(x1 + PADDING, w)

                patch = source[
                    :, :, py0:py1, px0:px1
                ].to(DEVICE)

                pred = model(patch).cpu()

                cy0 = (y - py0) * SCALE
                cx0 = (x - px0) * SCALE

                cy1 = cy0 + (y1-y)*SCALE
                cx1 = cx0 + (x1-x)*SCALE

                result[
                    :, :,
                    y*SCALE:y1*SCALE,
                    x*SCALE:x1*SCALE
                ] = pred[
                    :, :, cy0:cy1, cx0:cx1
                ]

    torch.cuda.synchronize()

    elapsed = perf_counter() - start

    return to_image(result), elapsed

# Experiment A: full-image reconstruction

with Image.open(SOURCE) as img:
    icc = img.info.get("icc_profile")
    original = img.convert("RGB")

print("\nTraining full-image model")

model, full_training = train_model(
    original, "full"
)

enlarged, full_inference = reconstruct(
    model, original
)

save_options = {"dpi": (300, 300)}

if icc:
    save_options["icc_profile"] = icc

enlarged.save(
    OUTPUT / "cappadocia_zssr_4x.png",
    **save_options
)

del model
torch.cuda.empty_cache()

# Experiment B: controlled evaluation
# Train ONLY on the degraded observation.

degraded = Image.open(
    CONTROL / "degraded.png"
).convert("RGB")

print("\nTraining independent controlled model")

model, controlled_training = train_model(
    degraded, "controlled"
)

reconstructed, controlled_inference = reconstruct(
    model, degraded
)

# Reference accessed only after training.

reference = Image.open(
    CONTROL / "reference.png"
).convert("RGB")

assert reconstructed.size == reference.size

reconstructed.save(CONTROL / "zssr.png")

ref = np.asarray(reference)
pred = np.asarray(reconstructed)

mse = np.mean(
    (ref.astype(np.float64) -
     pred.astype(np.float64)) ** 2
)

psnr = peak_signal_noise_ratio(
    ref, pred, data_range=255
)

ssim = structural_similarity(
    ref, pred,
    channel_axis=2,
    data_range=255
)

projected = np.asarray(
    reconstructed.resize(
        degraded.size,
        Image.Resampling.BICUBIC
    )
)

lr = np.asarray(degraded)

consistency = np.mean(
    (lr.astype(np.float64) -
     projected.astype(np.float64)) ** 2
)

record = {
    "method": "zssr",
    "device": "CUDA",
    "scale": SCALE,
    "reference_width": reference.width,
    "reference_height": reference.height,
    "mse": float(mse),
    "psnr_db": float(psnr),
    "ssim": float(ssim),
    "downsampling_consistency_mse":
        float(consistency),
    "reconstruction_seconds":
        controlled_inference,
    "training_seconds":
        controlled_training
}

with open(
    METRICS / "zssr_controlled_exact4x.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=record.keys()
    )

    writer.writeheader()
    writer.writerow(record)

configuration = {
    "architecture": "ZSSR-inspired residual CNN",
    "external_pretraining": False,
    "seed": SEED,
    "scale": SCALE,
    "patch_size": PATCH,
    "batch_size": BATCH,
    "training_steps": STEPS,
    "learning_rate": LR,
    "loss": "L1",
    "optimizer": "Adam",
    "tile_size": TILE,
    "padding": PADDING,
    "gpu": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "full_training_seconds": full_training,
    "full_inference_seconds": full_inference,
    "controlled_training_seconds":
        controlled_training,
    "controlled_inference_seconds":
        controlled_inference,
    "output_width": enlarged.width,
    "output_height": enlarged.height
}

with open(
    METRICS / "zssr_configuration.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(configuration, f, indent=2)

print("\nConfiguration:")
print(json.dumps(configuration, indent=2))

print("\nControlled evaluation:")
print(json.dumps(record, indent=2))

print("\nZSSR-inspired experiments completed.")

