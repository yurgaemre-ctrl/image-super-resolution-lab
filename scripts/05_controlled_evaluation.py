from pathlib import Path
from time import perf_counter
import hashlib
import csv
import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "originals/cappadocia_original.jpeg"
MODEL = ROOT / "models/RealESRGAN_x4plus.pth"
OUTPUT = ROOT / "outputs/controlled_exact4x"
METRICS = ROOT / "metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)

assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == (
    "69086e4521e80fddc740d577eef7cdde4"
    "bb64fcaa50c8c6130848d818c8afb3b"
)

assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == (
    "4fa0d38905f75ac06eb49a7951b426670"
    "021be3018265fd191d2125df9d682f1"
)

scale = 4

with Image.open(SOURCE) as img:
    original = img.convert("RGB")

w, h = original.size

w = w - w % scale
h = h - h % scale

reference = original.crop((0, 0, w, h))

degraded = reference.resize(
    (w // scale, h // scale),
    Image.Resampling.BICUBIC
)

reference.save(OUTPUT / "reference.png")
degraded.save(OUTPUT / "degraded.png")

ref = np.asarray(reference)
lr = np.asarray(degraded)

records = []

def evaluate(name, reconstructed, elapsed, device):

    predicted = np.asarray(reconstructed)

    assert predicted.shape == ref.shape

    mse = np.mean(
        (ref.astype(np.float64) -
         predicted.astype(np.float64)) ** 2
    )

    psnr = peak_signal_noise_ratio(
        ref, predicted, data_range=255
    )

    ssim = structural_similarity(
        ref, predicted,
        channel_axis=2,
        data_range=255
    )

    projected = np.asarray(
        reconstructed.resize(
            degraded.size,
            Image.Resampling.BICUBIC
        )
    )

    consistency_mse = np.mean(
        (lr.astype(np.float64) -
         projected.astype(np.float64)) ** 2
    )

    reconstructed.save(OUTPUT / f"{name}.png")

    records.append({
        "method": name,
        "device": device,
        "scale": scale,
        "reference_width": w,
        "reference_height": h,
        "mse": mse,
        "psnr_db": psnr,
        "ssim": ssim,
        "downsampling_consistency_mse": consistency_mse,
        "reconstruction_seconds": elapsed
    })

    print(
        f"{name:15s} | "
        f"MSE: {mse:.4f} | "
        f"PSNR: {psnr:.4f} | "
        f"SSIM: {ssim:.6f} | "
        f"Consistency: {consistency_mse:.4f} | "
        f"Time: {elapsed:.4f}s"
    )

methods = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS
}

for name, method in methods.items():

    start = perf_counter()

    reconstructed = degraded.resize(
        reference.size, method
    )

    elapsed = perf_counter() - start

    evaluate(name, reconstructed, elapsed, "CPU")

assert torch.cuda.is_available()

model = ModelLoader().load_from_file(
    str(MODEL)
).eval().cuda()

assert model.scale == scale

tensor = torch.from_numpy(
    np.array(degraded, dtype=np.float32) / 255.0
).permute(2, 0, 1).unsqueeze(0).cuda()

# GPU warm-up
with torch.inference_mode():
    warmup = model(tensor[:, :, :64, :64])

del warmup

torch.cuda.synchronize()

start = perf_counter()

with torch.inference_mode():
    result = model(tensor)

torch.cuda.synchronize()

elapsed = perf_counter() - start

result = (
    result.squeeze(0)
    .clamp(0, 1)
    .permute(1, 2, 0)
    .cpu()
    .numpy()
)

result = np.rint(result * 255).astype(np.uint8)

evaluate(
    "realesrgan",
    Image.fromarray(result),
    elapsed,
    "CUDA"
)

with open(
    METRICS / "controlled_exact4x.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)

print("\nReference dimensions:", reference.size)
print("Degraded dimensions:", degraded.size)
print("Controlled evaluation completed.")

