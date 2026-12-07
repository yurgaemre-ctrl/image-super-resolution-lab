from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import hashlib
import json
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
MODEL = ROOT / "models/SwinIR_classical_x4.pth"
OUTPUT = ROOT / "outputs/swinir"
CONTROL = ROOT / "outputs/controlled_exact4x"
METRICS = ROOT / "metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest()

assert source_hash == (
    "69086e4521e80fddc740d577eef7cdde4"
    "bb64fcaa50c8c6130848d818c8afb3b"
)

expected_model_hash = (
    METRICS / "swinir_model_hash.txt"
).read_text().strip().lower()

assert model_hash == expected_model_hash

device = torch.device("cuda")
scale = 4
tile_size = 256
padding = 32

print("Loading SwinIR...")

model = ModelLoader().load_from_file(
    str(MODEL)
).eval().to(device)

assert model.scale == scale

print("Architecture:", model.architecture)
print("GPU:", torch.cuda.get_device_name(0))

def to_tensor(image):

    array = np.array(image, dtype=np.float32) / 255.0

    return torch.from_numpy(array).permute(
        2, 0, 1
    ).unsqueeze(0)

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

def tiled_inference(image):

    source = to_tensor(image)
    height, width = source.shape[-2:]

    result = torch.empty(
        (1, 3, height * scale, width * scale),
        dtype=torch.float32
    )

    total = (
        ((height + tile_size - 1) // tile_size)
        * ((width + tile_size - 1) // tile_size)
    )

    completed = 0

    with torch.inference_mode():

        for y in range(0, height, tile_size):

            for x in range(0, width, tile_size):

                y1 = min(y + tile_size, height)
                x1 = min(x + tile_size, width)

                py0 = max(y - padding, 0)
                px0 = max(x - padding, 0)

                py1 = min(y1 + padding, height)
                px1 = min(x1 + padding, width)

                tile = source[
                    :, :, py0:py1, px0:px1
                ].to(device)

                prediction = model(tile).cpu()

                cy0 = (y - py0) * scale
                cx0 = (x - px0) * scale

                cy1 = cy0 + (y1 - y) * scale
                cx1 = cx0 + (x1 - x) * scale

                result[
                    :, :,
                    y * scale:y1 * scale,
                    x * scale:x1 * scale
                ] = prediction[
                    :, :, cy0:cy1, cx0:cx1
                ]

                del tile, prediction

                completed += 1

                print(
                    f"Tile {completed}/{total}",
                    flush=True
                )

    return result

# Full-resolution reconstruction

with Image.open(SOURCE) as img:
    icc = img.info.get("icc_profile")
    original = img.convert("RGB")

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

start = perf_counter()

result = tiled_inference(original)

torch.cuda.synchronize()

elapsed = perf_counter() - start

peak_allocated = (
    torch.cuda.max_memory_allocated() / 1024**3
)

peak_reserved = (
    torch.cuda.max_memory_reserved() / 1024**3
)

destination = OUTPUT / "cappadocia_swinir_4x.png"

save_options = {"dpi": (300, 300)}

if icc:
    save_options["icc_profile"] = icc

enlarged = to_image(result)
enlarged.save(destination, **save_options)

metrics = {
    "method": "SwinIR_classical_x4",
    "source_sha256": source_hash,
    "model_sha256": model_hash,
    "output_sha256": hashlib.sha256(
        destination.read_bytes()
    ).hexdigest(),
    "torch_version": torch.__version__,
    "spandrel_version": version("spandrel"),
    "cuda_version": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "precision": "FP32",
    "scale": scale,
    "tile_size": tile_size,
    "padding": padding,
    "input_width": original.width,
    "input_height": original.height,
    "output_width": enlarged.width,
    "output_height": enlarged.height,
    "inference_seconds": elapsed,
    "peak_allocated_vram_gib": peak_allocated,
    "peak_reserved_vram_gib": peak_reserved,
    "output_bytes": destination.stat().st_size
}

with open(
    METRICS / "swinir_inference.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))

del result, enlarged

# Controlled reconstruction experiment

print("\nStarting controlled evaluation...")

reference = Image.open(
    CONTROL / "reference.png"
).convert("RGB")

degraded = Image.open(
    CONTROL / "degraded.png"
).convert("RGB")

tensor = to_tensor(degraded).cuda()

with torch.inference_mode():
    warmup = model(tensor[:, :, :64, :64])

del warmup

torch.cuda.synchronize()

start = perf_counter()

with torch.inference_mode():
    result = model(tensor)

torch.cuda.synchronize()

controlled_elapsed = perf_counter() - start

reconstructed = to_image(result)

assert reconstructed.size == reference.size

reconstructed.save(CONTROL / "swinir.png")

ref = np.asarray(reference)
pred = np.asarray(reconstructed)
lr = np.asarray(degraded)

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

consistency = np.mean(
    (lr.astype(np.float64) -
     projected.astype(np.float64)) ** 2
)

record = {
    "method": "swinir",
    "device": "CUDA",
    "scale": scale,
    "reference_width": reference.width,
    "reference_height": reference.height,
    "mse": mse,
    "psnr_db": psnr,
    "ssim": ssim,
    "downsampling_consistency_mse": consistency,
    "reconstruction_seconds": controlled_elapsed
}

with open(
    METRICS / "swinir_controlled_exact4x.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=record.keys()
    )

    writer.writeheader()
    writer.writerow(record)

print("\nControlled evaluation results:")
print(json.dumps(record, indent=2))
print("\nSwinIR experiments completed.")

