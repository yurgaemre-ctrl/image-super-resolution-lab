from pathlib import Path
from time import perf_counter
import hashlib
import json
import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "originals/cappadocia_original.jpeg"
MODEL = ROOT / "models/RealESRGAN_x4plus.pth"
OUTPUT = ROOT / "outputs/realesrgan"
METRICS = ROOT / "metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(exist_ok=True)

assert torch.cuda.is_available()

source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest()

assert source_hash == (
    "69086e4521e80fddc740d577eef7cdde4"
    "bb64fcaa50c8c6130848d818c8afb3b"
)

assert model_hash == (
    "4fa0d38905f75ac06eb49a7951b426670"
    "021be3018265fd191d2125df9d682f1"
)

device = torch.device("cuda")

tile_size = 256
padding = 32
scale = 4

print("Loading Real-ESRGAN...")
print("GPU:", torch.cuda.get_device_name(0))

model = ModelLoader().load_from_file(str(MODEL))
model = model.eval().to(device)

assert model.scale == scale

with Image.open(SOURCE) as img:
    icc = img.info.get("icc_profile")
    rgb = np.asarray(img.convert("RGB")).copy()

height, width = rgb.shape[:2]

source = torch.from_numpy(rgb).permute(2, 0, 1)
source = source.unsqueeze(0).float() / 255.0

result = torch.empty(
    (1, 3, height * scale, width * scale),
    dtype=torch.float32,
    device="cpu"
)

total_tiles = (
    ((height + tile_size - 1) // tile_size)
    * ((width + tile_size - 1) // tile_size)
)

completed = 0

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

start = perf_counter()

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
                f"Tile {completed}/{total_tiles}",
                flush=True
            )

torch.cuda.synchronize()

elapsed = perf_counter() - start

peak_allocated = (
    torch.cuda.max_memory_allocated() / 1024**3
)

peak_reserved = (
    torch.cuda.max_memory_reserved() / 1024**3
)

array = (
    result.squeeze(0)
    .permute(1, 2, 0)
    .clamp(0, 1)
    .mul(255)
    .round()
    .byte()
    .numpy()
)

destination = OUTPUT / "cappadocia_realesrgan_4x.png"

save_options = {"dpi": (300, 300)}

if icc:
    save_options["icc_profile"] = icc

Image.fromarray(array).save(
    destination,
    **save_options
)

metrics = {
    "method": "RealESRGAN_x4plus",
    "architecture": "ESRGAN",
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
    "total_tiles": total_tiles,
    "input_width": width,
    "input_height": height,
    "output_width": width * scale,
    "output_height": height * scale,
    "inference_seconds": elapsed,
    "peak_allocated_vram_gib": peak_allocated,
    "peak_reserved_vram_gib": peak_reserved,
    "output_bytes": destination.stat().st_size
}

with open(
    METRICS / "realesrgan_inference.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
print("\nReal-ESRGAN reconstruction completed.")
print("Saved:", destination)
