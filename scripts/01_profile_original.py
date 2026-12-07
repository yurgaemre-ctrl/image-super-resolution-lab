from pathlib import Path

from case_study_source import case_study_source
from PIL import Image
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = case_study_source()
OUTPUT = ROOT / "metrics/original_profile.json"

with Image.open(SOURCE) as img:
    w, h = img.size
    dpi = img.info.get("dpi")

    profile = {
        "filename": SOURCE.name,
        "format": img.format,
        "width": w,
        "height": h,
        "megapixels": round(w * h / 1e6, 3),
        "colour_mode": img.mode,
        "file_size_bytes": SOURCE.stat().st_size,
        "dpi": [float(x) for x in dpi] if dpi else None,
        "exif_available": bool(img.getexif()),
        "icc_profile_available": bool(img.info.get("icc_profile")),
        "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    }

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(json.dumps(profile, indent=4) + "\n")

print(json.dumps(profile, indent=4))
print(f"\nProfile saved to: {OUTPUT}")
