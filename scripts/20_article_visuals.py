from pathlib import Path

from case_study_source import case_study_source
from PIL import Image, ImageOps, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1]
destination = root / "article" / "visuals" / "phase12"
destination.mkdir(parents=True, exist_ok=True)

methods = [
    ("Source JPEG", case_study_source()),
    ("Nearest", root / "outputs/nearest/cappadocia_nearest_4x.png"),
    ("Bilinear", root / "outputs/bilinear/cappadocia_bilinear_4x.png"),
    ("Bicubic", root / "outputs/bicubic/cappadocia_bicubic_4x.png"),
    ("Lanczos", root / "outputs/lanczos/cappadocia_lanczos_4x.png"),
    ("Real-ESRGAN", root / "outputs/realesrgan/cappadocia_realesrgan_4x.png"),
    ("SwinIR", root / "outputs/swinir/cappadocia_swinir_4x.png"),
    ("ZSSR-inspired CNN", root / "outputs/zssr/cappadocia_zssr_4x.png"),
]

font = ImageFont.truetype("arial.ttf", 32)
small = ImageFont.truetype("arial.ttf", 23)

tile_w, tile_h = 600, 830

canvas = Image.new(
    "RGB", (tile_w * 4, tile_h * 2), "white"
)

draw = ImageDraw.Draw(canvas)

for i, (name, path) in enumerate(methods):
    image = Image.open(path).convert("RGB")
    dimensions = image.size

    preview = ImageOps.contain(
        image, (560, 720),
        Image.Resampling.LANCZOS
    )

    x = (i % 4) * tile_w
    y = (i // 4) * tile_h

    canvas.paste(
        preview,
        (x + (tile_w-preview.width)//2, y+75)
    )

    draw.text(
        (x+tile_w//2, y+20),
        name, fill="black",
        font=font, anchor="mt"
    )

    draw.text(
        (x+tile_w//2, y+800),
        f"{dimensions[0]} x {dimensions[1]}",
        fill="black", font=small, anchor="mt"
    )

output = destination / "01_full_image_comparison.png"
canvas.save(output)

print(f"Saved: {output.resolve()}")
