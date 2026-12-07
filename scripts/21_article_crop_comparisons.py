from pathlib import Path

from case_study_source import case_study_source
from PIL import Image, ImageDraw, ImageFont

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

# Coordinates in the original 960 x 1191 image
regions = {
    "02_left_balloon": (15, 550, 115, 675),
    "03_central_balloon": (410, 475, 510, 600),
    "04_upper_balloon": (680, 310, 780, 435),
    "05_rocky_landscape": (550, 725, 700, 850),
    "06_sky_clouds": (60, 110, 210, 235),
}

font = ImageFont.truetype("arial.ttf", 28)
small = ImageFont.truetype("arial.ttf", 18)

tile_w, tile_h = 640, 600

for region_name, coords in regions.items():

    canvas = Image.new(
        "RGB", (tile_w * 4, tile_h * 2), "white"
    )

    draw = ImageDraw.Draw(canvas)

    for i, (name, path) in enumerate(methods):

        with Image.open(path) as source:
            image = source.convert("RGB")

        scale = 1 if name == "Source JPEG" else 4
        crop_coords = tuple(v * scale for v in coords)

        crop = image.crop(crop_coords)

        # Display original pixels without smoothing
        if name == "Source JPEG":
            crop = crop.resize(
                (crop.width * 4, crop.height * 4),
                Image.Resampling.NEAREST
            )

        x = (i % 4) * tile_w
        y = (i // 4) * tile_h

        canvas.paste(
            crop,
            (x + (tile_w - crop.width)//2, y + 55)
        )

        draw.text(
            (x + tile_w//2, y + 15),
            name,
            fill="black",
            font=font,
            anchor="mt"
        )

        if name == "Source JPEG":
            draw.text(
                (x + tile_w//2, y + 570),
                "Source pixels enlarged for inspection",
                fill="black",
                font=small,
                anchor="mt"
            )

    output = destination / f"{region_name}.png"
    canvas.save(output)
    print(f"Saved: {output}")


