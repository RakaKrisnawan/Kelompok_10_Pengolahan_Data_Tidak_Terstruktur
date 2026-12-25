from pathlib import Path
import random
import math
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "dataset" / "dataset_900"
OUT = PROJECT / "results" / "audit_dataset.jpg"

CLASSES = ["baik", "rusak_ringan", "rusak_berat"]
SPLITS = ["train", "test"]
SAMPLES_PER_CLASS = 8
SEED = 2026
THUMB_W, THUMB_H = 220, 150
LABEL_H = 32
GAP = 12
HEADER_H = 42

def main():
    rng = random.Random(SEED)
    font = ImageFont.load_default()
    panels = []

    for split in SPLITS:
        for label in CLASSES:
            folder = DATA / split / label
            if not folder.exists():
                raise FileNotFoundError(f"Folder tidak ditemukan: {folder}")
            files = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in
                {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            if not files:
                raise ValueError(f"Tidak ada gambar di {folder}")
            chosen = rng.sample(files, min(SAMPLES_PER_CLASS, len(files)))
            panels.append((split, label, chosen))

    panel_cols = 4
    panel_rows = math.ceil(len(panels) / panel_cols)
    panel_w = 2 * THUMB_W + 3 * GAP
    panel_h = HEADER_H + 4 * (THUMB_H + LABEL_H + GAP) + GAP
    canvas = Image.new(
        "RGB",
        (panel_cols * panel_w + GAP, panel_rows * panel_h + GAP),
        "white"
    )
    draw = ImageDraw.Draw(canvas)

    for idx, (split, label, files) in enumerate(panels):
        px = GAP + (idx % panel_cols) * panel_w
        py = GAP + (idx // panel_cols) * panel_h
        draw.text((px, py), f"{split.upper()} - {label} (sampel {len(files)})",
                  fill="black", font=font)

        for j, path in enumerate(files):
            row, col = divmod(j, 2)
            x = px + col * (THUMB_W + GAP)
            y = py + HEADER_H + row * (THUMB_H + LABEL_H + GAP)
            try:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((THUMB_W, THUMB_H))
                    tile = Image.new("RGB", (THUMB_W, THUMB_H), "#e8e8e8")
                    ox = (THUMB_W - im.width) // 2
                    oy = (THUMB_H - im.height) // 2
                    tile.paste(im, (ox, oy))
                    canvas.paste(tile, (x, y))
                draw.text((x, y + THUMB_H + 2), path.name[:28],
                          fill="black", font=font)
            except Exception as e:
                draw.text((x, y), f"Gagal: {path.name}", fill="red", font=font)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, quality=90)
    print("Contact sheet selesai dibuat:")
    print(OUT)
    print("Menampilkan 8 sampel acak dari setiap kombinasi split dan kelas.")
    print("Total sampel visual:", len(panels) * SAMPLES_PER_CLASS)

if __name__ == "__main__":
    main()
