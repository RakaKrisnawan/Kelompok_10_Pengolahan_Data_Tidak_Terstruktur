from pathlib import Path
import random
import shutil
import csv

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "dataset" / "preprocessed"
DEST = PROJECT / "dataset" / "dataset_900"
CLASSES = ["baik", "rusak_ringan", "rusak_berat"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_PER_CLASS = 200
TEST_PER_CLASS = 100
SEED = 42

def main():
    if DEST.exists():
        raise FileExistsError(
            f"{DEST} sudah ada. Ubah nama/hapus folder tersebut sebelum menjalankan ulang."
        )

    rng = random.Random(SEED)
    manifest_rows = []

    for split, wanted in [("train", TRAIN_PER_CLASS), ("test", TEST_PER_CLASS)]:
        for label in CLASSES:
            source_folder = SOURCE / split / label
            if not source_folder.exists():
                raise FileNotFoundError(f"Folder tidak ditemukan: {source_folder}")

            images = sorted(
                p for p in source_folder.rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            )
            if len(images) < wanted:
                raise ValueError(
                    f"Gambar {split}/{label} hanya {len(images)}, perlu {wanted}."
                )

            selected = rng.sample(images, wanted)
            output_folder = DEST / split / label
            output_folder.mkdir(parents=True, exist_ok=True)

            for image in selected:
                # Keep a unique, stable filename and preserve the original extension.
                target_name = image.name
                target = output_folder / target_name
                if target.exists():
                    target_name = f"{image.stem}_{len(manifest_rows)}{image.suffix}"
                    target = output_folder / target_name

                shutil.copy2(image, target)
                manifest_rows.append([
                    split, label, str(image.relative_to(SOURCE)), str(target.relative_to(DEST))
                ])

            print(f"{split}/{label}: {len(selected)} gambar disalin.")

    manifest = DEST / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "label", "source_path", "subset_path"])
        writer.writerows(manifest_rows)

    print("\nSELESAI")
    print("Total gambar:", len(manifest_rows))
    print("Train:", TRAIN_PER_CLASS * len(CLASSES))
    print("Test:", TEST_PER_CLASS * len(CLASSES))
    print("Folder hasil:", DEST)
    print("Daftar file:", manifest)

if __name__ == "__main__":
    main()
