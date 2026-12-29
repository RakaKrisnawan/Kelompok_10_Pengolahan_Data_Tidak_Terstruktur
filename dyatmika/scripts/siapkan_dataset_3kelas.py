from pathlib import Path
import shutil
import sys

# Run this script from C:\RoadDamageProject
PROJECT = Path(__file__).resolve().parent
DATASET = PROJECT / "dataset"
OUTPUT = DATASET / "dataset_3class"

# Dataset mapping for the project:
# 1 + 2 -> baik
# 3     -> rusak_ringan
# 4     -> rusak_berat
# 5 + 6 -> excluded (not road-severity classes)
MAPPING = {
    "1": "baik",
    "2": "baik",
    "3": "rusak_ringan",
    "4": "rusak_berat",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_class_root(split_name):
    base = DATASET / split_name
    if not base.exists():
        raise FileNotFoundError(f"Folder tidak ditemukan: {base}")

    candidates = []
    for folder in base.rglob("*"):
        if folder.is_dir():
            class_dirs = {p.name for p in folder.iterdir() if p.is_dir()}
            if set(MAPPING).issubset(class_dirs):
                candidates.append(folder)

    # Pick the deepest matching folder, e.g. train/RQD_train/RQD_train
    if not candidates:
        raise FileNotFoundError(
            f"Tidak menemukan folder kelas 1, 2, 3, dan 4 di dalam {base}."
        )
    candidates.sort(key=lambda p: len(p.parts), reverse=True)
    return candidates[0]


def main():
    print("Mencari folder sumber train dan test...")
    sources = {
        "train": find_class_root("train"),
        "test": find_class_root("test"),
    }
    for split, path in sources.items():
        print(f"{split}: {path}")

    if OUTPUT.exists():
        print(f"\nFolder output sudah ada: {OUTPUT}")
        print("Agar tidak menimpa hasil lama, hapus/ubah nama folder itu terlebih dahulu.")
        sys.exit(1)

    total = {split: {label: 0 for label in set(MAPPING.values())}
             for split in ("train", "test")}

    for split, source in sources.items():
        for class_id, label in MAPPING.items():
            source_class = source / class_id
            destination = OUTPUT / split / label
            destination.mkdir(parents=True, exist_ok=True)

            images = [
                p for p in source_class.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            for image in images:
                # Prefix source class to avoid filename collisions after merging classes 1 and 2.
                target = destination / f"class{class_id}_{image.name}"
                shutil.copy2(image, target)
                total[split][label] += 1

    print("\nSELESAI. Ringkasan jumlah gambar:")
    for split in ("train", "test"):
        print(f"\n{split.upper()}")
        for label, count in total[split].items():
            print(f"  {label}: {count}")
    print(f"\nHasil tersimpan di: {OUTPUT}")
    print("Folder kelas 5 dan 6 sengaja tidak disertakan.")


if __name__ == "__main__":
    main()
