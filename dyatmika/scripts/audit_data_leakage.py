from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import itertools
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "dataset" / "dataset_900"
RESULTS = PROJECT / "results"
MANIFEST = DATA / "manifest.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def dhash(path, size=8):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size))
        pixels = np.asarray(im)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value

def hamming(a, b):
    return (a ^ b).bit_count()

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Folder tidak ditemukan: {DATA}")

    train = sorted(p for p in (DATA / "train").rglob("*")
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    test = sorted(p for p in (DATA / "test").rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)
    print(f"Jumlah train: {len(train)}")
    print(f"Jumlah test : {len(test)}")

    print("\nMenghitung hash file...")
    train_hash = defaultdict(list)
    test_hash = defaultdict(list)
    for p in train:
        train_hash[sha256(p)].append(p)
    for p in test:
        test_hash[sha256(p)].append(p)

    exact = []
    for value in train_hash.keys() & test_hash.keys():
        for a in train_hash[value]:
            for b in test_hash[value]:
                exact.append((str(a), str(b), value))

    print("Duplikat identik lintas train-test:", len(exact))

    print("\nMemeriksa nama file...")
    train_names = defaultdict(list)
    test_names = defaultdict(list)
    for p in train:
        train_names[p.name.lower()].append(p)
    for p in test:
        test_names[p.name.lower()].append(p)
    common_names = sorted(train_names.keys() & test_names.keys())
    print("Nama file sama lintas train-test:", len(common_names))

    print("\nMenghitung perceptual hash untuk pemeriksaan kemiripan...")
    train_hashes = [(p, dhash(p)) for p in train]
    test_hashes = [(p, dhash(p)) for p in test]
    near = []
    # dHash distance <= 4 is a candidate for visual review, not proof of leakage.
    for a, ha in train_hashes:
        for b, hb in test_hashes:
            distance = hamming(ha, hb)
            if distance <= 4:
                near.append((str(a), str(b), distance))

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "leakage_audit_exact.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_file", "test_file", "sha256"])
        w.writerows(exact)

    with (RESULTS / "leakage_audit_near.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_file", "test_file", "dhash_distance"])
        w.writerows(sorted(near, key=lambda x: x[2]))

    with (RESULTS / "leakage_audit_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"Train images: {len(train)}\n")
        f.write(f"Test images: {len(test)}\n")
        f.write(f"Exact duplicate pairs: {len(exact)}\n")
        f.write(f"Common filenames: {len(common_names)}\n")
        f.write(f"Near-duplicate candidates (dHash distance <= 4): {len(near)}\n")
        f.write("\nNear duplicates are candidates for visual review, not confirmed leakage.\n")

    print("\n=== RINGKASAN AUDIT ===")
    print("Duplikat identik:", len(exact))
    print("Nama file sama:", len(common_names))
    print("Kandidat gambar mirip (dHash <= 4):", len(near))
    print("Laporan tersimpan di:", RESULTS)
    print("Periksa leakage_audit_near.csv jika ada kandidat gambar mirip.")

if __name__ == "__main__":
    main()
