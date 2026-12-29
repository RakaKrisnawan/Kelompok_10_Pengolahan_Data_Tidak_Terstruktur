
from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "dataset" / "dataset_3class"
OUTPUT_DIR = BASE_DIR / "dataset" / "preprocessed"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = (224, 224)


def preprocess_image(image_path, output_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return False

    # Resize gambar
    image = cv2.resize(image, IMAGE_SIZE)

    # CLAHE pada kanal luminance (LAB)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(l_channel)
    lab = cv2.merge((enhanced, a_channel, b_channel))
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(output_path), result)


def main():
    total = 0
    failed = 0

    for split in ("train", "test"):
        for class_dir in (SOURCE_DIR / split).iterdir():
            if not class_dir.is_dir():
                continue

            for image_path in class_dir.rglob("*"):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                relative_path = image_path.relative_to(SOURCE_DIR)
                output_path = OUTPUT_DIR / relative_path

                if preprocess_image(image_path, output_path):
                    total += 1
                else:
                    failed += 1

        print(f"Selesai memproses: {split}")

    print("\nPREPROCESSING SELESAI")
    print("Berhasil:", total)
    print("Gagal:", failed)
    print("Lokasi:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
