import csv
import json
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "Dataset" / "dataset_900" / "test"
API_URL = "http://127.0.0.1:5000/predict"
CLASSES = ["baik", "rusak_ringan", "rusak_berat"]
SAMPLES_PER_CLASS = 10
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


def predict_image(image_path):
    boundary = "----RoadDamageBoundary7MA4YWxkTrZu0gW"
    file_bytes = image_path.read_bytes()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    rows = []
    print("Pengujian 10 gambar per kelas melalui Flask API")
    print("Pastikan app.py masih berjalan di PowerShell pertama.\n")

    for true_label in CLASSES:
        folder = TEST_DIR / true_label
        if not folder.exists():
            print(f"Folder tidak ditemukan: {folder}")
            return

        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )[:SAMPLES_PER_CLASS]

        if len(images) < SAMPLES_PER_CLASS:
            print(f"Peringatan: {true_label} hanya memiliki {len(images)} gambar.")

        for index, image_path in enumerate(images, start=1):
            try:
                result = predict_image(image_path)
                predicted = result.get("prediction", "ERROR")
                confidence = result.get("confidence", 0)
                probabilities = result.get("probabilities", {})

                rows.append({
                    "actual_label": true_label,
                    "predicted_label": predicted,
                    "correct": predicted == true_label,
                    "confidence": confidence,
                    "prob_baik": probabilities.get("baik", ""),
                    "prob_rusak_ringan": probabilities.get("rusak_ringan", ""),
                    "prob_rusak_berat": probabilities.get("rusak_berat", ""),
                    "filename": image_path.name,
                    "error": "",
                })
                print(
                    f"[{true_label}] {index:02d}/{len(images)} "
                    f"-> {predicted} (confidence {confidence:.2%})"
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
                rows.append({
                    "actual_label": true_label,
                    "predicted_label": "ERROR",
                    "correct": False,
                    "confidence": "",
                    "prob_baik": "",
                    "prob_rusak_ringan": "",
                    "prob_rusak_berat": "",
                    "filename": image_path.name,
                    "error": str(error),
                })
                print(f"[{true_label}] {index:02d}/{len(images)} -> ERROR: {error}")

    csv_path = OUTPUT_DIR / "uji_api_30_gambar.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    valid_rows = [row for row in rows if row["predicted_label"] != "ERROR"]
    correct_count = sum(row["correct"] for row in valid_rows)
    accuracy = correct_count / len(valid_rows) if valid_rows else 0

    print("\n=== RINGKASAN UJI API ===")
    print(f"Total gambar berhasil diproses: {len(valid_rows)} dari {len(rows)}")
    print(f"Prediksi benar: {correct_count}")
    print(f"Prediksi salah: {len(valid_rows) - correct_count}")
    if valid_rows:
        print(f"Akurasi pada sampel uji ini: {accuracy:.2%}")
    print(f"CSV hasil: {csv_path}")


if __name__ == "__main__":
    main()
