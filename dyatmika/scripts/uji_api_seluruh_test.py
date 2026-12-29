import csv
import json
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "Dataset" / "dataset_900" / "test"
API_URL = "http://127.0.0.1:5000/predict"
CLASS_NAMES = ["baik", "rusak_ringan", "rusak_berat"]
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


def predict_image(image_path):
    boundary = "----RoadDamageBoundary7MA4YWxkTrZu0gW"
    file_bytes = image_path.read_bytes()
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8")
    body = header + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    rows = []
    y_true, y_pred = [], []
    total = sum(
        1 for label in CLASS_NAMES
        for p in (TEST_DIR / label).iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    completed = 0
    print(f"Menguji seluruh data test melalui API: {total} gambar.")
    print("Pastikan app.py masih berjalan di PowerShell pertama.\n")

    for true_label in CLASS_NAMES:
        folder = TEST_DIR / true_label
        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        for image_path in images:
            completed += 1
            try:
                result = predict_image(image_path)
                predicted = result["prediction"]
                confidence = float(result["confidence"])
                probabilities = result.get("probabilities", {})
                correct = predicted == true_label
                y_true.append(true_label)
                y_pred.append(predicted)
                rows.append({
                    "actual_label": true_label,
                    "predicted_label": predicted,
                    "correct": correct,
                    "confidence": confidence,
                    "prob_baik": probabilities.get("baik", ""),
                    "prob_rusak_ringan": probabilities.get("rusak_ringan", ""),
                    "prob_rusak_berat": probabilities.get("rusak_berat", ""),
                    "filename": image_path.name,
                    "error": "",
                })
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, KeyError) as error:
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

            if completed % 10 == 0 or completed == total:
                print(f"Progress: {completed}/{total}")

    csv_path = OUTPUT_DIR / "uji_api_seluruh_test.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    if not y_true:
        print("Tidak ada gambar yang berhasil diprediksi. Periksa Flask API.")
        return

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=CLASS_NAMES, target_names=CLASS_NAMES,
        zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)

    report_path = OUTPUT_DIR / "uji_api_classification_report.txt"
    report_path.write_text(
        f"Jumlah berhasil: {len(y_true)} dari {total}\n"
        f"Akurasi: {accuracy:.4f}\n\n{report}\n"
        f"Urutan kelas confusion matrix: {CLASS_NAMES}\n{matrix}\n",
        encoding="utf-8"
    )
    np.savetxt(
        OUTPUT_DIR / "uji_api_confusion_matrix.csv",
        matrix, delimiter=",", fmt="%d"
    )

    print("\n=== HASIL UJI SELURUH TEST SET ===")
    print(f"Berhasil diprediksi: {len(y_true)} dari {total}")
    print(f"Akurasi API: {accuracy:.2%}")
    print("\nClassification report:")
    print(report)
    print("Confusion matrix (urutan kelas: baik, rusak_ringan, rusak_berat):")
    print(matrix)
    print(f"\nCSV: {csv_path}")
    print(f"Laporan: {report_path}")


if __name__ == "__main__":
    main()
