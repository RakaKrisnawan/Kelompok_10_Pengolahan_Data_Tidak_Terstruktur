from pathlib import Path
import time
import joblib
import cv2
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "dataset" / "dataset_900"
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"
CLASSES = ["baik", "rusak_ringan", "rusak_berat"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HOG = cv2.HOGDescriptor(
    _winSize=(224, 224), _blockSize=(32, 32),
    _blockStride=(16, 16), _cellSize=(16, 16), _nbins=9
)

def extract_features(split):
    features, labels = [], []
    for label in CLASSES:
        folder = DATA_DIR / split / label
        if not folder.exists():
            raise FileNotFoundError(f"Folder tidak ditemukan: {folder}")
        images = [p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS]
        print(f"{split}/{label}: {len(images)} gambar")
        for i, path in enumerate(images, 1):
            image = cv2.imread(str(path))
            if image is None:
                print(f"Peringatan gambar tidak terbaca: {path}")
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (224, 224))
            features.append(HOG.compute(gray).flatten())
            labels.append(label)
            if i % 500 == 0:
                print(f"  {i}/{len(images)} selesai")
    return np.asarray(features, dtype=np.float32), np.asarray(labels)

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    print("=== Ekstraksi fitur train ===")
    X_train, y_train = extract_features("train")
    print("=== Ekstraksi fitur test ===")
    X_test, y_test = extract_features("test")
    print("Ukuran fitur train:", X_train.shape)
    print("Ukuran fitur test:", X_test.shape)

    print("=== Melatih Linear SVM ===")
    model = LinearSVC(C=1.0, class_weight="balanced",
                      max_iter=5000, random_state=42)
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    start = time.time()
    predictions = model.predict(X_test)
    predict_time = time.time() - start

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, labels=CLASSES,
        target_names=CLASSES, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=CLASSES)

    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Waktu training: {train_time:.2f} detik")
    print(f"Waktu prediksi test: {predict_time:.2f} detik")
    print("\\nClassification report:\\n", report)
    print("Confusion matrix (baik, rusak_ringan, rusak_berat):")
    print(matrix)

    joblib.dump(model, MODEL_DIR / "hog_svm_model.joblib")
    (RESULT_DIR / "hog_svm_report.txt").write_text(
        f"Accuracy: {accuracy:.4f}\\n"
        f"Training time (seconds): {train_time:.2f}\\n"
        f"Test prediction time (seconds): {predict_time:.2f}\\n\\n"
        f"Classification report:\\n{report}\\n"
        f"Confusion matrix:\\n{matrix}\\n", encoding="utf-8"
    )
    np.savetxt(RESULT_DIR / "hog_svm_confusion_matrix.csv",
               matrix, delimiter=",", fmt="%d")
    print("Model tersimpan:", MODEL_DIR / "hog_svm_model.joblib")
    print("Laporan tersimpan:", RESULT_DIR / "hog_svm_report.txt")

if __name__ == "__main__":
    main()
