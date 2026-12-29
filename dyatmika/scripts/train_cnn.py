from pathlib import Path
import time
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "dataset" / "dataset_900"
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 20
SEED = 42

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    train_dir = DATA_DIR / "train"
    test_dir = DATA_DIR / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {DATA_DIR}. "
            "Pastikan folder train dan test tersedia."
        )

    print("TensorFlow:", tf.__version__)
    print("Perangkat:", tf.config.list_physical_devices("GPU") or "CPU")
    print("Memuat data train dan validation...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        shuffle=True,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = train_ds.class_names
    print("Urutan kelas:", class_names)

    # Cache in memory is deliberately avoided to keep RAM use lower.
    train_ds = train_ds.prefetch(1)
    val_ds = val_ds.prefetch(1)
    test_ds = test_ds.prefetch(1)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomBrightness(0.10),
    ], name="data_augmentation")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        augmentation,
        tf.keras.layers.Rescaling(1.0 / 255),

        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(len(class_names), activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "cnn_best.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    print("\n=== TRAINING CNN ===")
    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    training_seconds = time.time() - start

    print("\n=== EVALUASI TEST ===")
    start = time.time()
    probabilities = model.predict(test_ds, verbose=1)
    prediction_seconds = time.time() - start
    predictions = np.argmax(probabilities, axis=1)

    true_labels = np.concatenate([y.numpy() for _, y in test_ds])
    accuracy = accuracy_score(true_labels, predictions)
    report = classification_report(
        true_labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    matrix = confusion_matrix(
        true_labels, predictions, labels=list(range(len(class_names)))
    )

    print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Waktu training: {training_seconds:.2f} detik")
    print(f"Waktu prediksi test: {prediction_seconds:.2f} detik")
    print("\nClassification report:\n")
    print(report)
    print("Confusion matrix (urutan kelas:", class_names, "):")
    print(matrix)

    model.save(MODEL_DIR / "cnn_road_damage.keras")
    (RESULT_DIR / "cnn_report.txt").write_text(
        f"Class order: {class_names}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Training time (seconds): {training_seconds:.2f}\n"
        f"Test prediction time (seconds): {prediction_seconds:.2f}\n\n"
        f"Classification report:\n{report}\n"
        f"Confusion matrix:\n{matrix}\n",
        encoding="utf-8",
    )
    np.savetxt(
        RESULT_DIR / "cnn_confusion_matrix.csv",
        matrix, delimiter=",", fmt="%d",
    )
    (RESULT_DIR / "cnn_training_history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )

    print("\nSelesai.")
    print("Model:", MODEL_DIR / "cnn_road_damage.keras")
    print("Laporan:", RESULT_DIR / "cnn_report.txt")

if __name__ == "__main__":
    main()
