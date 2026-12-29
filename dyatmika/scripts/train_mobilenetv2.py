from pathlib import Path
import time
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "dataset" / "dataset_900"
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"

IMAGE_SIZE = (160, 160)   # lebih ringan untuk CPU
BATCH_SIZE = 8
EPOCHS = 12
SEED = 42

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    train_dir = DATA_DIR / "train"
    test_dir = DATA_DIR / "test"
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"Folder train/test tidak ditemukan di {DATA_DIR}")

    print("TensorFlow:", tf.__version__)
    print("Memuat dataset...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, labels="inferred", label_mode="int",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        validation_split=0.2, subset="training", seed=SEED, shuffle=True
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, labels="inferred", label_mode="int",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        validation_split=0.2, subset="validation", seed=SEED, shuffle=True
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, labels="inferred", label_mode="int",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=False
    )

    class_names = train_ds.class_names
    print("Urutan kelas:", class_names)
    train_ds = train_ds.prefetch(1)
    val_ds = val_ds.prefetch(1)
    test_ds = test_ds.prefetch(1)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.08),
    ], name="augmentation")

    # Bobot ImageNet akan diunduh otomatis saat pertama kali dijalankan.
    base = tf.keras.applications.MobileNetV2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(160, 160, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_DIR / "mobilenetv2_best.keras"),
            monitor="val_loss", save_best_only=True
        )
    ]

    print("\n=== TRAINING TRANSFER LEARNING MOBILENETV2 ===")
    start = time.time()
    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS, callbacks=callbacks, verbose=1
    )
    train_seconds = time.time() - start

    print("\n=== EVALUASI TEST ===")
    start = time.time()
    probs = model.predict(test_ds, verbose=1)
    predict_seconds = time.time() - start
    y_pred = np.argmax(probs, axis=1)
    y_true = np.concatenate([y.numpy() for _, y in test_ds])

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    print(f"\nAccuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"Waktu training: {train_seconds:.2f} detik")
    print(f"Waktu prediksi test: {predict_seconds:.2f} detik")
    print("\nClassification report:\n", report)
    print("Urutan kelas:", class_names)
    print("Confusion matrix:\n", matrix)

    model.save(MODEL_DIR / "mobilenetv2_road_damage.keras")
    (RESULT_DIR / "mobilenetv2_report.txt").write_text(
        f"Class order: {class_names}\n"
        f"Accuracy: {acc:.4f}\n"
        f"Training time (seconds): {train_seconds:.2f}\n"
        f"Test prediction time (seconds): {predict_seconds:.2f}\n\n"
        f"Classification report:\n{report}\n"
        f"Confusion matrix:\n{matrix}\n",
        encoding="utf-8"
    )
    np.savetxt(RESULT_DIR / "mobilenetv2_confusion_matrix.csv",
               matrix, delimiter=",", fmt="%d")
    (RESULT_DIR / "mobilenetv2_history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    print("\nSelesai. Model dan laporan tersimpan di folder models dan results.")

if __name__ == "__main__":
    main()
