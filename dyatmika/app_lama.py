import os
import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model


app = Flask(__name__)
CORS(app)

# Model MobileNetV2 yang sudah dilatih
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mobilenetv2_road_damage.keras")

IMAGE_SIZE = (160, 160)

# Urutan label harus sama dengan urutan kelas saat model dilatih.
CLASS_NAMES = ["baik", "rusak_berat", "rusak_ringan"]

print("Memuat model...")
model = load_model(MODEL_PATH)
print("Model berhasil dimuat.")


@app.get("/")
def home():
    return jsonify({
        "message": "Road Damage Detection API aktif",
        "status": "running"
    })


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "File gambar tidak ditemukan."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Pilih gambar terlebih dahulu."}), 400

    try:
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        probabilities = model.predict(image_array, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))

        return jsonify({
            "prediction": CLASS_NAMES[predicted_index],
            "confidence": round(float(probabilities[predicted_index]), 4),
            "probabilities": {
                CLASS_NAMES[i]: round(float(probabilities[i]), 4)
                for i in range(len(CLASS_NAMES))
            }
        })

    except Exception as error:
        return jsonify({
            "error": "Gagal memproses gambar.",
            "detail": str(error)
        }), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
