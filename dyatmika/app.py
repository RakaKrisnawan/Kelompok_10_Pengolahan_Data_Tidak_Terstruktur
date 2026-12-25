
import os
import io
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import uuid
from flask_cors import CORS
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mobilenetv2_road_damage.keras")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

IMAGE_SIZE = (160, 160)
CLASS_NAMES = ["baik", "rusak_berat", "rusak_ringan"]

# Koneksi MongoDB
mongo_client = MongoClient(
    "mongodb://localhost:27017/",
    serverSelectionTimeoutMS=5000
)
mongo_client.admin.command("ping")

db = mongo_client["road_damage_db"]
reports_collection = db["reports"]
predictions_collection = db["predictions"]

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

print("Memuat model...")
model = load_model(MODEL_PATH)
print("Model berhasil dimuat.")
print("MongoDB berhasil terhubung.")


@app.get("/")
def home():
    return jsonify({
        "message": "Road Damage Detection API aktif",
        "status": "running"
    })


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.get("/upload")
def upload():
    return render_template("upload.html")


@app.get("/health")
def health():
    try:
        mongo_client.admin.command("ping")
        connected = True
    except PyMongoError:
        connected = False

    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "mongodb_connected": connected
    })


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "File gambar tidak ditemukan."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Pilih gambar terlebih dahulu."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Format file harus JPG, JPEG, atau PNG."
        }), 400
    # Mengambil data lokasi

    latitude = request.form.get("latitude", "").strip()
    longitude = request.form.get("longitude", "").strip()
    kabupaten = request.form.get("kabupaten", "").strip()
    kecamatan = request.form.get("kecamatan", "").strip()
    address = request.form.get("address", "").strip()

    # Memastikan kabupaten dan kecamatan diisi
    if not kabupaten or not kecamatan:
        return jsonify({
            "error": "Kabupaten/kota dan kecamatan wajib diisi."
        }), 400

    # Memastikan koordinat tidak kosong
    if not latitude or not longitude:
        return jsonify({
            "error": "Latitude dan longitude wajib diisi."
        }), 400

          # Memastikan koordinat berupa angka
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except ValueError:
        return jsonify({
            "error": "Latitude dan longitude harus berupa angka."
        }), 400

    # Memastikan koordinat berada dalam rentang yang valid
    if not np.isfinite(latitude) or not -90 <= latitude <= 90:
        return jsonify({
            "error": "Latitude tidak valid."
        }), 400

    if not np.isfinite(longitude) or not -180 <= longitude <= 180:
        return jsonify({
            "error": "Longitude tidak valid."
        }), 400


    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)

    try:
        file.stream.seek(0)
        file.save(image_path)
        file.stream.seek(0)

        with Image.open(io.BytesIO(file.read())) as img:
            img.verify()

        file.stream.seek(0)

        with Image.open(file.stream) as img:
            image = img.convert("RGB")

        image = image.resize(IMAGE_SIZE)

        # Preprocessing sudah berada di dalam model.
        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        probabilities = model.predict(image_array, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))

        prediction = CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index])
        created_at = datetime.now(timezone.utc)

        location = {
            "latitude": latitude,
            "longitude": longitude,
            "address": address,
            "kabupaten": kabupaten,
            "kecamatan": kecamatan
        }

        report_result = reports_collection.insert_one({
            "filename": unique_name,
            "image_path": image_path,
            "location": location,
            "status": "processed",
            "created_at": created_at
        })

        predictions_collection.insert_one({
            "report_id": report_result.inserted_id,
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": {
                CLASS_NAMES[i]: float(probabilities[i])
                for i in range(len(CLASS_NAMES))
            },
            "model": "MobileNetV2",
            "created_at": created_at
        })

        return jsonify({
            "report_id": str(report_result.inserted_id),
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "saved_to_mongodb": True
        })

    except (PyMongoError, OSError, ValueError) as error:
        return jsonify({
            "error": "Gagal memproses atau menyimpan laporan.",
            "detail": str(error)
        }), 500


@app.get("/reports")
def get_reports():
    try:
        documents = list(
            reports_collection.find().sort("created_at", -1).limit(100)
        )

        for document in documents:
            document["_id"] = str(document["_id"])

        return jsonify(documents)

    except PyMongoError as error:
        return jsonify({"error": str(error)}), 500

@app.get("/stats")
def get_stats():
    try:
        pipeline = [{
            "$group": {
                "_id": "$prediction",
                "total": {"$sum": 1},
                "average_confidence": {"$avg": "$confidence"}
            }
        }]

        results = list(predictions_collection.aggregate(pipeline))

        return jsonify({
            "total_predictions": predictions_collection.count_documents({}),
            "by_class": [
                {
                    "class": item["_id"],
                    "total": item["total"],
                    "average_confidence": round(
                        item["average_confidence"], 4
                    )
                }
                for item in results
            ]
        })

    except PyMongoError as error:
        return jsonify({"error": str(error)}), 500


@app.get("/priority")
def get_priority():
    try:
        pipeline = [
            {
                "$lookup": {
                    "from": "reports",
                    "localField": "report_id",
                    "foreignField": "_id",
                    "as": "report"
                }
            },
            {"$unwind": "$report"},
            {
                "$match": {
                    "report.location.kabupaten": {
                        "$exists": True,
                        "$nin": [None, ""]
                    },
                    "report.location.kecamatan": {
                        "$exists": True,
                        "$nin": [None, ""]
                    }
                }
            },
            {
                "$group": {
                    "_id": {
                        "kabupaten": "$report.location.kabupaten",
                        "kecamatan": "$report.location.kecamatan"
                    },
                    "rusak_berat": {
                        "$sum": {
                            "$cond": [
                                {"$eq": ["$prediction", "rusak_berat"]},
                                1, 0
                            ]
                        }
                    },
                    "rusak_ringan": {
                        "$sum": {
                            "$cond": [
                                {"$eq": ["$prediction", "rusak_ringan"]},
                                1, 0
                            ]
                        }
                    }
                }
            },
            {
                "$sort": {
                    "rusak_berat": -1,
                    "rusak_ringan": -1
                }
            }
        ]

        results = list(predictions_collection.aggregate(pipeline))

        priority_data = []

        for index, item in enumerate(results, start=1):
            berat = item["rusak_berat"]
            ringan = item["rusak_ringan"]

            if berat > 0:
                status = "Prioritas Tinggi"
            elif ringan > 0:
                status = "Prioritas Sedang"
            else:
                status = "Tidak Perlu Perbaikan"

            priority_data.append({
                "ranking": index,
                "kabupaten": item["_id"]["kabupaten"],
                "kecamatan": item["_id"]["kecamatan"],
                "rusak_berat": berat,
                "rusak_ringan": ringan,
                "status": status
            })

        return jsonify({
            "total_wilayah": len(priority_data),
            "prioritas": priority_data
        })

    except PyMongoError as error:
        return jsonify({"error": str(error)}), 500
       
@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Ukuran file terlalu besar. Maksimal 5 MB."
    }), 413

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
