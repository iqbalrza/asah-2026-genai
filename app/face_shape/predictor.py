"""Klasifikasi bentuk wajah (model MobileNetV2 dari tim Data Science).

Berbasis `predict_faceshape.py` serah terima Ryan (3 Des 2026), salinan aslinya ada di
docs/predict_faceshape_original.py. RESEP preprocessing TIDAK diubah sama sekali.
Yang ditambahkan untuk kebutuhan produksi:
  - skema keluaran konsisten (key selalu ada, null jika tidak berlaku) + daftar `warnings`
  - lock agar aman dipanggil dari banyak request bersamaan (MediaPipe tidak thread-safe)
  - warm-up saat start agar request pertama tidak lambat
  - peringatan kualitas foto (lebih dari 1 wajah, wajah terlalu kecil)
  - close() untuk melepas detektor dengan rapi
Keakuratan dicek terhadap samples/faces/expected.json (scripts/check_faceshape.py & tests).
"""

import io
import threading

import numpy as np
from PIL import Image

import mediapipe as mp
import tensorflow as tf
from tensorflow import keras

# ---------------------------------------------------------------------------
# RESEP (jangan diubah tanpa melatih ulang model) - identik dengan serah terima DS
# ---------------------------------------------------------------------------
CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]  # urutan = indeks keluaran model (0..4)
IMG_SIZE = 224
MARGIN = 0.30
Y_SHIFT = 0.20
MIN_DET_CONF = 0.5
JPEG_QUALITY = 95

# ---------------------------------------------------------------------------
# ATURAN TAMPILAN (hasil analisis test set DS)
# ---------------------------------------------------------------------------
THRESH_SINGLE = 0.90
THRESH_RETAKE = 0.50

# Peringatan kualitas foto (tidak mengubah prediksi, hanya memberi tahu frontend)
MIN_FACE_RATIO = 0.15  # lebar kotak wajah < 15% sisi terpendek foto -> wajah terlalu kecil/jauh


def crop_face(img, box, margin=MARGIN, y_shift=Y_SHIFT, size=IMG_SIZE):
    """Potong wajah persegi dengan margin, titik tengah digeser ke atas, lalu resize.
    Bagian di luar foto diisi hitam (sama seperti saat training)."""
    cx = box.origin_x + box.width / 2
    cy = box.origin_y + box.height / 2 - y_shift * box.height
    side = max(box.width, box.height) * (1 + 2 * margin)
    left, top = cx - side / 2, cy - side / 2
    crop = img.crop((int(left), int(top), int(left + side), int(top + side)))
    return crop.resize((size, size))


def _empty_result(status: str, n_faces: int, message: str, warnings: list[str]) -> dict:
    return {
        "status": status,
        "n_faces": n_faces,
        "prediction": None,
        "top2": [],
        "probabilities": None,
        "display": "retake",
        "message": message,
        "warnings": warnings,
    }


class FaceShapePredictor:
    def __init__(self, model_path, detector_path):
        self.model = keras.models.load_model(model_path)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_path)),
            min_detection_confidence=MIN_DET_CONF,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)
        self._lock = threading.Lock()

    def warmup(self) -> None:
        """Jalankan model sekali dengan input kosong supaya graph TensorFlow sudah siap."""
        with self._lock:
            self.model(tf.zeros((1, IMG_SIZE, IMG_SIZE, 3), tf.float32), training=False)

    def close(self) -> None:
        try:
            self.detector.close()
        except Exception:
            pass

    def predict(self, img: Image.Image) -> dict:
        """`img` adalah PIL.Image RGB yang sudah melewati app.images.load_image
        (rotasi EXIF diterapkan + convert RGB, sama dengan langkah 1 resep)."""
        with self._lock:
            return self._predict(img)

    def _predict(self, img: Image.Image) -> dict:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img)))
        detections = self.detector.detect(mp_img).detections

        if not detections:
            return _empty_result(
                "no_face",
                0,
                "Wajah tidak terdeteksi. Coba foto ulang dengan wajah menghadap kamera dan cahaya cukup.",
                ["no_face"],
            )

        warnings = []
        if len(detections) > 1:
            warnings.append("multiple_faces")

        best = max(detections, key=lambda d: d.categories[0].score)
        if best.bounding_box.width < MIN_FACE_RATIO * min(img.size):
            warnings.append("face_too_small")

        face = crop_face(img, best.bounding_box)

        # Langkah 5 resep: JPEG q95 di memori lalu dibuka dengan TensorFlow.
        buf = io.BytesIO()
        face.save(buf, "JPEG", quality=JPEG_QUALITY)
        x = tf.io.decode_jpeg(buf.getvalue(), channels=3)

        # Langkah 6: piksel 0-255 float32, normalisasi ada di dalam model.
        # training=False -> layer augmentasi di dalam model nonaktif (sama dengan model.predict).
        x = tf.cast(x, tf.float32)[None, ...]
        probs = self.model(x, training=False).numpy()[0]

        order = np.argsort(probs)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        conf = float(probs[top1])

        if conf >= THRESH_SINGLE:
            display = "single"
            message = f"Bentuk wajah Anda kemungkinan besar {CLASSES[top1]}."
        elif conf >= THRESH_RETAKE:
            display = "top2"
            message = f"Bentuk wajah Anda kemungkinan {CLASSES[top1]} atau {CLASSES[top2]}."
        else:
            display = "retake"
            message = (
                f"Hasil kurang yakin (kemungkinan {CLASSES[top1]} atau {CLASSES[top2]}). "
                "Coba foto ulang dengan wajah menghadap kamera, atau pilih bentuk wajah sendiri."
            )

        return {
            "status": "ok",
            "n_faces": len(detections),
            "prediction": {"shape": CLASSES[top1], "confidence": round(conf, 3)},
            "top2": [
                {"shape": CLASSES[top1], "confidence": round(conf, 3)},
                {"shape": CLASSES[top2], "confidence": round(float(probs[top2]), 3)},
            ],
            "probabilities": {c: round(float(p), 3) for c, p in zip(CLASSES, probs)},
            "display": display,
            "message": message,
            "warnings": warnings,
        }
