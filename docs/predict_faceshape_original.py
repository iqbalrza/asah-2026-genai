"""
predict_faceshape.py - Klasifikasi bentuk wajah untuk fitur rekomendasi frame (Nexolution x ABC_KACAMATA79)

Alur: foto pembeli -> deteksi wajah (MediaPipe) -> potong wajah (resep sama dengan training)
      -> model MobileNetV2 -> 5 persentase -> aturan tampilan.

PENTING: konstanta di bagian "RESEP" HARUS sama dengan saat model dilatih.
Mengubahnya membuat hasil di aplikasi berbeda dengan hasil pengujian.

Pemakaian dari terminal:
    python predict_faceshape.py foto.jpg

Pemakaian dari kode (misalnya di backend):
    from predict_faceshape import FaceShapePredictor
    predictor = FaceShapePredictor('faceshape_mnv2_finetune_20261203.keras',
                                   'blaze_face_short_range.tflite')
    hasil = predictor.predict('foto.jpg')   # bisa juga bytes atau PIL.Image
"""

import io
import json
import sys

import numpy as np
from PIL import Image, ImageOps

import mediapipe as mp
import tensorflow as tf
from tensorflow import keras

# ---------------------------------------------------------------------------
# RESEP (jangan diubah tanpa melatih ulang model)
# ---------------------------------------------------------------------------
CLASSES = ['Heart', 'Oblong', 'Oval', 'Round', 'Square']  # urutan = indeks keluaran model (0..4)
IMG_SIZE = 224          # ukuran input model (piksel)
MARGIN = 0.30           # kotak wajah diperluas 30% ke setiap sisi
Y_SHIFT = 0.20          # titik tengah digeser ke atas 20% tinggi kotak (kotak MediaPipe cenderung ke bawah)
MIN_DET_CONF = 0.5      # keyakinan minimal pendeteksi wajah
JPEG_QUALITY = 95       # potongan wajah disimpan sebagai JPEG q95 saat training, lalu dibuka dengan TensorFlow

# ---------------------------------------------------------------------------
# ATURAN TAMPILAN (hasil analisis test set; perlu dikonfirmasi dengan data tambahan)
# ---------------------------------------------------------------------------
THRESH_SINGLE = 0.90    # keyakinan >= 0.90 -> tampilkan 1 bentuk wajah
THRESH_RETAKE = 0.50    # keyakinan <  0.50 -> sarankan foto ulang (tetap kirim 2 kemungkinan)


def crop_face(img, box, margin=MARGIN, y_shift=Y_SHIFT, size=IMG_SIZE):
    """Potong wajah persegi dengan margin, titik tengah digeser ke atas, lalu resize.
    Bagian di luar foto diisi hitam (sama seperti saat training)."""
    cx = box.origin_x + box.width / 2
    cy = box.origin_y + box.height / 2 - y_shift * box.height
    side = max(box.width, box.height) * (1 + 2 * margin)
    left, top = cx - side / 2, cy - side / 2
    crop = img.crop((int(left), int(top), int(left + side), int(top + side)))
    return crop.resize((size, size))


class FaceShapePredictor:
    def __init__(self, model_path, detector_path):
        self.model = keras.models.load_model(model_path)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=detector_path),
            min_detection_confidence=MIN_DET_CONF,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    @staticmethod
    def _open(image):
        """Terima path, bytes, atau PIL.Image. Rotasi EXIF dari kamera HP diterapkan."""
        if isinstance(image, Image.Image):
            img = image
        elif isinstance(image, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image))
        else:
            img = Image.open(image)
        img = ImageOps.exif_transpose(img)
        return img.convert('RGB')

    def predict(self, image):
        img = self._open(image)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img)))
        detections = self.detector.detect(mp_img).detections

        if not detections:
            return {
                'status': 'no_face',
                'n_faces': 0,
                'display': 'retake',
                'message': 'Wajah tidak terdeteksi. Coba foto ulang dengan wajah menghadap kamera dan cahaya cukup.',
            }

        # Sama seperti saat training: pakai wajah dengan keyakinan deteksi tertinggi.
        best = max(detections, key=lambda d: d.categories[0].score)
        face = crop_face(img, best.bounding_box)

        # Samakan dengan jalur training: potongan wajah disimpan sebagai JPEG (kualitas 95)
        # lalu dibuka dengan TensorFlow. Tanpa langkah ini keyakinan bisa bergeser hingga ~0,12
        # (terbukti pada IMG00525: 0,718 tanpa JPEG, 0,776 JPEG+Pillow, 0,837 JPEG+TensorFlow = training).
        buf = io.BytesIO()
        face.save(buf, 'JPEG', quality=JPEG_QUALITY)
        x = tf.io.decode_jpeg(buf.getvalue(), channels=3)

        # Model menerima piksel 0-255 (RGB, float32). Normalisasi sudah ada DI DALAM model.
        x = tf.cast(x, tf.float32)[None, ...]
        probs = self.model.predict(x, verbose=0)[0]

        order = np.argsort(probs)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        conf = float(probs[top1])

        if conf >= THRESH_SINGLE:
            display = 'single'
            message = f'Bentuk wajah Anda kemungkinan besar {CLASSES[top1]}.'
        elif conf >= THRESH_RETAKE:
            display = 'top2'
            message = f'Bentuk wajah Anda kemungkinan {CLASSES[top1]} atau {CLASSES[top2]}.'
        else:
            display = 'retake'
            message = (f'Hasil kurang yakin (kemungkinan {CLASSES[top1]} atau {CLASSES[top2]}). '
                       'Coba foto ulang dengan wajah menghadap kamera, atau pilih bentuk wajah sendiri.')

        return {
            'status': 'ok',
            'n_faces': len(detections),
            'prediction': {'shape': CLASSES[top1], 'confidence': round(conf, 3)},
            'top2': [
                {'shape': CLASSES[top1], 'confidence': round(conf, 3)},
                {'shape': CLASSES[top2], 'confidence': round(float(probs[top2]), 3)},
            ],
            'probabilities': {c: round(float(p), 3) for c, p in zip(CLASSES, probs)},
            'display': display,
            'message': message,
        }


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Pemakaian: python predict_faceshape.py foto.jpg [model.keras] [detector.tflite]')
        sys.exit(1)
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'faceshape_mnv2_finetune_20261203.keras'
    detector_path = sys.argv[3] if len(sys.argv) > 3 else 'blaze_face_short_range.tflite'
    predictor = FaceShapePredictor(model_path, detector_path)
    print(json.dumps(predictor.predict(sys.argv[1]), indent=2, ensure_ascii=False))
