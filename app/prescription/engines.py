"""Dua engine OCR resep yang dibandingkan (lihat scripts/evaluate_ocr.py & README):

  local  : RapidOCR (model deteksi+pengenalan teks PaddleOCR dalam format ONNX, jalan di CPU,
           gratis, tanpa internet) + parser posisi tabel (parser.py).
  groq   : model vision di Groq dengan prompt terstruktur + few-shot, keluaran JSON
           yang divalidasi dengan skema Pydantic (PrescriptionExtract).
"""

import io
import threading

import numpy as np
from PIL import Image

from .. import groq
from .parser import parse_ocr
from .schema import PrescriptionExtract

# ---------------------------------------------------------------------------
# Engine lokal
# ---------------------------------------------------------------------------
# Hasil penyetelan (scripts/tune_local_ocr.py, reports/local_ocr_tuning.md):
# menurunkan ambang skor teks 0.5 -> 0.3 agar token pendek (R/L, angka buram) tidak terbuang.
LOCAL_OCR_PARAMS = {"text_score": 0.3}

_rapid = None
_rapid_lock = threading.Lock()


def _get_rapid():
    global _rapid
    if _rapid is None:
        from rapidocr_onnxruntime import RapidOCR

        _rapid = RapidOCR(**LOCAL_OCR_PARAMS)
    return _rapid


def local_extract(img: Image.Image) -> PrescriptionExtract:
    with _rapid_lock:
        boxes, _ = _get_rapid()(np.asarray(img)[:, :, ::-1])  # RapidOCR memakai urutan BGR
    return parse_ocr(boxes or [])


def warmup_local() -> None:
    local_extract(Image.new("RGB", (320, 200), "white"))


# ---------------------------------------------------------------------------
# Engine Groq
# ---------------------------------------------------------------------------
GROQ_SYSTEM = """Kamu adalah asisten optik yang membaca foto resep kacamata dari dokter mata/optometris di Indonesia.
Tugasmu HANYA menyalin angka yang tertulis ke format JSON. Jangan menebak, jangan menghitung ulang, jangan memberi saran medis.

ATURAN
1. Mata kanan = R / OD / RE / Kanan. Mata kiri = L / OS / LE / Kiri.
2. Kolom: SPH = Sferis/Spheris, CYL = Silinder, AXIS = AX/Aksis, ADD = Adisi, PD = Jarak Pupil.
3. Tulis angka desimal dengan titik. Koma desimal (-1,25) berarti -1.25. Pertahankan tanda + atau -.
4. "PL", "Plano", atau "0.00" pada SPH = 0.
5. Sel kosong, "-", atau tidak terbaca = null. JANGAN mengisi nilai yang tidak terlihat jelas.
6. Format ringkas "-2.25 / -0.75 x 180" artinya SPH -2.25, CYL -0.75, AXIS 180.
7. Jika ADD hanya ditulis sekali, isi ADD yang sama untuk kedua mata.
8. PD: satu angka (mis. 62) -> pd. Dua angka per mata (mis. 31/31 atau kolom PD per baris) -> pd_right & pd_left, pd = null.
9. Abaikan nama pasien, tanggal, alamat, tanda tangan.
10. Jika gambar bukan resep kacamata, set is_prescription = false dan semua nilai null.
11. Jawab HANYA dengan satu objek JSON berkunci right, left, pd, pd_right, pd_left, is_prescription seperti contoh, tanpa teks lain.

CONTOH 1 (tabel)
Teks pada gambar:
      SPH    CYL    AXIS   ADD
  R  -2,50  -0,75   180   +1,50
  L  -2,00    -      -    +1,50
  PD: 64 mm
JSON:
{"right":{"sph":-2.5,"cyl":-0.75,"axis":180,"add":1.5},"left":{"sph":-2.0,"cyl":null,"axis":null,"add":1.5},"pd":64,"pd_right":null,"pd_left":null,"is_prescription":true}

CONTOH 2 (ringkas, PD monokular)
Teks pada gambar:
  OD : PL / -1.00 x 90
  OS : +0.75
  PD 31/30.5
JSON:
{"right":{"sph":0,"cyl":-1.0,"axis":90,"add":null},"left":{"sph":0.75,"cyl":null,"axis":null,"add":null},"pd":null,"pd_right":31,"pd_left":30.5,"is_prescription":true}
"""

GROQ_USER = "Salin nilai resep kacamata pada foto ini ke JSON sesuai aturan."


def _to_jpeg(img: Image.Image) -> bytes:
    img = img.copy()
    img.thumbnail((1600, 1600))  # hemat token & waktu unggah, teks resep tetap terbaca
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def groq_extract(img: Image.Image) -> PrescriptionExtract:
    return groq.generate(
        GROQ_USER,
        image=_to_jpeg(img),
        system=GROQ_SYSTEM,
        schema=PrescriptionExtract,
        temperature=0.0,
    )
