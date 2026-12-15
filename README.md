# Asah 2026 · Gen AI — Layanan AI untuk UMKM Toko Kacamata

REST API (FastAPI) untuk toko kacamata online.

1. **Face Match**: saran gaya frame dari bentuk wajah, dengan bentuk hidung dan mata sebagai atribut tambahan untuk mengurutkan produk.
2. **OCR resep kacamata**: pembeli memotret resep dari dokter mata/optometris, sistem membaca SPH, CYL, AXIS, ADD, dan PD untuk mata kanan dan kiri secara otomatis.
3. **Aset Virtual Try-On**: toko mengubah foto frame tampak depan menjadi PNG transparan.
4. **Chatbot toko**: jawaban dengan rujukan katalog dan panduan toko, memakai Groq jika tersedia.

> Bagian Gen AI dari tim Nexolution. Model bentuk wajah dibuat tim Data Science (Ryan). Serah terimanya ada di [`docs/serah-terima-model-bentuk-wajah.md`](docs/serah-terima-model-bentuk-wajah.md).

---

## 1. Permasalahan yang diselesaikan

UMKM kacamata yang berjualan online menghadapi dua hambatan yang di toko fisik ditangani langsung oleh penjual:

- **"Frame mana yang cocok untuk wajah saya?"** Pembeli online tidak bisa mencoba frame dan tidak ada pramuniaga yang memberi saran. Akibatnya pembeli ragu, banyak bertanya lewat chat, dan tingkat retur karena "tidak cocok" tinggi.
- **Menyalin resep itu lambat dan rawan salah.** Penjual harus mengetik ulang angka resep dari foto yang dikirim lewat chat. Salah satu tanda minus atau angka aksis berarti lensa yang dipesan salah, dan lensa custom tidak bisa diretur.

Layanan ini memberi saran frame dari foto wajah dan mengisi data resep otomatis. **Keputusan akhir tetap di tangan manusia**: bentuk wajah ditampilkan sebagai saran yang bisa diganti pembeli, dan hasil OCR resep selalu dikonfirmasi sebelum lensa dipesan.

## 2. Arsitektur

```
                         ┌────────────────────── FastAPI (app/main.py) ─────────────────────┐
Foto wajah ──► validasi ─┤ /v1/face-shape   MediaPipe deteksi ► crop (resep DS) ► MobileNetV2 │
               gambar    │ /v1/face-match   └─► probabilitas 5 bentuk ─► FrameRecommender ──┼─► gaya frame + produk
                         │ /v1/frames/recommend  (aturan JSON, bobot probabilitas)  └► Groq (penjelasan, opsional)
Foto resep ──► validasi ─┤ /v1/prescriptions/ocr                                            │
               gambar    │   engine=auto: Groq Vision (JSON mode) ──gagal/kuota habis──► RapidOCR + parser tabel
                         │   ► validasi nilai resep ► needs_review + warnings               │
                         └──────────────────────────────────────────────────────────────────┘
```

## 3. Struktur folder

```
app/
  main.py                 endpoint, error handler, Swagger
  config.py               konfigurasi (env / .env)
  images.py               validasi & pembukaan gambar unggahan
  groq.py                 pembungkus Groq API (timeout, kuota, error)
  face_shape/predictor.py model bentuk wajah (resep DS tidak diubah)
  face_shape/attributes.py  estimasi bentuk hidung dan mata dari landmark wajah
  frames/                 aturan rekomendasi + katalog contoh + recommender
  chat/                   pencarian katalog, FAQ, dan jawaban dengan sumber
  prescription/           skema & validasi resep, engine OCR, parser, service
  try_on/cutout.py        foto frame -> PNG transparan untuk Virtual Try-On
models/                   model .keras (DS) + detektor wajah .tflite
samples/faces/            3 foto uji + expected.json (dari DS)
samples/prescriptions/    60 foto resep SINTETIS + labels.json
scripts/                  cek model, generator dataset, evaluasi & tuning OCR
reports/                  hasil evaluasi OCR
tests/                    pytest (86 tes)
docs/                     serah terima DS + kode asli DS
```

## 4. Menjalankan

```sh
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install -r requirements-dev.txt
cp .env.example .env                                     # isi GROQ_API_KEY (opsional)
python scripts/download_face_landmarker.py               # model landmark untuk deteksi atribut
python scripts/check_faceshape.py                        # cek model sama dengan hasil DS
uvicorn app.main:app --reload --port 8000
```

Buka **http://localhost:8000/docs** untuk mencoba semua endpoint langsung (Swagger UI).
Tes: `pytest -q`. Tes tidak memanggil Groq sungguhan.

Docker:

```sh
docker build -t asah-genai .
docker run -p 8000:8000 --env-file .env asah-genai
```

Tanpa `GROQ_API_KEY`, OCR memakai engine lokal, penjelasan frame memakai template, dan chatbot menjawab langsung dari sumber yang ditemukan.

## 5. Kontrak API (untuk tim Full-stack)

| Method | Endpoint | Input | Output |
|---|---|---|---|
| GET | `/health` | - | status, model dimuat, Groq aktif |
| POST | `/v1/face-shape` | `multipart: image` | `FaceShapeResult` |
| POST | `/v1/face-match` | `multipart: image`, `?explain=true` | `{face_shape, recommendation}` |
| POST | `/v1/frames/recommend` | JSON `{shape}` atau `{probabilities}`, `explain` | `Recommendation` |
| POST | `/v1/prescriptions/ocr` | `multipart: image`, `?engine=auto\|groq\|local` | `Prescription` |
| POST | `/v1/try-on/asset` | `multipart: image` (foto frame tampak depan) | file `image/png` transparan |
| POST | `/v1/chat` | JSON `{question, product_id?, products?, lenses?, shipping_cost?}` | `{answer, sources, mode}` |

Gambar: JPG/PNG/WEBP, maksimal 8 MB, sisi terpendek minimal 160 px. Foto **tidak disimpan**.

**Contoh `/v1/face-match`**

```json
{
  "face_shape": {
    "status": "ok", "n_faces": 1,
    "prediction": {"shape": "Round", "confidence": 0.988},
    "top2": [{"shape": "Round", "confidence": 0.988}, {"shape": "Oval", "confidence": 0.01}],
    "probabilities": {"Heart": 0.001, "Oblong": 0.0, "Oval": 0.01, "Round": 0.988, "Square": 0.0},
    "display": "single",
    "message": "Bentuk wajah Anda kemungkinan besar Round.",
    "warnings": []
  },
  "recommendation": {
    "based_on": {"shape": "Round", "probabilities": {"...": 0}},
    "recommended_styles": [{"style": "rectangle", "name": "Persegi panjang", "score": 1.999}, "..."],
    "avoid_styles": [{"style": "round", "name": "Bulat"}],
    "products": [{"id": "FR-002", "name": "...", "style": "rectangle", "price": 320000}],
    "reason": "Wajah bulat terlihat lebih tegas dengan frame bersudut ...",
    "explanation": null, "explanation_source": null,
    "rules_version": "2026-12-06-sementara"
  }
}
```

**Contoh `/v1/prescriptions/ocr`**

```json
{
  "right": {"sph": -4.5, "cyl": -0.75, "axis": 180, "add": 2.75},
  "left":  {"sph": 3.25, "cyl": -0.25, "axis": 160, "add": 2.75},
  "pd": 70.0, "pd_right": null, "pd_left": null,
  "is_prescription": true,
  "status": "ok",
  "needs_review": false,
  "warnings": [],
  "engine": "local", "fallback_from": null, "latency_ms": 540
}
```

**Aset Virtual Try-On (`/v1/try-on/asset`)**

Latar dihapus berdasarkan warna di tepi foto, jadi lensa bening ikut kosong dan mata pembeli tetap terlihat. Lensa gelap dibiarkan. Frame yang sedikit miring diluruskan, bayangan lembut dibuang, lalu gambar dipotong pas di tepi frame (lebar maksimal 1000 px).

Foto yang cocok: tepat dari depan, latar polos yang warnanya berbeda dari frame, ada ruang kosong di sekeliling. Foto yang tidak bisa dipakai ditolak dengan 400 `invalid_image`, alasannya di `details.reason`: `background_not_plain`, `frame_not_found`, `frame_too_small`, `frame_cropped`, atau `not_front_view`.

**Aturan tampilan untuk frontend**

- `display` (Face Match): `single` tampilkan 1 bentuk, `top2` tampilkan 2 kemungkinan, `retake` sarankan foto ulang. Pembeli **selalu** bisa memilih bentuk wajah sendiri, lalu panggil `/v1/frames/recommend` dengan `{"shape": "<pilihan>"}`.
- `fit_analysis.profile` (Face Match) berisi atribut yang diperkirakan dari foto. Nilai kosong disertai alasan di `warnings`. Baca `recommendation.based_on.fit_profile` untuk atribut yang akhirnya dipakai, termasuk koreksi pembeli.
- `needs_review = true` (resep): sorot field yang disebut di `warnings` dan minta konfirmasi sebelum lanjut checkout.

**Format error (semua endpoint)**

```json
{"error": {"code": "file_too_large", "message": "Ukuran file melebihi batas 8 MB.", "details": {"max_mb": 8}}}
```

| HTTP | `code` | Kapan |
|---|---|---|
| 400 | `invalid_image` | file kosong, bukan gambar, rusak/terpotong, resolusi terlalu kecil, foto frame tidak bisa dibuat aset try-on |
| 413 | `file_too_large` | > 8 MB atau resolusi > 40 MP |
| 415 | `unsupported_media_type` | bukan JPG/PNG/WEBP |
| 422 | `invalid_request` | parameter salah / field wajib kosong |
| 503 | `ai_unavailable` | Groq tidak dikonfigurasi, kuota habis (`details.reason = quota_exceeded`), error server |
| 504 | `ai_timeout` | Groq lebih dari 30 detik |
| 500 | `internal_error` | error tak terduga (detail hanya di log server) |

Dengan `engine=auto` (default), error 503/504 dari Groq **tidak** sampai ke pengguna. Sistem otomatis memakai OCR lokal dan mengisi `fallback_from: "groq"`.

## 6. Fitur 1: Face Match

### Model (dari tim Data Science)
MobileNetV2 fine-tune, 5 kelas (Heart, Oblong, Oval, Round, Square). Preprocessing ("resep") dipakai **persis** sama dengan training: rotasi EXIF, RGB, deteksi wajah MediaPipe BlazeFace, crop persegi +30% margin dan geser ke atas 20%, 224×224, JPEG q95 yang dibuka dengan `tf.io.decode_jpeg`, piksel 0-255. Pemasangan diverifikasi: ketiga foto contoh menghasilkan probabilitas yang sama dengan `expected.json` (selisih 0,000), baik dengan Keras 3.13.2 maupun 3.16.

### Perbaikan dari kode serah terima
| Temuan | Perbaikan |
|---|---|
| File rusak/bukan gambar membuat crash (`UnidentifiedImageError`) | validasi di `app/images.py` → error 400/413/415 yang jelas |
| Skema JSON berubah saat `no_face` (key hilang) | key selalu ada (`null` / `[]`) + daftar `warnings` |
| MediaPipe tidak thread-safe | `threading.Lock` di predictor |
| Request pertama ±2 detik | warm-up saat server start |
| Tidak ada peringatan kualitas foto | `warnings`: `multiple_faces`, `face_too_small` |
| Versi Keras tidak dipin | `keras==3.13.2` (versi saat model disimpan) |

### Rekomendasi frame
Skor tiap gaya frame = Σ probabilitas(bentuk) × skor aturan(bentuk, gaya), dengan skor 2 sangat cocok, 1 cocok, 0 netral, -1 hindari. Hasil model yang ragu (mis. Heart 0,84 / Oval 0,06) otomatis condong ke gaya yang aman untuk kedua kemungkinan. Aturan ada di [`app/frames/frame_rules.json`](app/frames/frame_rules.json) dan **bersifat sementara** (panduan stylist umum). File ini tinggal diganti dengan tabel dari tim DS setelah disetujui pemilik toko, tanpa mengubah kode. Katalog `catalog.sample.json` berisi produk fiktif.

### Profil hidung dan mata

`POST /v1/face-match` menggunakan MediaPipe Face Landmarker untuk membaca titik hidung dan kelopak dari foto frontal satu wajah. Rasio lebar memberi label visual sementara `triangular`, `rounded`, atau `straight` untuk hidung, dan `almond` atau `round` untuk mata. Jika foto kurang jelas, titik wajah gagal terbaca, atau label meragukan, atribut yang bersangkutan dilewati. Model diunduh dari [aset resmi MediaPipe](https://github.com/google-ai-edge/mediapipe-samples-web/blob/main/src/tasks/face-landmarker.ts) dengan checksum tetap. Foto dan titik wajah diproses di server.

Koreksi lewat query `nose_shape` atau `eye_shape` pada unggahan foto. `nose_bridge` (`low` atau `standard`) diisi pembeli. Frontend juga bisa mengirim profil tanpa foto ke `POST /v1/frames/recommend`:

```json
{
  "shape": "Oval",
  "fit_profile": {"nose_shape": "triangular", "eye_shape": "almond", "nose_bridge": "low"}
}
```

Toko dapat memberi beberapa nilai per atribut pada `fit_tags` suatu produk. Dengan profil aktif, produk dari gaya berskor positif diurutkan berdasarkan lebih sedikit label yang berbeda, lebih banyak label yang cocok, skor gaya, lalu harga. Label kosong memberikan skor netral sehingga katalog lama tetap bisa digunakan. `fit_match.matched` dan `fit_match.different` menjelaskan label produk yang dibandingkan. Contoh label dan ambang pengukuran masih perlu divalidasi bersama toko dan tim Data Science. Atribut dari foto hanya untuk saran pemilihan frame.

Fitur generatif (`explain=true`): Groq menulis penjelasan 2-3 kalimat dengan gaya bahasa toko ("Kak ..."). Prompt membatasinya agar tidak menyebut merek/harga atau membuat klaim kesehatan. Jika Groq tidak tersedia, dipakai template.

### Keterbatasan (dari laporan DS)
Akurasi test set 71,1% (88,5% dengan 2 jawaban). Pada 6 relawan perempuan Indonesia (5 berhijab) hasilnya hanya 2/6 benar. Data latih berisi wajah selebriti perempuan tanpa hijab. Karena itu hasil **selalu ditampilkan sebagai saran**, dan perlu data tambahan (berhijab, laki-laki) sebelum fitur diklaim akurat.

## 7. Fitur 2: OCR resep kacamata

### Dua engine yang dibandingkan
| | **local** | **groq** |
|---|---|---|
| Cara kerja | RapidOCR (model PP-OCRv3 dalam ONNX) membaca potongan teks + posisinya, lalu parser menyusun ulang tabel dari posisi header & label baris | model vision di Groq membaca foto, keluaran JSON divalidasi dengan skema Pydantic |
| Biaya | gratis, offline, CPU | API berbayar/kuota gratis |
| Kekuatan | cepat, data tidak keluar server | memahami tata letak bebas & tulisan tangan |
| Kelemahan | tergantung tata letak, lemah di tulisan tangan | butuh internet, kuota, latensi |

**Prompt terstruktur (Groq)** di [`app/prescription/engines.py`](app/prescription/engines.py): peran + 11 aturan (sinonim R/OD/Kanan, koma desimal, PL = 0, sel kosong = null, larangan menebak) + 2 contoh few-shot (format tabel dan format ringkas "-2.25 / -0.75 x 180"), `temperature=0`, dan `response_schema`. Gambar yang bukan resep → `is_prescription=false` (menolak di luar konteks).

**Validasi nilai** ([`schema.py`](app/prescription/schema.py)), berlaku untuk kedua engine: SPH/CYL kelipatan 0,25 dan dalam rentang wajar, AXIS 0-180 dan wajib ada jika CYL ≠ 0, ADD 0,5-4, PD 45-80 mm (monokular 22-40 mm), ADD kanan = kiri. Nilai janggal **tidak diubah diam-diam**, tetapi ditandai `needs_review` beserta alasannya.

### Data uji
Belum ada foto resep asli dari toko, jadi dibuat **60 foto resep sintetis** dengan kunci jawaban pasti ([`scripts/generate_prescriptions.py`](scripts/generate_prescriptions.py)). Variasinya: 4 tata letak (tabel R/L, OD/OS + PD monokular, istilah Indonesia Sferis/Silinder/Aksis/Adisi, format ringkas satu baris), kondisi scan atau foto (miring, blur, bayangan, kompresi JPEG), koma/titik desimal, dan PL/Plano. **Keterbatasan: semuanya teks cetak, belum ada tulisan tangan.**

### Metrik
- **Field accuracy**: % benar dari 9 field (R/L × SPH, CYL, AXIS, ADD + PD).
- **Exact match**: % resep yang semua field-nya benar.
- **Silent error**: % resep yang salah **tanpa** ditandai `needs_review`. Ini metrik terpenting, karena kesalahan yang tidak ketahuan berujung lensa salah.
- **Ditandai review**: % resep yang diminta dicek manusia (biaya operasional).

### Hasil

| Engine | Field acc (%) | Exact match (%) | Silent error (%) | Ditandai review (%) | Latensi (ms) |
|---|---|---|---|---|---|
| local (text_score 0.3) | 98,1 | 95,0 | **0,0** | 8,3 | ±580 |
| groq | *belum diukur* | | | | |

Engine lokal per kelompok: kondisi scan 99,7% / foto 96,4% field acc. Tata letak OD/OS dengan kolom PD paling sulit (94,1%). Detail ada di [`reports/ocr_comparison.md`](reports/ocr_comparison.md).

> **Groq belum diukur** karena lingkungan pengembangan tidak punya akses ke Groq API. Jalankan:
> ```sh
> GROQ_API_KEY=... python scripts/evaluate_ocr.py --engines local groq
> ```
> Tabel di `reports/ocr_comparison.md` akan terisi otomatis. Salin hasilnya ke sini.

**Pilihan model saat ini**: `engine=auto`, yaitu Groq sebagai engine utama (diharapkan unggul di tulisan tangan yang tidak ada di data uji) dengan OCR lokal sebagai cadangan otomatis. Alasan ini **perlu dikonfirmasi** dengan angka Groq di atas dan dengan foto resep asli. Jika engine lokal ternyata setara pada resep cetak, pertimbangkan local sebagai default untuk menghemat biaya dan menjaga data tetap di server.

### Penyetelan engine lokal (hyperparameter tuning)

| Konfigurasi RapidOCR | Field acc (%) | Exact match (%) | Silent error (%) | Ditandai review (%) |
|---|---|---|---|---|
| default (text_score 0.5) | 98,0 | 93,3 | 1,7 | 5,0 |
| **text_score 0.3 (dipilih)** | 98,1 | 95,0 | 0,0 | 8,3 |
| text_score 0.3 + box_thresh 0.4 | 98,1 | 95,0 | 0,0 | 8,3 |
| text_score 0.3 + limit_side_len 960 | 98,1 | 95,0 | 0,0 | 8,3 |

Menurunkan ambang skor teks membuat token pendek (label R/L, angka buram) tidak terbuang. Pengaturan lain tidak memberi tambahan. Perbaikan parser yang ikut berpengaruh: normalisasi karakter lebar (`PD：67`), `0S`→`OS`, dan angka di area tabel tanpa header terdekat kini ditandai (sebelumnya dibuang diam-diam). Penyetelan dilakukan di data sintetis, jadi berisiko terlalu pas dengan data itu. Ulangi dengan `python scripts/tune_local_ocr.py` setelah ada foto asli.

## Chatbot toko (RAG)

`POST /v1/chat` dipanggil backend toko, bukan langsung dari browser. Backend mengirim pertanyaan beserta data toko saat itu, jadi harga dan stok di jawaban selalu sama dengan katalog:

```json
{
  "question": "Ada frame titanium di bawah 700 ribu?",
  "product_id": null,
  "products": [{"id": "samudra-round-gold", "name": "Samudra Round Gold", "style": "round", "price": 650000,
                "material": "Titanium Murni", "color": "Gold", "face_shapes": ["Persegi"], "in_stock": true}],
  "lenses": [{"id": "blue_light", "name": "Anti-Radiasi Blue Light", "price": 180000, "starting_price": 330000}],
  "shipping_cost": 20000
}
```

Cara kerjanya:

1. **Pahami pertanyaan** ([`language.py`](app/chat/language.py)): imbuhan ("ongkirnya"), sinonim ("muka", "hitam"), salah ketik ringan, batas harga ("budget 500rb"), dan bentuk wajah.
2. **Cari sumber** ([`service.py`](app/chat/service.py)): nama, warna, bahan, gaya, kategori, dan harga frame; lensa; serta [panduan toko](app/chat/knowledge.id.json). Saran bentuk wajah memakai aturan yang sama dengan Face Match.
3. **Rangkai jawaban**: Groq menulis dari sumber yang ditemukan. Jika pencarian tidak menemukan apa pun, Groq memilih dari seluruh panduan. Jawaban yang mengutip sumber tidak dikenal atau menyebut harga yang tidak ada di sumber diganti dengan teks sumbernya.

`mode` berisi `groq`, `knowledge` (teks sumber, saat Groq mati atau jawabannya ditolak), atau `clarification` (sapaan atau informasi tidak ada). Untuk pertanyaan lanjutan seperti "Bahannya apa?", kirim `product_id` dari sumber jawaban sebelumnya. Tanpa `products`, dipakai katalog contoh dan jawabannya diberi keterangan demo.

Isi panduan diambil dari halaman website toko (footer, ketentuan layanan, FAQ lensa). Aturan retur dan garansi belum ada, jadi pembeli diarahkan ke WhatsApp. Ubah isinya di `knowledge.id.json` atau lewat `CHAT_KNOWLEDGE_PATH`; formatnya daftar `id`, `title`, `terms` (kata atau frasa pencarian), dan `answer`. Saat Groq aktif, pertanyaan dan potongan sumber dikirim ke Groq.

## 8. Checklist Gen AI

**Main Quest**

| Checklist | Status | Di mana |
|---|---|---|
| Menjelaskan permasalahan | ✅ | Bagian 1 |
| Membangun model AI sesuai data tim DS | 🟡 | Model bentuk wajah dilatih DS dan diintegrasikan + diperbaiki di sini; pipeline OCR (engine + parser + validasi) dibangun di sini. *Konfirmasi ke mentor apakah ini cukup atau perlu model yang dilatih sendiri.* |
| Preprocessing data | ✅ | Resep DS (bagian 6); untuk OCR: EXIF, RGB, resize untuk Groq, normalisasi teks OCR |
| Mencantumkan sumber | ✅ | Bagian 9 |
| Fitur generatif dengan API proprietary | ✅ | Groq Vision (OCR) + Groq penjelasan frame |
| Bandingkan ≥2 model/konfigurasi, metrik sama | 🟡 | 4 konfigurasi engine lokal ✅; local vs Groq menunggu dijalankan dengan API key |
| REST API FastAPI | ✅ | `app/main.py`; deploy online bersama tim Full-stack |

**Side Quest**

| Checklist | Status | Catatan |
|---|---|---|
| Cek & tangani ketidakseimbangan kelas | ⬜ | Ranah model DS (kelas Heart terlalu sering ditebak) |
| Teknik peningkatan kinerja + pengaruhnya | ✅ | Penyetelan RapidOCR + perbaikan parser |
| Uji dengan test set + metrik sesuai | ✅ | Field acc, exact match, silent error, latensi |
| Model tambahan (mis. sentimen) | ⬜ | |
| RAG / intent classifier | ✅ | `/v1/chat` mengambil sumber dari FAQ dan katalog untuk merangkai jawaban via Groq |
| Prompt terstruktur (template, few-shot) | ✅ | Prompt OCR + prompt penjelasan |
| Menolak di luar konteks + uji ≥10 pertanyaan | 🟡 | OCR menolak gambar bukan resep; uji 10 kasus belum dibuat |
| Kontrak API disepakati | 🟡 | Draf di bagian 5, perlu disepakati dengan Full-stack |
| Tangani input tidak valid & AI lambat/kuota habis | ✅ | Bagian 5 + fallback otomatis + tes |
| Integrasi Telegram/WhatsApp | ⬜ | |
| Dokumentasi API interaktif | ✅ | `/docs` (Swagger), `/redoc` |

## 9. Sumber data, model, library, dan API

| Item | Sumber | Dipakai untuk |
|---|---|---|
| Model bentuk wajah MobileNetV2 | Tim Data Science (Ryan), dilatih dengan dataset Niten (foto bentuk wajah selebriti) | Klasifikasi bentuk wajah |
| MediaPipe BlazeFace short range | Google MediaPipe | Deteksi wajah |
| TensorFlow / Keras | tensorflow.org | Inferensi model |
| RapidOCR (rapidocr-onnxruntime) + model PP-OCRv3 | github.com/RapidAI/RapidOCR, PaddleOCR | OCR lokal |
| Groq API (model `qwen/qwen3.8-27b`) | Groq | OCR Vision & teks penjelasan |
| FastAPI, Pydantic, Uvicorn, Pillow, NumPy, OpenCV | PyPI | API & pemrosesan gambar |
| Dataset resep uji | Sintetis, dibuat sendiri (`scripts/generate_prescriptions.py`) | Evaluasi OCR |
| Aturan frame vs bentuk wajah | Panduan umum stylist optik, sementara | Rekomendasi gaya frame |
| Foto `samples/faces/` | Serah terima tim DS (foto selebriti dari test set) | Cek pemasangan model; **jangan dipublikasikan** |

## 10. Privasi

Foto wajah dan resep adalah data pribadi; resep termasuk data kesehatan. Semua gambar diproses di memori dan tidak disimpan maupun di-log. Dengan engine `groq`/`auto`, foto resep dikirim ke Groq. Tampilkan pemberitahuan ini ke pembeli, atau pakai `engine=local` jika toko tidak mengizinkan.

## 11. Langkah berikutnya

1. Jalankan evaluasi Groq dan isi tabel di bagian 7.
2. Kumpulkan 30-50 foto resep asli (dengan izin, nama disamarkan), terutama tulisan tangan, lalu evaluasi ulang.
3. Sepakati kontrak API dengan Full-stack, lalu deploy.
4. Ganti `frame_rules.json` dan katalog dengan versi dari DS dan pemilik toko.
5. Opsional: chatbot WhatsApp/Telegram yang memanggil endpoint ini (Side Quest integrasi kanal).
