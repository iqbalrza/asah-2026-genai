# Serah Terima Model Bentuk Wajah \- untuk Iqbal (AI Engineer)

Dari: Ryan (Data Science) · Tanggal: 3 Des 2026 Fitur: Face Match \- pembeli mengunggah foto, website menyarankan bentuk wajah, lalu menampilkan frame yang cocok.

## 1\. Isi folder

| File | Fungsi |
| :---- | :---- |
| `faceshape_mnv2_finetune_20261203.keras` | Model bentuk wajah (MobileNetV2, 5 kelas) |
| `blaze_face_short_range.tflite` | Model pendeteksi wajah MediaPipe (dipakai untuk memotong wajah) |
| `predict_faceshape.py` | Kode siap pakai: foto masuk \-\> hasil JSON keluar |
| `requirements.txt` | Versi library yang dipakai saat pengujian |
| `contoh_foto/` \+ `contoh_hasil.json` | Foto uji \+ jawaban yang seharusnya keluar (untuk cek pemasangan) |

## 2\. Cara pakai

```sh
pip install -r requirements.txt
python predict_faceshape.py contoh_foto/<nama_file>.jpg
```

Dari kode backend:

```py
from predict_faceshape import FaceShapePredictor
predictor = FaceShapePredictor('faceshape_mnv2_finetune_20261203.keras',
                               'blaze_face_short_range.tflite')   # muat SEKALI saat server start
hasil = predictor.predict(foto_bytes)   # path file, bytes, atau PIL.Image
```

Muat model **sekali** saat server menyala, jangan setiap request (memuat model butuh beberapa detik).

## 3\. Contoh output

```json
{
  "status": "ok",
  "n_faces": 1,
  "prediction": {"shape": "Oval", "confidence": 0.72},
  "top2": [{"shape": "Oval", "confidence": 0.72}, {"shape": "Heart", "confidence": 0.18}],
  "probabilities": {"Heart": 0.18, "Oblong": 0.05, "Oval": 0.72, "Round": 0.03, "Square": 0.02},
  "display": "top2",
  "message": "Bentuk wajah Anda kemungkinan Oval atau Heart."
}
```

Jika wajah tidak ditemukan: `"status": "no_face"`, `"display": "retake"`.

## 4\. Aturan tampilan di website (kolom `display`)

| `display` | Kondisi | Yang ditampilkan |
| :---- | :---- | :---- |
| `single` | keyakinan \>= 0,90 | 1 bentuk wajah |
| `top2` | 0,50 \<= keyakinan \< 0,90 | 2 kemungkinan bentuk wajah |
| `retake` | keyakinan \< 0,50 atau wajah tidak ditemukan | Saran foto ulang \+ 2 kemungkinan (jika ada) |

**Rekomendasi Data Science:** hasil model ditampilkan sebagai **saran**, dan pembeli **selalu bisa memilih bentuk wajahnya sendiri**. Rekomendasi frame mengikuti pilihan akhir pembeli. Alasan: lihat bagian 6\.

## 5\. Resep yang TIDAK boleh diubah

Model dilatih dengan foto yang diproses persis begini (semua sudah ada di `predict_faceshape.py`):

1. Rotasi EXIF diterapkan, gambar diubah ke RGB.  
2. Wajah dideteksi MediaPipe (BlazeFace short range, keyakinan minimal 0,5). Jika lebih dari 1 wajah, pakai yang keyakinannya tertinggi.  
3. Kotak wajah diperluas **30%** ke setiap sisi, titik tengah digeser **ke atas 20%** dari tinggi kotak, dibuat persegi; area di luar foto diisi hitam.  
4. Diubah ke **224 x 224** piksel.  
5. Disimpan sebagai **JPEG kualitas 95** (di memori), lalu **dibuka dengan TensorFlow** (`tf.io.decode_jpeg`).  
6. Dikirim ke model sebagai piksel **0-255 (float32)**. Normalisasi sudah ada di dalam model \- jangan dinormalisasi lagi.  
7. Urutan kelas keluaran: `0 Heart, 1 Oblong, 2 Oval, 3 Round, 4 Square`.

Contoh nyata (foto IMG00525): tanpa langkah 5 keyakinan 0,718; dengan JPEG tetapi dibuka Pillow 0,776; persis seperti langkah 5 \= 0,837 (sama dengan pengujian). Model cukup sensitif terhadap detail piksel, jadi jangan menambah/mengurangi langkah.

Jika salah satu langkah berbeda, hasil di website bisa berbeda dengan hasil pengujian walaupun kodenya tidak error.

## 6\. Kinerja & keterbatasan (baca sebelum menampilkan hasil)

| Pengujian | Hasil |
| :---- | :---- |
| Test set Niten (998 foto selebriti) | Akurasi 71,1%; dengan 2 jawaban 88,5% |
| Keyakinan \>= 0,90 (37% foto test) | Akurasi 89,7% |
| Relawan (6 perempuan Indonesia, foto HP, 5 berhijab) | Benar 2/6 (1 jawaban), 4/6 (2 jawaban) |

- Data latih hanya berisi **wajah perempuan (selebriti), tanpa hijab**. Kinerja pada wajah **berhijab**, **laki-laki**, dan foto dengan **filter kamera** kemungkinan lebih rendah.  
- Bentuk **Oval** paling sering tertukar; model cenderung terlalu sering menebak **Heart**.  
- Nilai test Niten kemungkinan optimis (orang yang sama bisa muncul di data latih dan test).  
- Tebakan yang salah pada relawan semuanya berkeyakinan rendah (\<= 0,69), sehingga aturan tampilan di atas tetap melindungi pembeli dari jawaban salah yang terlihat yakin.

## 7\. Cek pemasangan

Jalankan `predict_faceshape.py` pada setiap foto di `contoh_foto/` dan bandingkan dengan `contoh_hasil.json`. Bentuk wajah dan keyakinan harus sama (selisih keyakinan \<= 0,01 wajar karena perbedaan hardware). Jika berbeda jauh, periksa versi library dan resep di bagian 5\.

## 8\. Privasi

Foto wajah pembeli adalah data pribadi. Saran: proses di memori dan **jangan simpan foto** kecuali ada persetujuan pembeli. Yang perlu disimpan cukup hasilnya (bentuk wajah).

## 9\. Berikutnya dari Data Science

- Tabel rekomendasi frame (bentuk wajah \-\> frame dari katalog), menunggu persetujuan pemilik toko.  
- Jika model dilatih ulang (mis. tambahan data berhijab/laki-laki), cukup ganti file `.keras`; kode tetap sama selama resep di bagian 5 tidak berubah.

&nbsp;