FROM python:3.13-slim

# libgl & glib dibutuhkan OpenCV (dipakai RapidOCR & MediaPipe)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/download_face_landmarker.py ./scripts/
RUN python scripts/download_face_landmarker.py
COPY app ./app
COPY models ./models

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
# 1 worker: model dimuat sekali per worker (+-500 MB RAM). Tambah worker jika RAM cukup.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
