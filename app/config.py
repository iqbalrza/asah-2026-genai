"""Konfigurasi layanan. Semua nilai bisa ditimpa lewat environment variable / file .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Model bentuk wajah (dari tim Data Science)
    faceshape_model_path: Path = ROOT / "models" / "faceshape_mnv2_finetune_20261203.keras"
    face_detector_path: Path = ROOT / "models" / "blaze_face_short_range.tflite"
    face_landmarker_path: Path = ROOT / "models" / "face_landmarker.task"

    # Aturan rekomendasi frame & katalog (bisa diganti file dari tim DS / pemilik toko)
    frame_rules_path: Path = ROOT / "app" / "frames" / "frame_rules.json"
    catalog_path: Path = ROOT / "app" / "frames" / "catalog.sample.json"
    chat_knowledge_path: Path = ROOT / "app" / "chat" / "knowledge.id.json"

    # Batas input gambar
    max_upload_mb: float = 8.0
    max_image_pixels: int = 40_000_000  # ~40 MP, mencegah "decompression bomb"
    min_image_side: int = 160

    # Groq (fitur generatif + OCR resep), model vision ala OpenAI
    groq_api_key: str | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    groq_timeout_s: float = 30.0

    # OCR: engine default untuk /v1/prescriptions/ocr
    # auto = Groq jika API key tersedia, otomatis jatuh ke OCR lokal jika Groq gagal/kuota habis
    ocr_default_engine: str = "auto"

    cors_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
