import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session", autouse=True)
def no_gemini_key():
    """Tes tidak boleh memanggil Gemini sungguhan."""
    from app.config import get_settings

    get_settings().gemini_api_key = None


@pytest.fixture(scope="session")
def client():
    from app.main import app

    with TestClient(app) as c:  # menjalankan lifespan -> model dimuat sekali
        yield c


@pytest.fixture
def jpeg_bytes():
    def make(color="white", size=(400, 400), fmt="JPEG"):
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, fmt)
        return buf.getvalue()

    return make


FACES = ROOT / "samples" / "faces"
RX = ROOT / "samples" / "prescriptions"
