import numpy as np
import pytest
from PIL import Image, ImageOps

from app.config import get_settings
from app.face_shape.attributes import FaceAttributePredictor, _classify_landmarks
from tests.conftest import FACES


def test_frontal_landmarks_classify_nose_and_eyes():
    points = np.zeros((478, 2))
    points[33], points[133], points[159], points[145] = (20, 40), (40, 40), (30, 36), (30, 44)
    points[263], points[362], points[386], points[374] = (100, 40), (80, 40), (90, 36), (90, 44)
    points[1], points[115], points[344], points[48], points[278] = (60, 65), (54, 55), (66, 55), (50, 70), (70, 70)
    assert _classify_landmarks(points).profile.model_dump(exclude_none=True) == {
        "nose_shape": "triangular", "eye_shape": "round",
    }

    points[1, 0] += 20
    assert _classify_landmarks(points).warnings == ["fit_frontal_photo_required"]


def test_official_landmarker_reads_sample_photo():
    model_path = get_settings().face_landmarker_path
    if not model_path.is_file():
        pytest.skip("Jalankan scripts/download_face_landmarker.py untuk uji model landmark.")
    predictor = FaceAttributePredictor(model_path)
    try:
        with Image.open(FACES / "IMG00192.jpg") as image:
            result = predictor.predict(ImageOps.exif_transpose(image).convert("RGB"))
    finally:
        predictor.close()
    assert "fit_landmarks_unavailable" not in result.warnings
    assert result.profile is not None
