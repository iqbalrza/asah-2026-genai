"""Perkiraan atribut visual untuk ranking frame dari landmark foto frontal."""

import logging
import threading
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image

from ..schemas import EyeShape, FitAnalysis, FitProfile, NoseShape

log = logging.getLogger(__name__)

# Sudut luar/dalam, kelopak atas/bawah pada topologi Face Landmarker.
EYES = ((33, 133, 159, 145), (263, 362, 386, 374))
NOSE_MIDDLE = (115, 344)
NOSE_BASE = (48, 278)
NOSE_TIP = 1


def _classify_landmarks(points: np.ndarray) -> FitAnalysis:
    left, right = ((points[outer] + points[inner]) / 2 for outer, inner, _, _ in EYES)
    baseline = right - left
    eye_distance = np.linalg.norm(baseline)
    if eye_distance < 1:
        return FitAnalysis(profile=None, warnings=["fit_landmarks_unavailable"])
    horizontal = baseline / eye_distance
    vertical = np.array([-horizontal[1], horizontal[0]])
    widths = [abs((points[outer] - points[inner]) @ horizontal) for outer, inner, _, _ in EYES]
    nose_offset = abs((points[NOSE_TIP] - (left + right) / 2) @ horizontal)
    if min(widths) < 1 or min(widths) / max(widths) < 0.74 or nose_offset > 0.17 * eye_distance:
        return FitAnalysis(profile=None, warnings=["fit_frontal_photo_required"])

    # Rasio dan zona ragu adalah heuristik awal, belum dikalibrasi terhadap label toko.
    openings = [
        abs((points[upper] - points[lower]) @ vertical) / width
        for (_, _, upper, lower), width in zip(EYES, widths)
    ]
    eye_shape: EyeShape | None = None
    if min(openings) >= 0.12 and abs(openings[0] - openings[1]) < 0.09:
        if max(openings) <= 0.26:
            eye_shape = "almond"
        elif min(openings) >= 0.30:
            eye_shape = "round"

    nose_shape: NoseShape | None = None
    middle_width = abs((points[NOSE_MIDDLE[0]] - points[NOSE_MIDDLE[1]]) @ horizontal)
    base_width = abs((points[NOSE_BASE[0]] - points[NOSE_BASE[1]]) @ horizontal)
    if base_width >= 1:
        taper = middle_width / base_width
        if 0.30 <= taper <= 0.76:
            nose_shape = "triangular"
        elif 0.80 <= taper <= 0.88:
            nose_shape = "rounded"
        elif 0.93 <= taper <= 1.10:
            nose_shape = "straight"

    warnings = []
    if eye_shape is None:
        warnings.append("fit_eye_shape_uncertain")
    if nose_shape is None:
        warnings.append("fit_nose_shape_uncertain")
    profile = FitProfile(eye_shape=eye_shape, nose_shape=nose_shape)
    return FitAnalysis(profile=profile if eye_shape or nose_shape else None, warnings=warnings)


class FaceAttributePredictor:
    def __init__(self, model_path: Path):
        self._lock = threading.Lock()
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                num_faces=2,
            ),
        )

    def close(self) -> None:
        self._landmarker.close()

    def predict(self, image: Image.Image) -> FitAnalysis:
        # Batasi ukuran untuk mesh. Foto yang sama tetap masuk pipeline bentuk wajah asli.
        photo = image.copy()
        photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        pixels = np.ascontiguousarray(np.asarray(photo))
        media_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
        try:
            with self._lock:
                faces = self._landmarker.detect(media_image).face_landmarks
        except (RuntimeError, ValueError):
            log.exception("Analisis atribut wajah gagal")
            return FitAnalysis(profile=None, warnings=["fit_landmarks_unavailable"])
        if not faces:
            return FitAnalysis(profile=None, warnings=["fit_landmarks_unavailable"])
        if len(faces) > 1:
            return FitAnalysis(profile=None, warnings=["multiple_faces"])
        points = np.array([(point.x * photo.width, point.y * photo.height) for point in faces[0]])
        return _classify_landmarks(points)
