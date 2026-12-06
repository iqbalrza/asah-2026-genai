"""Pemilihan engine OCR resep + fallback.

engine="auto"   : Gemini jika API key ada; jika Gemini gagal (kuota habis, timeout, error),
                  otomatis memakai OCR lokal dan memberi tanda `fallback_from="gemini"`.
engine="gemini" : hanya Gemini; error diteruskan ke pengguna (503/504) dengan pesan jelas.
engine="local"  : hanya OCR lokal (gratis, tanpa internet).
"""

import logging
import time

from PIL import Image

from .. import gemini
from ..errors import AIUnavailableError, AITimeoutError, InvalidRequestError
from . import engines
from .schema import Prescription, validate

log = logging.getLogger(__name__)
ENGINES = ("auto", "gemini", "local")


def read_prescription(img: Image.Image, engine: str = "auto") -> Prescription:
    if engine not in ENGINES:
        raise InvalidRequestError(f"Engine '{engine}' tidak dikenal.", {"allowed": list(ENGINES)})

    fallback_from = None
    if engine in ("auto", "gemini") and (engine == "gemini" or gemini.is_configured()):
        t = time.perf_counter()
        try:
            rx = validate(engines.gemini_extract(img), "gemini")
            rx.latency_ms = round((time.perf_counter() - t) * 1000)
            return rx
        except (AIUnavailableError, AITimeoutError) as ex:
            if engine == "gemini":
                raise
            log.warning("Gemini gagal (%s), fallback ke OCR lokal", ex.details or ex.message)
            fallback_from = "gemini"

    t = time.perf_counter()
    rx = validate(engines.local_extract(img), "local")
    rx.latency_ms = round((time.perf_counter() - t) * 1000)
    if fallback_from:
        rx.fallback_from = fallback_from
        rx.warnings.append("ai_fallback_to_local")
    return rx
