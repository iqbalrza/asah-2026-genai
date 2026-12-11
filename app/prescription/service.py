"""Pemilihan engine OCR resep + fallback.

engine="auto"   : Groq jika API key ada; jika Groq gagal (kuota habis, timeout, error),
                  otomatis memakai OCR lokal dan memberi tanda `fallback_from="groq"`.
engine="groq"   : hanya Groq; error diteruskan ke pengguna (503/504) dengan pesan jelas.
engine="local"  : hanya OCR lokal (gratis, tanpa internet).
"""

import logging
import time

from PIL import Image

from .. import groq
from ..errors import AIUnavailableError, AITimeoutError, InvalidRequestError
from . import engines
from .schema import Prescription, validate

log = logging.getLogger(__name__)
ENGINES = ("auto", "groq", "local")


def read_prescription(img: Image.Image, engine: str = "auto") -> Prescription:
    if engine not in ENGINES:
        raise InvalidRequestError(f"Engine '{engine}' tidak dikenal.", {"allowed": list(ENGINES)})

    fallback_from = None
    if engine in ("auto", "groq") and (engine == "groq" or groq.is_configured()):
        t = time.perf_counter()
        try:
            rx = validate(engines.groq_extract(img), "groq")
            rx.latency_ms = round((time.perf_counter() - t) * 1000)
            return rx
        except (AIUnavailableError, AITimeoutError) as ex:
            if engine == "groq":
                raise
            log.warning("Groq gagal (%s), fallback ke OCR lokal", ex.details or ex.message)
            fallback_from = "groq"

    t = time.perf_counter()
    rx = validate(engines.local_extract(img), "local")
    rx.latency_ms = round((time.perf_counter() - t) * 1000)
    if fallback_from:
        rx.fallback_from = fallback_from
        rx.warnings.append("ai_fallback_to_local")
    return rx
