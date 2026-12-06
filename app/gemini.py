"""Pembungkus Gemini API: satu tempat untuk API key, timeout, dan penerjemahan error.

Error Gemini diterjemahkan ke error aplikasi supaya API selalu memberi pesan jelas:
  - API key kosong / tidak valid     -> AIUnavailableError (503)
  - kuota gratis habis (HTTP 429)    -> AIUnavailableError (503, code detail "quota_exceeded")
  - server Gemini error (5xx)        -> AIUnavailableError (503)
  - terlalu lama                     -> AITimeoutError (504)
"""

from typing import TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from .config import get_settings
from .errors import AITimeoutError, AIUnavailableError

T = TypeVar("T", bound=BaseModel)

_client: genai.Client | None = None


def is_configured() -> bool:
    return bool(get_settings().gemini_api_key)


def _get_client() -> genai.Client:
    global _client
    s = get_settings()
    if not s.gemini_api_key:
        raise AIUnavailableError("Gemini belum dikonfigurasi (GEMINI_API_KEY kosong).", {"reason": "no_api_key"})
    if _client is None:
        _client = genai.Client(
            api_key=s.gemini_api_key,
            http_options=types.HttpOptions(timeout=int(s.gemini_timeout_s * 1000)),
        )
    return _client


def generate(
    contents: list,
    *,
    system: str,
    schema: type[T] | None = None,
    temperature: float = 0.0,
) -> T | str:
    """Panggil Gemini. Jika `schema` diberikan, keluaran dipaksa JSON sesuai skema Pydantic."""
    s = get_settings()
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json" if schema else "text/plain",
        response_schema=schema,
    )
    try:
        resp = _get_client().models.generate_content(model=s.gemini_model, contents=contents, config=config)
    except genai_errors.APIError as ex:
        if ex.code == 429:
            raise AIUnavailableError(
                "Kuota layanan AI sedang habis. Coba lagi beberapa saat lagi.", {"reason": "quota_exceeded"}
            )
        if ex.code in (400, 401, 403) and "API key" in str(ex):
            raise AIUnavailableError("API key Gemini tidak valid.", {"reason": "invalid_api_key"})
        raise AIUnavailableError("Layanan AI sedang bermasalah. Coba lagi nanti.", {"reason": f"http_{ex.code}"})
    except (httpx.TimeoutException, TimeoutError):
        raise AITimeoutError("Layanan AI terlalu lama merespons. Coba lagi.", {"timeout_s": s.gemini_timeout_s})
    except httpx.HTTPError as ex:
        raise AIUnavailableError("Tidak bisa terhubung ke layanan AI.", {"reason": type(ex).__name__})

    if schema:
        if resp.parsed is None:
            raise AIUnavailableError("Respons AI tidak sesuai format.", {"reason": "unparseable_response"})
        return resp.parsed
    return (resp.text or "").strip()


def image_part(data: bytes, mime_type: str = "image/jpeg") -> types.Part:
    return types.Part.from_bytes(data=data, mime_type=mime_type)
