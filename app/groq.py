"""Pembungkus Groq API (endpoint ala OpenAI): satu tempat untuk API key, timeout, dan penerjemahan error.

Error Groq diterjemahkan ke error aplikasi supaya API selalu memberi pesan jelas:
  - API key kosong / tidak valid     -> AIUnavailableError (503)
  - batas pemakaian habis (HTTP 429) -> AIUnavailableError (503, code detail "quota_exceeded")
  - server Groq error (5xx)          -> AIUnavailableError (503)
  - terlalu lama                     -> AITimeoutError (504)
"""

import base64
import json
import re
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import get_settings
from .errors import AITimeoutError, AIUnavailableError

T = TypeVar("T", bound=BaseModel)

API_URL = "https://api.groq.com/openai/v1/chat/completions"
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def is_configured() -> bool:
    return bool(get_settings().groq_api_key)


def image_url(data: bytes, mime_type: str = "image/jpeg") -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode()}"


def _post(payload: dict) -> dict:
    s = get_settings()
    if not s.groq_api_key:
        raise AIUnavailableError("Groq belum dikonfigurasi (GROQ_API_KEY kosong).", {"reason": "no_api_key"})
    try:
        resp = httpx.post(
            API_URL,
            json=payload,
            headers={"Authorization": f"Bearer {s.groq_api_key}"},
            timeout=s.groq_timeout_s,
        )
    except httpx.TimeoutException:
        raise AITimeoutError("Layanan AI terlalu lama merespons. Coba lagi.", {"timeout_s": s.groq_timeout_s})
    except httpx.HTTPError as ex:
        raise AIUnavailableError("Tidak bisa terhubung ke layanan AI.", {"reason": type(ex).__name__})

    if resp.status_code == 429:
        raise AIUnavailableError(
            "Kuota layanan AI sedang habis. Coba lagi beberapa saat lagi.", {"reason": "quota_exceeded"}
        )
    if resp.status_code in (401, 403):
        raise AIUnavailableError("API key Groq tidak valid.", {"reason": "invalid_api_key"})
    if resp.status_code >= 400:
        raise AIUnavailableError("Layanan AI sedang bermasalah. Coba lagi nanti.", {"reason": f"http_{resp.status_code}"})
    return resp.json()


def generate(
    prompt: str,
    *,
    system: str,
    schema: type[T] | None = None,
    image: bytes | None = None,
    temperature: float = 0.0,
) -> T | str:
    """Panggil Groq. Jika `schema` diberikan, keluaran diminta berupa JSON lalu divalidasi dengan skema Pydantic."""
    s = get_settings()
    content: list[dict] = [{"type": "text", "text": prompt}]
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": image_url(image)}})
    payload = {
        "model": s.groq_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": temperature,
        "max_completion_tokens": 1024,
    }
    if schema:
        payload["response_format"] = {"type": "json_object"}

    data = _post(payload)
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise AIUnavailableError("Respons AI tidak sesuai format.", {"reason": "unparseable_response"})
    text = _THINK.sub("", text).strip()

    if schema:
        try:
            return schema.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError):
            raise AIUnavailableError("Respons AI tidak sesuai format.", {"reason": "unparseable_response"})
    return text
