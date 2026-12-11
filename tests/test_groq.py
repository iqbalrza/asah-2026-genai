import json

import httpx
import pytest

from app import groq
from app.config import get_settings
from app.errors import AITimeoutError, AIUnavailableError
from app.prescription.schema import PrescriptionExtract

RX = {
    "right": {"sph": -2.5, "cyl": -0.75, "axis": 180, "add": None},
    "left": {"sph": -2.0, "cyl": None, "axis": None, "add": None},
    "pd": 64,
    "pd_right": None,
    "pd_left": None,
    "is_prescription": True,
}


@pytest.fixture
def groq_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "groq_api_key", "kunci-uji")


def fake_post(monkeypatch, status=200, content=None, exc=None):
    sent = {}

    def post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, json=json, headers=headers)
        if exc:
            raise exc
        body = {"choices": [{"message": {"content": content}}]} if status == 200 else {"error": {}}
        return httpx.Response(status, json=body)

    monkeypatch.setattr(groq.httpx, "post", post)
    return sent


def test_without_key_is_unavailable(monkeypatch):
    monkeypatch.setattr(get_settings(), "groq_api_key", None)
    with pytest.raises(AIUnavailableError) as ex:
        groq.generate("halo", system="s")
    assert ex.value.details["reason"] == "no_api_key"


def test_json_with_image_is_validated(groq_key, monkeypatch):
    sent = fake_post(monkeypatch, content=json.dumps(RX))
    rx = groq.generate("baca", system="s", schema=PrescriptionExtract, image=b"\xff\xd8gambar")
    assert rx.right.sph == -2.5 and rx.pd == 64
    body = sent["json"]
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0] == {"role": "system", "content": "s"}
    image = body["messages"][1]["content"][1]
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert sent["headers"]["Authorization"] == "Bearer kunci-uji"


def test_text_strips_reasoning(groq_key, monkeypatch):
    fake_post(monkeypatch, content="<think>mikir dulu</think>\nKak, frame bulat cocok.")
    assert groq.generate("halo", system="s") == "Kak, frame bulat cocok."


def test_invalid_json_is_unavailable(groq_key, monkeypatch):
    fake_post(monkeypatch, content="bukan json")
    with pytest.raises(AIUnavailableError) as ex:
        groq.generate("baca", system="s", schema=PrescriptionExtract)
    assert ex.value.details["reason"] == "unparseable_response"


@pytest.mark.parametrize(
    ("status", "reason"),
    [(429, "quota_exceeded"), (401, "invalid_api_key"), (500, "http_500")],
)
def test_http_errors(groq_key, monkeypatch, status, reason):
    fake_post(monkeypatch, status=status)
    with pytest.raises(AIUnavailableError) as ex:
        groq.generate("halo", system="s")
    assert ex.value.details["reason"] == reason


def test_timeout(groq_key, monkeypatch):
    fake_post(monkeypatch, exc=httpx.ReadTimeout("lama"))
    with pytest.raises(AITimeoutError):
        groq.generate("halo", system="s")
