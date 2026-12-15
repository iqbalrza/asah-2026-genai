import json

import pytest

from app.errors import AIUnavailableError
from app.prescription.schema import EyeRx, PrescriptionExtract, validate
from app.schemas import FitAnalysis, FitProfile
from tests.conftest import FACES, RX

EXPECTED = json.loads((FACES / "expected.json").read_text())


def post_image(client, url, data, name="foto.jpg", **params):
    return client.post(url, files={"image": (name, data, "image/jpeg")}, params=params)


# --------------------------------------------------------------------------- face shape
@pytest.mark.parametrize("name", list(EXPECTED))
def test_face_shape_matches_ds_handoff(client, name):
    """Cek pemasangan (bagian 7 serah terima DS): hasil harus sama dengan contoh_hasil.json."""
    r = post_image(client, "/v1/face-shape", (FACES / name).read_bytes())
    assert r.status_code == 200
    got, exp = r.json(), EXPECTED[name]
    assert got["prediction"]["shape"] == exp["prediction"]["shape"]
    assert got["display"] == exp["display"]
    for c, p in exp["probabilities"].items():
        assert abs(got["probabilities"][c] - p) <= 0.01


def test_face_shape_no_face_has_consistent_schema(client, jpeg_bytes):
    r = post_image(client, "/v1/face-shape", jpeg_bytes())
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "no_face" and body["display"] == "retake"
    assert body["prediction"] is None and body["top2"] == [] and "warnings" in body


def test_face_match_returns_recommendation(client):
    r = post_image(client, "/v1/face-match", (FACES / "IMG00192.jpg").read_bytes())
    body = r.json()
    assert body["face_shape"]["prediction"]["shape"] == "Round"
    styles = [s["style"] for s in body["recommendation"]["recommended_styles"]]
    assert "round" not in styles and styles  # wajah bulat tidak disarankan frame bulat
    assert body["recommendation"]["products"]


def test_face_match_combines_detected_attributes_with_manual_override(client, monkeypatch):
    from app.main import state

    class Predictor:
        def predict(self, _):
            return FitAnalysis(profile=FitProfile(nose_shape="rounded", eye_shape="almond"))

    monkeypatch.setitem(state, "face_attributes", Predictor())
    r = post_image(
        client, "/v1/face-match", (FACES / "IMG00192.jpg").read_bytes(), nose_shape="triangular",
    )
    assert r.status_code == 200
    data = r.json()
    assert data["fit_analysis"]["profile"]["nose_shape"] == "rounded"
    assert data["recommendation"]["based_on"]["fit_profile"] == {"nose_shape": "triangular", "eye_shape": "almond"}
    assert data["recommendation"]["products"][0]["id"] == "FR-002"


def test_face_match_with_no_face_does_not_classify_attributes(client, jpeg_bytes):
    response = post_image(client, "/v1/face-match", jpeg_bytes())
    assert response.status_code == 200
    data = response.json()
    assert data["fit_analysis"] == {"profile": None, "warnings": ["no_face"]}
    assert data["recommendation"] is None


# --------------------------------------------------------------------------- input tidak valid
def test_not_an_image(client):
    r = post_image(client, "/v1/face-shape", b"bukan gambar")
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_image"


def test_empty_file(client):
    r = post_image(client, "/v1/face-shape", b"")
    assert r.status_code == 400


def test_unsupported_format(client, jpeg_bytes):
    r = post_image(client, "/v1/face-shape", jpeg_bytes(fmt="BMP"), name="x.bmp")
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"


def test_too_small(client, jpeg_bytes):
    r = post_image(client, "/v1/face-shape", jpeg_bytes(size=(50, 50)))
    assert r.status_code == 400 and "Resolusi" in r.json()["error"]["message"]


def test_truncated_jpeg(client):
    data = (FACES / "IMG00192.jpg").read_bytes()
    r = post_image(client, "/v1/face-shape", data[: len(data) // 3])
    assert r.status_code == 400


def test_too_large(client, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 0.01)
    r = post_image(client, "/v1/face-shape", (FACES / "IMG00192.jpg").read_bytes())
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"


def test_missing_file(client):
    r = client.post("/v1/face-shape")
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


# --------------------------------------------------------------------------- rekomendasi
def test_recommend_by_user_choice(client):
    r = client.post("/v1/frames/recommend", json={"shape": "Square", "explain": True})
    body = r.json()
    assert r.status_code == 200
    assert body["recommended_styles"][0]["style"] in {"round", "oval", "aviator"}
    assert {"square", "rectangle"} <= {s["style"] for s in body["avoid_styles"]}
    assert body["explanation_source"] == "template"  # tanpa API key -> template


def test_recommend_requires_input(client):
    r = client.post("/v1/frames/recommend", json={})
    assert r.status_code == 422


def test_recommend_unknown_shape(client):
    r = client.post("/v1/frames/recommend", json={"shape": "Triangle"})
    assert r.status_code == 422


def test_recommend_ranks_catalog_matches_even_outside_top_styles(client):
    r = client.post("/v1/frames/recommend", json={
        "shape": "Oval", "top_k_styles": 1, "max_products": 1,
        "fit_profile": {"nose_shape": "rounded", "eye_shape": "round", "nose_bridge": "standard"},
    })
    assert r.status_code == 200
    body = r.json()
    assert body["recommended_styles"][0]["style"] == "rectangle"
    assert body["products"][0]["id"] == "FR-007"
    assert body["products"][0]["fit_match"]["matched"] == ["nose_shape", "eye_shape", "nose_bridge"]


def test_chat_grounds_product_answer_and_supports_follow_up(client):
    r = client.post("/v1/chat", json={"question": "Berapa harga FR-007?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "knowledge"
    assert "Rp160.000" in body["answer"] and "katalog demo" in body["answer"]
    assert [source["id"] for source in body["sources"]] == ["product:FR-007"]
    follow_up = client.post("/v1/chat", json={
        "question": "Bahannya apa?", "product_id": body["sources"][0]["product_id"],
    })
    assert "TR90" in follow_up.json()["answer"]


def test_chat_retrieves_guide_and_handles_out_of_scope_question(client):
    guide = client.post("/v1/chat", json={"question": "Kak, berapa ongkir ke Bandung?"}).json()
    assert guide["sources"][0]["id"] == "guide:pengiriman"
    unrelated = client.post("/v1/chat", json={"question": "Berapa lama merebus telur?"}).json()
    assert unrelated["mode"] == "clarification" and unrelated["sources"] == []


def test_chat_falls_back_when_groq_cites_unknown_source(client, monkeypatch):
    from app import groq
    from app.chat.service import GeneratedAnswer

    monkeypatch.setattr(groq, "is_configured", lambda: True)
    monkeypatch.setattr(groq, "generate", lambda *args, **kwargs: GeneratedAnswer(
        answer="Diskon 80 persen", source_ids=["product:unknown"],
    ))
    body = client.post("/v1/chat", json={"question": "Berapa harga FR-007?"}).json()
    assert body["mode"] == "knowledge"
    assert "Rp160.000" in body["answer"] and "80 persen" not in body["answer"]


# --------------------------------------------------------------------------- OCR resep
def test_ocr_local_reads_sample(client):
    labels = json.loads((RX / "labels.json").read_text())
    name = "rx_000_grid_scan.jpg"
    r = post_image(client, "/v1/prescriptions/ocr", (RX / name).read_bytes(), engine="local")
    body = r.json()
    assert r.status_code == 200 and body["engine"] == "local"
    assert body["right"]["sph"] == labels[name]["right"]["sph"]
    assert body["left"]["sph"] == labels[name]["left"]["sph"]
    assert body["pd"] == labels[name]["pd"]


def test_ocr_groq_without_key_is_503(client):
    r = post_image(client, "/v1/prescriptions/ocr", (RX / "rx_000_grid_scan.jpg").read_bytes(), engine="groq")
    assert r.status_code == 503 and r.json()["error"]["code"] == "ai_unavailable"


def test_ocr_auto_falls_back_when_quota_exceeded(client, monkeypatch):
    from app import groq
    from app.prescription import engines

    monkeypatch.setattr(groq, "is_configured", lambda: True)

    def quota(*_a, **_k):
        raise AIUnavailableError("kuota habis", {"reason": "quota_exceeded"})

    monkeypatch.setattr(engines, "groq_extract", quota)
    r = post_image(client, "/v1/prescriptions/ocr", (RX / "rx_000_grid_scan.jpg").read_bytes())
    body = r.json()
    assert r.status_code == 200
    assert body["engine"] == "local" and body["fallback_from"] == "groq"
    assert "ai_fallback_to_local" in body["warnings"]


def test_ocr_not_a_prescription(client):
    r = post_image(client, "/v1/prescriptions/ocr", (FACES / "IMG00897.jpg").read_bytes(), engine="local")
    body = r.json()
    assert body["status"] == "not_found" and body["needs_review"]


def test_ocr_unknown_engine(client):
    r = post_image(client, "/v1/prescriptions/ocr", (RX / "rx_000_grid_scan.jpg").read_bytes(), engine="xyz")
    assert r.status_code == 422


# --------------------------------------------------------------------------- validasi resep
def test_validation_flags_suspicious_values():
    rx = validate(
        PrescriptionExtract(right=EyeRx(sph=-2.3, cyl=-0.75), left=EyeRx(sph=-1.0, axis=90), pd=120),
        "test",
    )
    assert rx.needs_review
    assert {"right.sph_not_quarter_step", "right.axis_missing", "left.axis_without_cyl", "pd_out_of_range"} <= set(rx.warnings)


def test_validation_clean_prescription():
    rx = validate(
        PrescriptionExtract(right=EyeRx(sph=-2.25, cyl=-0.75, axis=180), left=EyeRx(sph=-2.0), pd=62), "test"
    )
    assert not rx.needs_review and rx.warnings == []


def test_validation_monocular_pd_sum():
    rx = validate(PrescriptionExtract(right=EyeRx(sph=1.0), left=EyeRx(sph=1.0), pd_right=31, pd_left=30.5), "t")
    assert rx.pd == 61.5 and not rx.needs_review


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["models_loaded"]


def test_swagger_available(client):
    assert client.get("/docs").status_code == 200
    assert "/v1/prescriptions/ocr" in client.get("/openapi.json").json()["paths"]
