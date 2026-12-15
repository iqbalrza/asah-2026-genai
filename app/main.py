"""REST API AI untuk UMKM toko kacamata: Face Match (bentuk wajah -> frame), OCR resep & aset try-on.

Jalankan:  uvicorn app.main:app --host 0.0.0.0 --port 8000
Dokumentasi interaktif: http://localhost:8000/docs (Swagger) dan /redoc
"""

import logging
from contextlib import ExitStack, asynccontextmanager

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from . import groq
from .chat.service import ChatRequest, ChatResponse, ShopChat
from .config import get_settings
from .errors import AppError, FileTooLargeError
from .face_shape.attributes import FaceAttributePredictor
from .face_shape.predictor import FaceShapePredictor
from .frames.recommender import FrameRecommender
from .images import load_image
from .prescription import engines as ocr_engines
from .prescription.service import read_prescription
from .schemas import (
    ErrorResponse, EyeShape, FaceMatchResult, FaceShapeResult, FitAnalysis, FitProfile,
    NoseBridge, NoseShape, Prescription, Recommendation, RecommendRequest,
)
from .try_on.cutout import make_asset

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")
VERSION = "1.0.0"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    with ExitStack() as cleanup:
        log.info("Memuat model bentuk wajah & detektor...")
        state["face"] = FaceShapePredictor(s.faceshape_model_path, s.face_detector_path)
        cleanup.callback(state["face"].close)
        state["face"].warmup()
        state["face_attributes"] = None
        if s.face_landmarker_path.is_file():
            state["face_attributes"] = FaceAttributePredictor(s.face_landmarker_path)
            cleanup.callback(state["face_attributes"].close)
        else:
            log.warning("Model landmark belum tersedia. Jalankan scripts/download_face_landmarker.py.")
        state["frames"] = FrameRecommender(s.frame_rules_path, s.catalog_path)
        state["chat"] = ShopChat(s.chat_knowledge_path, state["frames"])
        log.info("Menyiapkan OCR lokal...")
        ocr_engines.warmup_local()
        log.info("Siap. Groq %s.", "aktif" if groq.is_configured() else "TIDAK aktif (GROQ_API_KEY kosong)")
        yield


ERRORS = {
    400: {"model": ErrorResponse, "description": "Gambar tidak valid / rusak / resolusi terlalu kecil"},
    413: {"model": ErrorResponse, "description": "File terlalu besar"},
    415: {"model": ErrorResponse, "description": "Format gambar tidak didukung"},
    422: {"model": ErrorResponse, "description": "Parameter tidak valid"},
}
AI_ERRORS = {
    503: {"model": ErrorResponse, "description": "Groq tidak tersedia / kuota habis"},
    504: {"model": ErrorResponse, "description": "Groq timeout"},
}

app = FastAPI(
    title="Asah 2026 - AI Toko Kacamata",
    version=VERSION,
    description=(
        "Layanan AI untuk UMKM toko kacamata.\n\n"
        "* **Face Match**: foto wajah -> bentuk wajah (MobileNetV2 dari tim DS) -> rekomendasi gaya frame.\n"
        "* **OCR resep**: foto resep kacamata -> SPH/CYL/AXIS/ADD/PD terstruktur (Groq Vision atau OCR lokal).\n"
        "* **Aset try-on**: foto frame tampak depan -> PNG transparan untuk Virtual Try-On.\n\n"
        "* **Chatbot toko**: tanya katalog dan panduan pembelian dengan sumber jawaban.\n\n"
        "Semua error berbentuk `{\"error\": {\"code\", \"message\", \"details\"}}`. "
        "Foto diproses di memori dan **tidak disimpan**."
    ),
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Error handler: satu format untuk semua error
# ---------------------------------------------------------------------------
def _err(status: int, code: str, message: str, details: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "details": details or {}}})


@app.exception_handler(AppError)
async def app_error_handler(_: Request, ex: AppError):
    return _err(ex.status_code, ex.code, ex.message, ex.details)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, ex: RequestValidationError):
    fields = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in ex.errors()]
    return _err(422, "invalid_request", "Request tidak valid.", {"fields": fields})


@app.exception_handler(Exception)
async def unhandled_handler(_: Request, ex: Exception):
    log.exception("Error tak terduga")
    return _err(500, "internal_error", "Terjadi kesalahan di server. Coba lagi.")


def _read_upload(file: UploadFile) -> bytes:
    # Endpoint dibuat `def` (bukan async) agar inferensi model yang berat berjalan di threadpool
    # dan tidak memblokir event loop.
    limit = int(get_settings().max_upload_mb * 1024 * 1024)
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(f"Ukuran file melebihi batas {get_settings().max_upload_mb:g} MB.")
    return data


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/health", tags=["Sistem"])
def health():
    return {
        "status": "ok",
        "version": VERSION,
        "models_loaded": "face" in state,
        "face_attributes_loaded": state.get("face_attributes") is not None,
        "groq_configured": groq.is_configured(),
    }


@app.post("/v1/face-shape", response_model=FaceShapeResult, responses=ERRORS, tags=["Face Match"])
def face_shape(image: UploadFile = File(..., description="Foto wajah (JPG/PNG/WEBP, maks 8 MB)")):
    """Prediksi bentuk wajah. Ikuti kolom `display` untuk menentukan tampilan di website."""
    img = load_image(_read_upload(image))
    return state["face"].predict(img)


@app.post("/v1/frames/recommend", response_model=Recommendation, responses={422: ERRORS[422]}, tags=["Face Match"])
def recommend(req: RecommendRequest):
    """Rekomendasi gaya frame + produk katalog. Isi `shape` jika pembeli memilih sendiri
    (disarankan tim DS), atau `probabilities` dari hasil model."""
    return state["frames"].recommend(
        shape=req.shape, probabilities=req.probabilities, top_k_styles=req.top_k_styles,
        max_products=req.max_products, explain=req.explain, fit_profile=req.fit_profile,
    )


@app.post("/v1/face-match", response_model=FaceMatchResult, responses=ERRORS, tags=["Face Match"])
def face_match(
    image: UploadFile = File(..., description="Foto wajah"),
    explain: bool = Query(False, description="Tambahkan penjelasan dari Groq"),
    nose_shape: NoseShape | None = Query(None, description="Koreksi manual untuk bentuk hidung"),
    eye_shape: EyeShape | None = Query(None, description="Koreksi manual untuk bentuk mata"),
    nose_bridge: NoseBridge | None = Query(None, description="Profil pangkal hidung pilihan pembeli"),
):
    """Satu langkah: foto -> bentuk wajah -> rekomendasi frame (dibobot probabilitas model)."""
    img = load_image(_read_upload(image))
    face = state["face"].predict(img)
    fit = FitAnalysis(profile=None, warnings=list(face["warnings"]))
    rec = None
    if face["status"] == "ok":
        if not fit.warnings:
            predictor = state["face_attributes"]
            fit = predictor.predict(img) if predictor else FitAnalysis(profile=None, warnings=["fit_model_unavailable"])
        profile = fit.profile.model_dump(exclude_none=True) if fit.profile else {}
        manual = FitProfile(nose_shape=nose_shape, eye_shape=eye_shape, nose_bridge=nose_bridge)
        profile.update(manual.model_dump(exclude_none=True))
        rec = state["frames"].recommend(
            probabilities=face["probabilities"], explain=explain, fit_profile=FitProfile(**profile),
        )
    return {"face_shape": face, "recommendation": rec, "fit_analysis": fit}


@app.post("/v1/chat", response_model=ChatResponse, responses={422: ERRORS[422]}, tags=["Chatbot Toko"])
def chat(request: ChatRequest):
    """Jawab dari katalog dan FAQ. Kirim product_id dari sources untuk pertanyaan lanjutan produk."""
    return state["chat"].answer(request)


@app.post("/v1/prescriptions/ocr", response_model=Prescription, responses={**ERRORS, **AI_ERRORS}, tags=["Resep"])
def prescription_ocr(
    image: UploadFile = File(..., description="Foto resep kacamata"),
    engine: str = Query(None, description="auto (default) | groq | local"),
):
    """Baca resep kacamata. **Selalu tampilkan hasil untuk dikonfirmasi pembeli/penjual**,
    terutama jika `needs_review` = true."""
    img = load_image(_read_upload(image))
    return read_prescription(img, engine or get_settings().ocr_default_engine)


@app.post(
    "/v1/try-on/asset",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "PNG transparan, terpotong pas di tepi frame"}, **ERRORS},
    tags=["Virtual Try-On"],
)
def try_on_asset(image: UploadFile = File(..., description="Foto frame tampak depan di latar polos")):
    """Hapus latar foto frame. Lensa bening ikut dikosongkan. Alasan penolakan ada di `details.reason`."""
    return Response(make_asset(load_image(_read_upload(image), "RGBA")), media_type="image/png")
