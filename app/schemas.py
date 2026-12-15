"""Skema request/response API (tampil di Swagger /docs)."""

from typing import Literal

from pydantic import BaseModel, Field

from .prescription.schema import Prescription

Shape = Literal["Heart", "Oblong", "Oval", "Round", "Square"]
NoseShape = Literal["triangular", "rounded", "straight"]
EyeShape = Literal["round", "almond"]
NoseBridge = Literal["low", "standard"]


class ShapeScore(BaseModel):
    shape: Shape
    confidence: float


class FaceShapeResult(BaseModel):
    status: Literal["ok", "no_face"]
    n_faces: int
    prediction: ShapeScore | None
    top2: list[ShapeScore]
    probabilities: dict[str, float] | None
    display: Literal["single", "top2", "retake"] = Field(
        description="single: tampilkan 1 bentuk | top2: tampilkan 2 kemungkinan | retake: sarankan foto ulang"
    )
    message: str
    warnings: list[str] = Field(description="no_face, multiple_faces, face_too_small")


class FitProfile(BaseModel):
    model_config = {"extra": "forbid"}

    nose_shape: NoseShape | None = Field(None, description="Bentuk hidung pilihan pembeli.")
    eye_shape: EyeShape | None = Field(None, description="Bentuk mata pilihan pembeli.")
    nose_bridge: NoseBridge | None = Field(None, description="Profil pangkal hidung pilihan pembeli.")


class RecommendRequest(BaseModel):
    shape: Shape | None = Field(None, description="Bentuk wajah pilihan pembeli (prioritas utama)")
    probabilities: dict[str, float] | None = Field(None, description="Probabilitas dari /v1/face-shape")
    top_k_styles: int = Field(3, ge=1, le=6)
    max_products: int = Field(6, ge=0, le=30)
    explain: bool = Field(False, description="Buat penjelasan dengan Groq (fallback template)")
    fit_profile: FitProfile | None = Field(None, description="Atribut tambahan untuk mengurutkan produk.")

    model_config = {"json_schema_extra": {"examples": [
        {"shape": "Round", "explain": True},
        {"shape": "Oval", "fit_profile": {"nose_shape": "triangular", "eye_shape": "almond", "nose_bridge": "low"}},
    ]}}


class StyleItem(BaseModel):
    style: str
    name: str
    score: float | None = None


class Recommendation(BaseModel):
    based_on: dict
    recommended_styles: list[StyleItem]
    avoid_styles: list[StyleItem]
    products: list[dict]
    reason: str
    explanation: str | None
    explanation_source: Literal["groq", "template"] | None
    rules_version: str


class FitAnalysis(BaseModel):
    profile: FitProfile | None = Field(description="Perkiraan dari foto yang dapat dikoreksi pembeli.")
    warnings: list[str] = Field(default_factory=list)


class FaceMatchResult(BaseModel):
    face_shape: FaceShapeResult
    recommendation: Recommendation | None = Field(
        description="null jika wajah tidak terdeteksi; frontend tetap bisa memanggil /v1/frames/recommend dengan pilihan pembeli"
    )
    fit_analysis: FitAnalysis


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict = {}


class ErrorResponse(BaseModel):
    error: ErrorBody


__all__ = ["FaceShapeResult", "RecommendRequest", "Recommendation", "FaceMatchResult", "Prescription", "ErrorResponse"]
