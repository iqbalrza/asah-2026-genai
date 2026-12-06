"""Skema request/response API (tampil di Swagger /docs)."""

from typing import Literal

from pydantic import BaseModel, Field

from .prescription.schema import Prescription

Shape = Literal["Heart", "Oblong", "Oval", "Round", "Square"]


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


class RecommendRequest(BaseModel):
    shape: Shape | None = Field(None, description="Bentuk wajah pilihan pembeli (prioritas utama)")
    probabilities: dict[str, float] | None = Field(None, description="Probabilitas dari /v1/face-shape")
    top_k_styles: int = Field(3, ge=1, le=6)
    max_products: int = Field(6, ge=0, le=30)
    explain: bool = Field(False, description="Buat penjelasan dengan Gemini (fallback template)")

    model_config = {"json_schema_extra": {"examples": [{"shape": "Round", "explain": True}]}}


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
    explanation_source: Literal["gemini", "template"] | None
    rules_version: str


class FaceMatchResult(BaseModel):
    face_shape: FaceShapeResult
    recommendation: Recommendation | None = Field(
        description="null jika wajah tidak terdeteksi; frontend tetap bisa memanggil /v1/frames/recommend dengan pilihan pembeli"
    )


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict = {}


class ErrorResponse(BaseModel):
    error: ErrorBody


__all__ = ["FaceShapeResult", "RecommendRequest", "Recommendation", "FaceMatchResult", "Prescription", "ErrorResponse"]
