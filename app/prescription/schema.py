"""Skema resep kacamata + validasi nilai.

Istilah:
  right = mata kanan (R / OD / Kanan), left = mata kiri (L / OS / Kiri)
  sph   = sferis / spheris (dioptri, kelipatan 0.25; "PL"/plano = 0)
  cyl   = silinder (dioptri, kelipatan 0.25)
  axis  = aksis (derajat, 1-180), wajib ada jika silinder tidak nol
  add   = adisi untuk baca/progresif (dioptri, +0.75 s.d. +3.50)
  pd    = jarak pupil (mm). pd_right/pd_left jika ditulis monokular per mata.

Validasi TIDAK mengubah angka secara diam-diam: nilai yang janggal tetap dikembalikan
tetapi `needs_review` = true beserta alasan di `warnings`, supaya penjual mengecek ulang
sebelum lensa dipesan. Resep adalah data kesehatan: salah baca berisiko.
"""

from pydantic import BaseModel, Field

EYE_FIELDS = ("sph", "cyl", "axis", "add")


class EyeRx(BaseModel):
    sph: float | None = Field(None, description="Sferis/SPH dalam dioptri, mis. -2.25. Plano/PL = 0.")
    cyl: float | None = Field(None, description="Silinder/CYL dalam dioptri, mis. -0.75. Kosong jika tidak ada.")
    axis: int | None = Field(None, description="Aksis/AXIS dalam derajat 1-180. Kosong jika tidak ada silinder.")
    add: float | None = Field(None, description="Adisi/ADD dalam dioptri, mis. +1.50. Kosong jika tidak ada.")


class PrescriptionExtract(BaseModel):
    """Bentuk mentah hasil OCR (dipakai juga sebagai skema JSON keluaran Groq)."""

    right: EyeRx = Field(default_factory=EyeRx, description="Mata kanan (R/OD/Kanan)")
    left: EyeRx = Field(default_factory=EyeRx, description="Mata kiri (L/OS/Kiri)")
    pd: float | None = Field(None, description="Jarak pupil total (binokular) dalam mm, mis. 62")
    pd_right: float | None = Field(None, description="PD monokular mata kanan (mm), jika ditulis per mata")
    pd_left: float | None = Field(None, description="PD monokular mata kiri (mm), jika ditulis per mata")
    is_prescription: bool = Field(True, description="false jika gambar bukan resep kacamata")


class Prescription(PrescriptionExtract):
    status: str = "ok"  # ok | not_found
    needs_review: bool = False
    warnings: list[str] = []
    engine: str = ""
    fallback_from: str | None = None
    latency_ms: int | None = None


def _quarter(v: float) -> bool:
    return abs(v * 4 - round(v * 4)) < 1e-6


def validate(extract: PrescriptionExtract, engine: str) -> Prescription:
    data = extract.model_dump()
    notes = data.pop("notes", [])
    rx = Prescription(**data, engine=engine)
    w: list[str] = list(notes)

    if not extract.is_prescription:
        rx.status = "not_found"
        rx.needs_review = True
        rx.warnings = ["not_a_prescription"]
        return rx

    for side in ("right", "left"):
        e: EyeRx = getattr(rx, side)
        if e.sph is not None:
            if not -25 <= e.sph <= 25:
                w.append(f"{side}.sph_out_of_range")
            elif not _quarter(e.sph):
                w.append(f"{side}.sph_not_quarter_step")
        if e.cyl is not None:
            if not -10 <= e.cyl <= 10:
                w.append(f"{side}.cyl_out_of_range")
            elif not _quarter(e.cyl):
                w.append(f"{side}.cyl_not_quarter_step")
        if e.axis is not None and not 0 <= e.axis <= 180:
            w.append(f"{side}.axis_out_of_range")
        if e.cyl not in (None, 0) and e.axis is None:
            w.append(f"{side}.axis_missing")
        if e.axis is not None and e.cyl in (None, 0):
            w.append(f"{side}.axis_without_cyl")
        if e.add is not None and not (0.5 <= e.add <= 4.0 and _quarter(e.add)):
            w.append(f"{side}.add_suspicious")
        if e.sph is None and e.cyl is None:
            w.append(f"{side}.missing")

    if rx.right.add is not None and rx.left.add is not None and rx.right.add != rx.left.add:
        w.append("add_differs_between_eyes")

    if (rx.pd_right is None) != (rx.pd_left is None):
        w.append("pd_incomplete")
    if rx.pd is None and rx.pd_right and rx.pd_left:
        rx.pd = round(rx.pd_right + rx.pd_left, 1)
    if rx.pd is not None and not 45 <= rx.pd <= 80:
        w.append("pd_out_of_range")
    for side, v in (("pd_right", rx.pd_right), ("pd_left", rx.pd_left)):
        if v is not None and not 22 <= v <= 40:
            w.append(f"{side}_out_of_range")
    if rx.pd is None:
        w.append("pd_missing")

    empty_eyes = all(getattr(getattr(rx, s), f) is None for s in ("right", "left") for f in EYE_FIELDS)
    if empty_eyes and rx.pd is None:
        rx.status = "not_found"
        w = ["no_prescription_values_found"]

    rx.warnings = w
    # pd_missing saja tidak wajib review (PD bisa diukur di toko); sisanya wajib dicek manusia.
    rx.needs_review = any(x != "pd_missing" for x in w)
    return rx


def flat_fields(rx: PrescriptionExtract) -> dict:
    """9 field utama untuk evaluasi: right/left x (sph, cyl, axis, add) + pd."""
    out = {f"{s}.{f}": getattr(getattr(rx, s), f) for s in ("right", "left") for f in EYE_FIELDS}
    pd = rx.pd
    if pd is None and rx.pd_right and rx.pd_left:
        pd = rx.pd_right + rx.pd_left
    out["pd"] = pd
    return out
