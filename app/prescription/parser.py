"""Parser hasil OCR lokal (kotak + teks) menjadi resep terstruktur.

OCR lokal hanya memberi potongan teks beserta posisinya. Parser ini menyusun ulang
tabel resep dari posisi tersebut:
  1. Format ringkas per baris      : "R : -2.25 / -0.75 x 180", "ADD +1.50", "PD : 62"
  2. Format tabel                   : header SPH/CYL/AXIS/ADD/PD (atau Sferis/Silinder/Aksis/Adisi),
                                      baris R/L, OD/OS, Kanan/Kiri. Nilai ditempatkan ke kolom
                                      header terdekat (sumbu x) dan ke baris terdekat (sumbu y).
     Jika label baris tidak terbaca, baris pertama = kanan, kedua = kiri (konvensi resep).
"""

import re
import unicodedata
from dataclasses import dataclass

from pydantic import Field

from .schema import EyeRx, PrescriptionExtract


class LocalExtract(PrescriptionExtract):
    """Hasil parser lokal + catatan masalah parsing (ikut jadi warnings saat validasi)."""

    notes: list[str] = Field(default_factory=list)


HEADER_PATTERNS = {
    "sph": re.compile(r"^(SPH|SPHERE|SFERIS|SPHERIS|SPHERICAL|SPH\.)$"),
    "cyl": re.compile(r"^(CYL|CYLINDER|SILINDER|SILINDRIS|CYL\.)$"),
    "axis": re.compile(r"^(AXIS|AX|AXS|AKSIS|AX\.)$"),
    "add": re.compile(r"^(ADD|ADISI|ADD\.|ADDITION)$"),
    "pd": re.compile(r"^(PD|P\.D\.?)$"),
}
RIGHT = re.compile(r"^(R|OD|RE|KANAN|R/OD|OD/R)[:.]?$")
LEFT = re.compile(r"^(L|OS|LE|KIRI|L/OS|OS/L)[:.]?$")

NUM = r"[+-]?\s?\d{1,2}(?:[.,]\d{1,2})?"
DIOPTER = rf"(PL|PLANO|{NUM})"
LINE_EYE = re.compile(
    rf"^(?P<eye>R|OD|RE|KANAN|L|OS|LE|KIRI)\s*[:.=]?\s*(?P<sph>{DIOPTER})"
    rf"(?:\s*/\s*(?P<cyl>{NUM})\s*[X×*]\s*(?P<axis>\d{{1,3}}))?\s*$"
)
LINE_ADD = re.compile(rf"^(ADD|ADISI)\s*[:.=]?\s*(?P<v>{NUM})$")
LINE_PD = re.compile(
    r"^(PD|P\.D\.?|JARAK\s*PUPIL)\s*[:.=]?\s*(?P<a>\d{2}(?:[.,]\d)?)"
    r"(?:\s*/\s*(?P<b>\d{2}(?:[.,]\d)?))?\s*(MM)?$"
)
CELL_NUM = re.compile(r"^[+-]?\d{1,3}(?:\.\d{1,2})?$")


@dataclass
class Tok:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def h(self):
        return self.y1 - self.y0


def _clean(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).upper().strip()  # mis. titik dua lebar '：' -> ':'
    t = re.sub(r"^0([DS])(?=\W|$)", r"O\1", t)  # OCR sering membaca 'OD'/'OS' sebagai '0D'/'0S'

    t = t.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", t)


def _fix_digits(t: str) -> str:
    """Perbaiki salah baca huruf<->angka yang umum pada OCR (hanya di bagian angka)."""
    return re.sub(
        r"(?<=[\d.,+-])[OoIl|]|[OoIl|](?=[\d.,])",
        lambda m: {"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"}[m.group(0)],
        t,
    )


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.replace(" ", "").replace(",", ".")
    if s in ("PL", "PLANO"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def _split(tok: Tok) -> list[Tok]:
    """Pecah token yang berisi beberapa kata (mis. 'SPH CYL AXIS') secara proporsional di sumbu x."""
    parts = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", tok.text)]
    if len(parts) <= 1:
        return [tok]
    n = len(tok.text)
    w = tok.x1 - tok.x0
    return [Tok(p, tok.x0 + w * a / n, tok.y0, tok.x0 + w * b / n, tok.y1) for p, a, b in parts]


def parse_ocr(boxes: list) -> LocalExtract:
    """`boxes`: keluaran RapidOCR -> list of [polygon 4 titik, teks, skor]."""
    raw = []
    for poly, text, _score in boxes:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        raw.append(Tok(_clean(_fix_digits(text)), min(xs), min(ys), max(xs), max(ys)))

    rx = LocalExtract()
    eyes = {"right": {}, "left": {}}
    rest: list[Tok] = []

    # 1) Baris utuh: format ringkas, ADD, PD
    for t in raw:
        compact = t.text.replace(" ", "") if len(t.text) < 40 else t.text
        if m := LINE_EYE.match(t.text) or LINE_EYE.match(compact):
            side = "right" if m.group("eye") in ("R", "OD", "RE", "KANAN") else "left"
            eyes[side].update(
                sph=_num(m.group("sph")), cyl=_num(m.group("cyl")),
                axis=int(m.group("axis")) if m.group("axis") else None,
            )
        elif m := LINE_ADD.match(t.text) or LINE_ADD.match(compact):
            v = _num(m.group("v"))
            eyes["right"].setdefault("add", v)
            eyes["left"].setdefault("add", v)
        elif m := LINE_PD.match(t.text) or LINE_PD.match(compact):
            a, b = _num(m.group("a")), _num(m.group("b"))
            if b is not None and a < 45 and b < 45:
                rx.pd_right, rx.pd_left = a, b
            else:
                rx.pd = a
        else:
            rest.append(t)

    # 2) Tabel
    toks = [s for t in rest for s in _split(t)]
    headers = {}
    for t in toks:
        for field, pat in HEADER_PATTERNS.items():
            if pat.match(t.text) and field not in headers:
                headers[field] = t
    if len(headers) >= 2:
        header_y = sum(h.cy for h in headers.values()) / len(headers)
        line_h = sum(h.h for h in headers.values()) / len(headers)
        xs = sorted(h.cx for h in headers.values())
        col_gap = min((b - a for a, b in zip(xs, xs[1:])), default=200)

        def is_value(t: Tok) -> bool:
            return CELL_NUM.match(t.text.replace(",", ".")) is not None or t.text in ("PL", "PLANO")

        labels = [t for t in toks if t.cy > header_y + line_h * 0.5 and (RIGHT.match(t.text) or LEFT.match(t.text))]
        values = [t for t in toks if t.cy > header_y + line_h * 0.5 and is_value(t)]

        # kelompokkan nilai per baris (berdasarkan y)
        rows: list[list[Tok]] = []
        for t in sorted(values, key=lambda t: t.cy):
            if rows and abs(t.cy - rows[-1][0].cy) < line_h * 0.7:
                rows[-1].append(t)
            else:
                rows.append([t])
        rows = [r for r in rows if r[0].cy < header_y + line_h * 6][:2]

        for i, row in enumerate(rows):
            y = row[0].cy
            label = min(labels, key=lambda l: abs(l.cy - y), default=None)
            if label is not None and abs(label.cy - y) < line_h * 0.8:
                side = "right" if RIGHT.match(label.text) else "left"
            else:
                side = "right" if i == 0 else "left"
            for t in row:
                field, h = min(headers.items(), key=lambda kv: abs(kv[1].cx - t.cx))
                if abs(h.cx - t.cx) > col_gap * 0.6:
                    # angka di area tabel tanpa header terdekat -> jangan dibuang diam-diam
                    rx.notes.append("unassigned_table_value")
                    continue
                v = _num(t.text)
                if field == "pd":
                    if side == "right":
                        rx.pd_right = v
                    else:
                        rx.pd_left = v
                elif field == "axis":
                    eyes[side]["axis"] = int(v) if v is not None else None
                else:
                    eyes[side][field] = v

    rx.right = EyeRx(**eyes["right"])
    rx.left = EyeRx(**eyes["left"])
    # PD monokular yang terbaca di kolom tabel tapi ternyata nilai binokular (>= 45)
    for side in ("pd_right", "pd_left"):
        v = getattr(rx, side)
        if v is not None and v >= 45 and rx.pd is None:
            rx.pd = v
            setattr(rx, side, None)
    rx.notes = sorted(set(rx.notes))
    return rx
