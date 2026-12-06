"""Membuat dataset uji SINTETIS foto resep kacamata + kunci jawaban.

    python scripts/generate_prescriptions.py --n 60 --out samples/prescriptions

Kenapa sintetis: belum ada foto resep asli dari toko. Dataset ini dipakai untuk
membandingkan engine OCR secara adil (kunci jawaban pasti benar). Keterbatasan: semua
teks cetak (font komputer), belum ada tulisan tangan dokter/optometris. Begitu ada foto
resep asli (dengan izin pembeli & nama disamarkan), tambahkan ke folder yang sama dan
isi labels.json - script evaluasi tidak perlu diubah.

Variasi yang dibuat:
  template : grid (R/L, SPH/CYL/AXIS/ADD), odos (OD/OS + kolom PD monokular),
             indo (Kanan/Kiri, Sferis/Silinder/Aksis/Adisi), ringkas (R: -2.25 / -0.75 x 180)
  kondisi  : scan (bersih) atau foto (miring, blur, bayangan, kompresi JPEG)
  format   : koma/titik desimal, PL untuk plano, sel kosong atau "-"
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Oblique.ttf",
]
FONTS = [f for f in FONTS if Path(f).exists()]
OPTIK = ["OPTIK SINAR JAYA", "OPTIK MATA SEHAT", "KLINIK MATA CERIA", "OPTIK PRIMA VISION"]
NAMA = ["Pasien A", "Pasien B", "Pasien C", "Pasien D"]  # sengaja anonim


def rand_eye(rng: random.Random, add: float | None) -> dict:
    sph = 0.0 if rng.random() < 0.1 else rng.choice([x / 4 for x in range(-24, 17) if x != 0])
    if rng.random() < 0.4:
        cyl, axis = None, None
    else:
        cyl = rng.choice([x / 4 for x in range(-12, 0)])
        axis = rng.choice(range(5, 181, 5))
    return {"sph": sph, "cyl": cyl, "axis": axis, "add": add}


def fmt_d(v: float | None, rng: random.Random, comma: bool, empty: str) -> str:
    if v is None:
        return empty
    if v == 0:
        return rng.choice(["PL", "Plano", "0.00"]) if not comma else rng.choice(["PL", "0,00"])
    s = f"{v:+.2f}"
    return s.replace(".", ",") if comma else s


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def draw_table(d, x0, y0, headers, rows, f, col_w, row_h, grid):
    for j, h in enumerate(headers):
        d.text((x0 + j * col_w + 12, y0 + 12), h, fill="black", font=f)
    for i, row in enumerate(rows, start=1):
        for j, cell in enumerate(row):
            d.text((x0 + j * col_w + 12, y0 + i * row_h + 12), cell, fill="black", font=f)
    if grid:
        n_r, n_c = len(rows) + 1, len(headers)
        for i in range(n_r + 1):
            d.line([(x0, y0 + i * row_h), (x0 + n_c * col_w, y0 + i * row_h)], fill="black", width=2)
        for j in range(n_c + 1):
            d.line([(x0 + j * col_w, y0), (x0 + j * col_w, y0 + n_r * row_h)], fill="black", width=2)
    return y0 + (len(rows) + 1) * row_h


def render(truth: dict, template: str, rng: random.Random) -> Image.Image:
    W, H = 1100, 760
    paper = rng.choice([(255, 255, 255), (250, 248, 240), (245, 245, 250)])
    img = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(img)
    fpath = rng.choice(FONTS)
    f_title, f = font(fpath, 40), font(fpath, 32)
    comma = rng.random() < 0.35
    empty = rng.choice(["", "-"])
    R, L = truth["right"], truth["left"]

    d.text((60, 40), rng.choice(OPTIK), fill="black", font=f_title)
    d.text((60, 100), f"Resep Kacamata   Nama: {rng.choice(NAMA)}", fill=(40, 40, 40), font=f)
    y = 180

    def eye_cells(e):
        return [fmt_d(e["sph"], rng, comma, empty), fmt_d(e["cyl"], rng, comma, empty),
                str(e["axis"]) if e["axis"] is not None else empty, fmt_d(e["add"], rng, comma, empty)]

    if template == "grid":
        y = draw_table(d, 60, y, ["", "SPH", "CYL", "AXIS", "ADD"],
                       [["R"] + eye_cells(R), ["L"] + eye_cells(L)], f, 190, 70, True)
        d.text((60, y + 40), f"PD : {truth['pd']:g} mm", fill="black", font=f)
    elif template == "odos":
        pr, pl = truth["pd_right"], truth["pd_left"]
        y = draw_table(d, 60, y, ["", "SPH", "CYL", "AX", "ADD", "PD"],
                       [["OD"] + eye_cells(R) + [f"{pr:g}"], ["OS"] + eye_cells(L) + [f"{pl:g}"]],
                       f, 165, 70, rng.random() < 0.6)
    elif template == "indo":
        f2 = font(fpath, 28)
        y = draw_table(d, 40, y, ["", "Sferis", "Silinder", "Aksis", "Adisi"],
                       [["Kanan"] + eye_cells(R), ["Kiri"] + eye_cells(L)], f2, 200, 70, rng.random() < 0.7)
        d.text((60, y + 40), f"Jarak Pupil : {truth['pd']:g} mm", fill="black", font=f)
    else:  # ringkas
        def line(lbl, e):
            s = f"{lbl} : {fmt_d(e['sph'], rng, comma, 'PL')}"
            if e["cyl"] is not None:
                s += f" / {fmt_d(e['cyl'], rng, comma, '')} x {e['axis']}"
            return s
        lbl_r, lbl_l = rng.choice([("R", "L"), ("OD", "OS")])
        d.text((60, y), line(lbl_r, R), fill="black", font=f)
        d.text((60, y + 70), line(lbl_l, L), fill="black", font=f)
        y += 140
        if R["add"] is not None:
            d.text((60, y), f"ADD : {fmt_d(R['add'], rng, comma, '')}", fill="black", font=f)
            y += 70
        d.text((60, y), f"PD : {truth['pd']:g}", fill="black", font=f)

    d.text((W - 380, H - 90), "Optometris: ____________", fill=(60, 60, 60), font=font(fpath, 26))
    return img


def photo_effects(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=(90, 80, 70))
    w, h = img.size
    shade = Image.linear_gradient("L").rotate(rng.choice([0, 90, 180, 270])).resize((w, h), Image.BILINEAR)
    k = rng.uniform(0.25, 0.45)
    shade = shade.point(lambda p: int(p * k))
    img = Image.composite(Image.new("RGB", (w, h), (0, 0, 0)), img, shade)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.6)))
    scale = rng.uniform(0.6, 0.9)
    return img.resize((int(w * scale), int(h * scale)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="samples/prescriptions")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    templates = ["grid", "odos", "indo", "ringkas"]
    labels = {}
    for i in range(a.n):
        template = templates[i % 4]
        cond = "foto" if (i // 4) % 2 else "scan"
        add = rng.choice([x / 4 for x in range(3, 13)]) if rng.random() < 0.3 else None
        truth = {"right": rand_eye(rng, add), "left": rand_eye(rng, add)}
        if template == "odos":
            truth["pd_right"] = rng.choice([x / 2 for x in range(56, 73)])
            truth["pd_left"] = rng.choice([x / 2 for x in range(56, 73)])
            truth["pd"] = truth["pd_right"] + truth["pd_left"]
        else:
            truth["pd"] = float(rng.randint(56, 72))
            truth["pd_right"] = truth["pd_left"] = None
        img = render(truth, template, rng)
        if cond == "foto":
            img = photo_effects(img, rng)
        name = f"rx_{i:03d}_{template}_{cond}.jpg"
        img.save(out / name, "JPEG", quality=rng.randint(55, 85) if cond == "foto" else 92)
        labels[name] = {"template": template, "condition": cond, **truth}
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"{a.n} gambar + labels.json -> {out}")


if __name__ == "__main__":
    main()
