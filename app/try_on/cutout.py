"""Foto frame tampak depan -> PNG transparan untuk Virtual Try-On.

Latar dikenali dari tepi foto (bukan model segmentasi), karena model umum ikut menganggap lensa
bening sebagai bagian benda sehingga mata pembeli tertutup. Syaratnya: latar polos dan frame tidak
menyentuh tepi foto.
"""

import io

import cv2
import numpy as np
from PIL import Image

from ..errors import InvalidImageError

MAX_SIDE = 1600  # ukuran kerja
OUT_WIDTH = 1000  # lebar maksimal hasil
MAX_BACKGROUND_NOISE = 14.0  # jarak warna Lab; di atas ini latar dianggap ramai
MIN_SYMMETRY = 0.8
MIN_ASPECT, MAX_ASPECT = 1.7, 5.0


def _fail(reason: str, message: str, **details):
    raise InvalidImageError(message, {"reason": reason, **details})


def _background(lab: np.ndarray) -> tuple[np.ndarray, float]:
    """Warna latar tiap piksel (permukaan halus, jadi cahaya tidak rata tetap terbaca) dan tingkat derau."""
    h, w = lab.shape[:2]
    y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j].astype(np.float32)
    basis = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], axis=-1)
    band = max(4, min(h, w) // 40)
    edge = np.ones((h, w), bool)
    edge[band:-band, band:-band] = False
    a, b = basis[edge], lab[edge]
    keep = np.ones(len(a), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(a[keep], b[keep], rcond=None)[0]
        dist = np.linalg.norm(b - a @ coef, axis=1)
        keep = dist <= max(2.0, 2.5 * float(np.median(dist)))
    return (basis @ coef).astype(np.float32), float(np.percentile(dist, 95))


def _with_shadow(lab: np.ndarray, bg: np.ndarray, low: float) -> np.ndarray:
    """Latar ditambah bayangan lembut, supaya bayangan tidak ikut terpotong bersama frame.

    Bayangan menggelap pelan-pelan dari latar tanpa berubah warna, sedangkan frame punya tepi tegas.
    """
    soft = cv2.GaussianBlur(lab, (0, 0), 2)
    diff = soft - bg
    slope = np.hypot(cv2.Sobel(soft[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(soft[..., 0], cv2.CV_32F, 0, 1)) / 8
    plain = np.linalg.norm(diff, axis=2) < low
    shade = (diff[..., 0] < 0) & (soft[..., 0] > 0.45 * bg[..., 0]) & (np.hypot(diff[..., 1], diff[..., 2]) < 7)
    area = ((slope < 1.6) & (plain | shade)).astype(np.uint8)
    area = cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # rim tipis bukan bayangan
    n, labels = cv2.connectedComponents(area, connectivity=4)
    total = np.bincount(labels.ravel(), minlength=n)
    touched = np.bincount(labels[plain], minlength=n) > 0.2 * total  # harus bersambung dengan latar
    touched[0] = False
    weight = touched[labels].astype(np.float32)
    near = cv2.GaussianBlur(weight, (0, 0), 6)
    local = cv2.GaussianBlur(lab * weight[..., None], (0, 0), 6) / np.maximum(near, 1e-3)[..., None]
    trust = np.clip(near * 20, 0, 1)[..., None]
    return local * trust + bg * (1 - trust)


def _alpha_from_background(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    bg, noise = _background(lab)
    if noise > MAX_BACKGROUND_NOISE:
        _fail("background_not_plain", "Latar foto kurang polos. Foto ulang di atas latar polos, misalnya kertas putih.")
    low = max(4.0, noise * 1.3)
    bg = _with_shadow(lab, bg, low)
    dist = np.linalg.norm(lab - bg, axis=2)
    alpha = np.clip((dist - low) / 16, 0, 1)
    bg_rgb = np.clip(cv2.cvtColor(bg, cv2.COLOR_LAB2RGB), 0, 1) * 255
    return alpha, bg_rgb


def _keep_frame(alpha: np.ndarray) -> np.ndarray:
    """Buang noda dan bayangan yang terpisah dari frame."""
    solid = (alpha > 0.35).astype(np.uint8)
    joined = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    if n < 2:
        _fail("frame_not_found", "Frame tidak terlihat di foto. Pakai latar yang warnanya berbeda dari frame.")
    area = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(area.argmax())
    keep = np.isin(labels, [i for i in range(1, n) if i == main or stats[i, cv2.CC_STAT_AREA] > 0.15 * area.max()])
    return alpha * cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8))


def _clear_lenses(alpha: np.ndarray) -> np.ndarray:
    """Kosongkan bagian dalam lensa bening, termasuk gagang yang terlihat di baliknya."""
    h, w = alpha.shape
    rim = cv2.morphologyEx((alpha > 0.25).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(1 - np.pad(rim, 1), connectivity=4)
    labels = labels[1:-1, 1:-1]
    outside = labels[0, 0] if rim[0, 0] == 0 else -1
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) | {outside}
    out = alpha.copy()
    for left in (True, False):
        holes = [
            i for i in range(1, n)
            if i not in border and stats[i, cv2.CC_STAT_AREA] > 0.004 * h * w
            and (centers[i][0] < 0.42 * w if left else centers[i][0] > 0.58 * w)
        ]
        if not holes:
            continue
        mask = np.isin(labels, holes).astype(np.uint8)
        points = cv2.findNonZero(mask)
        hull = cv2.fillConvexPoly(np.zeros_like(mask), cv2.convexHull(points), 1)
        lens = hull if hull.sum() < 1.35 * mask.sum() else mask
        out[lens > 0] = 0
    return out


def _level(rgba: np.ndarray) -> np.ndarray:
    """Luruskan frame yang sedikit miring, lalu potong pas di tepinya."""
    solid = (rgba[..., 3] > 90).astype(np.uint8)
    m = cv2.moments(solid, binaryImage=True)
    angle = float(np.degrees(0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])))
    if 0.4 < abs(angle) < 20:
        h, w = solid.shape
        pad = int(0.2 * w)
        rgba = cv2.copyMakeBorder(rgba, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        center = (m["m10"] / m["m00"] + pad, m["m01"] / m["m00"] + pad)
        turn = cv2.getRotationMatrix2D(center, angle, 1)
        premult = rgba.astype(np.float32)
        premult[..., :3] *= premult[..., 3:] / 255
        premult = cv2.warpAffine(premult, turn, (w + 2 * pad, h + 2 * pad), flags=cv2.INTER_LINEAR)
        premult[..., :3] *= 255 / np.maximum(premult[..., 3:], 1)
        rgba = np.clip(premult, 0, 255).astype(np.uint8)
    x, y, w, h = cv2.boundingRect((rgba[..., 3] > 40).astype(np.uint8))
    return rgba[y : y + h, x : x + w]


def _symmetry(alpha: np.ndarray) -> float:
    """Bagian frame yang cocok dengan bayangan cerminnya. Foto dari samping nilainya rendah."""
    h, w = alpha.shape
    size = (400, max(1, round(400 * h / w)))
    mask = (cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > 60).astype(np.uint8)
    near = cv2.dilate(mask[:, ::-1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    return float((mask & near).sum() / max(1, mask.sum()))


def make_asset(img: Image.Image) -> bytes:
    img = img.convert("RGBA")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    data = np.asarray(img)
    rgb = data[..., :3].astype(np.float32)
    given = data[..., 3].astype(np.float32) / 255
    if (given < 0.05).mean() > 0.1:  # latar sudah transparan dari sananya
        alpha, color = given, rgb
    else:
        alpha, bg = _alpha_from_background(data[..., :3])
        mix = alpha[..., None]
        color = np.clip((rgb - bg * (1 - mix)) / np.maximum(mix, 0.25), 0, 255)  # hilangkan sisa warna latar
    alpha = _keep_frame(alpha)

    x, y, w, h = cv2.boundingRect((alpha > 0.35).astype(np.uint8))
    if w < 200:
        _fail("frame_too_small", "Frame terlalu kecil di foto. Foto lebih dekat.", width=w)
    if x <= 1 or y <= 1 or x + w >= alpha.shape[1] - 1 or y + h >= alpha.shape[0] - 1:
        _fail("frame_cropped", "Frame terpotong di tepi foto. Sisakan ruang kosong di sekeliling frame.")
    box = np.s_[y - 1 : y + h + 1, x - 1 : x + w + 1]
    alpha = _clear_lenses(alpha[box])
    rgba = _level(np.dstack([color[box], alpha * 255]).astype(np.uint8))

    h, w = rgba.shape[:2]
    if not MIN_ASPECT <= w / h <= MAX_ASPECT or _symmetry(rgba[..., 3]) < MIN_SYMMETRY:
        _fail(
            "not_front_view",
            "Frame belum terbaca utuh. Foto tepat dari depan, di atas latar polos yang warnanya berbeda dari frame.",
        )
    out = Image.fromarray(rgba, "RGBA")
    out.thumbnail((OUT_WIDTH, OUT_WIDTH), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "PNG", optimize=True)
    return buf.getvalue()
