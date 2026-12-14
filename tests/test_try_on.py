import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from app.errors import InvalidImageError
from app.try_on.cutout import make_asset


def photo(bg=(225, 222, 215), tilt=0.0, shadow=False, one_lens=False, lens=None, size=(1200, 800), dx=0):
    """Foto tiruan: frame hitam dua lensa dengan gagang terlihat di balik lensa."""
    layer = Image.new("RGBA", size)
    d = ImageDraw.Draw(layer)
    cx, cy = size[0] // 2 + dx, size[1] // 2
    ink = (25, 25, 30, 255)
    for side in (-1, 1)[: 1 if one_lens else 2]:
        c = cx + side * 190
        d.ellipse((c - 150, cy - 110, c + 150, cy + 110), fill=lens, outline=ink, width=18)
        if lens is None:
            d.line((c + side * 140, cy - 20, c + side * 60, cy + 60), fill=ink, width=6)
    d.line((cx - 50, cy - 20, cx + 50, cy - 20), fill=ink, width=18)
    layer = layer.rotate(tilt, Image.BICUBIC)
    img = Image.new("RGB", size, bg)
    if shadow:
        dark = layer.getchannel("A").filter(ImageFilter.GaussianBlur(14)).point(lambda a: a // 4)
        img.paste((0, 0, 0), (10, 16), dark)
    img.paste(layer, (0, 0), layer)
    noise = np.random.default_rng(0).normal(0, 3, (size[1], size[0], 3))
    return Image.fromarray(np.clip(np.asarray(img) + noise, 0, 255).astype(np.uint8))


def alpha(img):
    return np.asarray(Image.open(io.BytesIO(make_asset(img))))[..., 3]


@pytest.mark.parametrize("kwargs", [{}, {"tilt": 5}, {"shadow": True}, {"bg": (90, 120, 170)}])
def test_background_lens_and_temple_are_removed(kwargs):
    a = alpha(photo(**kwargs))
    h, w = a.shape
    assert 2.8 < w / h < 3.4  # lurus dan terpotong pas, tanpa bayangan
    for x in (0.22, 0.78):
        assert a[int(0.25 * h) : int(0.75 * h), int((x - 0.1) * w) : int((x + 0.1) * w)].max() == 0
    assert a[int(0.42 * h), w // 2] > 200  # jembatan tetap ada
    assert a[:5, :5].max() == 0


def test_dark_lens_is_kept():
    a = alpha(photo(lens=(60, 50, 40, 255)))
    assert a[a.shape[0] // 2, int(0.22 * a.shape[1])] > 200


def test_transparent_png_keeps_its_own_alpha():
    img = photo().convert("RGBA")
    img.putalpha(Image.fromarray((np.asarray(img.convert("L")) < 120).astype(np.uint8) * 255))
    assert alpha(img).max() == 255


@pytest.mark.parametrize(
    "img, reason",
    [
        (Image.new("RGB", (800, 600), "white"), "frame_not_found"),
        (Image.effect_noise((800, 600), 120).convert("RGB"), "background_not_plain"),
        (photo(one_lens=True), "not_front_view"),
        (photo(dx=270), "frame_cropped"),
    ],
)
def test_bad_photo_is_rejected_with_reason(img, reason):
    with pytest.raises(InvalidImageError) as e:
        make_asset(img)
    assert e.value.details["reason"] == reason


def test_endpoint(client):
    buf = io.BytesIO()
    photo().save(buf, "JPEG")
    r = client.post("/v1/try-on/asset", files={"image": ("frame.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r.content)).mode == "RGBA"

    r = client.post("/v1/try-on/asset", files={"image": ("x.jpg", b"bukan gambar", "image/jpeg")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_image"
