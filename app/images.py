"""Validasi & pembukaan gambar unggahan (dipakai Face Match, OCR resep, dan aset try-on)."""

import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import get_settings
from .errors import FileTooLargeError, InvalidImageError, UnsupportedMediaError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def load_image(data: bytes, mode: str = "RGB") -> Image.Image:
    """Bytes -> PIL.Image dengan rotasi EXIF diterapkan.

    Melempar error yang jelas (bukan crash) untuk file kosong, terlalu besar,
    bukan gambar, format tidak didukung, rusak, atau resolusi terlalu kecil.
    """
    s = get_settings()
    if not data:
        raise InvalidImageError("File kosong. Unggah foto JPG, PNG, atau WEBP.")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise FileTooLargeError(
            f"Ukuran file melebihi batas {s.max_upload_mb:g} MB.",
            {"max_mb": s.max_upload_mb, "size_mb": round(len(data) / 1024 / 1024, 2)},
        )

    Image.MAX_IMAGE_PIXELS = s.max_image_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            fmt = img.format
            if fmt not in ALLOWED_FORMATS:
                raise UnsupportedMediaError(
                    f"Format {fmt or 'tidak dikenal'} tidak didukung. Gunakan JPG, PNG, atau WEBP.",
                    {"allowed": sorted(ALLOWED_FORMATS)},
                )
            img.load()  # memaksa decode penuh -> file terpotong/rusak ketahuan di sini
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise FileTooLargeError("Resolusi gambar terlalu besar.", {"max_pixels": s.max_image_pixels})
    except UnidentifiedImageError:
        raise InvalidImageError("File bukan gambar yang valid atau rusak.")
    except (OSError, SyntaxError, ValueError) as ex:
        raise InvalidImageError("Gambar rusak atau tidak lengkap.", {"reason": str(ex)})

    img = ImageOps.exif_transpose(img).convert(mode)
    if min(img.size) < s.min_image_side:
        raise InvalidImageError(
            f"Resolusi terlalu kecil ({img.width}x{img.height}). Minimal sisi terpendek {s.min_image_side} piksel.",
            {"width": img.width, "height": img.height},
        )
    return img
