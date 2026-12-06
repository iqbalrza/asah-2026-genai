"""Error terstandar. Semua error API berbentuk:

    {"error": {"code": "invalid_image", "message": "...", "details": {...}}}

Daftar kode error ada di README (bagian Kontrak API).
"""


class AppError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidImageError(AppError):
    status_code = 400
    code = "invalid_image"


class UnsupportedMediaError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"


class InvalidRequestError(AppError):
    status_code = 422
    code = "invalid_request"


class AIUnavailableError(AppError):
    """Layanan AI eksternal (Gemini) tidak tersedia: API key kosong, kuota habis, atau error server."""

    status_code = 503
    code = "ai_unavailable"


class AITimeoutError(AppError):
    status_code = 504
    code = "ai_timeout"
