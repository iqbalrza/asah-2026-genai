"""Pemahaman pertanyaan sehari-hari: imbuhan, sinonim, salah ketik ringan, harga, dan bentuk wajah."""

import re
from difflib import get_close_matches

# Kata yang tidak menentukan isi pertanyaan.
STOPWORDS = set(
    "ada adakah yang yg di ke dari dan atau dong deh sih ya kak kakak min gan bang mas mbak mau ingin pengen cari nyari "
    "tolong dengan untuk buat itu ini nih kah apakah kalau kalo jika sama juga lagi aku gue kami kita punya".split()
)
SYNONYMS = {
    "muka": "wajah", "mukanya": "wajah", "warnanya": "warna", "gagang": "tangkai", "aja": "saja", "doang": "saja", "cuma": "saja",
    "duit": "harga", "price": "harga", "gimana": "cara", "bagaimana": "cara", "gmn": "cara", "brp": "berapa",
    "pembayaran": "bayar", "membayar": "bayar", "dibayar": "bayar", "pengiriman": "kirim", "dikirim": "kirim",
    "mengirim": "kirim", "kirimin": "kirim", "ongkos": "ongkir", "pesanan": "pesan", "memesan": "pesan", "orderan": "pesan",
    "order": "pesan", "orderanku": "pesan", "paketku": "pesan", "pemesanan": "pesan", "pembatalan": "batal",
    "membatalkan": "batal", "dibatalkan": "batal", "batalin": "batal", "batalkan": "batal", "pengembalian": "kembali",
    "kembaliin": "kembali", "dikembalikan": "kembali", "mengembalikan": "kembali", "balikin": "kembali",
    "penukaran": "tukar", "ditukar": "tukar", "tuker": "tukar", "menukar": "tukar", "pembelian": "beli", "membeli": "beli",
    "dibeli": "beli", "warranty": "garansi", "password": "password", "sandi": "password", "dimana": "mana", "lokasinya": "lokasi",
    "nyampe": "sampai", "sampe": "sampai", "nyampai": "sampai", "rekomendasiin": "rekomendasi", "saran": "rekomendasi",
    "rekomen": "rekomendasi", "sarankan": "rekomendasi", "menyarankan": "rekomendasi", "cocoknya": "cocok", "pas": "cocok",
    "mencoba": "coba", "dicoba": "coba", "cobain": "coba", "nyobain": "coba", "disimpan": "simpan", "menyimpan": "simpan",
    "optiknya": "toko", "optik": "toko", "gerai": "toko", "tokonya": "toko", "berlokasi": "lokasi", "silindris": "silinder",
    "black": "hitam", "gold": "emas", "golden": "emas", "silver": "perak", "brown": "cokelat", "coklat": "cokelat",
    "white": "putih", "clear": "bening", "transparan": "bening", "blue": "biru", "red": "merah", "pink": "pink",
    "acetate": "asetat", "titan": "titanium", "besi": "metal", "logam": "metal", "plastik": "asetat",
    "bahannya": "bahan", "material": "bahan", "round": "bulat", "bundar": "bulat", "bunder": "bulat", "square": "kotak",
    "light": "ringan", "enteng": "ringan", "sunglass": "sunglasses", "progressive": "progresif", "murahan": "murah", "termurah": "murah", "terjangkau": "murah",
    "termahal": "mahal", "stock": "stok", "ready": "stok", "tersedia": "stok", "radiation": "radiasi",
}
SUFFIXES = ("nya", "kah", "lah", "pun")
PHRASES = {
    "cat eye": "cateye", "cat-eye": "cateye", "mata kucing": "cateye", "blue light": "bluelight", "bluelight": "bluelight",
    "blue ray": "bluelight", "blueray": "bluelight", "anti radiasi": "bluelight", "antiradiasi": "bluelight",
    "kacamata hitam": "sunglasses", "sun glasses": "sunglasses", "kaca mata": "kacamata", "persegi panjang": "rectangle",
    "kacamata baca": "kacamatabaca", "ganti warna": "photochromic", "berubah gelap": "photochromic",
    "fotokromik": "photochromic", "photocromic": "photochromic", "fotocromic": "photochromic", "tanpa bingkai": "rimless",
    "bingkai": "frame", "kata sandi": "password", "biaya kirim": "ongkir", "ongkos kirim": "ongkir",
    "apa saja": "apasaja", "apa aja": "apasaja", "terima kasih": "terimakasih", "single vision": "singlevision", "di mana": "dimana",
}
FACE_SHAPES = {
    "bulat": "Round", "oval": "Oval", "kotak": "Square", "persegi": "Square", "segi": "Square", "tegas": "Square",
    "hati": "Heart", "lonjong": "Oblong", "panjang": "Oblong", "rectangle": "Oblong",
}
_PHRASE = re.compile(r"\b(" + "|".join(re.escape(p) for p in sorted(PHRASES, key=len, reverse=True)) + r")\b")
_AMOUNT = r"(?:rp\.?\s*)?(\d{1,3}(?:\.\d{3})+|\d+(?:[.,]\d+)?)\s*(ribuan|ribu|rebu|rb|k|jutaan|juta|jt)?\b"
_RANGE = re.compile(r"(?:antara\s+)?" + _AMOUNT + r"\s*(?:-|sampai|sampe|hingga|s/d|dan)\s*" + _AMOUNT)
_UP_TO = re.compile(
    r"(?:di\s*bawah|dibawah|kurang dari|maksimal|maks|max|budget|bujet|anggaran|paling mahal|gak lebih dari|tidak lebih dari)"
    r"\D{0,15}?" + _AMOUNT
)
_FROM = re.compile(r"(?:di\s*atas|diatas|lebih dari|minimal|mulai dari)\D{0,15}?" + _AMOUNT)
_AROUND = re.compile(r"(?:harga|sekitar|kisaran|seharga)\D{0,12}?" + _AMOUNT)


def _stem(word: str) -> str:
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    """Kata dasar berurutan. Dipakai untuk pertanyaan dan sumber, jadi keduanya selalu sebanding."""
    text = _PHRASE.sub(lambda m: PHRASES[m.group(1)], text.casefold())
    text = _PHRASE.sub(lambda m: PHRASES[m.group(1)], text)
    result = []
    for word in re.findall(r"[^\W_]+", text):
        word = SYNONYMS.get(word) or SYNONYMS.get(_stem(word)) or _stem(word)
        result.append(word)
    return result


def correct(words: list[str], vocabulary: set[str]) -> list[str]:
    """Betulkan salah ketik ringan pada kata panjang, misalnya "titaniun" menjadi "titanium"."""
    known = [word for word in vocabulary if len(word) >= 5]
    fixed = []
    for word in words:
        if len(word) >= 5 and word not in vocabulary and word not in STOPWORDS and not word.isdigit():
            close = get_close_matches(word, known, n=1, cutoff=0.84)
            word = close[0] if close else word
        fixed.append(word)
    return fixed


def _rupiah(number: str, unit: str | None) -> int:
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", number):
        value = float(number.replace(".", ""))
    else:
        value = float(number.replace(",", "."))
    if unit and unit.startswith(("rib", "reb", "rb", "k")):
        value *= 1_000
    elif unit:
        value *= 1_000_000
    elif value < 1_000:
        value *= 1_000  # "di bawah 200" berarti 200 ribu
    return round(value)


def price_range(text: str) -> tuple[int, int] | None:
    """Batas harga (minimum, maksimum) yang disebut pembeli."""
    text = text.casefold()
    if m := _RANGE.search(text):
        unit = m[2] or m[4]
        if unit or "." in m[1]:
            low, high = sorted((_rupiah(m[1], unit), _rupiah(m[3], m[4] or unit)))
            return low, high
    if m := _UP_TO.search(text):
        return 0, _rupiah(m[1], m[2])
    if m := _FROM.search(text):
        return _rupiah(m[1], m[2]), 10**12
    if (m := _AROUND.search(text)) and (m[2] or "." in m[1]):
        value = _rupiah(m[1], m[2])
        return round(value * 0.8), round(value * 1.25)
    return None


def face_shape(words: list[str]) -> str | None:
    if "wajah" not in words and "kepala" not in words:
        return None
    start = words.index("wajah") if "wajah" in words else words.index("kepala")
    return next((FACE_SHAPES[w] for w in words[start + 1 : start + 5] if w in FACE_SHAPES), None)
