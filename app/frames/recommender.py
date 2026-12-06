"""Rekomendasi gaya frame dari bentuk wajah.

Skor gaya = sum_bentuk( peluang(bentuk) x skor_aturan(bentuk, gaya) )

Dengan begitu hasil `top2` dari model (mis. Heart 0.84 / Oval 0.06) ikut dipertimbangkan:
gaya yang cocok untuk kedua kemungkinan naik ke atas. Jika pembeli memilih bentuk wajahnya
sendiri (rekomendasi tim DS), peluang bentuk itu = 1.
"""

import json
from pathlib import Path

from .. import gemini
from ..errors import AppError, InvalidRequestError

SHAPES = ["Heart", "Oblong", "Oval", "Round", "Square"]

EXPLAIN_SYSTEM = (
    "Kamu adalah pramuniaga ramah di toko kacamata UMKM di Indonesia. "
    "Tulis penjelasan singkat (maksimal 3 kalimat), bahasa Indonesia santai tapi sopan, sapa dengan 'Kak'. "
    "Jelaskan kenapa gaya frame yang disebutkan cocok untuk bentuk wajah pembeli. "
    "Hanya gunakan fakta yang diberikan. Jangan menyebut merek, harga, atau klaim kesehatan mata. "
    "Ingatkan bahwa ini saran dan pembeli tetap bebas memilih."
)


class FrameRecommender:
    def __init__(self, rules_path: Path, catalog_path: Path | None = None):
        self.rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))
        self.style_names: dict[str, str] = self.rules["styles"]
        self.catalog: list[dict] = []
        if catalog_path and Path(catalog_path).exists():
            self.catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))["products"]
        self._validate()

    def _validate(self) -> None:
        missing = set(SHAPES) - set(self.rules["shapes"])
        if missing:
            raise ValueError(f"frame_rules.json belum punya aturan untuk: {sorted(missing)}")
        for shape, r in self.rules["shapes"].items():
            unknown = set(r["scores"]) - set(self.style_names)
            if unknown:
                raise ValueError(f"Gaya tidak dikenal di aturan {shape}: {sorted(unknown)}")

    @staticmethod
    def _normalize_probs(shape: str | None, probabilities: dict[str, float] | None) -> dict[str, float]:
        if shape:
            if shape not in SHAPES:
                raise InvalidRequestError(f"Bentuk wajah '{shape}' tidak dikenal.", {"allowed": SHAPES})
            return {shape: 1.0}
        if probabilities:
            unknown = set(probabilities) - set(SHAPES)
            if unknown:
                raise InvalidRequestError(f"Bentuk wajah tidak dikenal: {sorted(unknown)}", {"allowed": SHAPES})
            total = sum(max(0.0, p) for p in probabilities.values())
            if total <= 0:
                raise InvalidRequestError("Nilai probabilities harus berisi angka positif.")
            return {k: max(0.0, v) / total for k, v in probabilities.items()}
        raise InvalidRequestError("Isi salah satu: `shape` (pilihan pembeli) atau `probabilities` (hasil model).")

    def recommend(
        self,
        shape: str | None = None,
        probabilities: dict[str, float] | None = None,
        top_k_styles: int = 3,
        max_products: int = 6,
        explain: bool = False,
    ) -> dict:
        probs = self._normalize_probs(shape, probabilities)
        main_shape = max(probs, key=probs.get)

        style_scores = {
            style: sum(p * self.rules["shapes"][s]["scores"].get(style, 0) for s, p in probs.items())
            for style in self.style_names
        }
        ranked = sorted(style_scores.items(), key=lambda kv: kv[1], reverse=True)
        recommended = [(st, sc) for st, sc in ranked if sc > 0][:top_k_styles]
        avoid = [st for st, sc in self.rules["shapes"][main_shape]["scores"].items() if sc < 0]

        rec_set = {st: sc for st, sc in recommended}
        products = sorted(
            (p for p in self.catalog if p["style"] in rec_set),
            key=lambda p: (-rec_set[p["style"]], p["price"]),
        )[:max_products]

        result = {
            "based_on": {"shape": main_shape, "probabilities": {k: round(v, 3) for k, v in probs.items()}},
            "recommended_styles": [
                {"style": st, "name": self.style_names[st], "score": round(sc, 3)} for st, sc in recommended
            ],
            "avoid_styles": [{"style": st, "name": self.style_names[st]} for st in avoid],
            "products": products,
            "reason": self.rules["shapes"][main_shape]["reason"],
            "explanation": None,
            "explanation_source": None,
            "rules_version": self.rules["version"],
        }
        if explain:
            result["explanation"], result["explanation_source"] = self._explain(main_shape, result)
        return result

    def _explain(self, shape: str, result: dict) -> tuple[str, str]:
        """Fitur generatif: Gemini menulis penjelasan dengan gaya bahasa toko.
        Jika Gemini tidak tersedia / kuota habis, pakai template supaya fitur tetap jalan."""
        styles = ", ".join(s["name"] for s in result["recommended_styles"]) or "-"
        avoid = ", ".join(s["name"] for s in result["avoid_styles"]) or "-"
        fallback = (
            f"Untuk wajah {shape}, Kak bisa coba frame {styles}. {result['reason']} "
            "Ini hanya saran ya Kak, silakan pilih yang paling nyaman."
        )
        if not gemini.is_configured():
            return fallback, "template"
        prompt = (
            f"Bentuk wajah: {shape}\nGaya frame yang disarankan: {styles}\n"
            f"Sebaiknya dihindari: {avoid}\nAlasan umum: {result['reason']}"
        )
        try:
            return gemini.generate([prompt], system=EXPLAIN_SYSTEM, temperature=0.6), "gemini"
        except AppError:
            return fallback, "template"
