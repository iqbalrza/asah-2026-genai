"""Rekomendasi gaya frame dari bentuk wajah.

Skor gaya = sum_bentuk( peluang(bentuk) x skor_aturan(bentuk, gaya) )

Dengan begitu hasil `top2` dari model (mis. Heart 0.84 / Oval 0.06) ikut dipertimbangkan:
gaya yang cocok untuk kedua kemungkinan naik ke atas. Jika pembeli memilih bentuk wajahnya
sendiri (rekomendasi tim DS), peluang bentuk itu = 1.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .. import groq
from ..errors import AppError, InvalidRequestError
from ..schemas import EyeShape, FitProfile, NoseBridge, NoseShape

SHAPES = ["Heart", "Oblong", "Oval", "Round", "Square"]
FIT_LABELS = {
    "nose_shape": "bentuk hidung",
    "eye_shape": "bentuk mata",
    "nose_bridge": "profil pangkal hidung",
}


class FitTags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nose_shape: list[NoseShape] = Field(default_factory=list)
    eye_shape: list[EyeShape] = Field(default_factory=list)
    nose_bridge: list[NoseBridge] = Field(default_factory=list)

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
        self.catalog_is_demo = False
        if catalog_path and Path(catalog_path).exists():
            catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
            self.catalog = catalog["products"]
            self.catalog_is_demo = catalog.get("is_demo", False)
        self._validate()

    def _validate(self) -> None:
        missing = set(SHAPES) - set(self.rules["shapes"])
        if missing:
            raise ValueError(f"frame_rules.json belum punya aturan untuk: {sorted(missing)}")
        for shape, r in self.rules["shapes"].items():
            unknown = set(r["scores"]) - set(self.style_names)
            if unknown:
                raise ValueError(f"Gaya tidak dikenal di aturan {shape}: {sorted(unknown)}")
        for product in self.catalog:
            if "fit_tags" in product:
                FitTags.model_validate(product["fit_tags"])

    def _rank_products(self, style_scores: dict[str, float], profile: dict[str, str]) -> list[dict]:
        ranked = []
        for product in self.catalog:
            style_score = style_scores.get(product["style"], 0)
            if style_score <= 0:
                continue
            tags = product.get("fit_tags", {})
            matched = [field for field, value in profile.items() if value in tags.get(field, [])]
            different = [field for field in profile if tags.get(field) and field not in matched]
            rank = (len(different), -len(matched), -style_score, product["price"])
            ranked.append((rank, {**product, "fit_match": {"matched": matched, "different": different}}))
        return [product for _, product in sorted(ranked, key=lambda item: item[0])]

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
        fit_profile: FitProfile | None = None,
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
        profile = fit_profile.model_dump(exclude_none=True) if fit_profile else {}
        if profile:
            products = self._rank_products(style_scores, profile)[:max_products]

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
        if profile:
            result["based_on"]["fit_profile"] = profile
        if explain:
            result["explanation"], result["explanation_source"] = self._explain(main_shape, result)
        return result

    def _explain(self, shape: str, result: dict) -> tuple[str, str]:
        """Fitur generatif: Groq menulis penjelasan dengan gaya bahasa toko.
        Jika Groq tidak tersedia / kuota habis, pakai template supaya fitur tetap jalan."""
        styles = ", ".join(s["name"] for s in result["recommended_styles"]) or "-"
        avoid = ", ".join(s["name"] for s in result["avoid_styles"]) or "-"
        fallback = (
            f"Untuk wajah {shape}, Kak bisa coba frame {styles}. {result['reason']} "
            "Ini hanya saran ya Kak, silakan pilih yang paling nyaman."
        )
        profile = result["based_on"].get("fit_profile", {})
        if profile:
            attributes = ", ".join(FIT_LABELS[field] for field in profile)
            fallback += f" Urutan produk juga mempertimbangkan label katalog untuk {attributes}."
        if not groq.is_configured():
            return fallback, "template"
        prompt = (
            f"Bentuk wajah: {shape}\nGaya frame yang disarankan: {styles}\n"
            f"Sebaiknya dihindari: {avoid}\nAlasan umum: {result['reason']}"
        )
        if profile:
            prompt += f"\nUrutan produk juga memakai label katalog untuk {attributes}. Ini panduan gaya dan pemilihan frame."
        try:
            return groq.generate(prompt, system=EXPLAIN_SYSTEM, temperature=0.6), "groq"
        except AppError:
            return fallback, "template"
