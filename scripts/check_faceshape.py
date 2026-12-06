"""Cek pemasangan model bentuk wajah (bagian 7 README serah terima DS).

    python scripts/check_faceshape.py

Membandingkan hasil predictor dengan samples/faces/expected.json.
Bentuk wajah harus sama dan selisih keyakinan <= 0.01.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.face_shape.predictor import FaceShapePredictor  # noqa: E402
from app.images import load_image  # noqa: E402

TOL = 0.01


def main() -> int:
    s = get_settings()
    predictor = FaceShapePredictor(s.faceshape_model_path, s.face_detector_path)
    expected = json.loads((ROOT / "samples/faces/expected.json").read_text())
    failed = 0
    for name, exp in expected.items():
        got = predictor.predict(load_image((ROOT / "samples/faces" / name).read_bytes()))
        same_shape = got["prediction"]["shape"] == exp["prediction"]["shape"]
        diff = max(abs(got["probabilities"][c] - exp["probabilities"][c]) for c in exp["probabilities"])
        ok = same_shape and diff <= TOL and got["display"] == exp["display"]
        failed += not ok
        print(f"{'OK  ' if ok else 'BEDA'} {name}: {got['prediction']} display={got['display']} "
              f"(harapan {exp['prediction']} display={exp['display']}, selisih maks {diff:.3f})")
    predictor.close()
    print("Semua cocok." if not failed else f"{failed} foto berbeda - cek versi library & resep.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
