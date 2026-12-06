"""Eksperimen penyetelan (hyperparameter tuning) engine OCR lokal.

    python scripts/tune_local_ocr.py

Membandingkan beberapa konfigurasi RapidOCR pada dataset uji yang sama dan menyimpan
tabelnya ke reports/local_ocr_tuning.md. Konfigurasi terpilih dipasang di
app/prescription/engines.py (LOCAL_OCR_PARAMS).

Catatan jujur: dataset uji masih sintetis, jadi penyetelan ini berisiko "pas" untuk
data sintetis saja. Ulangi setelah ada foto resep asli.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.prescription import engines  # noqa: E402
from scripts.evaluate_ocr import evaluate  # noqa: E402

CONFIGS = {
    "default (text_score 0.5)": {},
    "text_score 0.3": {"text_score": 0.3},
    "text_score 0.3 + box_thresh 0.4": {"text_score": 0.3, "box_thresh": 0.4},
    "text_score 0.3 + limit_side_len 960": {"text_score": 0.3, "limit_side_len": 960},
}


def main():
    from rapidocr_onnxruntime import RapidOCR

    rows = []
    for name, params in CONFIGS.items():
        engines._rapid = RapidOCR(**params)
        s = evaluate("local", ROOT / "samples/prescriptions", None)["overall"]
        rows.append((name, s))
        print(name, s)
    md = ("## Penyetelan engine OCR lokal (RapidOCR)\n\n"
          "| Konfigurasi | Field acc (%) | Exact match (%) | Silent error (%) | Ditandai review (%) | Latensi (ms) |\n"
          "|---|---|---|---|---|---|\n")
    md += "".join(f"| {n} | {s['field_acc']} | {s['exact_match']} | {s['silent_error']} | {s['flagged']} | {s['latency_ms']} |\n"
                  for n, s in rows)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/local_ocr_tuning.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
