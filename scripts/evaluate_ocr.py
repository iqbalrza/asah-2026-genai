"""Bandingkan engine OCR resep dengan metrik yang sama.

    python scripts/evaluate_ocr.py                       # engine lokal saja
    GEMINI_API_KEY=... python scripts/evaluate_ocr.py --engines local gemini

Metrik (per engine):
  field_acc       : % field benar dari 9 field (R/L x SPH,CYL,AXIS,ADD + PD)
  exact_match     : % resep yang SEMUA field-nya benar
  silent_error    : % resep yang ada field salah TAPI needs_review = false
                    (paling berbahaya: salah tanpa peringatan -> lensa salah dipesan)
  flagged         : % resep yang ditandai needs_review
  latency_ms      : rata-rata waktu per gambar
Hasil per gambar disimpan ke reports/ocr_eval_<engine>.json, ringkasan ke reports/ocr_comparison.md.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.images import load_image  # noqa: E402
from app.prescription import engines  # noqa: E402
from app.prescription.schema import PrescriptionExtract, flat_fields, validate  # noqa: E402


def same(field: str, pred, truth) -> bool:
    # cyl/add kosong dan 0 dianggap sama (sama-sama "tidak ada")
    if field.endswith((".cyl", ".add")):
        pred = pred or None
        truth = truth or None
    if pred is None or truth is None:
        return pred is None and truth is None
    return abs(float(pred) - float(truth)) < 1e-6


def evaluate(engine: str, data_dir: Path, limit: int | None) -> dict:
    labels = json.loads((data_dir / "labels.json").read_text())
    items = list(labels.items())[:limit]
    fn = engines.local_extract if engine == "local" else engines.gemini_extract
    per = []
    for name, lab in items:
        img = load_image((data_dir / name).read_bytes())
        t = time.perf_counter()
        try:
            ext = fn(img)
            err = None
        except Exception as ex:  # error dihitung sebagai semua field salah
            ext, err = PrescriptionExtract(), f"{type(ex).__name__}: {ex}"
        ms = (time.perf_counter() - t) * 1000
        rx = validate(ext, engine)
        truth = flat_fields(PrescriptionExtract(**{k: lab[k] for k in ("right", "left", "pd", "pd_right", "pd_left")}))
        pred = flat_fields(ext)
        wrong = [f for f in truth if not same(f, pred[f], truth[f])]
        per.append({"file": name, "template": lab["template"], "condition": lab["condition"],
                    "wrong_fields": wrong, "pred": pred, "truth": truth, "needs_review": rx.needs_review,
                    "warnings": rx.warnings, "latency_ms": round(ms), "error": err})
        if engine == "gemini":
            time.sleep(4)  # tetap di bawah batas request/menit tier gratis

    n = len(per)
    n_fields = n * 9

    def summarize(rows):
        k = len(rows)
        return {
            "n": k,
            "field_acc": round(100 * (1 - sum(len(r["wrong_fields"]) for r in rows) / (k * 9)), 1),
            "exact_match": round(100 * sum(not r["wrong_fields"] for r in rows) / k, 1),
            "silent_error": round(100 * sum(bool(r["wrong_fields"]) and not r["needs_review"] for r in rows) / k, 1),
            "flagged": round(100 * sum(r["needs_review"] for r in rows) / k, 1),
            "latency_ms": round(sum(r["latency_ms"] for r in rows) / k),
        }

    groups = defaultdict(list)
    for r in per:
        groups[f"template={r['template']}"].append(r)
        groups[f"kondisi={r['condition']}"].append(r)
    field_err = defaultdict(int)
    for r in per:
        for f in r["wrong_fields"]:
            field_err[f] += 1
    return {
        "engine": engine,
        "overall": summarize(per),
        "by_group": {g: summarize(rs) for g, rs in sorted(groups.items())},
        "field_error_rate": {f: round(100 * field_err[f] / n, 1) for f in per[0]["truth"]},
        "n_fields": n_fields,
        "items": per,
    }


def to_markdown(results: list[dict]) -> str:
    cols = ["field_acc", "exact_match", "silent_error", "flagged", "latency_ms"]
    head = "| Engine | Field acc (%) | Exact match (%) | Silent error (%) | Ditandai review (%) | Latensi (ms) |\n|---|---|---|---|---|---|\n"
    rows = "".join(f"| {r['engine']} | " + " | ".join(str(r["overall"][c]) for c in cols) + " |\n" for r in results)
    out = "## Perbandingan engine OCR resep\n\n" + head + rows
    for r in results:
        out += f"\n### {r['engine']} per kelompok\n\n| Kelompok | n | Field acc | Exact match | Silent error |\n|---|---|---|---|---|\n"
        for g, s in r["by_group"].items():
            out += f"| {g} | {s['n']} | {s['field_acc']} | {s['exact_match']} | {s['silent_error']} |\n"
        out += "\nError rate per field (%): " + ", ".join(f"{k} {v}" for k, v in r["field_error_rate"].items()) + "\n"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["local"], choices=["local", "gemini"])
    ap.add_argument("--data", default=str(ROOT / "samples/prescriptions"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    results = []
    for e in a.engines:
        r = evaluate(e, Path(a.data), a.limit)
        (reports / f"ocr_eval_{e}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        results.append(r)
        print(e, r["overall"])
    md = to_markdown(results)
    (reports / "ocr_comparison.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
