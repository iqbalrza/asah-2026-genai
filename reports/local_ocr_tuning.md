## Penyetelan engine OCR lokal (RapidOCR)

| Konfigurasi | Field acc (%) | Exact match (%) | Silent error (%) | Ditandai review (%) | Latensi (ms) |
|---|---|---|---|---|---|
| default (text_score 0.5) | 98.0 | 93.3 | 1.7 | 5.0 | 577 |
| text_score 0.3 | 98.1 | 95.0 | 0.0 | 8.3 | 561 |
| text_score 0.3 + box_thresh 0.4 | 98.1 | 95.0 | 0.0 | 8.3 | 574 |
| text_score 0.3 + limit_side_len 960 | 98.1 | 95.0 | 0.0 | 8.3 | 600 |
