## Perbandingan engine OCR resep

| Engine | Field acc (%) | Exact match (%) | Silent error (%) | Ditandai review (%) | Latensi (ms) |
|---|---|---|---|---|---|
| local | 98.1 | 95.0 | 0.0 | 8.3 | 600 |

### local per kelompok

| Kelompok | n | Field acc | Exact match | Silent error |
|---|---|---|---|---|
| kondisi=foto | 28 | 96.4 | 92.9 | 0.0 |
| kondisi=scan | 32 | 99.7 | 96.9 | 0.0 |
| template=grid | 15 | 100.0 | 100.0 | 0.0 |
| template=indo | 15 | 98.5 | 93.3 | 0.0 |
| template=odos | 15 | 94.1 | 86.7 | 0.0 |
| template=ringkas | 15 | 100.0 | 100.0 | 0.0 |

Error rate per field (%): right.sph 1.7, right.cyl 1.7, right.axis 1.7, right.add 1.7, left.sph 1.7, left.cyl 1.7, left.axis 1.7, left.add 1.7, pd 3.3
