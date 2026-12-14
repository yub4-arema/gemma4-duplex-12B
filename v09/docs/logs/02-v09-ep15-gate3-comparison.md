# Gate 3 Quantization Comparison (`Q4_0` vs `Q4_K_M`)

| Metric | Q4_0 | Q4_K_M |
| --- | ---: | ---: |
| 240ms probe median (ms) | 28.32 | 30.69 |
| Co-resident VRAM used (MiB) | 14573 | 14933 |
| Common Voice JA CER | 0.948195 | 0.842229 |
| CV JA CER delta (pt) | 71.8996 | 61.303 |
| Tofulive leaks | 0 | 0 |
| Tofulive [skip] accuracy | 1.0 | 1.0 |
| Macro F1 (Gate 2) | 0.7526 | 0.804 |
| F1: ACT_SPEAK | 0.7409 | 0.7772 |
| F1: ACT_LISTEN | 0.7251 | 0.7676 |
| F1: ACT_IDLE | 0.8093 | 0.9268 |
| F1: ACT_YIELD | 0.7351 | 0.7444 |
| Mid-speech false interrupt (<=0.10) | 0.126 | 0.1641 |
| Speech-end -> SPEAK median ms (<=480) | 202.6 | 286.2 |
| 5-min ambient false-fire /min (<=0.2) | 10.6 | 1.0 |
| YIELD recall (>=0.85) | 0.925 | 0.825 |
| YIELD stop median ms (<=600) | 142.1 | 494.9 |
| PLAYING-LISTEN pass-through (>=0.85) | 0.386 | 0.5877 |
| Gate 2.5 PASS | False | False |
