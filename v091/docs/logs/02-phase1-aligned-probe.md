# 02: Phase 1 初回実験 — ランタイム整合 LISTENING プローブ学習と blind `eval_v2` 比較

- **実施日**: 2026-12-20
- **使用環境**:
  - 特徴抽出・学習・`val` 閉ループ校正: `gpu02.ced.cei.uec.ac.jp`（8 GPU 並列、`/data/t2511162/tofu-llm`）
  - ベースライン固定・最終 blind 評価: ローカル Windows RTX 5070 Ti（`gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-gemma-4-12B-it-BF16.gguf`）
- **対象コード**:
  - `v091/train/extract_aligned.py`
  - `v091/train/train_listening_probe.py`
  - `v091/scripts/eval_candidate.py`（`v09/scripts/eval_gates.py` 互換の `ensure_comfort_floor` + ceil パディング実装）

---

## 1. 現行 Champion (`option_c_v4`) ベースライン固定

ローカル RTX 5070 Ti で `v09/work/probe_bundles/option_c_v4` を `eval_candidate.py` により完全計測した。

### `val.jsonl`（n=555, 14 非 ambient 話者）
| 指標 | 値 | 95% 信頼区間 |
| --- | ---: | --- |
| Macro F1 | `0.9130` | — |
| `mid_speech_interrupt` | `7.19%` | `[5.22%, 8.67%]` (n=167, 14 clusters) |
| `speak_recall` | `86.84%` | `[80.23%, 91.54%]` (n=114, 14 clusters) |
| `speak_latency_ms` | `206.4 ms` | `[181.4, 251.5]` (n=99) |
| `yield_recall` | `91.58%` | `[89.01%, 93.94%]` (n=95, 6 clusters) |
| `yield_latency_ms` | `603.8 ms` | `[571.2, 622.1]` (n=87) |
| `backchannel_passthrough` | `91.49%` | `[86.46%, 95.70%]` (n=94, 6 clusters) |
| `idle_false_speak` | `0.00%` | `[0.00%, 0.00%]` (n=55) |
| `speak_onset_drops` | `2.25 回` | `[1.89, 2.65]` (n=114) |

### `eval_v2.jsonl`（blind, n=872, 16 非 ambient 話者）
| 指標 | 値 | 95% 信頼区間 | Gate 2.5 |
| --- | ---: | --- | --- |
| Macro F1 | `0.9112` | — | — |
| `mid_speech_interrupt` | `8.13%` | `[4.90%, 11.54%]` (n=209, 16 clusters) | PASS |
| `speak_recall` | `81.36%` | `[75.79%, 86.70%]` (n=220, 16 clusters) | — |
| `speak_latency_ms` | `220.4 ms` | `[190.9, 246.2]` (n=179) | PASS |
| `yield_recall` | `90.57%` | `[85.62%, 94.67%]` (n=159, 16 clusters) | PASS |
| `yield_latency_ms` | `569.6 ms` | `[533.1, 605.2]` (n=144) | PASS |
| `backchannel_passthrough` | `91.18%` | `[84.85%, 96.48%]` (n=136, 16 clusters) | PASS |
| `idle_false_speak` | `0.00%` | `[0.00%, 0.00%]` (n=96) | — |
| `speak_onset_drops` | `2.00 回` | `[1.78, 2.24]` (n=220) | — |
| **Gate 2.5 総合** | — | — | **全 6 項目 PASS** |

---

## 2. ランタイム整合学習のイテレーション（`val` のみで実施）

### v1 (`v091_aligned_listen_v1`)
- `extract_aligned.py --mode runtime_aligned` により、`train` 3,083 件・`val` 336 件（LISTENING 対象）を `gpu02` 8 GPU で抽出。
- 6-member GRU ensemble (`hidden=128, dropout=0.35, noise_rel=0.10, AdamW lr=1e-3, wd=0.05, 25ep`) を学習（`best_val_loss = 0.10735〜0.11372`）。
- **ローカル `val.jsonl` 実測**:
  - `speak_recall = 90.35%`（`+3.51pt`）、`mid_speech_interrupt = 6.59%`（`-0.60pt`）、`speak_onset_drops = 0.46 回`（約 1/5）と発話側は改善。
  - **課題**: `idle_false_speak = 27.27%`（15/55、すべて `idle_listening` の 12〜21 tick 長尺無音）。`ACT_IDLE` バイアスを `2.75` まで上げても `9.09%`（5/55）残存。
  - **原因特定**: `extract_aligned.py` が `idle` クリップの 80% で `_drop_idle_span` 後の 3 tick 窓のみを抽出したため、長尺無音の `ACT_IDLE` 学習 tick が激減し、1 回でも `ACT_LISTEN` 側へ抜けた後に `ACT_SPEAK` へ誤発火していた。
- 参考: `diag_extract_runtime_mismatch.py` の Exp 1（32 クリップ）では `raw_dec_agree = 1.000`、`speak_flip_count = 0` を確認。

### v2 (`v091_aligned_listen_v2`)
- **処方箋**: `idle` クリップ全件（`train` +600 件、`val` +55 件）について連続ストリーム全 tick を追加抽出（`train=3,683`、`val=391`）し、巻き戻し窓と連続長尺無音の両方を学習。
- 6-member GRU の `best_val_loss` が `0.109 → 0.09816〜0.10118` へ大幅改善。
- `gpu02` 4 GPU で本物の閉ループ `DuplexSession` on `val.jsonl` によるバイアス校正（4 点）を実施:

| 設定 (`v091_aligned_listen_v2` on `val.jsonl`) | Macro F1 | `mid_err` | `speak_rec` | `speak_ms` | `idle_err` | `onset_drops` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ib=0.50, sb=+0.25, α=1.0`（開ループ初期） | 0.8968 | 6.59% | 92.11% | 201.1 | 12.73% | 0.48 |
| `ib=1.75, sb=0.00, α=1.0` | 0.9028 | 6.59% | 87.72% | 201.1 | 9.09% | 0.60 |
| `ib=2.25, sb=0.00, α=0.7` | 0.9101 | 4.19% | 79.82% | 299.1 | 0.00% | 0.82 |
| `ib=2.25, sb=0.00, α=1.0` | 0.9105 | 6.59% | 87.72% | 201.1 | 3.64% | 0.66 |
| **`ib=2.75, sb=0.00, α=1.0`（採用候補）** | **0.9195** | **6.59%** | **87.72%** | **201.1** | **0.00%** | **0.71** |

- `val.jsonl` 上では `ib=2.75, sb=0.00, α=1.0` が `option_c_v4` を全指標で上回る（または同率 `0.00%`）。これを 1 点のみ確定し、blind `eval_v2.jsonl` の一発検証へ進めた。

---

## 3. Blind `eval_v2`（n=872）+ `ambient_5min.wav` 決戦結果

ローカル RTX 5070 Ti で 1 回のみ実行（`eval_v2` 向けの調整は一切行わない）。

| 指標 | `option_c_v4` (Champion) | `v091_aligned_listen_v2` | Δ (Paired Cluster Bootstrap 95% CI) | 判定 |
| --- | ---: | ---: | --- | --- |
| Macro F1 | **0.9112** | 0.8959 | `-0.0153` | Champion 優位 |
| `mid_speech_interrupt` | 8.13% `[4.90, 11.54]` | **4.78% `[1.83, 8.12]`** | **`-3.35pt [-6.45, -0.47]`** | **統計的有意改善 (`improved`)** |
| `speak_recall` | **81.36% `[75.79, 86.70]`** | 72.73% `[69.10, 76.32]` | **`-8.64pt [-14.16, -3.59]`** | **統計的有意悪化 (`regressed`)** |
| `speak_latency_ms` | 220.4 ms | **216.15 ms** | `-4.25 ms` | 微改善 |
| `speak_onset_drops` | 2.00 回 `[1.78, 2.24]` | **0.67 回 `[0.59, 0.76]`** | **`-1.33 回`** | 大幅改善 |
| `idle_false_speak` | 0.00% (0/96) | 0.00% (0/96) | `0.00pt` | 同率 |
| `ambient_5min` (300s) | **0.0/min (0 回)** | 0.8/min (4 回) | `+0.8/min` | **FAIL（基準 ≤ 0.2/min）** |
| `yield_recall` / `yield_ms` | 90.57% / 569.6 ms | 90.57% / 569.6 ms | `0.0` (PLAYING 同一) | — |
| `backchannel_passthrough` | 91.18% | 91.18% | `0.0` (PLAYING 同一) | — |

### 採否判定
- **現行 Champion `option_c_v4` を維持**（`v091_aligned_listen_v2` は Gate 2.5 の `ambient` FAIL および `speak_recall` 有意悪化のため不採用）。

---

## 4. 分析と次フェーズ（Phase 1.5）への具体的指針

1. **ランタイム整合抽出の有効性は blind で実証された**:
   - `mid_speech_interrupt` は 8.13% → **4.78%**（`listen_gap_clean` 6 件 + `listen_long20s` 2 件を修正、悪化わずか 1 件）と統計的有意に改善し、`speak_onset_drops` も 2.00 → **0.67 回**へ激減した。
2. **何が `speak_recall` 低下と `ambient` 誤発火を招いたか**:
   - `speak_recall` の取りこぼし差分 15 件のうち **13 件が `speak_general`**（実録・短発話中心）、2 件が `speak_tts`。
   - (a) `option_c_v4` の `LISTENING` ヘッド（v3）が含んでいた **実環境雑音 (`ambient`) 負例および `logit_ema_alpha = 0.7` の平滑化**が今回の v2 学習セット・推論設定に不足していた（`alpha=1.0` の単 tick 判定で実環境雑音の突発ピークに反応した）。
   - (b) `audit_splits.py` が事前に検出していた **`val/speak_vs_listen` の長さショートカット（AUC 0.729）** により、`val` だけでの `ib=2.75` 選択が `eval_v2` の短発話 `speak_general` に対して過度に保守的になった。
3. **次の一手（Phase 1.5）**:
   - `train` に実環境雑音 (`ambient`) 負例と、ランタイム整合抽出＋旧連続抽出の**混合学習**（両分布をカバー）を入れる。
   - `val` に実環境雑音チェックを組み込み、`logit_ema_alpha`（0.7〜0.85）を含めた閉ループ校正を行う。
   - `railsearch` の `rail check -c <candidate>` / `rail board` へ今回の `option_c_v4` と `v091_aligned_listen_v2` を登録し、改善・トレードオフを候補単位で継続比較する。
