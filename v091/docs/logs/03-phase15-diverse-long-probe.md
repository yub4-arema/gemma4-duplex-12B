# 03: Phase 1.5 実験 — 多様プロンプト・逆頻度境界重み・長尺完結 SPEAK の統合と blind `eval_v2` 検証

- **実施日**: 2026-12-20
- **使用環境**:
  - 特徴抽出・学習・閉ループ校正: `gpu02.ced.cei.uec.ac.jp` / `gpu04.ced.cei.uec.ac.jp`（空き GPU 4 並列）
  - 最終 blind 評価: ローカル Windows RTX 5070 Ti（`gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-gemma-4-12B-it-BF16.gguf`）
- **対象コード**:
  - `v091/train/extract_aligned.py`（多様システムプロンプト割当・`meta.spans` 対応・タイミングメタ出力）
  - `v091/train/train_listening_probe.py`（逆頻度平方根クラス重み・境界重み・label smoothing・prompt-offset augmentation・長尺 `listen` クロップ）
  - `v091/train/eval_val_suite.py`（`val.jsonl` 555 件 + 未知 11 プロンプト `val_ambient` 44.7 分 + 話者分離 `v4_val_long` 40 本の閉ループ一括計測）

---

## 1. Phase 1 (`v091_aligned_listen_v2`) 敗因の定量特定

Phase 1 の `eval_v2` 記録を発話長別に分解したところ、悪化 25 件のうち 19 件が **7 秒超の長尺発話** に集中していた（0〜4 秒では Phase 1 が Champion を上回っていた）：

| 発話長 (`speech_dur_ms`) | 件数 | `option_c_v4` (Champion) | Phase 1 (`v2`) |
| --- | ---: | ---: | ---: |
| 0〜2.0 秒 | 23 | 73.9% (17) | **78.3% (18)** |
| 2.0〜4.0 秒 | 109 | 95.4% (104) | **97.2% (106)** |
| 4.0〜7.0 秒 | 28 | 85.7% (24) | 75.0% (21) |
| **7.0〜20.0 秒** | **60** | **56.7% (34)** | **25.0% (15)** |

原因は 2 点：
1. `duplex_v2/train.jsonl` は 7 秒超 `listen` が 291 本ある一方 7 秒超 `speak` が 0 本（tick 比 `LISTEN:SPEAK = 49,975 : 2,634 ≈ 19:1`）であり、Phase 1 の固定重み `[1.0, 1.0, 1.25]` では「長尺＝絶対 LISTEN」の長さショートカットが形成された。
2. Phase 1 は元 5 プロンプトのみで抽出＋`alpha = 1.0` だったため、未知プロンプトの `ambient_5min.wav` で 4 回誤発火した。

---

## 2. Phase 1.5 学習と閉ループ校正（`eval_v2` 非参照）

- **追加特徴抽出（ランタイム整合）**:
  - `feats_div_aligned`: `system_prompts.json` の train 35 種 / val 11 種（`eval_gates` ambient 文は除外済み）で `duplex_v2` を再抽出（train 3,683 / val 391）。既存 `feats_aligned` からは `AMBIENT_ECHO` 該当行を除外して混合。
  - `feats_v4_long`: 話者完全分離（`eval_v2` 重複 0）の `v4` `listen_pause`（7〜36 秒完結 SPEAK、260/260 文末完結）＋ `noise_listen`（train 580 / val 88）。
- **4 候補を 6-member GRU ensemble (`bndshift` × 3 + `bnd` × 3, `cw=sqrt`, `ls=0.05`, `bweight=True`) で並列学習**（全候補 NumPy パリティ `< 1e-6`）：
  - `v3a_clean`: `duplex_v2` のみ、`crop=0.0`
  - `v3b_crop`: `duplex_v2` のみ、`listen_crop_prob=0.5`
  - `v3c_long`: `duplex_v2 + v4_long`、`crop=0.0`
  - `v3d_long_crop`: `duplex_v2 + v4_long`、`listen_crop_prob=0.35`

### 閉ループ校正の主要比較（`val.jsonl` 555 件 + 未知 11 プロンプト `val_ambient` 44.7 分 + `v4_val_long` 40 本）

| 候補 / 設定 | `val` Macro F1 | `val` `midInt` | `val` `spkRec` | `val` `spkLat` | `val` `onsetDrop` | `val_ambient` (11 prompts) | `v4_val_long` (n=40) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Champion (`option_c_v4`) | 0.9072 | 7.19% | 85.09% | 212.6 ms | 2.46 | 0 (0.00/min) | 30.0% |
| `v3a_clean` (`ib=2.75, sb=0.00, a=0.85`) | 0.9108 | 6.59% | 88.60% | 175.8 ms | 2.25 | 1 (0.022/min) | 42.5% |
| `v3b_crop` (`ib=2.75, sb=0.00, a=0.85`) | 0.9133 | 8.38% | 90.35% | 175.8 ms | 1.97 | 1 (0.022/min) | 40.0% |
| `v3d_long_crop` (`ib=2.50, sb=0.00, a=0.85`) | 0.9245 | 8.38% | 93.86% | 176.7 ms | 1.51 | 1 (0.022/min) | 87.5% |
| `v3d_long_crop` (`ib=2.75, sb=0.00, a=0.85`) | 0.9138 | 8.38% | 88.60% | 175.2 ms | 1.85 | **0 (0.00/min)** | 85.0% |
| **`v3d_long_crop` (`ib=2.75, sb=-0.25, a=0.85`, 選出)** | **0.9134** | **7.19%** | **86.84%** | **184.6 ms** | **1.85** | **0 (0.00/min)** | **80.0%** |

- `val_ambient` 44.7 分で誤発火 0 かつ `val` 全項目で Champion 以上または同率、`v4_val_long` が 30.0% → 80.0% となった **`v091_p15_v3d_ib275_sbn025_a085`** を 1 点のみ確定し、blind `eval_v2` へ進めた。
- なお `val` の時点で残課題として `listen_long20s` 正解率の低下（Champion 11/12 → v3d 8/12）および `v4_val_long` の終端前発火（11/40）を観測していた。

---

## 3. Blind `eval_v2`（n=872）+ `ambient_5min.wav` 一発結果

ローカル RTX 5070 Ti で 1 回のみ実行（`v091/work/evals/v091_p15_v3d_ib275_sbn025_a085_eval_v2.json`, 516.6s）。

| 指標 | `option_c_v4` (Champion) | `v091_p15_v3d` | Δ (Paired Cluster Bootstrap 95% CI) | Gate 2.5 |
| --- | ---: | ---: | --- | --- |
| **Macro F1** | 0.9112 | **0.9152** | **`+0.0040`** | — |
| `mid_speech_interrupt` | **8.13%** (17/209) | 10.53% (22/209) | `+2.39pt [-0.48, +5.48]` (`inconclusive`) | **FAIL**（上限 ≤10.0%） |
| **`speak_recall`** | 81.36% (179/220) | **85.91% (189/220)** | **`+4.55pt [0.00, +9.22]`** | — |
| **`speak_latency_ms`** | 220.4 ms | **193.2 ms** | **`-27.2 ms`** | PASS |
| **`speak_onset_drops`** | 2.00 回 | **1.69 回** | **`-0.31 回`** | — |
| `idle_false_speak` | 0.00% (0/96) | **0.00% (0/96)** | `0.00pt` | — |
| **`ambient_5min` (300s)** | **0.0/min (0 回)** | **0.0/min (0 回)** | **`0.0/min`** | **PASS** |
| `yield_recall` / `yield_ms` | 90.57% / 569.6 ms | 90.57% / 569.6 ms | `0.0` (PLAYING 同一) | PASS |
| `backchannel_passthrough` | 91.18% | 91.18% | `0.0` (PLAYING 同一) | PASS |

### 長さ別・サブタイプ別内訳（決定的診断）
- **`speak_recall` は全長さ帯・全サブタイプで Champion 以上または同率**:
  - 0〜2s: `73.9% → 78.3%`, 2〜4s: `95.4% → 95.4%`, 4〜7s: `85.7% → 92.9%`, **7〜20s: `56.7% → 68.3%` (+11.6pt)**
  - `speak_general`: `67.5% → 85.0%` (+17.5pt), `tofulive_audio`: `60.0% → 62.5%`, `speak_tts`: `91.4% → 92.9%`
- **誤割り込み増加の原因は `listen_long20s` の 1 サブタイプのみ**:
  - `listen_mid_tts`: `2.4% (3/124) → 3.2% (4/124)`
  - **`listen_gap_clean`**: `18.3% (11/60) → 11.7% (7/60)` (**-6.6pt 大幅改善**)
  - **`listen_long20s`**: `12.0% (3/25) → 44.0% (11/25)` (**+8 件悪化**)

### 採否判定と Phase 1.6 への指針
- **判定**: Gate 2.5 の `mid_speech_interrupt`（10.53% > 10.0%）のみ 2 件超過のため不採用とし、現行 Champion `option_c_v4` を維持。
- **Phase 1.6 の一手**（`val` の `listen_long20s` 低下 66.7% と `v4_val_long` 終端前発火 11/40 の解消のみを目標に設計）：
  1. `listen_long20s` を切り刻む `--listen-crop-prob` を下げ/撤廃しつつ、`--hard-listen-weight`（`1.5〜2.5`）で長尺進行中発話・文途中ポーズの LISTEN 維持を強化する。
  2. `v4_long`（複数文 30 秒朗読）の途中 LISTEN tick も `hard_listen` 対象に含め、長尺途中の句点ポーズでの早切りを抑えつつ末尾完結 SPEAK のみを学習させる。
