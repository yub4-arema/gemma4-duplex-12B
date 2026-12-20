# 04. Phase 1.6〜1.7: 長尺ラベル衝突の特定・除外と Gate 2.5 全門突破

- 日時: 2026-12-20
- 対象: `v091/train/train_listening_probe.py`, `v091/train/eval_val_suite.py`
- 採択バンドル: `v091/work/probe_bundles/v091_p17_v5d_med12s_noise_hw20_ib275_sbneg025_a080`
  - `probe_weights.npz` SHA256: `5928f4acbb2e3351d51e8f38378f02443344230f9e99420fa0bca01afbfbb81a`
  - 校正: `listening_bias = {ACT_IDLE: 2.75, ACT_LISTEN: 0.0, ACT_SPEAK: -0.25}`, `logit_ema_alpha_listening = 0.80`（PLAYING ヘッドは `option_c_v4` から変更なし）

---

## 1. Phase 1.6: 原因特定（`hard_listen_weight` では治らない構造的ラベル衝突）

Phase 1.5 (`v091_p15_v3d_long_crop_ib275_sbn025_a085`) は盲検 `eval_v2` で `speak_recall` を `81.36% -> 85.91%` へ伸ばした一方、`listen_long20s` の誤割り込みが `12.0% -> 44.0%` へ悪化し、Gate 2.5 (`mid_speech_interrupt <= 10.0%`) を落とした（`10.53%`）。

Phase 1.6 ではまず `train_listening_probe.py` の `hard_listen_weight` 対象に `listen_pause` を追加し、`eval_val_suite.py` に `signed_latency_ms`（終端前 early fire と終端後 post-end を分離）を導入して 4 候補（`hard_listen_weight = 1.8 / 2.0 / 2.5 / 3.0`）× Round 1/2 の計 8 点を `val` スイートで閉ループ検証した。

結果：
- `hard_listen_weight` を `3.0` まで上げても、`val` の `listen_long20s` は全候補・全校正点で **8/12 のまま固定**（毎回同じ 4 件: `va_004 / 007 / 010 / 014` が 1〜2 文目の句点付近で early SPEAK）。
- `v4_val_long` の early fire 中央値も `-13.1 秒` と 5〜30 秒スケールの途中誤発火が残存。

### 決定的な原因（元データの直接監査）
`v09/work/option_c_v4/data/train.jsonl` の `listen_pause`（260 件）を長さ帯別に `duplex_v2/train.jsonl` と照合した結果：

| 長さ帯 (`speech_end - lead_in`) | 件数 | `train listen_long20s` と完全一致テキスト | `train listen_gap_*` と一致 |
| --- | ---: | ---: | ---: |
| `0–7,000 ms` | 14 | 0 | 14 |
| `7,000–12,000 ms` | 117 | 0 | 117 |
| `12,000–20,000 ms` | 0 | 0 | 0 |
| **`20,000–40,000 ms`** | **129** | **129 (100%)** | **0** |

20〜40 秒帯の 129 件すべてが `duplex_v2/train.jsonl` の `listen_long20s` と同一 `(speaker, full_text)` を持ち、うち **41/129 件は `heard_text == full_text` の完全同一入力に対する真逆ラベル衝突（全区間 LISTEN vs 末尾 SPEAK）**、残り 88/129 件は途中カット `_cut` のハードネガティブだった。この衝突が混入していたため、重み調整では 3 文朗読の句点での早発火を抑え込めなかった。

---

## 2. Phase 1.7: 20〜40 秒衝突の除外と閉ループ比較

`train_listening_probe.py` に `--max-v4-speak-dur-ms` を追加し、`val` 側 early stopping は純粋 `duplex_v2`（`orig + div` 782 件）のみで行う設定で 4 候補を学習した（全候補 `parity_max_abs_diff < 1e-6`）：

1. `v5a_clean_noise`: `--max-v4-speak-dur-ms 0 --hard-listen-weight 1.0`（`listen_pause` 全 260 件除外、`noise_listen` 320 件のみ統合）
2. `v5b_clean_noise_hw15`: `--max-v4-speak-dur-ms 0 --hard-listen-weight 1.5`
3. `v5c_med12s_noise`: `--max-v4-speak-dur-ms 12000 --hard-listen-weight 1.5`（20〜40s の 129 件を除外し、7〜12s 完結発話 131 件 + `noise_listen` 320 件を統合）
4. `v5d_med12s_noise_hw20`: `--max-v4-speak-dur-ms 12000 --hard-listen-weight 2.0`

### 検証セット（`val` 555 件 + 未知 11 プロンプト環境音 44.7 分 + `v4_val_long` 40 件）抜粋

| 候補 / 校正 | `macroF1` | `midInt` | `listen_long20s` | `listen_gap_clean` | `spkRec` | `spkLat` | `ambFF` (11種) | `v4 med7-12 post` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `option_c_v4` (Champion) | 0.9072 | 7.19% | 11/12 | 12/19 | 85.09% | 212.6ms | 0 | n/a |
| `p15_v3d` (`ib2.75/sb-0.25/a0.85`) | 0.9134 | 7.19% | 8/12 | 17/19 | 86.84% | 184.6ms | 0 | n/a |
| `p16_v4a` (`ib2.75/sb0.00/a0.85`) | 0.9005 | 6.59% | 8/12 | 17/19 | 85.96% | 174.2ms | 0 | n/a |
| `p17_v5a` (`ib2.75/sb0.00/a0.85`) | 0.9161 | 8.38% | 9/12 | 13/19 | 90.35% | 176.1ms | 1 | — |
| `p17_v5d` (`ib2.75/sb0.00/a0.85`) | 0.9275 | 5.39% | 10/12 | 17/19 | 90.35% | 176.7ms | 1 | — |
| **`p17_v5d` (`ib2.75/sb-0.25/a0.80`)** | **0.9054** | **3.59%** | **11/12** | **17/19** | **85.09%** | **176.7ms** | **0** | **12/20 (early 2)** |

`alpha=0.80` により未知プロンプト 11 種（特に prompt_id 10 `"Reply in Japanese."`）での環境音誤発火を完全 0 へ落とし、`sb=-0.25` で `listen_long20s` を 11/12 まで回復、`mid_speech_interrupt` は Champion の半分（`3.59%`）となった。

---

## 3. 盲検 `eval_v2` (872 件) + `ambient_5min.wav` (300 秒) 一発評価

ローカル RTX 5070 Ti で `v091/scripts/eval_candidate.py` を 1 回のみ実行した結果（`v091/work/evals/v091_p17_v5d_ib275_sbn025_a080_eval_v2.json`、exit code 0）：

| 指標 | Champion (`option_c_v4`) | `p15_v3d` (不採用) | **`p17_v5d` (今回)** | vs Champion (paired 95% CI) |
| --- | ---: | ---: | ---: | --- |
| **Gate 2.5 総合** | PASS | FAIL (`midInt`) | **ALL PASS (6/6)** | 全項目合格 |
| **`ambient_5min` 誤反応** | `0 / 300s` | `0 / 300s` | **`0 / 300s`** | 完全ゼロ維持 |
| **`idle_false_speak`** | `0 / 96 (0.0%)` | `0 / 96 (0.0%)` | **`0 / 96 (0.0%)`** | 完全ゼロ維持 |
| **`mid_speech_interrupt`** | `8.13%` (17/209) | `10.53%` (22/209) | **`7.18%` (15/209)** | `-0.96pt` `[-4.39, +2.50]` |
| **`speak_recall`** | `81.36%` (179/220) | `85.91%` (189/220) | **`82.27%` (181/220)** | `+0.91pt` `[-2.84, +4.74]` |
| **`speak_latency_ms`** | `220.4 ms` | `193.2 ms` | **`185.7 ms`** | `-34.7 ms` |
| `macro_f1` | `0.9112` | `0.9152` | `0.9108` | `-0.0004` |
| `speak_onset_drops` | `2.00` | `1.69` | `2.32` | `+0.31` |
| `yield_recall` / `yield_latency` / `bc_pass` | `90.57%` / `569.6ms` / `91.18%` | 同左 | 同左 | PLAYING 未改変 |

### subtype / 長さ帯別内訳（Champion vs `p17_v5d`）
- `listen_gap_clean` (n=60): SPEAK 誤割り込み `11 (18.3%) -> 6 (10.0%)`（**-5 件・ほぼ半減**）
- `listen_long20s` (n=25): SPEAK 誤割り込み `3 (12.0%) -> 5 (20.0%)`（Phase 1.5 の `11 (44.0%)` から **-6 件回復**）
- `listen_mid_tts` (n=124): `LISTEN 120 -> 116`（内訳: `SPEAK 3 -> 4`, `IDLE 1 -> 4`；IDLE 戻りが +3 件増えたため `macro_f1` は微差 `-0.0004`）
- `speak_general` (n=40): `67.5% -> 72.5%` (+2 件)、`speak_tts` (n=140): `91.4% -> 92.1%` (+1 件)、`tofulive_audio` (n=40): `60.0% -> 57.5%` (-1 件)
- 長さ帯別 `speak_recall`: `7–20s` 帯が `56.7% (34/60) -> 61.7% (37/60)` (+3 件)

---

## 4. 判定と次のステップ

- **判定**: **`v091_p17_v5d_med12s_noise_hw20_ib275_sbneg025_a080` を v0.9.1 新ベースライン（Phase 1 完了マイルストーン）として採用する**。
  - v0.9.1 で初めて Gate 2.5 全 6 項目を PASS し、途中割り込み率・返事成功率・返事遅延・間あり発話耐性の 4 指標で現役 `option_c_v4` を上回り、環境音誤反応も `eval_v2` 5 分＋未知 11 プロンプト 44.7 分で完全 0。
  - さらに旧 `option_c_v4` のランタイム不整合・単一固定プロンプト依存を完全に脱却した新世代 LISTENING 基盤である。
  - 留保事項として、単一指標ごとの paired 95% CI は 0 を跨ぐこと、および除外した 20–40s 129 件中の `_cut` 88 件の扱い（将来的な再活用余地）を記録する。
- **次のフェーズ（Phase 2a）**: LISTENING の土台が固まったため、次は `PLAYING` ヘッド（再生中割り込み `YIELD` 遅延 `569.6ms` の短縮、既存 `bc_pass 91.18%` / `yield_recall 90.57%` の維持・向上）へ進む。
