# Phase 2b: 自動頷き・相槌（独立二値ヘッド）の実装・学習・盲検検証

## 結論
- 既存の `listening` / `playing` 3 クラスヘッドや FSM・KV 巻き戻しに **1 bit も干渉しない独立二値ヘッド（`backchannel`: `NO_BACKCHANNEL` / `ACT_BACKCHANNEL`）** を `OptionCProbe` / `DuplexSession` に実装し、Gemma 4 12B のランタイム整合特徴量（話者完全分離 train 7,946 / val 870 クリップ）で 6 メンバー GRU アンサンブル 3 候補を `gpu02` 上で学習・閉ループ校正した。
- 最終採択バンドル **`v091_p2b_v2strict_t075_a085_m5_c12_k1`**（`threshold=0.75, ema_alpha=0.85, min_speech_ticks=5, cooldown_ticks=12, confirm_ticks=1`）は、未知 17 話者の盲検 `eval_v2` (872 件) + `ambient_5min.wav` (300 秒) で以下を達成し、**Phase 2b ベースラインとして採択**する：
  - **無改変 `eval_candidate.py` Gate 2.5 全 6 項目 ALL PASS**（`listening.*` / `playing.*` 重み SHA256 は Phase 1.7 と完全一致・ゼロ回帰）
  - **環境音 5 分 (`ambient_5min.wav`, 1,250 ticks)**: `bc_fires = 0`, `speak_fires = 0`, `max_bc_prob = 0.0`
  - **無音 (`idle_listening`, 96 件)**: `0 / 96 (0.0%)`
  - **発声真っ最中 (`listen_mid_tts`, 124 件)**: `1 / 124 (0.81%)`
  - **文末誤相槌（`speak_*` 180 件のうち `t >= speech_end - 120ms`）**: **`4 / 180 (2.22%)`**（短い通常発話 `speak_tts` は **`1 / 140 (0.71%)`**）
  - **自然な文中頷き**: `listen_gap_clean` **`39 / 60 (65.0%)`**、`listen_long20s` **`21 / 25 (84.0%)`・`7.77 回/分`**、未知 17 話者 **`pause_auc = 0.8870`**

## 設計と非干渉保証
- `OptionCProbe` に任意の `heads["backchannel"]` を追加（`has_backchannel` で後方互換を保ち、既存 2 ヘッドバンドルを無改変で読み込み可能）。
- `DuplexSession` は `LISTENING` スパン中のみ `backchannel` ヘッドを並走させ、`raw_decision == ACT_LISTEN` かつ `decision == ACT_LISTEN` かつ `not held` (`veto_speak` 非保持) かつ `speech_seen_in_span` の条件下で、`min_speech_ticks`・`cooldown_ticks`・`confirm_ticks` ゲートを通過したときだけ `ProbeResult.backchannel = True` を返す。
- 閉ループ `val` 400 クリップ（10,088 ticks）で `decision` / `raw_decision` の差分 `0 ticks`、PyTorch vs NumPy ランタイム逐次パリティ `< 1.2e-7`、単体テスト `v091/tests/test_backchannel_head.py` を含む全 24 テスト PASS を確認。

## 音響ショートカット監査（データ品質）
- 正例（文中息継ぎ・節境界ポーズ）とハード負例（`speak_*` 文末ポーズ）のポーズ長分布を実測し、単純な無音検出器が成立しないことを確認した：
  - `train`: 正例 3,041 イベント（中央値 `500ms`） vs `speak_end` ハード負例 1,070 箇所（中央値 `490ms`）、長さ AUC `0.5393` / RMS AUC `0.1591`
  - `val` (15 話者分離): 正例 350 イベント（中央値 `470ms`） vs ハード負例 108 箇所（中央値 `480ms`）、長さ AUC `0.5078` / RMS AUC `0.1236`
- 盲検 `eval_v2` ラベル (`bc_labels_eval_v2.json`, 262 イベント / 85 正例クリップ) は学習・校正探索に一切使用せず、最終採択後の盲検評価専用として隔離した。

## `val` 閉ループ比較と候補選定（400 クリップ・10,088 ticks）

| 候補 | 設定 | `pause_auc` | `event_f1` | `precision` | `recall` | `speak_false` | `mid_false` | `idle/noise` | `bc/min` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_strict` (F1 最大点) | `thr=0.40, a=0.70, m=5, c=10, k=2` | `0.9618` | `0.6605` | `72.2%` | `60.9%` | `8.89%` | `3.95%` | `0.0%` | `10.94` |
| **`v2_strict` (採択・高精度低遅延)** | **`thr=0.75, a=0.85, m=5, c=12, k=1`** | **`0.9618`** | `0.5926` | **`77.4%`** | `48.0%` | **`4.44%`** | **`1.32%`** | **`0.0%`** | **`8.25`** |

## 盲検 `eval_v2` 最終検証（未知 17 話者）

### 1. Gate 2.5 非干渉チェック（無改変 `eval_candidate.py`, 872 クリップ + `ambient_5min.wav`）
- **Gate 2.5 総合**: **ALL PASS (6/6)**
- `mid_speech_interrupt = 0.0622` (Champion `0.0813`) / `speak_recall = 0.8318` (Champion `0.8136`) / `speak_latency_ms = 190.9ms` (Champion `220.4ms`)
- `yield_recall = 0.8994` / `yield_latency_ms = 570.6ms` / `backchannel_passthrough = 0.8897`
- `listening.*` SHA256 `13a5bd052359a5feaec2619f8c548dafd5c9f1c424db7bb9f56bbbbe688886ca`、`playing.*` SHA256 `2a2c655df96cf5c2febc698cf8b099fd1f38fb1c6f959d5b1174ff3ef6e6ffb3`（Phase 1.7 と完全一致）

### 2. 盲検相槌サブタイプ別内訳（525 LISTENING クリップ + `ambient_5min.wav`、実 `DuplexSession(auto=True)`）

| サブタイプ | クリップ発火率 | 総発火数 | 文中節切れ目 / 文末誤爆の内訳 |
| --- | ---: | ---: | --- |
| `ambient_5min.wav` (300秒) | `0 / 1,250 ticks (0.0%)` | `0` | `max_bc_prob = 0.0` |
| `idle_listening` (96件) | `0 / 96 (0.0%)` | `0` | 完全ゼロ |
| `listen_mid_tts` (124件) | `1 / 124 (0.8%)` | `1` | 発声中被せほぼゼロ |
| `speak_tts` (140件) | `4 / 140 (2.9%)` | `5` | 文中節切れ目 `4` / **文末誤爆 `1` (0.71%)** |
| `speak_general` (7–20秒, 40件) | `26 / 40 (65.0%)` | `35` | 長尺発話途中の節切れ目 `32` / **文末誤爆 `3` (7.5%)** |
| `tofulive_audio` (40件) | `24 / 40 (60.0%)` | `32` | 発話途中の節切れ目 `25` / 文末 `7` |
| `listen_gap_clean` (60件) | **`39 / 60 (65.0%)`** | `46` | 文中息継ぎでの的確な頷き |
| `listen_long20s` (25件) | **`21 / 25 (84.0%)`** | `109` | **`7.77 回/分`**（約 7.7 秒に 1 回） |

- Runtime vs CPU simulator 不一致: `0 ticks`
- 粗イベント指標（`speak_general` / `tofulive_audio` の発話途中頷きを負例扱いした厳格集計）: `pause_auc = 0.8870`, `event_recall = 0.3626`, `event_precision = 0.4167`, `event_f1 = 0.3878`
- 今後の改善課題: 評価器で `speak_general` 等の長尺発話内ポーズを文末と区別する指標整備、および `/talk` サーバ (`server.py`) への相槌イベント配信・実機音声再生連携（Phase 2b.2）。
