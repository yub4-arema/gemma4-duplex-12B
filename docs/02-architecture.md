# Lv.1 推論ランタイム設計 & 実装ステータス (`tofu-llm`)

> **最終更新**: 2026-12-10  
> **対象コード**: `src/tofu_llm/runtime/llama_lv1.py`, `src/tofu_llm/demo/lv1_session.py`, `src/tofu_llm/demo/session.py`  
> **ステータス**: v0.7 / Protocol v3（VAD レス 2 状態機械・`ACT_IDLE` 破棄・安全 TTS 検証済み）へ移行中

本書は、Gemma 4 12B (`gemma4_unified`) の構造仕様に基づく **Lv.1 連続音声推論ランタイム** の設計、厳守すべき禁止ルール、および実装・検証ステータス台帳の正本である。学習レシピ・評価ゲートは `docs/03-training-and-eval.md` を参照すること。

---

## 1. ハード禁止ルール（Red Lines / 自動失格条件）

v0.6 崩壊の再発を防ぐため、以下を例外なしの禁止事項とする。

1. **Shadow VAD の全面禁止**: 推論本体だけでなく、**ベンチマーク・評価スクリプト（`scripts/run_realtime_duplex_bench.py` 等）内であっても**、RMS 閾値（`rms >= ...`）や外部 VAD（Silero VAD 等）による発話区間の切り出し・フィルタリングを入れた時点で自動 FAIL とする。
2. **主観ラベルの使用禁止**: `docs/03-training-and-eval.md` の必須ゲート（Gate 0〜4）すべてに再現可能な PASS 記録が揃うまで、「実戦レベル」「実用可能」「完成」「安定動作」という表現をドキュメント・コミット・報告で使用禁止とする。
3. **未実装の設計を「実装済み」扱いしない**: 下表の `Impl` 列には実在ファイルパスとコミット、`Verified` 列には実測ログ・実音声確認結果がない限りチェックを入れない。

---

## 2. Gemma 4 12B (`gemma4_unified`) の確定仕様と音響特性

出典: [Gemma 4 Technical Report (arXiv:2607.02770)](https://arxiv.org/html/2607.02770v1), [Gemma 4 12B Developer Guide](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/), [`modeling_gemma4_unified.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py), [`config.json`](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json)

- **Encoder-Free 40ms 独立射影と `RMSNorm(640)` の性質**:
  - 16kHz モノラル生 PCM を 40ms（640 サンプル）単位でフレーム内 `RMSNorm(640, eps=1e-6)` → `Linear(640, 3840)` のみで投影（25 tok/s）。畳み込み・クリップ全体正規化なし。
  - 重要特性: フレーム内 `RMSNorm(640, eps=1e-6)` は `-60 dBFS`（RMS ≈ `0.001`）以上の微小暗騒音も単位分散へ増幅するため、デジタル無音（0.0）だけでは実環境の無音・秒針・紙めくり・空調音を識別できない。v0.7 では多様な実環境音（`RMS 0.0005..0.05`）で `ACT_IDLE` を学習する。
- **完全 causal アテンション**: 48 層（`sliding_attention` 40 層 `n_swa=1024` ＋ `full_attention` 8 層）すべてで音声・テキストは完全 causal（画像のみローカル層双方向、[llama.cpp#28318](https://github.com/ggml-org/llama.cpp/issues/28318)）。
- **暗黙の Audio Encoder（L0–12）**: [Harwath et al. (arXiv:2610.24239)](https://arxiv.org/html/2610.24239v1) / [Rahul et al. (arXiv:2611.20954)](https://papers.cool/arxiv/2611.20954) により、L0–12 が音響特徴〜語彙の暗黙エンコーダ、L13–47 が意味・対話層。
- **テキスト先行・音声後置ルール**: Gemma 4 12B は `user` ターン内で説明テキスト・イベントの **後** に `<|audio|>` を置く必要がある（逆順は劣化、[llama.cpp#24138](https://github.com/ggml-org/llama.cpp/issues/24138)）。
- **30 秒の崖**: 単一 `<|audio>...<audio|>` が 30 秒（750 tok）を超えると無限ループ・文字化けが起きる（[llama.cpp#24138](https://github.com/ggml-org/llama.cpp/issues/24138)）。ランタイムで **20 秒（500 tok）到達時に `<audio|><|audio>` 境界を自動挿入** して回避する。
- **`swa_full = true` 必須**: `llama.cpp` で `llama_memory_seq_rm` による末尾 KV ロールバックを安全に行うには `ctx_params.swa_full = true` が必須（[llama.cpp#29045](https://github.com/ggml-org/llama.cpp/issues/29045)）。

---

## 3. ターゲット推論基盤（RTX 5070 Ti 16GB / Windows）

旧 `llama-server` HTTP API 構成は廃止し、以下を唯一のターゲット基盤とする：

- **LLM エンジン**: `llama.dll` + `mtmd.dll`（`llama.cpp` build `12207`, CUDA 13）を直接駆動する `Lv1StreamingEngine`（2 状態機械 `STATE_IDLE_LISTENING` / `STATE_PLAYING`、0.6s 周期の 0 トークン思考プローブ、`ACT_IDLE` 2.0s 破棄 + 0.4s ルックバック、`ACT_YIELD` 文節ウォーターマーク KV 巻き戻し＋割り込み PCM 再投入、`repeat_penalty=1.15` + n-gram/文反復停止、`thought_budget_cap=16`）。
- **音声出力（Tofulive 準拠 + Gate 0.3 実測安全パラメータ）**:
  - `SentenceCutter`（初文節 11 文字以降の `、` または `[。！？!?\n]`、全チャンク上限 `max_clause_chars=38`）＋ `speech.cpp`（`irodori-tts:q8_0`, **`speed=1.0`, `seed=1`, `steps=16`**）並列合成＋`ACT_YIELD` 時の即時キャンセル。
  - **Gate 0.3 実測（`scripts/verify_tts_safety.py`, Qwen3-ASR-1.7B 往復評価）**: v0.6 失敗文 3 件に対し、`speech.cpp` `speed=1.1` では語句脱落（`CER=0.1250`）が起きた一方、**`speed=1.0, seed=1, steps=16`**（一括 `avg_cer=0.0200, max_cer=0.0600, avg_synth=420ms` / 38 文字分割 `avg_cer=0.0611, max_cer=0.1000, avg_synth=785ms`）および `Irodori-TTS v5`（`speed=1.0, seed=1, steps=16, split38` `avg_cer=0.0200, max_cer=0.0600`）で謎言語崩壊 0 件を確認。
- **VRAM 予算（16,303 MiB 上限）**: `Q5_K_M`（L0–12 `Q8_0` 保護）全層 GPU + `n_ctx=4096` + `swa_full=true` + `speech.cpp` 共存で約 14.3 GiB（OOM なし）。

---

## 4. 実装・検証ステータス台帳（Spec / Impl / Verified）

| 機能・要件 | Spec（設計根拠） | Impl（実コード・コミット） | Verified（実測・事実） |
| :--- | :--- | :--- | :--- |
| 40ms 連続 KV 流し込み＋`swa_full=true` ロールバック | `01-protocol.md` §4 | `[x]` `src/tofu_llm/runtime/llama_lv1.py` (`ae53936`) | `[x]` `test_lv1_streaming.py`: 全長一括 vs 200ms 分割・50% ロールバックで `max_abs_diff = 0.0` |
| 初文節ストリーミング TTS (`SentenceCutter` 上限38字 + `speech.cpp`) | 本書 §3 | `[x]` `demo/session.py`, `demo/lv1_session.py` | `[x]` `scripts/verify_tts_safety.py`: `speed=1.0, seed=1, steps=16` で `max_cer <= 0.10`（謎言語崩壊 0 件） |
| サンプラ `repeat_penalty`＋n-gram/文反復停止 | v0.6 ポストモーテム | `[x]` `runtime/llama_lv1.py`, `demo/lv1_session.py` | `[x]` `tests/test_lv1_sampling.py` 5/5 PASS |
| プロトコル v3 移行（`ACT_IDLE` 追加・`VOICE_*` 撤廃・テキスト先行 ASR） | `01-protocol.md` §1–2 | `[x]` `schema.py`, `protocol.py` | `[x]` `tests/test_protocol.py` 単体検証済み（実モデル検証は Gate 1/2） |
| 20 秒スパン自動分割＋思考予算上限 (`thought_budget_cap`) | 本書 §2 / `01-protocol.md` §3–4 | `[x]` `runtime/llama_lv1.py` | `[x]` `tests/test_lv1_v3_runtime.py` 単体 PASS |
| 中期自動要約＋KV リセット | `01-protocol.md` §4 | `[x]` `demo/lv1_session.py` `_summarize_and_reset()` (`f23eafc`) | `[x]` `test_lv1_session.py` 単体確認済み（長尺実音声での連続耐久は Gate 4 待ち） |
| **VAD レス連続 2 状態プローブ＋`ACT_IDLE` 0.4s 破棄** | `01-protocol.md` §4 | `[x]` `demo/lv1_session.py` `feed_continuous_pcm`, `run_realtime_duplex_bench.py` | `[x]` `tests/test_lv1_v3_runtime.py` 単体 PASS（1.0× 実音声は Gate 4 待ち） |
| **割り込み（`ACT_YIELD`）時 文節ウォーターマーク KV 巻き戻し＋PCM 再投入** | `01-protocol.md` §4 | `[x]` `demo/lv1_session.py` + `runtime/llama_lv1.py` `rewind_and_recommit_turn` | `[x]` `tests/test_lv1_v3_runtime.py` 単体 PASS（実音声は Gate 4 待ち） |
| **TWL 消失対策（Forked-Slot 2 相コミット）** | `01-protocol.md` §4 | `[x]` `demo/lv1_session.py` `_forked_tool_tasks` | `[x]` `tests/test_lv1_v3_runtime.py` 単体 PASS |
