# Lv.1 推論ランタイム設計 & 実装ステータス (`tofu-llm`)

> **最終更新**: 2026-12-10  
> **対象コード**: `src/tofu_llm/runtime/llama_lv1.py`, `src/tofu_llm/demo/lv1_session.py`, `src/tofu_llm/demo/session.py`  
> **ステータス**: コア KV 流し込み・ロールバックは実装済み／VAD レス連続プローブ・KV 巻き戻し・`repeat_penalty` 等は未実装

本書は、Gemma 4 12B (`gemma4_unified`) の構造仕様に基づく **Lv.1 連続音声推論ランタイム** の設計、厳守すべき禁止ルール、および実装・検証ステータス台帳の正本である。学習レシピ・評価ゲートは `docs/03-training-and-eval.md` を参照すること。

---

## 1. ハード禁止ルール（Red Lines / 自動失格条件）

v0.6 崩壊の再発を防ぐため、以下を例外なしの禁止事項とする。

1. **Shadow VAD の全面禁止**: 推論本体だけでなく、**ベンチマーク・評価スクリプト（`scripts/run_realtime_duplex_bench.py` 等）内であっても**、RMS 閾値（`rms >= ...`）や外部 VAD（Silero VAD 等）による発話区間の切り出し・フィルタリングを入れた時点で自動 FAIL とする。
2. **主観ラベルの使用禁止**: `docs/03-training-and-eval.md` の必須ゲート（Gate 0〜4）すべてに再現可能な PASS 記録が揃うまで、「実戦レベル」「実用可能」「完成」「安定動作」という表現をドキュメント・コミット・報告で使用禁止とする。
3. **未実装の設計を「実装済み」扱いしない**: 下表の `Impl` 列には実在ファイルパスとコミット、`Verified` 列には実測ログ・実音声確認結果がない限りチェックを入れない。

---

## 2. Gemma 4 12B (`gemma4_unified`) の確定仕様

出典: [Gemma 4 Technical Report (arXiv:2607.02770)](https://arxiv.org/html/2607.02770v1), [Gemma 4 12B Developer Guide](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/), [`modeling_gemma4_unified.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py), [`config.json`](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json)

- **Encoder-Free 40ms 独立射影**: 16kHz モノラル生 PCM を 40ms（640 サンプル）単位でフレーム内 `RMSNorm(640)` → `Linear(640, 3840)` のみで投影（25 tok/s）。畳み込み・クリップ全体正規化なし。
- **完全 causal アテンション**: 48 層（`sliding_attention` 40 層 `n_swa=1024` ＋ `full_attention` 8 層）すべてで音声・テキストは完全 causal（画像のみローカル層双方向、[llama.cpp#28318](https://github.com/ggml-org/llama.cpp/issues/28318)）。
- **暗黙の Audio Encoder（L0–12）**: [Harwath et al. (arXiv:2610.24239)](https://arxiv.org/html/2610.24239v1) / [Rahul et al. (arXiv:2611.20954)](https://papers.cool/arxiv/2611.20954) により、L0–12 が音響特徴〜語彙の暗黙エンコーダ、L13–47 が意味・対話層。
- **30 秒の崖**: 単一 `<|audio>...<audio|>` が 30 秒（750 tok）を超えると無限ループ・文字化けが起きる（[llama.cpp#24138](https://github.com/ggml-org/llama.cpp/issues/24138)）。単一スパンは **18〜25 秒以内** に分割必須。
- **`swa_full = true` 必須**: `llama.cpp` で `llama_memory_seq_rm` による末尾 KV ロールバックを安全に行うには `ctx_params.swa_full = true` が必須（[llama.cpp#29045](https://github.com/ggml-org/llama.cpp/issues/29045)）。

---

## 3. ターゲット推論基盤（RTX 5070 Ti 16GB / Windows）

旧 `llama-server` HTTP API 構成は廃止し、以下を唯一のターゲット基盤とする：

- **LLM エンジン**: `llama.dll` + `mtmd.dll`（`llama.cpp` build `12207`, CUDA 13）を直接駆動する `Lv1StreamingEngine`（現行 Python `ctypes`、安定後に必要なら薄い C++ ワーカーへ昇格）。
- **音声出力（Tofulive 準拠）**: `SentenceCutter`（初文節 11 文字以降の `、` または `[。！？!?\n]` で即切り出し）＋ `speech.cpp`（`irodori-tts:q8_0`）並列合成＋`ACT_YIELD` 時の 3 段即時キャンセル（再生停止・待機キュー破棄・LLM ストリーム中断）。
- **VRAM 予算（16,303 MiB 上限）**: `Q5_K_M`（L0–12 `Q8_0` 保護）全層 GPU + `n_ctx=4096` + `swa_full=true` + `speech.cpp` 共存で約 14.3 GiB（実測・OOM なし）。

---

## 4. 実装・検証ステータス台帳（Spec / Impl / Verified）

| 機能・要件 | Spec（設計根拠） | Impl（実コード・コミット） | Verified（実測・事実） |
| :--- | :--- | :--- | :--- |
| 40ms 連続 KV 流し込み＋`swa_full=true` ロールバック | `01-protocol.md` §4 | `[x]` `src/tofu_llm/runtime/llama_lv1.py` (`ae53936`) | `[x]` `test_lv1_streaming.py`: 全長一括 vs 200ms 分割・50% ロールバックで `max_abs_diff = 0.0`、rollback `0.03–0.05ms` |
| 初文節ストリーミング TTS (`SentenceCutter` + `speech.cpp`) | 本書 §3 | `[x]` `demo/session.py`, `demo/lv1_session.py` (`00c1a01`) | `[△]` 速度は初文節 E2E 中央値 848ms 確認済みだが、**`speed=1.2` で謎言語崩壊（01:49/02:34/03:30）が発生・未解決** |
| 中期自動要約＋KV リセット | `01-protocol.md` §4 | `[x]` `demo/lv1_session.py` `_summarize_and_reset()` (`f23eafc`) | `[x]` `test_lv1_duplex_dynamics.py` で単体発火・文脈継続確認済み（長尺実音声での連続耐久は未検証） |
| **VAD レス連続ストリーム＋定期プローブ** | `01-protocol.md` §1, §4 | `[ ]` **未実装**（`run_realtime_duplex_bench.py` は依然 `rms >= 0.018` の RMS VAD を使用中） | `[ ]` 未検証 |
| **サンプラ `repeat_penalty`＋反復打ち切り** | v0.6 ポストモーテム | `[ ]` **未実装**（`llama_lv1.py` `generate_stream()` に未搭載） | `[ ]` 未検証（未実装のため 3〜12 連呼ループ発生） |
| **割り込み（`ACT_YIELD`）時 文節ウォーターマーク KV 巻き戻し** | `01-protocol.md` §4 | `[ ]` **未実装**（`cancel_active_speech()` は TTS 停止のみで KV に未再生テキストが残留） | `[ ]` 未検証 |
| **18〜25 秒スパン自動分割（30 秒の崖対策）** | 本書 §2 / `01-protocol.md` §4 | `[ ]` **未実装** | `[ ]` 未検証 |
| **TWL 消失対策（Forked-Slot 2 相コミット）** | `01-protocol.md` §4 | `[ ]` **未実装** | `[ ]` 未検証 |
| **プロトコル v3 移行（VAD 由来入力タグ撤廃）** | `01-protocol.md` §2 | `[ ]` **未実装**（`protocol.py` は旧 v2 のまま） | `[ ]` 未検証 |
