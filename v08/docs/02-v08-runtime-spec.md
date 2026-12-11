# Tofu-LLM v0.8 ランタイム詳細仕様（Runtime Architect 調査結果）

対象既存コード（実ファイル検証済み）:
- `src/tofu_llm/runtime/llama_lv1.py`
- `src/tofu_llm/demo/lv1_session.py` (1,385行)
- `src/tofu_llm/demo/session.py` (662行)
- `scripts/run_realtime_duplex_bench.py`

## 1. 現行のロック競合箇所（`src/tofu_llm/demo/lv1_session.py`）
- `feed_continuous_pcm` (`L250–L323`): `self._lock` の内側で `_push_chunk_sync` (`L309`) と `_run_continuous_probe_locked` (`L319–L323`) を直列実行。
- `_run_continuous_probe_locked` (`L385–L545`): `self._lock` 保持中の `finally:` 内で `await fut` (`L535`) に続けて `await tts_worker_task` (`L544`) を待機 → LLM生成＋全句TTS合成の間、`STATE_PLAYING` 遷移と `ACT_YIELD` 検知が物理的に不能。
- `_stream_generate_and_finalize` (`L1026–L1194`): `await tts_worker_task` (`L1194`) で同様のブロッキング。
- `_finalize_action` (`L1247–L1268`, `L1308`): 非ストリーミング TTS と `_summarize_and_reset` をロック内同期実行。

## 2. 3レーン分離アーキテクチャ（`v08/src/`）
- **Lane A (`Audio Ingest & Watermark`, `_ingest_lock`)**: 200ms PCM を非ブロッキング (<0.5ms) で `_ingest_ring` へ格納。`_lookback_pcm`・`_playing_bargein_pcm`・`_played_text_watermark` を管理。
- **Lane B (`KV / LLM Engine Worker`, `_kv_lock` + `ThreadPoolExecutor(max_workers=1)`)**: `llama_context` / `mtmd_ctx` の唯一の所有者。`<turn|>` 到達直後に `_kv_lock` を即解放し TTS 完了を待たない。`ACT_LISTEN` のたびにプローブ用トークンを `seq_rm` で即時KV破棄。
- **Lane C (`Persistent Async TTS Worker`, `_kv_lock` の完全外側)**: `SpeechCancelToken(gen_id, event, active_http_task)`。`ACT_YIELD` 発火時は進行中 httpx を即 abort＋キュー破棄し、Lane B で既再生テキスト末尾まで原子的に `rewind_and_recommit_turn` を実行。

## 3. `ProtocolV3FSM` 挿入仕様（`v08/src/fsm.py` & `llama_engine.py`）
- 挿入位置: `sample_next_token()` (`llama_lv1.py:925–961`) の `logit_bias` 後、`argmax`/softmax 直前に `logit_mask_fn(logits)` を適用（NumPy 配列マスクで `<0.05 ms/token`）。
- Gate 1 ASR 評価は `fsm=None` で完全無制約維持。
- 状態遷移:
  - `THOUGHT`: `{6..17, 48, 49, 100, 105, 106}` 禁止 → `101 (<channel|>)` で `DECISION`
  - `DECISION`: `IDLE/LISTENING` は `{9, 12, 13, 14}` のみ許可、`PLAYING` は `{9, 14, 15}` のみ許可
  - `BODY_SPEAK` / `BODY_BACKCHANNEL`: **`available_tags == []` なら `16 (TAG_START)` を物理マスク**、`available_tools == []` なら `48 (TOOL_CALL_START)` を物理マスク
  - `TAG_BODY`: `max_tag_tokens=8` 到達時は `{17 (TAG_END)}` のみ許可（未閉鎖暴走防止）
  - `TOOL_CALL`: `49 (<tool_call|>)` で復帰

## 4. `v08/src/` 独立モジュール構成（7ファイル）
1. `v08/src/schema.py`（クリーンコピー）
2. `v08/src/protocol.py`（v2分岐除去・Protocol v3純粋化）
3. `v08/src/fsm.py`（新規クリーンルーム）
4. `v08/src/runtime_config.py`（`swa_full=True` 起動時アサート、ペルソナ明示注入）
5. `v08/src/llama_engine.py`（`llama_lv1.py` ベース＋FSM・`cancel_event` 拡張）
6. `v08/src/tts_worker.py`（`SentenceCutter`・Zero-Latency Filler Bank・`SpeechCancelToken`・`AsyncTtsWorker`）
7. `v08/src/session_manager.py`（3レーン分離 `V08DuplexSessionManager`）

※ `tofu_llm.data.*` / `tofu_llm.demo.*` / `tofu_llm.eval.*` の import 禁止。
