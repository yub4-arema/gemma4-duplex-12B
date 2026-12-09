# Gemma 4 12B 深掘り設計書 & v0.6 / Lv.1 ロードマップ

作成日: 2026-12-09  
正本リポジトリ: `https://github.com/yub4-arema/gemma4-duplex-12B`

本書は、Gemma 4 12B Unified（`gemma4_unified`）の公式仕様・実装コード・メカニズム解析論文・`llama.cpp` 実装を裏取りした上で、**Audio-IN → Text/Tag-OUT 全二重対話（調咲トウフ）** を RTX 5070 Ti (16GB) ＋ UEC A4000×8〜10 環境で達成するための最終設計をまとめる。

## 1. Gemma 4 12B (`gemma4_unified`) の確定仕様

出典: [Gemma 4 Technical Report (arXiv:2607.02770)](https://arxiv.org/html/2607.02770v1), [Gemma 4 12B Developer Guide](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/), [`modeling_gemma4_unified.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py), [`config.json`](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json)

- **Encoder-Free 音声入力（完全フレーム独立）**:
  - 16kHz モノラル生 PCM（`float32` `[-1, 1]`）を **40ms = 640 サンプル** ごとに重複なしで分割（25 tok/s）。
  - `Gemma4UnifiedMultimodalEmbedder`: `Gemma4UnifiedRMSNorm(640, eps=1e-6, with_scale=False)`（フレーム内 `dim=-1` のみ正規化）→ `Linear(640, 3840, bias=False)`。
  - 畳み込み・メル変換・クリップ全体正規化は一切ないため、**フレーム境界の歪みゼロで逐次エンコード可能**。
- **アテンション構造と KV キャッシュ**:
  - **48 層** = `sliding_attention` 40 層（`sliding_window = 1024` ≒ 40.96 秒）＋ `full_attention` 8 層（層 5, 11, 17, 23, 29, 35, 41, 47、5:1 比率）。
  - **音声・テキストは全 48 層で完全 causal**（画像ブロックのみローカル層で双方向、`llama.cpp` PR `#21824` / [Issue #28318](https://github.com/ggml-org/llama.cpp/issues/28318)）。
  - Global 層は `attention_k_eq_v = true`（K=V 共有）＋ p-RoPE（`p=0.25, theta=1M`）。12B では層間 KV 共有は `num_kv_shared_layers = 0`。
- **音声特殊トークンと配置制約**:
  - `<|audio>` (`256000`) / `<|audio|>` (`258881`) / `<audio|>` (`258883`)。
  - **配置ルール**: 12B ではユーザーターン内の **テキストの後に音声** を配置する（逆順は認識劣化、[llama.cpp#24138](https://github.com/ggml-org/llama.cpp/issues/24138)）。
  - **30 秒の崖**: 単一 `<|audio>...<audio|>` が 30 秒（750 トークン）を超えると、HF BF16 でも `llama.cpp` でも無限思考ループ・文字化けが起きる（[llama.cpp#24138](https://github.com/ggml-org/llama.cpp/issues/24138)）。単一スパンは **20〜25 秒以内** に収める。
- **暗黙の Audio Encoder は Layer 0〜12**:
  - [Harwath et al. (arXiv:2610.24239)](https://arxiv.org/html/2610.24239v1) および [Rahul et al. (arXiv:2611.20954)](https://papers.cool/arxiv/2611.20954) により、L0–3 がメルフィルタバンク相当、L4–8 がピッチ・話者・有声性・音素、L9–11 が語彙・音素境界、**L12 までがモダリティ独立の暗黙 Audio Encoder** であることが判明。
- **MTP（Multi-Token Prediction）**:
  - `google/gemma-4-12B-it-assistant`（400M / 4層、VRAM +約 760 MiB）で `--spec-type draft-mtp --spec-draft-n-max 2` により生成速度 1.5〜2.2 倍（`llama.cpp` `b11548+` でマルチモーダル併用修正済み、[Unsloth MTP Guide](https://unsloth.ai/docs/models/mtp)）。

## 2. 推論ランタイム設計（Lv.1 連続 KV 流し込み＋ロールバック）

### ローカル環境の実測確認（2026-12-09）
- Windows RTX 5070 Ti (16,303 MiB VRAM) に **`llama.cpp` build `12207` (`commit 998200491`, CUDA 13)** が導入済み（`$env:LOCALAPPDATA\Programs\llama.cpp\current\`）。
- `llama.dll` (3.85 MB) / `mtmd.dll` (2.22 MB) / `llama-imatrix.exe` / `llama-quantize.exe` がすべて同梱されており、まずは **Python `ctypes` で `llama.dll` + `mtmd.dll` を直叩きする最小プロトタイプ** で即検証し、安定後に薄い C++ ワーカーへ昇格できる。

### Lv.1 コアループ（`swa_full = true` 必須）
- `llama-server` の HTTP API は毎回 `<audio|>` を閉じ、`/v1/realtime` も 12B (`PROJECTOR_TYPE_GEMMA4UA`) 未対応（[llama.cpp#32760](https://github.com/ggml-org/llama.cpp/issues/32760)）。
- また `swa_full = false`（デフォルト）だと `llama_kv_cache_iswa::seq_rm()` でキャッシュ不整合バグが出る（[Issue #29045](https://github.com/ggml-org/llama.cpp/issues/29045), [Discussion #27213](https://github.com/ggml-org/llama.cpp/discussions/27213)）。
- **`ctx_params.swa_full = true` (`--swa-full`)** を有効にすることで、末尾ロールバック `llama_memory_seq_rm(mem, 0, rollback_pos, -1)` が `kv_base` / `kv_swa` 双方で厳密・安全に動作する（`q8_0` KV での追加 VRAM は約 0.5〜1.0 GB）。
- **処理手順**:
  1. ユーザー発話開始時に `<|turn>user\n<unused0><|audio>` を一度だけ decode。
  2. 160〜500ms ごと（4〜12 フレーム × 640 float32）に `mtmd_bitmap_init_from_audio` → `mtmd_tokenize` → `MTMD_INPUT_CHUNK_TYPE_AUDIO` のみ抽出 → `mtmd_encode_chunk` → `mtmd_get_output_embd` で `(n_frames, 3840)` を取得し、`llama_batch.embd` で KV キャッシュへ連続追記。
  3. 判定タイミングだけ `rollback_pos = n_past` を保存して `<audio|><turn|>\n<|turn>model\n<|channel>thought\n` を仮 decode し、`ACT_*` を判定。
  4. `ACT_LISTEN` なら `llama_memory_seq_rm(mem, 0, rollback_pos, -1)` で仮トークンを消し、`<|audio>` を開いたまま次のフレームへ繋ぐ。

### 3 つの設計地雷への対策（必須仕様）
1. **TWL 消失対策（Forked-Slot 2相コミット）**:
   - Slot 0（正本音声ストリーム）には `ACT_LISTEN` や途中思考を一切コミットしない。
   - 途中プローブで `<|tool_call>` が出た場合、オーケストレータ側で非同期実行して結果をバッファし、`ACT_SPEAK` 確定時に `<audio|>` の直後に `<|tool_call>`＋`<|tool_response>` を正規スキーマで一括注入する。
2. **割り込み（`ACT_YIELD`）時の未来テキスト汚染対策（文節ウォーターマーク巻き戻し）**:
   - Irodori-TTS へ 10〜25 文字の文節チャンクで流し、再生完了済みチャンク位置を追跡。
   - `ACT_YIELD` 発火時は TTS を即時フェードアウト停止し、KV を当該発話の開始位置 `kv_turn_start` へ戻して **実際に再生されたテキスト＋中断マーカーだけ再 prefill**（10ms 未満）してから割り込み音声を繋ぐ。
   - 再生中の入力は「エコー無視 / 相づち継続 / 割り込み譲歩」の 3 値で判定する。
3. **30 秒超発話・長時間通話対策**:
   - 単一 `<|audio>` が 18〜25 秒に達したら最初の微小ポーズ（>120ms）で `<audio|>` を閉じて新規スパンへ分割。
   - 2〜3 ターン古い音声はテキスト要約へ脱水し、長時間通話でも VRAM と遅延を一定に保つ。

## 3. `v0.6` 学習・量子化・評価ゲート設計

### 学習レシピ（`v0.5` の失敗を踏まえた刷新）
1. **BF16 LoRA ＋ 暗黙 Audio Encoder 凍結**:
   - `use_qlora: false`（公式ガイド [Audio fine-tuning with Gemma 4](https://gemma.ai/tuning/audio-qlora/) の通り、4-bit NF4 QLoRA は音声精度を落とすため BF16 + ZeRO-3 / FSDP へ移行）。
   - `exclude_modules` で `embed_audio` / `embed_vision` / `layers.0..15`（最低でも `layers.0..12`）を凍結し、上位層のみ `r=16, lora_alpha=16, lr=5e-5, epochs=2`（0.25 epoch ごと評価）で保守的に学習。
2. **肉声リプレイ 40–50% ＋ Zero-VRAM KL 正則化**:
   - 構成目標: 肉声 ASR 20%（ReazonSpeech / Common Voice JA / JVS）＋ 肉声会話 QA 15% ＋ 実肉声 Duplex スライス 15% ＋ 多話者合成 Duplex（100% RIR/ノイズ/マイクEQ 拡張）50%。
   - リプレイバッチに対して `with model.disable_adapter():` で Base ロジットを取り、KL ペナルティ（$\beta \in [0.005, 0.02]$, [arXiv:2512.22337](https://arxiv.org/html/2512.22337v1)）を付与して肉声忘却を抑制。
3. **Lv.1 整合のマルチプレフィックス形式**:
   - 細切れチャンクの直列連鎖ではなく、1 本の連続発話 $A[0..T]$ の複数プレフィックス（`[0..t1] -> ACT_LISTEN`, `[0..t2] -> ACT_BACKCHANNEL`, `[0..T] -> ACT_SPEAK`）および再生中 `EVT_PLAYING` の相づちスルー／割り込み譲歩で学習。

### 量子化と自動評価ゲート
- **量子化**: 日本語＋制御タグの `imatrix`（[GIPU 検証](https://gipu.app/gemma4_ud_japanese_press_release.html)）＋ **`Q5_K_M` ベースで L0–12 と `token_embd` を `Q8_0` 保護**（`--tensor-type "blk\.([0-9]|1[0-2])\..*=q8_0"`, 約 9.3 GB）。`mmproj` は BF16/F16 固定。ビルドスクリプトに `check_patch_gguf_tokens.py`（`token_type[6:18]=4`）を必須組み込み。
- **3 段階評価ゲート（デプロイ必須条件）**:
  - **Gate 1（実肉声聴解カナリア）**: `064.wav` / `068.wav` / `070.wav` を含む未見実マイク WAV 群で Base 比 $\Delta\text{CER} \le +1.5\text{ pp}$、無関係ハルシネーション 0%。
  - **Gate 2（日本語 Duplex 制御）**: ポーズ待機 (`ACT_LISTEN`) ≥ 90%、発話終了 (`ACT_SPEAK`) F1 ≥ 90%、再生中相づちスルー ≥ 90%、割り込み譲歩 ≥ 85%、非同期ツール JSON ≥ 95%。
  - **Gate 3（量子化劣化チェック）**: GGUF vs BF16 の $\Delta\text{CER} \le +0.5\text{ pp}$。

## 4. 開発フェーズ

- **Phase 0（完了）**: GitHub (`yub4-arema/gemma4-duplex-12B`) 連携、ドキュメント整備、旧一時ファイル掃除。
- **Phase 1（着手中）**:
  - `src/tofu_llm/eval/real_mic_gate.py`（Gate 1 実肉声評価ハーネス）実装。
  - `src/tofu_llm/runtime/llama_lv1.py`（ローカル `llama.dll` + `mtmd.dll` build 12207 を使った **Lv.1 連続 40ms 流し込み＋`swa_full=true`＋`llama_memory_seq_rm` ロールバック** の最小疎通プロトタイプ）実装・RTX 5070 Ti 実機検証。
- **Phase 2**: `train_lora.py` に KL 正則化リプレイ＋`v0.6` BF16 設定 (`uec_gpu04_v06.yaml`) を追加し、`gpu04` で `v0.6` 学習 → Gate 1–3 通過 → `Q5_K_M` (L0–12 `Q8_0`) 変換・デプロイ。
- **Phase 3**: デモサーバー (`session.py`) へ Lv.1 エンジン＋Forked-Slot TWL＋文節ウォーターマーク割り込みを統合。
