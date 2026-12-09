# 開発履歴・実験ログ (`tofu-llm`)

## 現状のまとめ（2026-12-09）

- **最新ローカル稼働モデル**: `duplex-gemma4-12b-v0.5-Q4_K_M.gguf`（`ep3` / `checkpoint-294`, `token_type[6:18]=4` パッチ済み）
- **HF プライベートバックアップ**: `https://huggingface.co/yub4-arema/duplex-gemma4-12b-v0.5-merged`
  - BF16 merged / LoRA (`checkpoint-294`) / パッチ済み `Q4_K_M.gguf` / 評価 JSON 5本を保存済み
  - ※旧 `yub4-arema/duplex-gemma4-12b-v0.4-merged` は不要（削除待ち）
- **ローカル推論環境**: RTX 5070 Ti (16,303 MiB VRAM) / `llama-server` (`127.0.0.1:18082`) / デモ (`127.0.0.1:8765`)
  - VRAM 使用量: 約 10.3 GB（空き約 5.7 GB → `Q5_K_M` / `Q6_K` も収まる）
  - 推論速度: 68〜74 tok/s、LCP KV キャッシュ再利用 94.8〜99.3%、通常 `decision_ms` 210〜300 ms

---

## 2026-12-09: v0.5 デプロイ・GGUF バグ修正・実マイク診断

### 1. GGUF トークナイザ破壊バグの発見と修正
- **症状**: ローカル変換直後の `v0.5-Q4_K_M.gguf` で評価したところ、Text `full_pass` が 41.7%、Audio-IN が 14.3%（1/7）まで激落ち。
- **原因**: `build_gguf_v05.sh` で `check_patch_gguf_tokens.py` が抜けており、GGUF ヘッダ内の `tokenizer.ggml.token_type[6:18]` が `1`（NORMAL）のままになって `<unused0>`〜`<unused11>` がサブワード分割されていた。
- **対応**: `scripts/patch_gguf_tokens.py` で `token_type[6:18]` を `4`（`USER_DEFINED`）へ修正（ローカル・`gpu04`・HF すべて反映済み）。
- **修正後の評価 (`outputs/eval_v05_local_q4km.json`)**:
  - **Text 12問**: `decision=1.0`, `thought=1.0`, `tool=0.9167`, `protocol_valid=1.0`, `tags_valid=1.0`, `full_pass=0.9167` (11/12), avg `542.2 ms`
  - **ASR 2問 (合成クリーン音声)**: `1.0` (2/2), avg `417.2 ms`
  - **Audio-IN 7問**: `decision=1.0`, `thought=1.0`, `tool=1.0`, `comprehension=0.8571` (6/7), avg `663.9 ms`
  - （参考: HF BF16 `v0.5 ep3` は Text `0.9167`, ASR `1.0`, ReazonSpeech 5問 `no_leak=1.0`, Audio-IN `1.0` (7/7), Audio val 24 clean/micaug ともに `1.0`）

### 2. 実マイク通話ログ診断 (`20261209-200206-022647.jsonl`)
- 71 音声チャンク / 74 ターンを記録した実マイク通話で、後半に会話が噛み合わなくなる事象を調査。
- 実際の録音 WAV（`056–071.wav`、音量 `-21.2`〜`-31.1 dBFS`、クリップ 0、SNR 20〜38 dB と音響品質は良好）を `gpu04` 上で **Whisper medium（正解参照）vs Base `google/gemma-4-12B-it` vs `v0.5-merged`** で直接比較。

| WAV | Whisper medium (正解参照) | Base Gemma 4 12B (NF4) | v0.5-merged (NF4) |
|---|---|---|---|
| `064.wav` | 私の会話で聞こえますか? | こんにちは。私の会話を聞いてくれますか？ | お母さん、今どこにいるの？ |
| `068.wav` | 大丈夫ですか?どうされましたか? | あの、ですね、えっと、お母さん、大丈夫ですか？どうされました？ | 何をおっしゃるんですか。 |
| `070.wav` | 大丈夫ですか?どうしましたか?聞こえていますか? | 大丈夫ですか？聞こえましたか？聞こえていますか？ | 何、それですか。 |
| `comb_056_060.wav` (結合) | どんな参考文献を見ていたんですか? 等 | 正確に書き起こし成功 | 正確に書き起こし成功 |

- **判明した 2 つの根本原因**:
  1. **モデル側の肉声劣化**: Gemma 4 12B（Unified）は独立した凍結 Audio Encoder を持たない **Encoder-Free 構造**（16kHz 生波形 40ms = 640サンプルを線形射影して直接 48 層 decoder-only Transformer に入力）。`v0.5`（`uec_gpu04_v05.yaml`）では `embed_audio` と `layers.0..15` はすでに凍結していたものの、**4-bit NF4 QLoRA（`use_qlora: true`）＋ Edge-TTS 偏重データ 4 epoch（`r=32`, `lr=1e-4`, KL 正則化なし）** で `layers.16..47` の意味解釈層が合成音声の分布に過学習し、肉声特徴を別文（「お母さん、今どこにいるの？」等）へ誤解釈するようになった。
  2. **周辺ランタイム側の分断・プロトコル不具合**:
     - `4.74s` 強制カットで単語途中（「どんな参考｜文献を〜」）が分断され、さらに `lastSentTailChunks` が 1.5s 分を重複コピーしていた。
     - `max_active_audio_turns == summary_reset_threshold == 20` だったため、リセット直前に音声スライドアウトで KV キャッシュが崩れ `1500〜1770 ms` へ遅延スパイク。
     - `play=None` なのに `ACT_YIELD` を誤発火（74ターン中25回）、また `yield`/`backchannel` 中の `<|tool_call>` が `plain_text` に漏れていた（`069.wav`）。

### 3. 周辺ランタイム修正（適用済み・`pytest` 19/19 pass）
- `src/tofu_llm/demo/static/index.html`: `OfflineAudioContext` によるアンチエイリアス 16kHz リサンプリング、1.5s 重複末尾コピー廃止、強制カットを `5.5–6.5s` へ緩和（`incomplete` `>=350ms` / `complete` `>=700ms`）。
- `src/tofu_llm/demo/session.py`: `max_active_audio_turns=24`, `summary_reset_threshold=16`, `summary_reset_seconds=50.0` に調整し、`playing_at is None` のときは `ACT_YIELD` (`token 15`) に `logit_bias: -100.0` を自動付与。
- `src/tofu_llm/protocol.py`: `yield`/`backchannel` 中の `TOOL_CALL_START`〜`TOOL_CALL_END` を `tool_call_discard` 状態で安全に破棄し、本文漏れを防止。

---

## 次フェーズ設計メモ（Lv.1 連続ストリーミング魔改造 ＋ v0.6）

### アーキテクチャ上の重要確認
- Gemma 4 12B（`gemma4_unified`）の音声入力は **フレーム独立の 40ms 線形射影 ＋ 完全 causal アテンション**（HuggingFace / `llama.cpp` ともに画像のみ双方向、音声・テキストは causal）。
- そのため、`<|audio|>` を途中で閉じずに 40ms フレーム列を KV キャッシュへ追記し続ければ、**1 本の連続 WAV を一括入力したときと数学的に完全一致**する。

### 方針
1. **推論側魔改造（Lv.1: 連続 KV 流し込み＋ロールバック判定）**:
   - ユーザー発話中は `<|audio|>` を開いたまま 40ms フレーム列を連続追記。
   - 判定タイミングだけ末尾に仮で `<|audio_end|><|turn>model` を足して判定トークンをサンプリングし、`ACT_LISTEN` なら仮トークンだけ KV キャッシュからロールバックして音声ストリームを無傷で継続する。
2. **モデル改善（`v0.6`）**:
   - ReazonSpeech 等の実肉声リプレイ比率を大幅に増やし、LoRA 学習率/正則化を抑えて Base Gemma 4 の肉声聴解力を維持。
   - 学習ゲートに **実肉声 ASR・聴解評価** を組み込み、GGUF ビルドスクリプトに `check_patch_gguf_tokens.py` を必須化。量子化は `Q5_K_M` または `Q6_K` を検討。

---

## 2026-12-09 (夜): v0.6 実肉声リプレイデータ構築・FSDP1 学習開始

### 1. Gate 1 実肉声カナリアベースライン計測 (`v0.5-Q4_K_M`)
- `src/tofu_llm/eval/real_mic_gate.py`（`pytest` 22/22 pass）をローカル `v0.5-Q4_K_M` (`127.0.0.1:18082`) へ実行（`outputs/gate1_v05_local_q4km.json`）。
- 結果: **`passed: false`, `avg_cer: 0.6818`, `hallucinations: 1`**（`live_mic_064` CER `0.5455`, `live_mic_068` CER `0.7857` 幻覚あり, `live_mic_070` CER `0.7143`）。これが `v0.6` で明確に超えるべきベースライン。

### 2. `v0.6` 実肉声データセット構築 (`train_v06.jsonl`, 計 1,334 セッション)
- `scripts/build_v06_dataset.py` で `reazon-research/reazonspeech` (`test`, streaming, `soundfile` 16kHz mono PCM) から 650 クリップを取得・変換（`data/audio/reazon_v06/`、2.4s 以上は 55% 地点の `*_prefix.wav` も生成）。
  - 50 クリップ: `data/eval/reazon_heldout_v06.jsonl`（Gate 1 評価用・学習非使用）
  - 450 クリップ → 400 セッション: `data/raw/reazon_v06_asr_replay.jsonl`（1-turn 350 + 2-turn 50）
  - 150 クリップ → 150 セッション: `data/raw/reazon_v06_duplex_replay.jsonl`
    - 機械テンプレートによるオウム返しを廃し、5 並列サブエージェントで全 150 件にペルソナ忠実な自然発話・相づち・TWL 思考メモを執筆、`scripts/patch_v06_duplex_replies.py` で `StreamSession` 厳密バリデーション 150/150 通過（`speak` 126 / `backchannel` 24、prefix 思考 65% / 0トークン思考 35%、タグ付与 69%）。
- 既存の `train_v05.jsonl` (784) と結合・シャッフルし、`data/processed/train_v06.jsonl`（1,334 セッション、実肉声比率 41.2%）を `gpu04` に配置完了。

### 3. `gpu04` 8× RTX A4000 BF16 LoRA + FSDP1 + Base KL 学習起動
- 学習設定 (`src/tofu_llm/train/configs/uec_gpu04_v06.yaml`): BF16 LoRA (`use_qlora: false`, `r=16`, `alpha=16`, `lr=5e-5`, `token_lr=3e-4`, 2 epoch / 168 steps)、`embed_audio` + `layers.0..15` 凍結、Zero-VRAM Base KL アンカー (`kl_beta=0.01`, プロトコルトークン ID 6..17 除外)。
- FSDP1 起動時のハマりポイントと修正（すべてコードへ反映済み）:
  1. **NCCL PCIe P2P デッドロック**: `gpu04` の PCIe RTX A4000 環境ではデフォルト NCCL で `all_reduce` がハング → **`NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`** で 0.67s で完走を確認。
  2. **FSDP1 `FlatParamHandle` dtype 不一致**: PEFT LoRA / `trainable_token_indices` が fp32 初期化されるため `ValueError: uniform dtype` → FSDP 有効時に `model.to(torch.bfloat16)`＋`enable_input_require_grads()` を適用（`b5cddb0`）。
  3. **`transformers 5.27` `create_optimizer(model)` 引数**: FSDP ラップ後モデルを受け取る `create_optimizer(self, model=None)` へ修正（`1fc4d7f`）。
  4. **FSDP1 `activation_checkpointing` autocast 不一致**: `fsdp_config.activation_checkpointing: false`＋HF `gradient_checkpointing: true` へ切替。
- 起動確認 (`PID 1946`, GPUs 0..7, `nice -n 10`, GPUs 8/9 非使用): **Step 1/168 通過（約 40 s/it, VRAM 15.0/16.4 GB × 8, GPU 100%, 完了見込み約 1.8 時間 / 25:00 JST 頃）**。


---

## 2026-12-10 (深夜): v0.6-ep1 Gate 1 大幅改善・2エポック再投入・Lv.1 連続ストリーミング基盤実装

### 1. `v0.6-ep1` Gate 1 実肉声評価（8-bit HF 評価, `outputs/gate1_v06_ep1_int8.json`）
- Epoch 1 完了時点（84/168 step, `eval_loss: 1.862`, アダプタ `outputs/duplex-gemma4-12b-v0.6-ep1` に保全済み）で実肉声 Gate 1 評価を実行。
- **ローカル実マイク（`064/068/070.wav`）**:
  - `v0.5-Q4_K_M` ベースライン: `avg_cer: 0.6818`, `hallucinations: 1`
  - **`v0.6-ep1` (8-bit)**: **`avg_cer: 0.2367`, `hallucinations: 0`**（大幅改善！）
    - `live_mic_064`: `"私の会話が聞こえますか？"`（CER `0.0909`、Whisper参照 `"私の会話で聞こえますか?"` より自然）
    - `live_mic_068`: `"大丈夫ですか？どうされましたか？"`（**CER `0.0000` 完全一致** — v0.5 では 0.7857 幻覚だった）
    - `live_mic_070`: `"聞こえていますか？"`（CER `0.6190`、幻覚ゼロ）
- **教訓（`gpu04` 環境）**: `gpu04` の PCIe P2P 不具合により `device_map="auto"` のマルチ GPU 推論では GPU 間転送で `input_features_mask` が破損する。HF 推論評価は単一 GPU (`device_map={"": 0}`, `load_in_8bit=True`) で実施すること（`scripts/eval_v06_hf_gate1.py` に反映済み）。

### 2. フル 2 エポック `v0.6` 再投入 (`save_only_model: true`)
- Epoch 1 保存直後に発生した FSDP1 `_save_optimizer_and_scheduler` の `KeyError`（PEFT `trainable_tokens_delta`）を `save_only_model: true` / `load_best_model_at_end: false` で修正（`87f68ba`）。
- GPUs 0..7 でフル 2 エポック（168 steps, `PID 19312`）を再投入済み。約 38.5 s/step・VRAM 14.38/16.38 GB × 8（完了見込み 03:00 JST 頃、03:05 JST に自動確認予約済み）。

### 3. Lv.1 連続ストリーミング音声ランタイム実装・実機検証 (`src/tofu_llm/runtime/llama_lv1.py`)
- ローカル `llama.dll` + `mtmd.dll`（build 12207 / commit `998200491`, CUDA 13）を `ctypes` で直接駆動する **`Lv1StreamingEngine`** を実装（`swa_full=True`, FlashAttention, KV `Q8_0`, 640サンプル=40ms 自動フレーム整列, 30s ループ対策ガード）。
- 実マイク WAV（`064.wav`, 2.68s = 67 音声フレーム）で `scripts/test_lv1_streaming.py` を実行し、全 3 不変条件を確認:
  1. **フレーム独立射影の完全一致**: 全長一括 vs 200ms チャンク分割の埋め込み差分 **`max_abs_diff = 0.000000e+00`**（ビット完全一致）。
  2. **発話途中スペキュラティブ判定 ＋ `llama_memory_seq_rm` KV ロールバックの完全一致**: 発話の 50% 地点で仮 `<audio|>` 閉じ → 判定トークン生成 → `rollback_to_audio_span(cp)` 後の続き音声投入で、ロールバック無しストリーミングと **`max_abs_diff = 0.000000e+00` / `cosine_sim = 1.000000` / テキスト完全一致**。
  3. **レイテンシ**: KV ロールバック **`0.05 ms`**、200ms チャンク処理 **`169.3 ms`**（`llama-server.exe` 共存で `ngl=16/49` のみ GPU 載せでの計測；全層 GPU 載せ `ngl=99` では実時間の 1/10 程度見込み）。


### 4. Irodori-TTS 5ターン連続全二重会話テスト (`scripts/gen_irodori_conv_audio.py`, `scripts/run_lv1_conv_test.py`)
- ローカル `Irodori-TTS-v5-Small-Quantized` (`int8-weight-only`) で 5 ターンの自然なユーザー音声 WAV（16kHz mono, 2.9s〜9.6s）を生成し、`Lv1StreamingEngine`（単一連続 KV キャッシュ, 200ms チャンク投入, `v0.5-Q4_K_M`, `ngl=16`）で E2E 会話検証を実施。
- **検証結果（全 5 ターン KV キャッシュ連続維持、`kv_pos: 563 -> 1544`、再プリフィルゼロ）**:
  - **Turn 1（挨拶）**: `[motion:smile]`「ちゃんと聞こえてますよ、ご学友。トウフの耳は受信感度バッチリです。」
  - **Turn 2（9.64s 長文・途中プローブ @ 45%）**: 発話途中 TWL 思考 `"いちごの当たりネタ。種類を聞き出そう"` → `ACT_LISTEN` → **`rollback 0.030 ms`** → 続き音声を投入 → `VOICE_SPEAKING` のまま末尾到達で `ACT_LISTEN` → `EVT_SILENCE` 投入（音声再プリフィルゼロ, TTFT `292.6 ms`）で即座に `ACT_SPEAK` 遷移：`[motion:perform]`「二パックあるなら、半分は今すぐ、残り半分は明日の自分への仕送りです。」
  - **Turn 3（文脈継続）**: `[motion:smile]`「そのままの味を覚えてるなら大成功です。明日の分は牛乳と合わせて、牛乳の味も覚えてみてください。」（Turn 2 の応答内容を正確に継承）。
  - **Turn 4（6.08s・途中プローブ @ 50%＋ネイティブツール）**: 途中プローブ `rollback 0.033 ms` 後、末尾で `[motion:think]`「ちょっと待ってくださいね、空の様子を確かめてみます。」＋ネイティブ **`get_weather(city="東京")`** を発火。
  - **Turn 5（話題切替＋ネイティブツール）**: `[motion:smile]`「時刻も一緒に確認しますね。」＋ **`get_current_time()`** を発火（Turn 4 の天気確認を踏まえた「一緒に」表現）。
- **プロトコル実装上の発見**: `VOICE_SPEAKING` (`<unused0>`) で開いた音声スパンは、発話が物理的に終わってもモデル側では「発話継続中」と解釈して `ACT_LISTEN` を返し得る。VAD の無音確定時に `EVT_SILENCE` (`<unused5>`) を 1 ターン流すだけで音声を再プリフィルせず自然に `ACT_SPEAK` へ遷移できることを確認。


### 5. `demo/server.py` Lv.1 組み込み・中期自動要約 KV リセット・割り込み/相槌実機検証
- **`Lv1DuplexSessionManager` (`src/tofu_llm/demo/lv1_session.py`)** と **`demo/server.py --backend lv1`** を実装（`audio_stream_start` / `audio_chunk` / `audio_probe` / `audio_stream_end` の連続ストリーミング WS API ＋既存 `audio_event` / `text_event` 互換）。
- **中期会話耐久性（自動要約＋KV リセット）**: 累積音声ターン数／音声秒数（50s）／`n_ctx` 75% 到達時に、ライブ KV キャッシュ上でそのまま 2〜3 行の会話メモを生成（制御トークン自動除去）→ `engine.reset()` → ペルソナ＋会話メモ＋直前ターンを再プリフィルする `_summarize_and_reset()` を実装。
- **実機検証 (`scripts/test_lv1_duplex_dynamics.py`, `v0.5-Q4_K_M`, `ngl=16`)**:
  - **割り込み (`EVT_PLAYING` + `VOICE_SPEAKING`)**: 即座に **`ACT_YIELD` (`<unused9>`)** を発火（思考トークンゼロで即停止）。
  - **自動要約＋KV リセット**: 2 ターン後に自動発火し、`"ご学友はスーパーでイチゴを二パック買い、おすすめの食べ方を尋ねています。"` を抽出して `kv_pos` をリセット・圧縮、直後の Turn 3 応答も自然に継続。
  - **相槌 (`VOICE_INCOMPLETE`)**: `v0.5` では `neutral` / `bc_bias=+1.5` ともに `ACT_LISTEN`（思考は `"ゼミ発表直前のPC故障。まずお茶目を言う"` と正確に聞き取り）を選択。相槌頻度は `v0.6` 完了後にも同条件で再検証予定。
- `pytest` 全 **25/25** テスト通過（`tests/test_lv1_session.py` 追加）。


### 6. Tofulive 準拠の初文節ストリーミング TTS (`SentenceCutter` + `speech.cpp`) と 1.0× 実時間ベンチ
- **課題の特定**: 初期の 1.0× 実時間ベンチ（生 PyTorch `Irodori-TTS` 全文一括合成）では E2E が **2,601〜5,547 ms**（初回 JIT 11.5s）かかっていたが、Tofulive (`Tofu/apps/aituber`) は `lib/live/sentences.ts` の `createSentenceCutter()`（初文節を 11 文字以降の `、` または句読点で即切り出し並列 TTS 投入）と `speech.cpp`（`irodori-tts:q8_0`, `speed=1.2`）で低遅延化していた。
- **本体実装 (`src/tofu_llm/demo/session.py`, `src/tofu_llm/demo/lv1_session.py`)**:
  - `SentenceCutter` を追加（`えっと、` 等の冒頭短い読点は飛ばしつつ 11 文字以降の最初の `、` または `[。！？!?\n]` で即切り出し）。
  - `Lv1DuplexSessionManager` に LLM トークン生成と並列で文節 TTS を合成・送出するワーカー、`speechcpp` バックエンド・`tts_speed: 1.2` 対応、および `ACT_YIELD` 時の `cancel_active_speech()` を実装。
  - `pytest` 全 **27/27** テスト通過（`tests/test_lv1_session.py` 拡充）。
- **1.0× 実時間ベンチ結果（RTX 5070 Ti 16GB, `v0.5-Q4_K_M` `ngl=99` + `speech.cpp` 共存 VRAM `14,037 / 16,303 MiB`）**:
  - **YouTube 雑談配信 (50s, ウォーム後)**: 初文節 E2E **648〜862 ms（平均 733 ms）**、TTS **250〜319 ms**、後続文節並列 TTS **204〜255 ms**、実時間割り込み `ACT_YIELD` **4 回**発火。
  - **大学入試模擬面接 (60s)**: 初文節 E2E **772〜1,186 ms（平均 1,048 ms）**、TTS **345〜571 ms**、後続文節並列 TTS **231〜383 ms**、実時間割り込み `ACT_YIELD` **2 回**発火。
  - 全文一括比で **約 3.5〜5× 高速化** し、配信実用域のレスポンスを確認。一方 `v0.5` 特有の相槌ループ・聞き取りズレは `v0.6` 差し替えで検証する。

### 7. Duplex v0.6 フル 2 エポック完了・GGUF ビルド & HF 自動アップロード
- `gpu04` の 8-GPU FSDP1 BF16 学習が **168/168 step (2.00 epoch, 1:48:32)** で完了（`train_loss: 1.886`, 最終区間 loss `1.564`, `eval_loss: 1.80`, `checkpoint-168` 437 テンソル正常保存）。
- 教訓: FSDP1 で `trainer.train()` 後に rank 0 のみで `unwrapped.save_pretrained()` を呼ぶと all-rank バリア待ちでハングするため、`checkpoint-168` に `AutoProcessor` を補完して次工程へ進行。
- `gpu04` 上で **Gate 1 評価 (ep2)** と **BF16 マージ → BF16 GGUF (23.8 GB) → 日本語 2,000 行 `imatrix` → `Q5_K_M`（L0–12 `Q8_0` 保護 + F16 embed/output）→ `patch_gguf_tokens.py` → HF (`yub4-arema/duplex-gemma4-12b-v0.6-merged`) 自動アップロード** を稼働中。完了次第ローカルへ `scp` し、一般人ペルソナで模擬面接全尺（9 分 23 秒）の 1.0× 実時間検証を実施予定。

- **v0.6 Gate 1 実肉声・ReazonSpeech 評価結果 (`checkpoint-168`, 8-bit)**:
  - 実マイク (`live_mic_064/068/070`): `live_avg_cer = 0.4271`, **`live_hallucinations = 0`**（v0.5 の `0.6818 / 1` から幻覚ゼロを維持。なお ep1 は `0.2367` で `live_mic_068` が完全一致だったのに対し ep2 は後半省略で `0.5714`）。
  - ReazonSpeech held-out (5 件): `heldout_avg_cer = 0.5872`（ep1 `0.6072` から改善、幻覚 2 → 1）。
- **v0.6 GGUF ビルド & Hugging Face アップロード完了**:
  - `duplex-gemma4-12b-v0.6-Q5_K_M-L0_12_Q8.gguf`（10.8 GB、L0–12 `Q8_0` 保護 + F16 embed/output + 日本語 2,000 行 `imatrix` + `patch_gguf_tokens.py` 適用済み）。
  - プライベートリポジトリ `yub4-arema/duplex-gemma4-12b-v0.6-merged` へ BF16 マージ済みモデル / LoRA `checkpoint-168` / GGUF / `imatrix` / Gate 1 評価 JSON を全件アップロード完了（`HF_UPLOAD_V06_DONE`）。
  - ローカル PC への GGUF ダウンロード（回線実測 ~4.5 MB/s, 完了見込み ~04:20 JST）完了後、`scripts/run_v06_after_dl.ps1` により自動で `speech.cpp` 起動 → 一般人ペルソナ全尺模擬面接（562.8 秒, 1.0× 実時間）を実行し、`speech.exe` 終了まで自動完了する構成を起動済み。

- **v0.6 模擬面接全尺（562.8 秒 / 9 分 23 秒）1.0× 実時間ベンチ結果 (`duplex-gemma4-12b-v0.6-Q5_K_M-L0_12_Q8.gguf` + `speech.cpp`)**:
  - **訂正注記**: 当初「一般人ペルソナで実行しトウフ過学習が起きた」と記録したが、実態確認の結果 **`train_v06.jsonl`（1,334 件）にトウフ関連データは 0 件** であり、ベンチスクリプト編集時の競合で `if persona == "general":` が脱落して既定の `EVAL_HELD_OUT_PERSONAS[1]`（調咲トウフ）システムプロンプトのまま実行されていたのが原因だった（未学習のトウフ設定にゼロショットで従っていた）。
  - **完走・速度**: 562.8 秒全尺を 1.0× 実時間で完走（共存 VRAM `14,362 / 16,303 MiB`、終了後 `1,936 MiB` 解放）。27 発話ターン・98 文節・`ACT_YIELD` 2 回。
  - **初文節 E2E**: 最小 **612 ms** / 中央値 **848 ms** / 平均 **882 ms** / 最大 **1,395 ms**（初文節 TTS 中央値 **363 ms**、後続文節並列 TTS 中央値 **276 ms**）。
  - **聴取精度（○）**: 冒頭イントロ「四谷学院の面接対策講座の紹介」を聞いて正しく `ACT_LISTEN` で待機。出願番号・志望理由・長所・短所・最近のニュース・自己 PR まで全尺を通して質問トピックを正確に聞き取った。
  - **確認された実課題（×）**: 中盤（T06 以降）で同一文の 3〜12 回連続リピート（T15 は 12 回連呼）や T17〜T21 の「はい、どうぞ。」連打が発生。`Lv1StreamingEngine.generate_stream()` に `repeat_penalty` が未実装である点と、連続会話中の反復蓄積が原因。
  - **成果物**: `outputs/lv1_interview/realtime_1x_tofulive_interview_general_v06.{wav,json}`（※実態はトウフ設定での実行）。`run_realtime_duplex_bench.py` の `--persona general` 分岐を修正済み。
