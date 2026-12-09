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
