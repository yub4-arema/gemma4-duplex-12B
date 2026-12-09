# 学習・データ・量子化プラン (`tofu-llm` / Audio-IN → Text-OUT Duplex v2)

## 1. ベースモデルと出力アーティファクト

- **学習ベースモデル**: `google/gemma-4-12B-it`（`Gemma4ForConditionalGeneration` + `AutoProcessor`）
  - 統合マルチモーダル（音声エンコーダ統合・decoder-only）モデルに対し、テキスト部・音声投影部を含む `all-linear` LoRA ＋ 制御トークン 12 行（`trainable_token_indices={"embed_tokens": [6..17]}`）を同時学習する。
- **正本（Primary Artifact）**: PEFT LoRA アダプタ（`r=32, lora_alpha=64`, `target_modules="all-linear"`, `trainable_token_indices={"embed_tokens": [6..17]}`）
- **ローカル推論用（Secondary Artifact）**: `merge_and_unload()` → `convert_hf_to_gguf.py` → `llama-quantize` の 1 本 GGUF（＋ `mmproj-gemma-4-12B-it-BF16.gguf`）。
  - 自宅 PC（RTX 5070 Ti 16GB、`llama-server`）で `ctx=8192〜32768, KV=q8_0` 構成に載る。

### RTX 5070 Ti ローカル実測ベンチマーク（2026-12-08 計測）

`gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-gemma-4-12B-it-BF16.gguf`（`llama-server`, `ctx=8192`, `fa=on`, `KV=q8_0`）での実測値：

| 指標 | 実測値 | 備考 |
|---|---|---|
| VRAM 使用量 | **9.56 GB / 16.3 GB** | `qwen3-asr` 不要になり `Irodori-TTS` と余裕で共存可能 |
| 単発音声チャンク TTFT | **121.4〜138.4 ms** | 0.5s / 1.0s / 1.5s / 2.0s / 3.0s すべて 140 ms 未満 |
| 音声トークン消費量 | **約 25 tok/s** | 1.0s チャンク ≒ 25 トークン（非常に軽量） |
| テキスト生成速度 | **80.5〜82.2 tok/s** | 12 単語の発話なら約 0.25〜0.4 秒で完了 |
| 音声履歴の累積影響 | **+6〜8 ms / チャンク** | Turn 2 (`114 ms`) → Turn 15 (`232 ms`)。完了した音声ターンをテキストへコンパクションすれば **120〜150 ms 台を維持可能** |

> **量子化の重要注意点**:
> 1. `llama.cpp` の動的 `--lora` は `embed_tokens` 更新を含むアダプタをそのまま読めないため、GGUF 運用は必ずマージ後に行う。
> 2. 新設した 12 個の `<unused0>`〜`<unused11>` 埋め込みベクトルが 4-bit 量子化で潰れるのを防ぐため、`llama-quantize` では `--token-embedding-type f16`（または `q8_0`）を指定し、かつ対話データによる `imatrix` を用いる。

---

## 2. 計算環境の役割分担

| マシン | GPU / VRAM | 役割 |
|---|---|---|
| **Google AI Pro Colab**（MCP 接続済み） | A100 40GB / L4 24GB | **最速プロトタイプ検証**。v0.1 スモーク学習（音声＋テキスト混在データ）、ハイパラ確認、HF マージ検証 |
| **自宅 PC (Windows)** | RTX 5070 Ti (16GB) | プロトコル開発、スクリプトでの会話台本合成＋`Irodori-TTS` 等による 16kHz WAV 音声レンダリング、GGUF 量子化、`llama-server`（`--mmproj`）での実測ベンチマーク・`Irodori-TTS` 結合テスト |
| **UEC サーバー A** | NVIDIA RTX A4000 × 8 (16GB×8=128GB) | **本学習環境**。BF16 LoRA + DeepSpeed ZeRO-3 または 8-GPU QLoRA DDP で v1.0 フル学習 |
| **UEC サーバー B** | RTX 3080 × 8 | アブレーション実験、ローカル大型モデルでの台本合成補助 |

---

## 3. データ設計（Audio-IN / Think-While-Listening / Async Tool Use）

1. **まず台本（`StreamSession` JSONL）を合成**し、次に **`tofu_llm.data.render_audio`** で発話チャンクを **16kHz モノラル PCM WAV**（`Irodori-TTS` / OpenAI 互換 `/v1/audio/speech` 等）へ変換する。
2. **学習時のハイブリッド表現（Active Audio 75% ＋ Compacted Text 25%）**:
   - 各セッションの大部分の発話イベント（約 75〜80%）を `<|audio|>`（生音声 WAV）で与え、残りの約 20〜25%（および過去の畳み込み済み履歴パターン）をテキスト `<unused0..3>{text}` として残す。
   - これにより「直近は生音声 `<|audio|>`、古いターンはテキスト要約」という低遅延ランタイム運用が 100% 学習分布内に収まる。

### 目標データ量（段階的スケール）
- **v0.1 パイロット（まず Colab で貫通＆実機体感）**: 300〜600 セッション（約 4,000〜8,000 ターン）
- **v0.5 実用ベータ**: 2,000〜3,000 セッション（約 25,000〜40,000 ターン）
- **v1.0 フル品質**: 6,000〜10,000 セッション（約 80,000〜120,000 ターン）

### シナリオ配分（推奨バランス）

| カテゴリ | 割合 | 学習させたい挙動 |
|---|---:|---|
| **通常フルデュプレックス＋聴きながら思考** (`think_while_listening`) | 35% | `VOICE_SPEAKING` / `INCOMPLETE` 中の `ACT_LISTEN` で 20〜50 文字の口語メモを書き、`VOICE_COMPLETE` 到着時は **思考 0 文字で即 `ACT_SPEAK`** |
| **非同期 Tool Use** (`async_tool_use`) | 25% | ① 繋ぎ喋り＋`<|tool_call>`（Speak-While-Calling） ② 聴きながら先読み `<|tool_call>`（Speculative Call-While-Listening） ③ `<|tool_response>` 到着後の自然回答 ④ ツール不要時に無駄打ちしない判断 |
| **割り込み・オーバーラップ制御** (`barge_in_overlap`) | 20% | `EVT_PLAYING` + `VOICE_SPEAKING` → 0 文字即 `ACT_YIELD`、`EVT_PLAYING` + `VOICE_BACKCHANNEL` → 止めずに `ACT_LISTEN` 継続、遮られた発話の続き認識 |
| **相づち・沈黙からの切り出し** (`backchannel_silence`) | 10% | `VOICE_INCOMPLETE` での軽快な `ACT_BACKCHANNEL`、`EVT_SILENCE` での自然な話題振り、急な単発質問での 10〜25 文字マイクロ思考→`ACT_SPEAK` |
| **多様性・一般会話リプレイ＆タグ汎化** (`general_diversity`) | 10% | 複数ペルソナ・複数話者音声・多様な演出タグ体系（`style:*`, `emotion:*`, `motion:*`, `sfx:*` 等）を混ぜ、過学習と一般知能退行を防ぐ |

---

## 4. 学習レシピ（重要ハイパーパラメータ）

1. **マルチモーダル Tokenization & Loss Masking**:
   - `AutoProcessor` が `<|audio|>` プレースホルダを複数トークンへ展開した後の `input_ids` に対し、`build_labels_and_decision_mask()` で `<|turn>model\n<|channel>thought\n` 以降〜`<turn|>` までを学習対象にし、それ以外を `-100` でマスクする。
2. **行動判断トークンの重み付け**:
   - `<channel|>` 直後の 1 トークン（`ACT_SPEAK` / `ACT_BACKCHANNEL` / `ACT_LISTEN` / `ACT_YIELD`）に対して `decision_loss_weight = 2.0` を掛け、ターンテイキング判断の精度を最優先する。
3. **初期化と学習率**:
   - `<unused0>`〜`<unused11>` の初期埋め込みは全語彙の平均埋め込み（mean embedding）で初期化し、学習初期の勾配不安定を防ぐ。
   - LoRA (`r=32, alpha=64`, `target_modules="all-linear"`) + `embed_tokens` 12 行: `lr = 1.5e-4`, cosine schedule, warmup 5%。
4. **KV キャッシュと学習時シーケンス設計**:
   - 学習サンプルでも過去ターンの短い思考メモを削らず保持したマルチターンとして学習し、推論時の Append-Only KV キャッシュ運用と一致させる。

---

## 5. 評価指標（Eval First）

学習のたびに `src/tofu_llm/eval/run_eval.py` でベースモデル（学習前）と学習後を定量比較する。

1. **Turn-Taking Decision F1（4 クラス）**: `ACT_SPEAK` / `ACT_BACKCHANNEL` / `ACT_LISTEN` / `ACT_YIELD` の正答率（特に `ACT_YIELD` 再現率と相手相づち時の誤停止率）。
2. **Think-While-Listening 規律スコア**: `ACT_YIELD` および聴きながら思考済み `ACT_SPEAK` での 0 文字思考率、ならびに思考長の暴走ゼロ。
3. **Async Tool Use 精度**: Gemma 4 ネイティブ `<|tool_call>` 構文の妥当率、Speak-While-Calling／Speculative Call-While-Listening 精度、過剰発火なし。
4. **Tag & TTS 安全性**: TTS 向け純テキストへのタグ文字列・制御トークン漏洩率 **0%**、未知タグ体系・未知ツールへの汎化。
5. **実測レイテンシ（RTX 5070 Ti / `llama-server --mmproj`）**: Audio-IN 1 トークン判定 TTFT が **150ms 以内**。
