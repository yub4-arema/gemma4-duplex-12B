# 01. アーキテクチャ・プロトコル・ランタイム仕様

**結論**: 過去実装（`v08`/`v08_1`）の致命的欠陥 5 件を根治したクリーンルーム版 `src/tofu_duplex/` を構築し、RTX 5070 Ti (16GB) 上で「連続音声対話」と「Tofulive コメント・Thinker 応答」を単一 Gemma 4 12B KV（`:8083`）で処理する。

---

## 1. Gemma 4 12B（`gemma4_unified`）の検証済み前提

| 項目 | 仕様（実モデル GGUF / `modeling_gemma4_unified.py` 確認値） | 運用上の制約 |
| --- | --- | --- |
| 音声入力 | `16 kHz` モノラル float32、**640 サンプル = 40 ms（25 tok/s）** | 外部音声エンコーダなし。毎フレーム `RMSNorm(640, eps=1e-6) -> Linear(640, 3840)` |
| 因果性 | 音声・テキストともに全 48 層で**完全因果マスク**（双方向は画像のみ） | 240ms（6フレーム）ごとの連続 KV 追記が一括入力と数値一致する |
| Attention | 40 層 SWA（`sliding_window=1024`, KV 8 heads×256）+ 8 層 Global（`kv_heads=1, dim=512, k_eq_v=True`） | `llama_memory_seq_rm` 巻き戻しには `swa_full=True` が必須 |
| 音声長上限 | 単一 `<\|audio>...<audio\|>` が 30 秒（750 tok）超で崩壊 | 20 秒（500 tok）で `<audio\|><\|audio>` 分割を自動挿入 |
| 配置順 | テキスト（イベント）が音声より**前**（後置きで認識精度低下） | `<\|turn>user\n<EVT>\n<\|audio>...` を厳守 |

---

## 2. 制御トークン契約（整数 ID 正本）

Gemma 4 ベースモデルでは `<unusedN>` の物理 ID は **`N + 6`** であり、素の GGUF では `token_type=1`（NORMAL）のため文字列トークナイズでサブワード分割される。**ランタイムでは制御トークンを一切文字列トークナイズせず、整数 ID で直接注入する。**

| 論理名 | 物理スロット | 整数 ID | 役割 |
| --- | --- | :---: | --- |
| `ACT_IDLE` | `<unused3>` | **9** | 無音・物音・環境音 |
| `EVT_LISTENING` | `<unused4>` | **10** | ユーザー聴取中イベント（`user\n` の直後） |
| `EVT_PLAYING` | `<unused5>` | **11** | AI 発話再生中イベント（`user\n` の直後） |
| `ACT_SPEAK` | `<unused6>` | **12** | 返答開始（確定後、**必ず ID 12 を KV へデコードしてから**本文生成） |
| `ACT_LISTEN` | `<unused8>` | **14** | 聴取継続（発話途中・言いよどみ・**再生中の相槌/曖昧頭**） |
| `ACT_YIELD` | `<unused9>` | **15** | 再生中の実質割り込み検知 → TTS 即時停止 |

- **ネイティブ制御 ID**: `BOS=2`, `TURN_START=105` (`<|turn>`), `TURN_END=106` (`<turn|>`), `CHANNEL_START=100` (`<|channel>`), `CHANNEL_END=101` (`<channel|>`), `BOA=256000` (`<|audio>`), `AUDIO_PAD=258881` (`<|audio|>`), `EOA=258883` (`<audio|>`).
- **起動時自己検証 (`verify_tokenizer_bijection`)**: HF・GGUF 双方で ID `9, 10, 11, 12, 14, 15` が `<unused3>..<unused9>` に 1対1・単一トークンで対応することを起動時に検証し、GGUF 未パッチ（`patch_gguf_tokens.py` 漏れ）なら即異常終了する。
- **出力マスク (`FORBIDDEN_GEN_IDS`)**: 応答本文の生成時は `[0, 2..5, 6..98, 100, 101, 105, 255999, 256000, 258880..258884]` および伏せ字記号 `["◯", "○", "●"]` の単一トークン ID を `-inf` で禁止する。
- **プロンプトインジェクション対策**: 視聴者コメント・相手名・ASR テキスト・システムプロンプト本文を含むすべての外部文字列は **`parse_special=False`** でトークナイズする。

---

## 3. 2 状態機械と P0 修正（過去バグの根治）

1. **P0-1 (`ACT_SPEAK` デコード漏れ修正)**: 判定位置で `ACT_SPEAK (12)` を選んだら、必ず `decode_tokens([12], compute_last_logits=True)` を実行してから本文をサンプリングする。学習 collator と推論ランタイムのトークン ID 列完全一致テストを Gate 0 で必須化する。
2. **P0-2 (ID 衝突・漏れ根治)**: 文字列 `<unused7>/<unused8>` 依存を撤廃し整数 ID のみを使用。全未使用帯域を禁止マスクに含める。
3. **P0-3 (生成中の割り込み盲目区間解消)**:
   - 音声応答の最大長を `max_voice_tokens = 128`（Tofulive 2〜3 文＋タグ）に制限する。
   - 第1文節を TTS へ送出した後、生成完了前でも新規音声が 240ms（6フレーム）溜まった文節境界ごとに `gen_pos` を退避し、同一シーケンス上で一時的に `<turn|> + EVT_PLAYING + buffered PCM + probe TAIL` を評価して `{LISTEN, YIELD, IDLE}` を判定する。`YIELD` なら生成を即中断、`LISTEN/IDLE` なら `rollback(gen_pos)`（約 0.04ms）で生成を継続する。
4. **P0-4 (`IDLE` によるユーザー発話消去ガード)**:
   - 現音声スパン内でモデル自身が `ACT_LISTEN` を 1 回以上返したら `speech_seen_in_span = True` とする（Shadow VAD は入れない）。
   - `drop_idle_span(lookback=480ms)` は **`speech_seen_in_span == False` の間のみ許可**する。発話後の `ACT_IDLE` は `ACT_LISTEN` として扱い、発話後 `IDLE` が 10 ティック（2.4秒）連続したら `ACT_SPEAK` へフォールバックする。
5. **P0-5 (デジタルゼロ排除＆取り込み遅延短縮)**:
   - `Tofu/apps/aituber/tools/audio-capture/AudioCapture.cs` に `--rate 16000 --pad-ms 40` を追加（従来の 24kHz＋200ms 遅延を解消）。
   - 学習・推論共通の `audio_dsp.py` で低レベルコンフォートフロア（`-58 dBFS` 相当）を付与し、ゼロ入力が `RMSNorm(640, eps=1e-6)` へ入るのを防ぐ。

### 非同期 ASR・PCM キャリーオーバー・LCP 再利用
- **投機的非同期 CPU ASR**: `LISTEN` 休止・`SPEAK` 時に裏スレッドで CPU `qwen3-asr-1.7b:q6_k` を走らせ、発話完了後に待たずに即 `EVT_PLAYING` へ入る。ASR が戻り次第、再生中の安全な区切りで生音声ターンをテキスト履歴へ差し替え、`transcript.ready` を Tofulive へ返す。
- **PCM キャリーオーバー**: `PLAYING -> LISTENING` 遷移時（`YIELD` だけでなく通常再生終了時も）、再生中スパンで `speech_seen_in_playing_span == True` なら `playing_speech_onset_idx` 以降の PCM を `LISTENING` へ再投入する。`YIELD` 直後の初回プローブは `{ACT_SPEAK, ACT_LISTEN}` に限定し `IDLE` を禁止する。
- **最長共通接頭辞（LCP）KV 再利用**: `n_ctx = 8192` とし、Tofulive の静的システムプロンプト＋不変履歴を KV 上で再利用する。手動指示などの可変テキストは `user` ターン側へ移す。

---

## 4. VRAM 予算（RTX 5070 Ti / 16,303 MiB）

現行 `Tofu` の `llama-server` は既定値 `swa_full = False` のため `ctx=32768` (`q8_0`) でも KV は約 0.30 GiB だったが、本ランタイムでは `seq_rm` 巻き戻しのため `swa_full = True` を有効化する。

| 構成 (`n_ctx=8192`, KV `q8_0`, `swa_full=True`) | Q4_0（QAT 相当） | Q4_K_M |
| --- | :---: | :---: |
| Gemma 4 12B 重み | ~6.50 GiB | ~7.98 GiB |
| KV キャッシュ（40 SWA + 8 Global） | 1.39 GiB | 1.39 GiB |
| `mmproj` (BF16) + 計算バッファ | ~0.7–1.0 GiB | ~0.7–1.0 GiB |
| `speech.exe` (`irodori-tts-v5:q8_0`) | ~2.5–3.6 GiB | ~2.5–3.6 GiB |
| **AI プロセス合計（デスクトップ/OBS 除く）** | **~11.1–12.5 GiB** | **~12.6–14.0 GiB** |

Gate 3 で OBS・Tofulive 同居状態の実測 VRAM と 240ms レイテンシを比較し、`Q4_0` / `Q4_K_M` の採否を決定する。

---

## 5. Tofulive (`C:\Users\tsuch\dev\tofu\Tofu`) 統合契約

- **単一 12B サーバー構成 (`:8083`)**: `duplexMode` 有効時は `llama-server` (`:8082`) と GPU ASR (`:8091`) を起動せず、`tofu-duplex`（WebSocket `/v1/duplex` + HTTP `/v1/judge`）が音声対話とコメント/手動/トピック応答の両方を担う。既存構成はフラグで即時切り戻し可能に保つ。
- **タグ互換性**: カスタム二値タグトークンは追加せず、既存の `[motion:<name>]`・Irodori-TTS v5 声タグ・`[skip]` をそのまま生成させ、`Tofu/apps/aituber/lib/live/tags.ts` と `createSentenceCutter()` → `speechcpp` へ接続する。
- **再生カーソルと Thinker**: `spokenPrefix`（停止時に相手へ実際に届いた文・文字位置）は再生 ACK と経過時間を持つ `Tofu` `engine.ts` 側が正本として `playback.stopped` で送信する。Thinker（Sakura API）は現状のまま Cloud で維持し、思考メモと `[say]`/`[read:N]` のみを `tofu-duplex` へ渡す。
