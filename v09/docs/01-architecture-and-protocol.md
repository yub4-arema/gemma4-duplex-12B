# 01. アーキテクチャ・プロトコル・ランタイム仕様

**結論**: クリーンルーム版 `v09/src/tofu_duplex/` を構築し、RTX 5070 Ti (16GB) 上の単一 Gemma 4 12B KV（`:8083`）で「240ms 全二重音声対話」と「Tofulive コメント・Thinker 応答」を処理する。中核プロトコルは **Option C（純正 12B 凍結＋隠れ状態プローブ）を第 1 候補**とし、検証完了後に最終確定する。

---

## 1. Gemma 4 12B（`gemma4_unified`）の検証済み前提

| 項目 | 仕様（実モデル GGUF / `modeling_gemma4_unified.py` 確認値） | 運用上の制約 |
| --- | --- | --- |
| 音声入力 | `16 kHz` モノラル float32、**640 サンプル = 40 ms（25 tok/s）** | 外部音声エンコーダなし。毎フレーム `RMSNorm(640, eps=1e-6) -> Linear(640, 3840)`。全 48 層で音声意味を処理する |
| 因果性 | 音声・テキストともに全 48 層で**完全因果マスク**（双方向は画像のみ） | 240ms（6 フレーム）ごとの連続追記で `mmproj` 入力は一括入力と一致（cos ≥ 0.999999、文字起こし一致）。ただし 48 層出力の隠れ状態は入力の `3e-7` 程度の丸め誤差で 5〜17% 揺れる（ログ 16） |
| Attention | 40 層 SWA（`sliding_window=1024`, KV 8 heads×256）+ 8 層 Global（`kv_heads=1, dim=512, k_eq_v=True`） | `llama_memory_seq_rm` 巻き戻しには `swa_full=True` が必須 |
| 音声長上限 | 単一 `<\|audio>...<audio\|>` が 30 秒（750 tok）超で崩壊 | 20 秒（500 tok）で `<audio\|><\|audio>` 分割を自動挿入 |
| 配置順 | テキストが音声より**前**（後置きで認識精度低下） | `user` ターン先頭にテキスト、その後ろに音声を配置 |

---

## 2. プロトコル方針（Option C 優先 / 制御トークンはレガシー・フォールバック）

### 2.1 第 1 候補: Option C ネイティブプロトコル（検証完了後に正本確定）
- **KV 内は 100% 純正 Gemma 4 フォーマット**: `<EVT_*>`・`<ACT_*>` 等の独自制御トークンを KV に一切挿入せず、`ACT_SPEAK (12)` デコードや `<unused>` トークン型パッチも不要にする。
- **240ms 判定**: `llama.dll` から取得した最新 6 フレームの隠れ状態埋め込み（`pool6_mean_last`）を軽量因果プローブ（純 NumPy）へ入力し、現在の状態（`LISTENING` / `PLAYING`）に応じた出力ヘッドで `{ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD}`（および `v09.2` 予約枠 `ACT_BACKCHANNEL`）を出力する。
- **応答生成**: `ACT_SPEAK` 確定後は、そのまま凍結純正 Gemma 4 12B が通常どおり日本語応答・Tofulive タグを生成する。

### 2.2 レガシー／フォールバック契約: 制御トークン整数 ID（Option A / B 用）
Option B / 修正版 Option A を採用する場合、および現行回帰テストの互換維持では以下の整数 ID 契約を用いる（文字列トークナイズ禁止・整数 ID 直接注入）。

| 論理名 | 物理スロット | 整数 ID | 役割 |
| --- | --- | :---: | --- |
| `ACT_IDLE` | `<unused3>` | **9** | 無音・物音・環境音 |
| `EVT_LISTENING` | `<unused4>` | **10** | ユーザー聴取中イベント（`user\n` の直後） |
| `EVT_PLAYING` | `<unused5>` | **11** | AI 発話再生中イベント（`user\n` の直後） |
| `ACT_SPEAK` | `<unused6>` | **12** | 返答開始（制御トークン方式では ID 12 をデコード後に本文生成） |
| `ACT_LISTEN` | `<unused8>` | **14** | 聴取継続（発話途中・言いよどみ・再生中の相槌） |
| `ACT_YIELD` | `<unused9>` | **15** | 再生中の実質割り込み検知 → TTS 即時停止 |

- **ネイティブ制御 ID**: `BOS=2`, `TURN_START=105` (`<|turn>`), `TURN_END=106` (`<turn|>`), `CHANNEL_START=100` (`<|channel>`), `CHANNEL_END=101` (`<channel|>`), `BOA=256000` (`<|audio>`), `AUDIO_PAD=258881` (`<|audio|>`), `EOA=258883` (`<audio|>`).
- **起動時自己検証 (`verify_tokenizer_bijection`)**: 制御トークン方式使用時は ID `9, 10, 11, 12, 14, 15` の 1 対 1 単一トークン対応を検証する。
- **出力マスク (`FORBIDDEN_GEN_IDS`)**: 本文生成時は未使用制御帯域 `[0, 2..5, 6..98, 100, 101, 105, 255999, 256000, 258880..258884]` および伏せ字記号 `["◯", "○", "●"]` を `-inf` で禁止する。
- **プロンプトインジェクション対策**: 視聴者コメント・相手名・ASR テキスト・システムプロンプト本文を含む外部文字列は常に **`parse_special=False`** でトークナイズする。

---

## 3. 2 状態 FSM・前段ゲート・ヒステリシス・P0 修正

1. **軽量 RMS 無音ガード（`server.py` `ListeningGuard`）**:
   - CPU VAD は未導入で、`server.py` の適応 RMS しきい値（`clamp(直近 30 秒の下位 25 パーセンタイル + 6 dB, -48, -38) dBFS`。環境ノイズ床を基準にするため、話者自身のレベルに追従しない。25 ティック未満は `-48 dBFS` 固定）による 5 種のガードを実装している（CLI 既定で有効）：
     - 聴取中：無音が 10 ティック（2.4 秒）連続または聴取スパンが 45 秒上限に達したら強制終了（発話あり＋有音 2 ティックなら `ACT_SPEAK`、なければ `ACT_IDLE`）。発話確定済み（`speech_seen_in_span`）のスパンへ強制 `ACT_IDLE` が入っても、ラッチは書き換えず P0-4 のフォールバック経路（下記 4）に乗る。
     - 発話開始前（`pre_speech_silence`）：無音が 2 ティック連続（`quiet_run >= 2`）かつ有音 2 ティック連続（`heard`）がなく、かつこのスパンに有音の tick（直近 480ms の再投入分・持ち越し PCM を含む。`voiced_in_span`）が一つもないなら、プローブの `ACT_LISTEN` を `ACT_IDLE` として扱う。有音 1 ティックだけの短発話（`speech_onset_confirm_ticks = 1` でラッチ済み）・`YIELD` の持ち越し・再生終了をまたぐ発話は、この判定では破棄しない（P0-4）。`server.py` は `step_audio(veto_listen_if_unheard=True)` を渡すだけで、`DuplexSession` 内で `_drop_idle_span` と同じ巻き戻しをする（KV・聴取フレーム・GRU 状態・発話ラッチ・onset 連続数を戻し、直近 480ms だけ再投入するので `audio_tokens_in_turn` は 12 以下）。無音は KV にも履歴の生音声にも残らない。`ListeningGuard` の状態の寿命は次のとおり。`quiet_run`（無音が続いた tick 数）は有音 tick を観測したときだけ 0 に戻り、`reset()`・`dropped_span()`・`pause()` では触らない（接続ごとにガードを作り直すとき 0 から始まる）ので、スパンをまたいで数え続ける。`heard` と有音ランの長さ（`voiced_ticks`）は `dropped_span()` では消えず、ターン境界・接続・復旧の `reset()` で消える（`voiced_in_span` も同時に消える）。`dropped_span()` は無音カウント（`silent_ticks`）を 0 にし、`voiced_in_span` をセッションが残す直近 480ms（2 ティック）分の有音だけにする。未ラッチのまま 4 ティック無音が続いたら `heard` と `voiced_in_span` は忘れる。
     - 発話中の有音 tick の `ACT_SPEAK` 保留（`hold_speak_on_voice`、CLI 既定で有効）：現在の tick が有音ならプローブの `ACT_SPEAK` を 1 ティックだけ `ACT_LISTEN` として保留する（応答遅延は最大 240ms）。保留は連続する `ACT_SPEAK` に対して 1 回だけで、ガードの強制 `ACT_SPEAK`（無音・45 秒上限）は保留しない。
     - 再生中（`playing_silence_guard`）：無音ティックでは `ACT_YIELD` を出さず `ACT_IDLE` 扱い。
     - 生成中（`in_gen_silence_skip`）：生成中に届いた無音では P0-3 プローブを省く。
2. **非対称ヒステリシス（`LISTENING` / `PLAYING` 共通原則）**:
   - 単発ティックのブレによる誤遷移を防ぐため、方向別に連続確認回数（`speech_onset_confirm_ticks` / `speak_confirm_ticks` / `yield_confirm_ticks`）を適用する。
   - 聴取中・再生中とも、`speech_onset_confirm_ticks` 未満の単発ノイズは最初の `ACT_IDLE` で即失効する。再生終了時点で継続中のランのみ `_listen_onset_streak` へ持ち越し、聴取再開後の連続確認へ引き継ぐ（S7 確定仕様）。
   - `LISTENING` だけでなく `PLAYING` および生成中プローブ（P0-3）にも一貫してヒステリシスを適用する。
3. **P0-3（生成中の割り込み盲目区間解消）**:
   - 音声応答の最大長を `max_voice_tokens = 128`（Tofulive 2〜3 文＋タグ）に制限する。
   - 生成中に新規音声が 240ms 溜まった文節境界（および 8 トークン周期）で `gen_pos` を退避し、一時的に `EVT_PLAYING` プローブで `{LISTEN, YIELD, IDLE}` を判定する。`YIELD` 確定なら生成を中断、`LISTEN/IDLE` なら `rollback(gen_pos)` で生成を継続する。
   - CLI 起動時は `stream_reply=True` となり、生成中に `reply.start` → トークンごとの `reply.delta` → Tofu `sentences.ts` 準拠（1 文目は動作タグ除外 11 文字以降の `、` または `[。！？!?\n]`、2 文目以降は `[。！？!?\n]`）の逐次 `clause` → `reply.done` を配信する。割り込み停止時はクライアントから `playback.stopped` の `spokenPrefix` を受けて履歴を整合させる。
4. **P0-4（`IDLE` によるユーザー発話消去ガード）**:
   - 現音声スパン内で発話開始が確定（`speech_seen_in_span == True`）した後は `drop_idle_span(lookback=480ms)` を禁止する。`server.py` を含む `DuplexSession` の外側から `speech_seen_in_span` などの FSM 状態・ラッチを書き換えてこの禁止を迂回してはならない（状態変更は `step_audio` の引数など公開メソッド経由）。
   - 発話確定後に `ACT_IDLE` が `post_speech_idle_fallback_ticks`（既定 10 ティック = 2.4 秒）連続したら `ACT_SPEAK` へフォールバックする。
5. **P0-5（デジタルゼロ排除＆取り込み遅延短縮）**:
   - `Tofu/apps/aituber/tools/audio-capture/AudioCapture.cs` に `--rate 16000 --pad-ms 40` を追加する。
   - ランタイム（`session.py`）はゼロ入力が `RMSNorm(640, eps=1e-6)` へ入るのを防ぐ。再生中（`PLAYING`）の音声には `audio_dsp.py` の低レベルコンフォートフロア（`-58 dBFS` 相当）を付与し、聞き取り中（`LISTENING`）の音声は厳密なゼロを `1e-6` へ置き換えるだけにする（床を足すと実マイク音声の聞き取りが崩れるため）。割り込みで `LISTENING` へ持ち越す冒頭の音声には床が残る。
   - 学習・評価データの生成（`audio_dsp.py`）は従来どおり全体にコンフォートフロアを付与する。

### 非同期 ASR・PCM キャリーオーバー・KV 整合
- **投機的非同期 CPU ASR**: 発話終了時に裏スレッドで CPU `qwen3-asr-1.7b:q6_k` を走らせ、各ジョブに一意なターン ID を紐付けて`transcript.ready` を返す（画面表示用）。モデルの履歴では過去ターンを**生音声のまま保持する**のが既定で、ASR テキストへの置換は `--replace-history-with-asr`（既定 OFF）のときだけ該当ターンに限って行う（実機で過去ターンのテキスト置換と信号系語彙を含むプロンプトが「えっ、何ですか／ノイズ／英語」の逃避ループを起こしたため）。再生中の未確定音声は ASR 入力（`utterance_pcm`）へ混ぜない。
- **生音声 KV の保護**: 履歴トリムや `enter_playing` 時に音声ターンを `AUDIO_PAD` 平文へ再デコードして音声内容を消失させてはならない。一意な音声 ID で KV スロットとフレームを対応付ける。
- **PCM キャリーオーバー**: `PLAYING -> LISTENING` 遷移時に、**`YIELD` で停止した場合、または再生終了時点で発話ランが継続中（`play_run > 0`）の場合のみ** onset の 480ms 前（プリロール）から該当 PCM を `LISTENING` へ引き継ぎ、`play_run` を `_listen_onset_streak` へ渡す。ランが `speech_onset_confirm_ticks` に達していた（`confirmed`）場合と `YIELD` ではラッチ（`speech_seen_in_span`）も立てる。再生中に `IDLE` へ戻ったら `play_run` と `confirmed` を戻すので、終わった相槌は持ち越さず、後続の単発 blip でラッチもしない。`server.py` は持ち越し結果で `ListeningGuard` を分ける：ラッチあり→`pause()`（`heard` も維持）、PCM のみ持ち越し（onset 未達）→`pause(keep_heard=False)`（有音ランは維持し、`heard` は忘れる。聴取側 1 ティック目で onset を満たせば発話確定できる）、持ち越しなし→`reset()`。`pause()` は `silent_ticks` だけを 0 にし、`keep_heard=False` では `heard` だけを消す（`voiced_ticks`・`voiced_in_span`・`quiet_run` はそのまま）。`YIELD` 直後の初回プローブは `{ACT_SPEAK, ACT_LISTEN}` に限定し `IDLE` を禁止する。
- **LCP KV 再利用**: `n_ctx = 8192` とし、静的システムプロンプト＋不変履歴を KV 上で再利用する。
- **逃避ターンの検疫**: 返答が「えっ、何ですか」「ノイズ」「英語」「通信状態」「聞き取れ」等の定型逃避（`session.is_escape_reply`）になったターンは履歴にも KV にも残さない（既定 ON、`--no-quarantine-escape` で無効化）。その返答の再生中に聞こえた分（`spokenPrefix`）で直前のターンを書き換えない。
- **丸コピー検疫**: 返答が直近 3 ターンの AI 返答と、空白・句読点を除いて完全一致、または `difflib.SequenceMatcher` 類似度 0.9 以上（`session.is_repeat_reply`。5 文字未満の相づちは対象外）のとき、逃避ターンと同じ経路（履歴にも KV にも残さず、`quarantined_turns` に加算）で扱う（`SessionConfig.quarantine_repeat_replies`、CLI は `--quarantine-repeat` 既定 ON）。
- **ターン跨ぎの反復ペナルティ**: 返答のサンプリング（`repeat_penalty`・`presence_penalty`）の窓（`repeat_last_n`）に、KV 末尾の音声以外のテキストトークン（直前の AI 返答を含む）と今回の生成分を入れる（`SessionConfig.cross_turn_repeat_penalty`、既定 ON。公式 `llama-server` と同じ）。返答 1 トークン目から直前の返答が抑制される。
- **生音声履歴の上限窓**: 生音声のまま保持する過去ターンは直近 `max_audio_history_turns` 個までとし、古いターンは ASR テキストへ置換せずターンごと履歴から外す。`tofu-duplex` サーバの既定は 3（`--max-audio-history-turns`、`0` で無制限）、`SessionConfig` 単体の既定は無制限（`None`）。同様に `quarantine_repeat_replies` も `SessionConfig` 単体の既定は OFF で、サーバ起動時（`SERVING_SESSION_DEFAULTS`）にだけ ON になる。
- **長時間会話の KV 耐久**: 履歴の生音声は KV に残るため、`ctx_soft_limit = 6400` を超えたら古いターンを `ctx_trim_target = 4800` まで一度にまとめて追い出して 1 回だけ再デコードする（1 ターンずつ追い出すと毎ターン全履歴を再デコードするため）。

### 将来拡張予約（`v09.2`）
- 現行フェーズ（v09.1）は 4 クラス（`IDLE` / `LISTEN` / `SPEAK` / `YIELD`）で Gate 0–4 を完走する。
- うなずき・短い相槌返答（`ACT_BACKCHANNEL` 等）は Gate 0–4 合格後の `v09.2` 拡張として、プローブ出力ヘッド・FSM アクション列挙に拡張余地を残す。

---

## 4. VRAM 予算（RTX 5070 Ti / 16,303 MiB）

`seq_rm` 巻き戻しのため `swa_full = True` を有効化する。

| 構成 (`n_ctx=8192`, KV `q8_0`, `swa_full=True`) | Q4_0（純正 QAT） | Q4_K_M |
| --- | :---: | :---: |
| Gemma 4 12B 重み | ~6.50 GiB | ~7.98 GiB |
| KV キャッシュ（40 SWA + 8 Global） | 1.39 GiB | 1.39 GiB |
| `mmproj` (BF16) + 計算バッファ | ~0.7–1.0 GiB | ~0.7–1.0 GiB |
| `speech.exe` (`irodori-tts-v5:q8_0`) | ~2.5–3.6 GiB | ~2.5–3.6 GiB |
| Option C 軽量プローブ + CPU VAD | `< 0.05 GiB`（VRAM 実質 0） | `< 0.05 GiB` |
| **AI プロセス合計（デスクトップ/OBS 除く）** | **~11.1–12.5 GiB** | **~12.6–14.0 GiB** |

※ 実測参考（Gate 0）: `Q4_0` + `irodori-tts-v5` 同居時 `14,573 MiB`（空き ~1.7 GiB）、`Q4_K_M` 同居時 `14,933 MiB`（空き ~1.0 GiB）。

---

## 5. Tofulive (`C:\Users\tsuch\dev\tofu\Tofu`) 統合契約

- **単一 12B サーバー構成 (`:8083`)**: `duplexMode` 有効時は `llama-server` (`:8082`) と GPU ASR (`:8091`) を起動せず、`tofu-duplex`（WebSocket `/v1/duplex` + HTTP `/v1/judge`）が音声対話とコメント/手動/トピック応答の両方を担う。既存構成はフラグで即時切り戻し可能に保つ。
- **タグ互換性**: カスタム二値タグトークンは追加せず、既存の `[motion:<name>]`・Irodori-TTS v5 声タグ・`[skip]` をそのまま生成させ、`Tofu/apps/aituber/lib/live/tags.ts` と `createSentenceCutter()` → `speechcpp` へ接続する（`VALID_TOFU_MOTIONS` の `"suprised"` / `"qestion"` は `Tofu` 側の現行定義に準拠）。
- **再生カーソルと Thinker**: `spokenPrefix`（停止時に相手へ実際に届いた位置）は `Tofu` `engine.ts` 側が正本として `playback.stopped` で送信する。Thinker（Sakura API）は Cloud 維持とし、思考メモと `[say]`/`[read:N]` のみを `tofu-duplex` へ渡す。
- **単体ブラウザ試聴 UI（`/talk`）**: `server.py` は単体検証用の `GET /talk`（`talk_ui.html`）・`GET /v1/talk/default-prompt`（316 字の凝縮トウフ人格）・`POST /v1/tts`（ローカル `speech.exe` プロキシ、話速既定 `1.0`＋末尾「、。」補完）および `--log-dir`（`events.jsonl`・`conversation.md`・`mic_conn<N>.wav`・`tts/*.wav` の逐次保存）を提供する。ブラウザの音声加工（`EC`／`NS`／`AGC`）は設定内のチェックボックスで切り替え（既定はすべて OFF の生マイク、接続中の切り替えは再接続）、指定値は `session.start` の `audio_constraints` としてログに残る。`v09/scripts/start_talk.ps1` でワンコマンド起動でき、既定で `v09/work/talk_logs/<日時>/` に自動保存する。
