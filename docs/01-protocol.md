# Duplex Protocol v3 仕様 (`tofu-llm` / Audio-IN → Text/Tag-OUT)

> **最終更新**: 2026-12-10  
> **対象コード**: `src/tofu_llm/protocol.py`, `src/tofu_llm/schema.py`  
> **ステータス**: **v3（VAD レス Lv.1 連続入力・5 行動判断・2 状態 KV 機械）を正本として確定**

本書は、Gemma 4 12B への入出力フォーマット、制御トークン、**2 状態 KV キャッシュ Commit / Rollback 境界規約**、および汎用システムプロンプト分離規約を定義する。推論エンジンの実装詳細は `docs/02-architecture.md`、学習レシピと評価基準は `docs/03-training-and-eval.md` を参照すること。

---

## 1. 設計原則（v3 / VAD レス Lv.1 準拠）

1. **ボキャブラリ非リサイズ**: Gemma 4 の未使用スロット `<unused0>`〜`<unused11>`（ID 6〜17）の範囲内で定義し、語彙サイズ（262,144）を変更しない。
2. **入力＝無ラベル生観測、出力＝状態判断への完全分離**:
   - **VAD 由来入力タグの廃止**: 旧 v2 に存在した `VOICE_SPEAKING` / `VOICE_COMPLETE` / `VOICE_INCOMPLETE` / `VOICE_BACKCHANNEL`（ID 6〜9）は入力から完全撤廃する。推論時に影の VAD（RMS 閾値・Silero VAD 等）を一切挟まない。
   - **v3 の入力方針**: 音声は無音・環境音・フィラー・発話を区別しない無ラベルの 40ms 連続ストリーム（`<|audio>`）として流し込み、入力側イベントタグは **システムが決定論的に確定できる外部イベント（`EVT_PLAYING`, `EVT_SYSTEM`, `<|tool_response>`）のみ** とする。
3. **テキスト先行・音声後置の厳守（Gemma 4 12B 制約）**:
   - すべての `user` ターンにおいて、説明テキスト・指示文・確定外部イベントは **必ず `<|audio>` / `<|audio|>` の前（先行）** に配置する（`render_event_body` および `render_replay_session` 共通）。
4. **無音破棄（`ACT_IDLE`）と発話保持（`ACT_LISTEN`）の分離**:
   - 無音・環境音に対して `ACT_LISTEN` で KV を残すと 25 tok/s で 30 秒の崖・SWA 窓破壊に達するため、旧 `<unused3>`（ID 9）を **`ACT_IDLE`** として再割り当てし、発話なしスパンを 0.4s ルックバックを残して KV から完全破棄する。
5. **汎用システムプロンプト分離規約**: キャラ設定・一人称・口調・利用可能演出タグ・ツール定義はすべて `system` ターンに閉じ込め、一般人・別キャラへの差し替え時に特定キャラ口調が漏れないことを必須要件とする。

---

## 2. 制御トークン定義

### 2.1 出力行動判断トークン（5 個: ID 9, 12〜15 / 必須）

`model` ターンの `<channel|>` 直後に必ず 1 つ出力する。

| ID | 物理トークン | 論理名 | 意味 | 後続出力 |
|---:|---|---|---|---|
| 9 | `<unused3>` | `ACT_IDLE` | 発話なし（無音・環境音・雑音のみ）のためスパン破棄 | なし（即 `<turn|>`、思考 0 文字） |
| 12 | `<unused6>` | `ACT_SPEAK` | ターンを取って発話する | 発話本文（演出タグ・非同期 `<|tool_call>` 併用可） |
| 13 | `<unused7>` | `ACT_BACKCHANNEL` | ターンを奪わず短い相槌のみ出す | 任意の演出タグ＋短い相槌（5〜15 文字、`tool_call` 不可） |
| 14 | `<unused8>` | `ACT_LISTEN` | 発話途中・再生中の相槌のため保持して聴き続ける | なし、または先読み `<|tool_call>` のみ（即 `<turn|>`） |
| 15 | `<unused9>` | `ACT_YIELD` | 自己発話中に割り込まれたため TTS を即停止して譲る | なし（即 `<turn|>`、思考 0 文字） |

### 2.2 インライン演出・TTS 制御タグ（2 個: ID 16〜17）

| ID | 物理トークン | 論理名 | 役割 |
|---:|---|---|---|
| 16 | `<unused10>` | `TAG_START` | 即時演出・TTS 制御タグ開始（例: `style:happy`, `motion:nod`） |
| 17 | `<unused11>` | `TAG_END` | 即時演出・TTS 制御タグ終了（TTS 読み上げ本文へ絶対に混入させない） |

### 2.3 確定外部イベントトークン（入力側）＆ 予約スロット

| ID | 物理トークン | 論理名 | v3 での扱い | 役割 |
|---:|---|---|---|---|
| 10 | `<unused4>` | `EVT_PLAYING` | **継続** | 自己発話が再生中であることを通知（実際にリスナーへ再生到達したプレフィックス文字列を `<|audio>` の前に付記） |
| 11 | `<unused5>` | `EVT_SYSTEM` | **再定義** | 配信コメントや無音タイマ通知等の確定外部テキストイベント（VAD 由来無音通知には使わない） |
| 6〜8 | `<unused0>`〜`<unused2>` | *(旧 `VOICE_*` 予約)* | **v3 で入力完全廃止** | 旧 v2 互換のため予約枠として残すが、v3 学習・推論では一切出力・入力しない |

---

## 3. 出力文法（ストリーミングパーサ契約 & 0 トークン思考プローブ）

```text
<|turn>model
<|channel>thought
[原則空、または短い口語思考メモ + 改行]<channel|><ACT_*>[本体]<turn|>
```

- **0 トークン思考プローブ原則**: `ACT_IDLE` / 非ツール `ACT_LISTEN` / `ACT_BACKCHANNEL` / `ACT_YIELD` および定常の `ACT_SPEAK` は **思考 0 トークン（`<channel|>` 直行）** とし、0.6 秒ごとのプローブ遅延を ~45ms（GPU 負荷 ~15%）に抑える。
- **思考予算上限（Thought Budget Cap）**: `<|channel>thought` が上限トークン（既定 16）に達した場合、`Lv1StreamingEngine` が `<channel|>`（ID 101）を強制注入して即座に行動判断へ移行させる。
- **ツール漏れガード**: `ACT_BACKCHANNEL` / `ACT_YIELD` / `ACT_IDLE` 中に万一 `<|tool_call>` やテキストが出た場合、パーサおよび制約検証で破棄し TTS 本文へ絶対に漏らさない。

---

## 4. 2 状態機械 ＆ KV キャッシュ Commit / Rollback 境界規約（Lv.1 必須仕様）

推論時はシステム状態を厳密な **2 状態** に分け、許可されない行動を `logit_bias = -100.0` で物理マスクすることで自己割り込み暴走を防ぐ。

### 状態 A：`STATE_IDLE_LISTENING`（AI 音声非再生中）
- **入力形式**: `<|turn>user\n<|audio>[連続 40ms PCM...]`（`EVT_PLAYING` なし）
- **ロジットマスク**: `ACT_YIELD` = `-100.0`（許可行動: `ACT_IDLE`, `ACT_LISTEN`, `ACT_BACKCHANNEL`, `ACT_SPEAK`）
- **プローブ処理（0.6s 周期）**:
  - **`ACT_IDLE`**: 蓄積スパンが閾値（例 2.0s）未満ならプローブ末尾のみロールバック、閾値到達時は **スパン開始位置（`span_start_pos`）へ完全ロールバックし、直近 0.4s（10 フレーム）のルックバック PCM のみを新 `<|audio>` へ再投入** する（無音が何分続いても KV 消費ゼロ）。
  - **`ACT_LISTEN`**: プローブ末尾のみを `llama_memory_seq_rm` でロールバックし、`<|audio>` を開いたまま音声投入を継続。先読み `<|tool_call>` がある場合はバックグラウンド実行を走らせ（Forked-Slot 2 相コミット）、後続 `ACT_SPEAK` 確定時に正規 `<|turn>model (listen + tool_call)` → `<|turn>user (tool_response)` としてコミットする。
  - **`ACT_BACKCHANNEL`**: `<audio|><turn|>\n` と短い相槌ターンを KV にコミットして合成再生し、即座に新しい `STATE_IDLE_LISTENING` スパンを開く。
  - **`ACT_SPEAK`**: `<audio|><turn|>\n` 直後の位置を `kv_turn_start` として記録し、発話ストリームをそのまま `SentenceCutter`＋並列 TTS へ送出しつつ状態 B（`STATE_PLAYING`）へ遷移する。

### 状態 B：`STATE_PLAYING`（AI 発話 TTS 再生中）
- **入力形式**: `<|turn>user\n<EVT_PLAYING>{再生中プレフィックス}\n<|audio>[連続 40ms PCM...]`
- **ロジットマスク**: **`ACT_SPEAK` = `-100.0`, `ACT_BACKCHANNEL` = `-100.0`**（許可行動: `ACT_IDLE`, `ACT_LISTEN`, `ACT_YIELD` のみ。自己発話中の二重応答・12 連呼ループを物理的に防止）
- **割り込み・終了処理**:
  - **`ACT_IDLE` / `ACT_LISTEN`**: プローブ末尾（または長い無音スパン）をロールバックし、再生と聴取を継続する。TTS 再生が割り込みなく自然完了したら、`STATE_PLAYING` 用に仮開きしていた `<|audio>` スパンを丸ごとロールバックして状態 A へ戻る。
  - **`ACT_YIELD`（割り込み確定）**:
    1. TTS 再生・待機キュー・生成ストリームを即座に全停止（`cancel_active_speech()`）。
    2. 実際にリスナーへ再生到達した文節ウォーターマーク文字列を取得し、`STATE_PLAYING` 中にバッファしていた割り込み生 PCM を退避。
    3. **KV キャッシュを `kv_turn_start` へ巻き戻し、実際に再生到達した文字列＋`……` のみを `<|turn>model\n<|channel>thought\n<channel|><ACT_SPEAK>[tags]{played_text}……<turn|>\n` として再 prefill・Commit する**（未再生の未来テキストを KV に残さない）。
    4. 状態 A（`STATE_IDLE_LISTENING`）へ戻り、新規 `<|audio>` スパンを開いて退避していた割り込み PCM を直ちに再投入する。

### 30 秒の崖回避と中期会話コンパクション
- **20 秒スパン自動分割**: 単一 `<|audio>` スパンが **20 秒（500 トークン）** に達したら `<audio|><|audio>` 境界を挿入して新規スパンへ切り替え、Gemma 4 の 30 秒（750 tok）崩壊崖を回避する。
- **中期自動要約リセット**: 累積ターン数・音声秒数・`n_ctx`（75%）到達時は会話の切れ目で要約を生成し、`engine.reset()` 後に `system` へ引き継ぐ。
