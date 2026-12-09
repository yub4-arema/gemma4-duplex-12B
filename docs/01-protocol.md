# Text-Duplex Protocol v2 (`tofu-llm` / Audio-IN → Text-OUT)

Gemma 4 12B を **「Audio-IN → Text-OUT 版 Shizuku-Duplex（モジュラー全二重音声対話脳）」** へ適応させるためのプロトコル仕様。

Gemma 4 ネイティブ音声入力（`<|audio|>`）で ASR 誤変換（例:「元気ですか」→「えきですか」）と抑揚・言い淀み欠落を根絶し、出力側は **テキスト＋演出タグ＋非同期ツール呼び出し** のみに絞ることで、手元のカスタム TTS（Irodori-TTS / Style-Bert-VITS2 / AivisSpeech 等）や Live2D を完全に自由差し替えできる構成を実現する。

---

## 1. 設計原則

1. **ボキャブラリをリサイズしない（12 トークンのみ）**: Gemma 4 の既存語彙（262,144）の未使用スロット `<unused0>`〜`<unused11>`（ID 6〜17）だけを割り当て、PEFT の `trainable_token_indices` で該当 12 行の `embed_tokens` のみ学習する。
2. **Audio-IN メイン＋Text-IN コンパクション互換（最重要）**:
   - **現在進行中の発話チャンク**は Gemma 4 ネイティブ音声 `<|audio|>`（ID 258881）をそのまま入れる（`<unused0><|audio|>` 等）。自宅 RTX 5070 Ti（`gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-gemma-4-12B-it-BF16.gguf`）で **0.5〜3.0 秒音声の 1 トークン判定 TTFT = 121〜138 ms、VRAM = 9.56 GB、音声トークン消費 ≒ 25 tok/s** を実測済み。
   - 過去音声が履歴に溜まり続けると 1 チャンクあたり +6〜8 ms ずつオーバーヘッドが増えるため、**完了した過去ターンや約 5 分ごとの履歴は同じトークン構文のままテキスト表現（`<unused0..3>{書き起こし/要約}`）へ畳み直す**。これにより 120〜150 ms 台の超低遅延を維持したまま長時間会話しても分布ズレ（out-of-distribution）が起きない。
3. **Gemma 4 公式テンプレート完全準拠（思考＋ツール有効）**:
   - `<|turn>system` 先頭に `<|think|>`（ID 98）を置き、ツール宣言は `<|tool>declaration:...<tool|>`（ID 46, 47）を使う。
   - 思考枠 `<|channel>thought ... <channel|>`（ID 100, 101）とツール呼び出し `<|tool_call>` / `<|tool_response>`（ID 48〜51）は事前学習済みのネイティブ表現をそのまま継承する。
4. **Think-While-Listening（3 ギア適応思考）**:
   - **ギア 0（反射・0 トークン / ~120ms）**: 割り込み譲歩（`ACT_YIELD`）、反射相づち（`ACT_BACKCHANNEL`）、および「聴きながら思考済み」の `ACT_SPEAK` は空の `<|channel>thought\n<channel|>` を出して即行動する。
   - **ギア 1（聴きながら思考・主役 / 体感待ち 0ms）**: 相手が話し途中（`VOICE_SPEAKING` / `VOICE_INCOMPLETE`）の `ACT_LISTEN` ターンで、20〜50 文字の口語メモや先読み `<|tool_call>` を済ませて KV キャッシュに溜める。
   - **ギア 2（発話直前マイクロ思考・例外時 / ~250ms）**: 相手が単発で急な質問をしてきた場合や、語尾で話が急展開した場合のみ、発話直前に 10〜25 文字だけ閃いてから喋る。
5. **推論時の行動バイアス調整**: 行動判断が単一トークン（`ACT_*`）なので、再学習なしで `logit_bias` により「相づち頻度」「割り込みやすさ」「聞き専寄り」をリアルタイムに微調整できる。
6. **TTS・キャラ完全非依存**: キャラ設定・口調・利用可能な演出タグ（TTS 感情・声色・笑い・Live2D モーション等）・ツール定義はすべて `system` ターンで与える。

---

## 2. トークン割り当て表

### 2.1 新規割り当て制御トークン（12 個: ID 6〜17）

物理トークン文字列は Gemma 4 公式トークナイザの `<unused0>`〜`<unused11>` をそのまま使い、アプリ層で論理名とマッピングする。

#### 入力イベントトークン（6 個: ID 6〜11）

| ID | 物理トークン | 論理名 | 役割 |
|---:|---|---|---|
| 6 | `<unused0>` | `VOICE_SPEAKING` | 相手がまだ話している途中（生音声 `<|audio|>` またはテキスト） |
| 7 | `<unused1>` | `VOICE_COMPLETE` | 相手の発話が一区切り完了（endpoint 確定） |
| 8 | `<unused2>` | `VOICE_INCOMPLETE` | 言い淀み・考え中の間（まだ続きそう） |
| 9 | `<unused3>` | `VOICE_BACKCHANNEL` | 相手の短い相づち（「うん」「へぇ」「なるほど」等） |
| 10 | `<unused4>` | `EVT_PLAYING` | 自分の直前発話が現在も再生中／途中で遮られた通知（実際にリスナーへ届いた箇所を付記。待機中時は省略） |
| 11 | `<unused5>` | `EVT_SILENCE` | 会話の沈黙経過（例: `5s`, `10s`） |

#### 出力行動判断トークン（4 個: ID 12〜15）

`model` ターンの `<channel|>` 直後に必ず 1 つ出力する。

| ID | 物理トークン | 論理名 | 意味 | 後続出力 |
|---:|---|---|---|---|
| 12 | `<unused6>` | `ACT_SPEAK` | ターンを取って発話する | 発話本文（任意の演出タグ・非同期 `<|tool_call>` 併用可） |
| 13 | `<unused7>` | `ACT_BACKCHANNEL` | ターンを奪わず短い相づちだけ出す | 任意の演出タグ＋短い相づち（5〜15 文字程度） |
| 14 | `<unused8>` | `ACT_LISTEN` | 黙って聴き続ける（`EVT_PLAYING` 中なら再生継続） | なし、または先読み `<|tool_call>` のみ（即 `<turn|>`） |
| 15 | `<unused9>` | `ACT_YIELD` | 自分の発話中に割り込まれたので再生を止めて譲る | なし（即 `<turn|>`） |

#### インライン演出・TTS 制御タグトークン（2 個: ID 16〜17）

| ID | 物理トークン | 論理名 | 役割 |
|---:|---|---|---|
| 16 | `<unused10>` | `TAG_START` | 即時演出・TTS 制御タグの開始（例: `style:excited`, `sfx:laugh`, `motion:nod`） |
| 17 | `<unused11>` | `TAG_END` | 即時演出・TTS 制御タグの終了 |

> 結果待ちが不要なリアルタイム制御（TTS の感情・抑揚・笑い・息遣い、Live2D モーション、効果音）は `<unused10>...<unused11>` に分離する。通常の `[...]` や `(...)` と絶対に衝突せず、ストリーミング TTS へタグ文字列が誤混入する事故を完全に防ぐ。

---

### 2.2 再利用する Gemma 4 ネイティブトークン（学習対象外・公式準拠）

| ID | トークン | 用途 |
|---:|---|---|
| 46 / 47 | `<|tool>` / `<tool|>` | `system` ターン内のツール宣言（`declaration:...`） |
| 48 / 49 | `<|tool_call>` / `<tool_call|>` | 非同期ツール呼び出し（`call:fn_name{...}`） |
| 50 / 51 | `<|tool_response>` / `<tool_response|>` | 非同期ツール結果のストリーム注入（`response:fn_name{...}`） |
| 52 | `<|"|>` | Gemma 4 ツール引数・宣言の文字列デリミタ |
| 98 | `<|think|>` | `system` ターン先頭の思考モード有効化トークン |
| 100 / 101 | `<|channel>` / `<channel|>` | 思考チャンネル（`<|channel>thought\n...\n<channel|>` / 空は `<|channel>thought\n<channel|>`） |
| 105 / 106 | `<|turn>` / `<turn|>` | ターン区切り |
| 258881 | `<|audio|>` | Gemma 4 ネイティブ音声入力プレースホルダ |

---

## 3. 出力文法（ストリーミングパーサ契約）

すべての `model` ターンは以下の厳密な文法に従う。

```text
<|turn>model
<|channel>thought
[空、または 1 行の口語思考メモ + 改行]<channel|><ACT_*>[本体]<turn|>
```

- `ACT_YIELD`: 思考は原則空。本体なし（即 `<turn|>`）。
- `ACT_LISTEN`: 思考は空、または 20〜50 文字の「聴きながらメモ」。本体は空、または 1 個以上の `<|tool_call>...<tool_call|>`（先読み起動）。
- `ACT_BACKCHANNEL`: 思考は原則空。本体は任意の `<TAG_START>...<TAG_END>` ＋短い相づちテキスト（`<|tool_call>` は不可）。
- `ACT_SPEAK`: 思考は「聴きながら思考済み」なら空、未準備の単発発話や急展開時のみ 10〜25 文字。本体は発話テキスト＋任意の `<TAG_START>...<TAG_END>`＋任意の非同期 `<|tool_call>...<tool_call|>`。

> **推論時の安全弁（Thought Budget Cap）**: 思考チャンネルが万一暴走して長考しないよう、推論クライアント側で `<|channel>thought` 内の生成が上限（例: `ACT_LISTEN` 想定 60 トークン / 即応答想定 35 トークン）に達したら `<channel|>` を強制注入して行動トークンへ遷移させる。

---

## 4. ストリーム表記例（Audio-IN → Text-OUT）

### 4.1 システムプロンプト（`system` ターン）

```text
<|turn>system
<|think|>
あなたはリアルタイム音声対話を行うパートナーです。相手の音声（またはテキスト化された直近履歴）を受け取り、話し途中は聴きながら頭の中で作戦を立て、話し終わった瞬間に自然なテンポで返答してください。
必要なら喋りながら、あるいは聴きながら非同期でツールを呼び出せます。

# キャラクター設定
（任意のキャラ設定・一人称・口調をここに差し込む）

# 利用可能な演出・TTSタグ
- style:neutral / style:happy / style:surprised / style:think
- sfx:laugh / sfx:sigh
- motion:nod / motion:smile / motion:tilt
<|tool>declaration:web_search{description:<|"|>最新情報や固有名詞を裏で調べる<|"|>,parameters:{properties:{query:{description:<|"|>検索クエリ<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>query<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><|tool>declaration:get_weather{description:<|"|>指定地域の天気を取得する<|"|>,parameters:{properties:{city:{description:<|"|>都市名<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>city<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>
```

### 4.2 主役パターン：Audio-IN 聴きながら思考 → 0 トークン即発話

```text
<|turn>user
<unused0><|audio|><turn|>    # ← 音声:「昨日さぁ、秋葉原で変なジャンクPC見つけちゃって」
<|turn>model
<|channel>thought
秋葉原のジャンクPCネタきた。値段とちゃんと動いたかツッコむ準備しよ
<channel|><unused8><turn|>
<|turn>user
<unused2><|audio|><turn|>    # ← 音声:「なんか箱ボロボロだったんだけど…」
<|turn>model
<|channel>thought
<channel|><unused7><unused10>style:happy<unused11>おっ、ジャンク！<turn|>
<|turn>user
<unused1><|audio|><turn|>    # ← 音声:「5000円だったからノリで買っちゃったんだよね」
<|turn>model
<|channel>thought
<channel|><unused6><unused10>style:surprised<unused11>5000円！？それ電源入ったんですか！？<turn|>
```

### 4.3 喋りながら非同期ツール起動（Speak-While-Calling）→ 結果到着で自然回答

```text
<|turn>user
<unused1><|audio|><turn|>    # ← 音声:「あ、そういえば明日の東京の天気ってどうだっけ？」
<|turn>model
<|channel>thought
天気確認。繋ぎ喋りしながら裏でツール投げよ
<channel|><unused6><unused10>style:think<unused11>ちょっと待ってね、今すぐ見てみるよ！<|tool_call>call:get_weather{city:<|"|>東京<|"|>}<tool_call|><turn|>
<|turn>user
<|tool_response>response:get_weather{condition:<|"|>晴れ<|"|>,temp_max:16}<tool_response|><turn|>
<|turn>model
<|channel>thought
<channel|><unused6><unused10>style:happy<unused11>あ、出た！明日の東京は晴れで最高16度だって、ちょうど良さそう！<turn|>
```

### 4.4 聴きながら先読みツール起動（Speculative Call-While-Listening）

```text
<|turn>user
<unused0><|audio|><turn|>    # ← 音声:「こないだ出たばっかの〇〇っていうインディーゲームやってるんだけど」
<|turn>model
<|channel>thought
〇〇ってゲームの話。聴きながら裏で概要だけ先読み検索しとこ
<channel|><unused8><|tool_call>call:web_search{query:<|"|>〇〇 インディーゲーム<|"|>}<tool_call|><turn|>
<|turn>user
<|tool_response>response:web_search{summary:<|"|>ローグライクdeckbuilder、先週発売で好評<|"|>}<tool_response|>
<unused1><|audio|><turn|>    # ← 音声:「あれマジで時間溶けるんだよね、知ってる？」
<|turn>model
<|channel>thought
<channel|><unused6><unused10>style:happy<unused11>あの先週出たローグライクのやつですよね！デッキ構築系ってほんと気づいたら朝になってません？<turn|>
```

### 4.5 発話中の割り込み（`ACT_YIELD`） vs 発話中の相手相づち（再生継続 `ACT_LISTEN`）

**ケース A：発話中に相手が「うんうん」と相づち → 止めずに続行**
```text
<|turn>user
<unused4>再生中: 「ちなみに昨日見つけた論文なんですけど」
<unused3><|audio|><turn|>
<|turn>model
<|channel>thought
<channel|><unused8><turn|>
```

**ケース B：発話中に相手が割り込んだ → 即 `ACT_YIELD` で再生停止**
```text
<|turn>user
<unused4>再生中: 「ちなみに昨日見つけた論文なんですけど、図が」
<unused0><|audio|><turn|>    # ← 音声:「あ、ごめんちょっと待って！いまチャイム鳴った！」
<|turn>model
<|channel>thought
<channel|><unused9><turn|>
```

---

## 5. ランタイムとの責務分担（モジュラー構成）

| レイヤー | 責務 |
|---|---|
| **VAD / Audio Chunker** | マイク／Discord 音声を無音・発話途中・言い淀み等で切り出し、`VOICE_SPEAKING` / `INCOMPLETE` / `COMPLETE` / `BACKCHANNEL` として `<|audio|>` チャンク送出（ASR モデルの常駐不要） |
| **Audio-IN → Text-OUT Duplex Gemma 4 (`tofu-llm`)** | 生音声を直接聴きながら思考・1 トークン行動判断・非同期 `<|tool_call>` 発火・演出タグ付き発話テキスト生成 |
| **Async Tool Runner / Background Agent** | `<|tool_call>` を受け取って非同期実行し、完了次第 `<|tool_response>` をストリームへ注入（重い調査は Shizuku-Duplex の `DELEGATE` 同様に別 LLM へ委譲可能） |
| **Custom TTS + Avatar (`Irodori-TTS` 等)** | ストリーミングパーサが分離した「純テキスト」と「演出タグ」を受け取り、自由に声色・演技・Live2D を制御。`ACT_YIELD` で即フェードアウトし、実際に再生できた位置を `EVT_PLAYING` に記録 |
| **Context Compactor（ターン区切り / 約 5 分ごと）** | 終わった音声ターンをテキスト表現へ畳み直したり会話要約を再構築し、KV キャッシュをスリムに保って 120〜150 ms 推論を維持 |
