# Tofu-LLM v0.7 全体設計・学習マスターガイド

> **最終更新**: 2026-12-10  
> **ステータス**: **Gate 0 通過・v0.7 学習実行中（Gate 1〜4 未実施／未検証）**  
> **関連仕様書**: [`01-protocol.md`](./01-protocol.md)（Protocol v3 規約） / [`02-architecture.md`](./02-architecture.md)（Lv.1 推論ランタイム） / [`03-training-and-eval.md`](./03-training-and-eval.md)（学習・Gate 基準） / [`04-devlog.md`](./04-devlog.md)（実験ログ）

本書は、Tofu-LLM v0.7 の「土台の仕組み → 改造ポイント → 学習データ → リリースまでの関門」を一望するための入門兼アーキテクチャガイドである。  
なお、`docs/02-architecture.md` §1 の禁止ルール（Red Lines）に従い、Gate 0〜4 の全通過記録が揃うまで本バージョンを「完成」「実用可能」とは見なさない。

---

## 1. 素の Gemma 4 12B (`gemma4_unified`) はどういう仕組みか？

Tofu-LLM の土台は Google の `google/gemma-4-12B-it`（`gemma4_unified` アーキテクチャ）である。一般的な音声 LLM（Whisper 等の専用音声エンコーダを前にくっつける方式）とは異なり、**生音声をほぼそのまま Transformer に流し込む「Encoder-Free 構造」**をとっている。

```mermaid
flowchart LR
    PCM["生PCM 16kHz モノラル<br/>40ms = 640サンプル"] --> PROJ["RMSNorm(640, eps=1e-6)<br/>+ Linear(640, 3840)"]
    PROJ --> TOK["音声トークン列<br/>25 tok/s"]
    TOK --> EAR["L0..L12 (凍結はL0..L15)<br/>暗黙の音声エンコーダ (耳)"]
    EAR --> BRAIN["L16..L47<br/>意味理解・対話・判断 (頭脳)"]
    BRAIN --> OUT["出力トークン<br/>(行動タグ + テキスト)"]
```

### 1.1 Encoder-Free の 40ms 独立射影
- 16kHz モノラルの生 PCM 波形を **40ms（640 サンプル）** ごとに切り出し、フレーム内で `RMSNorm(640, eps=1e-6)` → `Linear(640, 3840)` を通すだけで **1 トークン** に変換する（1 秒あたり **25 トークン**）。
- 畳み込み（CNN）や音声クリップ全体の正規化を持たないため、40ms ごとに独立してトークン化でき、ストリーミングで少しずつ KV キャッシュへ追記する設計と相性が極めて良い。

### 1.2 全 48 層の役割分担（「耳」と「頭脳」）
Gemma 4 12B は全 48 層（`sliding_attention` 40 層 `n_swa=1024` ＋ `full_attention` 8 層）で構成される。先行研究（Harwath et al., arXiv:2610.24239 / Rahul et al., arXiv:2611.20954）により、内部で役割が分かれていることが分かっている。
- **L0〜L12（暗黙の音声エンコーダ＝「耳」）**: 波形トークンから音響特徴・音素・語彙を読み取る層。v0.7 では安全マージンを取り、**`L0..15` までを丸ごと凍結**して「耳」を保護する。
- **L16〜L47（意味理解・対話＝「頭脳」）**: 聞き取った内容の意味を理解し、相槌・割り込み判断や返答を組み立てる層。v0.7 の学習対象はここだけに絞る。

### 1.3 素の Gemma 4 12B が持つ 4 つの重要なクセ（制約）

| クセ・制約 | 中身と起きる現象 | v0.7 での対策 |
| :--- | :--- | :--- |
| **完全 causal アテンション** | 音声・テキストは全 48 層で過去のみを参照する（双方向なのは画像のローカル層だけ）。 | 40ms ずつ順次 KV キャッシュへ追記しても、一括入力とビット完全一致する（実測 `max_abs_diff = 0.0`）。 |
| **テキスト先行・音声後置** | `user` ターン内で説明文やイベントタグを `<|audio|>` の「後」に置くと認識精度が劣化する。 | すべての学習データ・推論入力・評価スクリプトで **テキスト／イベント先 → `<|audio>` 後** を厳守する。 |
| **30 秒の崖** | 単一の `<|audio>...<audio|>` スパンが **30 秒（750 tok）** を超えると無限ループや文字化けが発生する。 | ランタイムで **20 秒（500 tok）** に達した時点で `<audio|><|audio>` 境界を自動挿入して分割する。 |
| **`RMSNorm` による微小ノイズ増幅** | フレーム内 `RMSNorm(640, eps=1e-6)` は `-60 dBFS`（RMS ≈ `0.001`）以上の小さな環境音も単位分散へ引き伸ばす。 | デジタル無音（0.0）だけでは実環境の無音を識別できないため、空調・秒針・紙めくり等の実環境音で `ACT_IDLE` を学習する。 |

> **KV ロールバックの前提**: `llama.cpp` で末尾 KV キャッシュを安全に巻き戻す（`llama_memory_seq_rm`）には、`ctx_params.swa_full = true` が必須となる。

---

## 2. どこを固定して、どこをどういじっているのか？（改造ポイント 4 つ）

v0.5 では QLoRA＋合成音声偏重で生声聴解が崩壊し（実マイク CER `0.6818`）、v0.6 では無音負例・汎用ペルソナの欠如や再生中マスク漏れにより 12 連呼ループ等の破綻が起きた。v0.7 ではこれらを根本から解消する **4 つの改造** を行っている。

```mermaid
flowchart TB
    subgraph FIXED["固定・保護する領域 (耳と土台の知識)"]
        E1["embed_audio / embed_vision"]
        E2["layers.0..15 (暗黙の耳)"]
        BASE["Baseモデル分布 (アダプタOFFで参照)"]
    end

    subgraph TRAIN["学習する領域 (全体の 0.36% = 43.8M のみ)"]
        T1["空きトークン埋め込み ID 6..17<br/>semantic_anchor初期化 / token_lr=3e-4"]
        T2["layers.16..47 全線形層 BF16 LoRA<br/>r=16, alpha=16, lr=5e-5"]
    end

    BASE -. "Zero-VRAM Base KL (kl_beta=0.015)<br/>制御トークン除外で忘却防止" .-> T2
    T1 --> T2
```

### 改造①：語彙拡張なしで空きスロット `<unused3..11>` に制御トークンを割り当て
- Gemma 4 の語彙サイズ（**262,144**）は一切変更せず、未使用スロット（ID 6〜17）の範囲内で Protocol v3 の制御トークンを定義する。
- 旧 v2 で使っていた VAD 由来入力タグ `VOICE_*`（`<unused0..2>`, ID 6〜8）は **v3 で完全廃止**（予約枠として残すのみで入出力しない）。
- 埋め込み層は制御スロット（ID 6〜17）だけを `semantic_anchor` で初期化し、高めの学習率 `token_lr = 3.0e-4` で学習する。損失関数でも行動判断トークンに `decision_loss_weight = 2.5`、さらにクラス別重み（`idle: 1.5, speak: 1.0, listen: 1.2, backchannel: 1.2, yield: 2.0`）を掛けて判断精度を優先している。

| ID | 物理トークン | 論理名 | 区分 | 役割 |
|---:|---|---|---|---|
| 6〜8 | `<unused0..2>` | *(旧 `VOICE_*` 予約)* | 廃止 | v3 では一切使用しない（Shadow VAD 排除） |
| 9 | `<unused3>` | `ACT_IDLE` | 出力行動 | 無音・環境音のみ。思考 0 文字で即終了し KV スパン破棄 |
| 10 | `<unused4>` | `EVT_PLAYING` | 入力イベント | AI 自身の TTS が再生中であることを通知（再生中テキストを音声前に付記） |
| 11 | `<unused5>` | `EVT_SYSTEM` | 入力イベント | 配信コメントやタイマ等の確定外部テキストイベント |
| 12 | `<unused6>` | `ACT_SPEAK` | 出力行動 | ターンを取って発話する（演出タグ・非同期 `<|tool_call>` 併用可） |
| 13 | `<unused7>` | `ACT_BACKCHANNEL` | 出力行動 | ターンを奪わず短い相槌（5〜15 文字）だけ返す（`tool_call` 不可） |
| 14 | `<unused8>` | `ACT_LISTEN` | 出力行動 | 発話途中・再生中の相槌のため保持して聴き続ける（先読み `<|tool_call>` 可） |
| 15 | `<unused9>` | `ACT_YIELD` | 出力行動 | 自己発話中に割り込まれたため TTS を即停止して譲る（思考 0 文字） |
| 16 | `<unused10>` | `TAG_START` | 演出タグ | 演出・TTS 制御タグ開始（例: `style:happy`、読み上げ本文へ混入禁止） |
| 17 | `<unused11>` | `TAG_END` | 演出タグ | 演出・TTS 制御タグ終了 |

### 改造②：「耳」は完全凍結し、「頭脳」だけに BF16 LoRA を挿す（0.36% = 43.8M）
- `embed_audio` / `audio_tower` / `embed_vision` / `vision_tower` / `language_model.layers.0..15` を正規表現 `exclude_modules` で完全に凍結する。
- 学習するのは頭脳にあたる **`layers.16..47` の全線形層（`target_modules: all-linear`）** のみ。量子化誤差を避けるため 4-bit QLoRA は使わず **BF16 LoRA**（`use_qlora: false`, `lora_r=16`, `lora_alpha=16`, `lora_dropout=0.05`, `learning_rate=5.0e-5`）を採用。
- 結果として学習対象パラメータはモデル全体の **0.36%（43.8M）** に収まり、素のモデルの聴解基盤を壊しにくい。

### 改造③：忘却防止（Zero-VRAM Base KL 正則化）
- 学習ステップ中に `with model.disable_adapter():` で LoRA アダプタを一時 OFF にし、追加のベースモデルを VRAM に載せずに Base モデル（`google/gemma-4-12B-it`）の出力確率分布を取得する。
- LoRA ON 時の出力分布と Base 分布の乖離に対して **`kl_beta = 0.015`** の KL ペナルティを課す（新設の制御トークンは除外）。これにより、Protocol v3 の行動制御を覚えさせつつ、人間の生声聴解力と汎用日本語能力の忘却を防ぐ。

### 改造④：推論ランタイム（Lv.1 VAD レス 2 状態機械）
旧 `llama-server` HTTP 構成を廃止し、`llama.dll` + `mtmd.dll`（`llama.cpp` build `12207`, CUDA 13）を直接駆動する `Lv1StreamingEngine` を採用。**RMS 閾値や Silero VAD などの Shadow VAD は推論本体にもベンチマークにも一切入れない。**

```mermaid
flowchart TD
    A["状態A: STATE_IDLE_LISTENING (AI非再生中)<br/>物理マスク: ACT_YIELD = -100.0"]
    B["状態B: STATE_PLAYING (AI TTS再生中)<br/>物理マスク: ACT_SPEAK / ACT_BACKCHANNEL = -100.0"]

    A -->|"ACT_IDLE: 2.0s到達でスパン破棄 (直近0.4s残し)"| A
    A -->|"ACT_LISTEN: プローブ破棄し聴取継続 (先読みツール可)"| A
    A -->|"ACT_BACKCHANNEL: 短い相槌をコミット・再生"| A
    A -->|"ACT_SPEAK: kv_turn_start記録・文節単位で並列TTS開始"| B

    B -->|"ACT_IDLE / ACT_LISTEN: 再生と聴取を継続"| B
    B -->|"TTS自然完了: 仮スパン破棄して待機へ"| A
    B -->|"ACT_YIELD: TTS即停止・再生済文節までKV巻戻し＋割込PCM再投入"| A
```

- **連続入力 & 0 トークン思考プローブ**: 40ms ごとに生 PCM を KV キャッシュへ追記しつつ、一定周期（現状 **0.6s**、短縮可）で「今どうすべきか？」をプローブする。思考トークンを原則 0（上限 `thought_budget_cap=16` で `<channel|>` 強制注入）にすることで、プローブ遅延を約 45ms に抑える。
- **無音破棄（`ACT_IDLE`）**: 状態 A で無音・環境音スパンが 2.0s に達したら、スパン開始位置へ KV を完全ロールバックし、直近 **0.4s（10 フレーム）** のルックバック PCM だけを再投入する。無音が何分続いても KV を消費しない。
- **文節ストリーミング TTS**: `ACT_SPEAK` が確定したら `SentenceCutter`（初文節 11 文字以降の `、` または `[。！？!?\n]`、全チャンク上限 `max_clause_chars=38`）で切り出し、`speech.cpp`（`irodori-tts:q8_0`, **`speed=1.0, seed=1, steps=16`**）へ並列投入する。
- **物理マスク & 割り込み巻き戻し（`ACT_YIELD`）**: 状態 B では `ACT_SPEAK` / `ACT_BACKCHANNEL` を `logit_bias = -100.0` で物理禁止し、v0.6 で起きた自己割り込み 12 連呼ループを防ぐ。割り込みで `ACT_YIELD` が出たら TTS を即停止し、実際にリスナーへ届いた文節ウォーターマーク `{played_text}……` だけを `kv_turn_start` から再コミットしたうえで、退避していた割り込み生 PCM を状態 A の新規 `<|audio>` スパンへ即再投入する。
- **その他の安全機構**: `repeat_penalty=1.15` ＋ n-gram/文反復停止、20 秒自動分割、先読み `<|tool_call>` の Forked-Slot 2 相コミット、累積 `n_ctx`（4096）の 75% 到達時の中期自動要約リセット。

---

## 3. v0.7 学習データセットの中身（実測値）

`data/processed/train_v07.jsonl` は、v0.6 の失敗要因（無音負例ゼロ・汎用ペルソナゼロ・Lv.1 形式不一致）をすべて潰した **3,759 セッション** で構成されている。

| 項目 | v0.7 実測値 | 設計要件（`03-training-and-eval.md`） | 狙い |
| :--- | :--- | :--- | :--- |
| **総セッション数** | **3,759 セッション** | 統計・目視確認通過後に学習開始 | Protocol v3 準拠・VAD 入力タグゼロ |
| **実肉声（ReazonSpeech）** | **52.6%** | 40〜55% | 人間の生声に対する聴解力維持（合成音声過学習の防止） |
| **環境音・無音 `ACT_IDLE` 負例** | **18.6%** | 15〜25% | `RMS 0.0005..0.05` の室内暗騒音・秒針・紙めくり・空調音等での誤発火防止 |
| **汎用ペルソナ比率** | **37.2%** | 30% 以上 | 一般人・丁寧語・面接系への差し替え時に特定キャラ口調が漏れるのを防止 |
| **旧合成データの v3 変換** | **700 件** | Protocol v3 形式へ変換 | 既存の対話・相槌・割り込みバリエーションの資産活用 |
| **評価データとのリーク** | **0 件** | 完全分離（`eval_tofu_like` / `eval_astronomy_cat` 除外） | Gate 1〜4 の公正な評価を担保 |

### データ構造の 3 つの工夫
1. **分岐マルチプレフィックス形式**: 推論時は途中プローブ（`ACT_LISTEN`）を KV ロールバックして破棄するため、学習データでも途中 `ACT_LISTEN` を `ACT_SPEAK` の直前に直列接続せず、独立ブランチとして学習する。
2. **発話冒頭の環境音 & 末尾無音**: 発話音声の冒頭に `0.2〜1.2s` の環境音、応答ターン末尾に `0.45〜1.1s` の無音を付与し、実マイク環境に近づけている。
3. **再生中オーバーラップ & KV 巻き戻し整合**: `EVT_PLAYING` 中の相槌・雑音は `ACT_LISTEN` / `ACT_IDLE`、明確な割り込みは `ACT_YIELD` とし、割り込み後の次ターンは `played_prefix……` で切られた KV 巻き戻し後履歴を前提にしている。

---

## 4. 学習〜リリースまでのロードマップ（Gate 0〜4 と現在地）

```mermaid
flowchart LR
    G0["Gate 0: PASS済<br/>単体テスト 38/38<br/>TTS安全設定確認"]
    TR["学習中 (現在地)<br/>gpu01 8GPU FSDP1<br/>0.5/1.0/1.5/2.0 ep"]
    G1["Gate 1: 未実施<br/>生声聴解・キャラ漏れ0"]
    G2["Gate 2: 未実施<br/>Duplex制御・無音耐性"]
    GGUF["GGUF変換: 未実施<br/>Q5_K_M + L0..12 Q8_0<br/>imatrix + tokenパッチ"]
    G3["Gate 3: 未実施<br/>量子化劣化チェック"]
    G4["Gate 4: 未実施<br/>562.8秒 1.0x耐久<br/>人間全尺聴取"]

    G0 --> TR --> G1 --> G2 --> GGUF --> G3 --> G4
```

### 各フェーズの合格基準と現在ステータス

| 段階 | ステータス | 実施内容・合格基準 |
| :--- | :--- | :--- |
| **Gate 0**<br>前提・単体検証 | **PASS 済** | Lv.1 v3 単体テスト **38/38 PASS**、Shadow VAD ゼロ確認済み。TTS 安全設定（`speech.cpp` `speed=1.0, seed=1, steps=16, max_clause_chars=38`）が往復 ASR 検証で `max_cer <= 0.10`・謎言語崩壊 0 件で PASS。 |
| **学習フェーズ**<br>UEC `gpu01` | **実行中（現在地）** | 8× RTX A4000 (16GB) / PyTorch FSDP1 / BF16 LoRA + Zero-VRAM Base KL (`uec_gpu01_v07.yaml`)。`epochs=2`, `save_steps=0.25` で **0.5 / 1.0 / 1.5 / 2.0 epoch** の全チェックポイントを保存し、過学習前（v0.6 では ep1 が最良で ep2 は悪化）の最良点を選定する。 |
| **Gate 1**<br>生声聴解 & ペルソナ | 未実施 | 実マイクカナリア（`064/068/070.wav`）で `avg_cer <= 0.24`、未見 ReazonSpeech 50 件で Base BF16 比 $\Delta\text{CER} \le +1.5\text{ pp}$、ハルシネーション **0 件**。一般人・面接系ペルソナで特定キャラ語彙混入 **0 件**。 |
| **Gate 2**<br>Duplex 制御・無音耐性 | 未実施 | 環境音 `ACT_IDLE` **≥ 95%**、発話途中 `ACT_LISTEN` **≥ 90%**、発話完了 `ACT_SPEAK` F1 **≥ 90%**、再生中相槌/雑音スルー **≥ 90%**、割り込み `ACT_YIELD` **≥ 85%**、非同期ツール JSON 妥当率 **≥ 95%**。 |
| **GGUF 変換**<br>RTX 5070 Ti 向け | 未実施 | 非空日本語＋v3 制御タグ `imatrix`（>500 行、CUDA `llama-imatrix`）計測 → **`Q5_K_M` ベース＋L0–12 `Q8_0` 保護＋`token_embd`/`output` `F16` 保護** → `patch_gguf_tokens.py`（`token_type[6:18]=4` へ修正しサブワード分割崩壊を防止）＋`verify_gguf_tokenizer.py`。ローカル 16GB VRAM で約 14.3 GiB に収める。 |
| **Gate 3**<br>量子化劣化検証 | 未実施 | 実運用 GGUF と最良 BF16 チェックポイントへ同一 Gate 1+2 セットを流し、$\Delta\text{CER} \le +0.5\text{ pp}$、Gate 2 行動一致率 **≥ 95%**。 |
| **Gate 4**<br>1.0× 実時間耐久（最終関門） | 未実施 | **VAD なし 1.0× 実時間**で **562.8 秒**の模擬面接（`--persona general`）とライブ雑談（`--persona tofu`）を完走。自動診断（`scripts/analyze_gate4_run.py`）＋**人間の耳による全尺聴取**で、無音誤発火・質問スルー・連呼ループ・TTS 謎言語化・割り込み破綻・キャラ漏れがすべて **0 件**。 |

---

## 5. 主要ハイパーパラメータ早見表（`uec_gpu01_v07.yaml`）

| パラメータ | 設定値 | 補足 |
| :--- | :--- | :--- |
| `base_model` | `google/gemma-4-12B-it` | BF16 (`use_qlora: false`), PyTorch FSDP1 |
| `lora_r` / `lora_alpha` / `lora_dropout` | `16` / `16` / `0.05` | `target_modules: all-linear`（`L16..47` のみ） |
| `learning_rate` / `token_lr` | `5.0e-5` / `3.0e-4` | cosine スケジュール、`warmup_steps: 0.05` |
| `kl_beta` | `0.015` | Zero-VRAM Base KL（制御トークン除外） |
| `decision_loss_weight` | `2.5` | クラス重み: `idle 1.5 / speak 1.0 / listen 1.2 / backchannel 1.2 / yield 2.0` |
| `max_length` / `epochs` | `4096` / `2` | `save_steps: 0.25` / `eval_steps: 0.25`（0.5 ep 刻み保存） |
| `per_device_train_batch_size` / `grad_accum` | `1` / `2` | `max_grad_norm: 1.0`, `gradient_checkpointing: true` |
