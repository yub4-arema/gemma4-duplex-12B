# Tofu-LLM v0.8 開発方針・設計仕様書

> **作成日**: 2026-12-10
> **ステータス**: 設計確定・レビュー待ち（v0.7 2.0 epoch 完走待ち＋事前診断前）
> **前提ルール**: Shadow VAD（RMS 閾値・Silero VAD 等）一切禁止。Gate 0〜4 すべて再現可能な PASS ログが揃うまで「完成」「実用可能」とは呼ばない。

---

## 1. エグゼクティブサマリ：なぜ v0.8 を作り直すのか

v0.7（Gemma 4 12B BF16 LoRA / Protocol v3）は、**「耳（`L0–15` + `embed_audio`）の完全凍結」「環境ノイズ込みの `ACT_IDLE` 学習」「Zero-VRAM Base KL」** により、生マイク ASR（`0.2366`, Base 比 `-15.73 pp`）と無音耐性（`ACT_IDLE 100%`）の土台を実証した。

しかし、3 体制の敵対的監査および Claude Code（独立アーキテクトレビュー）とのクロスチェックにより、**v0.7 はモデル容量不足ではなく「① 学習データの構造的欠損」「② 評価ハーネスの無言フォールバック欠陥」「③ 推論時の無制約デコーディング」の 3 要因で Gate 1/2 を落としている**ことが確定した。

| 軸 | v0.7 で確定した致命的欠陥 | v0.8 での根本対策 |
| :--- | :--- | :--- |
| **データ構造** | `playing_at + listen`（相槌スルー）が **2/511 件 (0.39%)** しかなく、`available_tags=[]` のツール例が **0/305 件**、汎用ペルソナのツール例が **0/305 件**（負例希釈 `76.4%`） | `playing_at + listen` を **240〜350 件**へ拡充、`available_tags=[]` を全 Duplex/ツールの **35%以上**、汎用ペルソナツール **40%**、負例希釈を **50%以下**へ圧縮 |
| **推論制御** | `<channel|>` 直後の 2 状態バイアスのみで、本文中の `ACT_*` 混入や `available_tags=[]` 時の `<unused6><unused10>` 無限ループを防げない | ランタイム（`llama_lv1.py`）＆ Gate 2/3/4 に **決定論的 FSM 文法制約デコーディング** を導入（Gate 1 ASR は生・無制約で厳格評価） |
| **学習レシピ** | `token_params` が `weight_decay=0.0` + `token_lr=3e-4` で ID `6..17` のノルム膨張リスク、`train_lora.py:293,313` の無言テキスト化・末尾切断 | `token_lr=1.5e-4` + `weight_decay=0.01` + ノルム監視、`kl_beta=0.02`、`decision_loss_weight=2.0`、`tool_call` (ID `48`) 重み付け、build 時 `<=4096` 全音声維持アサート |
| **評価ハーネス** | 欠損 WAV を無言で空ターン化（`gate2_tool` 18/20・`playing_bc` 11/20 無効）、`gate2_playing_yield` が非現実な 1 ターン構成、ペルソナ切替の 4/15 プロトコル破綻を `0` 漏れ報告 | 欠損 WAV は即 `FileNotFoundError`、Gate 2 音声を完全自己完結化、`EVT_PLAYING` 全件を 2 ターン化、制御トークン漏れ・ループ・プロトコルエラーを Gate 1/2 の必須不合格条件化 |
| **ローカル実行** | `run_realtime_duplex_bench.py` が `n_gpu_layers=99` 固定のため、Windows WDDM 断片化下で `10,249 MiB` 連続確保が OOM | `n_gpu_layers` CLI 引数を追加し、常駐アプリ併用時は **`40–44`**（`~8.2–9.0 GiB`）で安全動作させる |

---

## 2. v0.7 敵対的ポストモーテム（v0.6 → v0.7 → v0.8 指標推移）

| Gate / 指標 | Base BF16 | v0.6 (`ep1`) | v0.7 `ep0.5` | v0.7 `ep1.0` | **v0.8 目標** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gate 0: Unit Test / TTS 安全** | N/A | FAIL (RMS VAD) | PASS (38/38) | PASS (38/38) | **PASS** + 監査強化 |
| **Gate 1: 生マイク CER (`064/068/070`)** | `0.3939` (`070`: `0.2857`) | `0.2367` | `0.2366` (`070` 3×ループ) | `0.2366` (`070` 先頭13字欠落) | **`<= 0.20`** (`070 <= 0.25`) |
| **Gate 1: Held-out CER (`n=50`)** | `0.7396` (med `0.5631`) | `0.6072` (n=5) | `1.1505` (med `0.3750`) | `0.7262` (med `0.3333`) | **`<= Base + 0.015`** |
| **Gate 1: トークン漏れ / ループ** | 0 漏れ / 18 hal | 2/5 hal | `<unused6>` 2件, `<channel|>` 1件 | `<unused6>` 1件, `<channel|>` 2件, `ho_004` 64×ループ | **漏れ `0` / ループ `0`** |
| **Gate 1: ペルソナ切替 (15 件)** | N/A | 未実施 (G4漏れ) | 0 漏れ / **4/15 プロトコル破綻** | 0 漏れ / **4/15 破綻 (`q0` 無限ループ)** | **`0/15` 漏れ & `15/15` 正常** |
| **Gate 2: `idle_silence_acc`** | N/A | N/A | `100.0%` | `100.0%` | **`>= 95%`** |
| **Gate 2: `mid_speech_listen_acc`** | N/A | N/A | `30.0%` | `63.3%` | **`>= 90%`** |
| **Gate 2: `complete_speak_f1`** | N/A | N/A | `76.9%` | `87.9%` | **`>= 90%`** |
| **Gate 2: `playing_backchannel_pass`** | N/A | N/A | `45.0%` (11件WAV欠損) | `50.0%` (11件WAV欠損) | **`>= 90%`** (`{"listen"}` 厳格) |
| **Gate 2: `playing_bargein_yield`** | N/A | N/A | `0.0%` (1ターン構造ズレ) | `0.0%` (1ターン構造ズレ) | **`>= 85%`** (2ターン実運用準拠) |
| **Gate 2: `tool_json_valid_rate`** | N/A | N/A | `0.0%` (18件WAV欠損) | `0.0%` (18件WAV欠損 + 0/2) | **`>= 95%`** (必須引数含む) |
| **Gate 3: GGUF vs BF16 整合** | N/A | 未実施 | 未実施 | 転送済 (WDDM OOM) | **`ΔCER <= +0.5 pp`, 一致 `>= 95%`** |
| **Gate 4: 562.8s 1.0× 実走** | N/A | FAIL (40/98人格漏れ・ループ多発) | 未実施 | 未実施 | **PASS (全尺人間聴取 0異常)** |

---

## 3. Claude Code 独立レビューとのクロスチェック結果

ローカルの Claude Code CLI による独立監査（`outputs/claude_v08_review.md`）をコードベースと照合し、**採用事項**と**修正・却下事項**を明確に分離した。

- **全面採用**:
  1. `L0–15` + `embed_audio` 凍結・BF16 LoRA (`r=16, α=16`) を維持し、モデル容量の過剰改造（Rank 拡大・DPO/RL・Protocol v4 化・`thought` 復活）は行わない。
  2. ランタイム＆ Gate 2/3/4 への **FSM 文法制約デコーディング** 導入。
  3. GPU 学習前のゼロコスト事前診断（ID `6..17` の L2 ノルム検査、`live_mic_070` 冒頭 0.3s パディング検証、`v0.7-ckpt236` での FSM 動作確認）。
  4. `ASR_SYSTEM_PROMPT` の学習・評価統一（`eval_v07_gates.py:227–234` 修正）。
- **コード検証に基づき修正・却下した点**:
  1. **ハイパラ一括弱体化の回避**: Claude 案（`token_lr 1e-4` + `kl_beta 0.03` + `decision_weight 1.5` + `class_weights 1.0` + `epochs 1.25`）は同時適用すると制御トークン学習不足と cosine スケジュール崩壊を招く。コード監査で `train_lora.py:553` の `token_params` が `weight_decay=0.0` だったことが判明したため、**`token_lr=1.5e-4` + `weight_decay=0.01` + `kl_beta=0.02` + `decision_loss_weight=2.0` + `epochs=1.5`** の中庸設定を採用。
  2. **Gate 1 ASR への文法マスク禁止**: Gate 1 ASR で制御トークン ID `6..17` をマスクすると埋め込みドリフトの検出が隠蔽されるため、**Gate 1 ASR は必ず生・無制約デコーディングで合否判定**する。
  3. **Forced Alignment 過剰構築の回避**: ノイジーな ReazonSpeech に対する MFA/Julius 構築は避け、既存 ASR タイムスタンプ＋音響品質フィルタ（尺 `0.65–2.40s`, `active_ratio >= 0.50`, `RMS >= 0.025`, `end_sil == 0`）でクリーンな途中切断を実現する。
  4. **追加発見（`eval_v07_gates.py:424`）**: `gate2_playing_backchannel` が `{"listen", "idle"}` 両方を正解扱いしていたバグを修正し、人間相槌のみ・`{"listen"}` 厳格判定に分離する。

---

## 4. v0.8 アーキテクチャ & 学習レシピ（`uec_gpu01_v08.yaml`）

### 4.1 推論 FSM 文法制約デコーディング（`llama_lv1.py` / Gate 2–4）

```mermaid
stateDiagram-v2
    [*] --> DECISION: "<channel|> (ID 101) 直後"
    DECISION --> TURN_END: "ACT_IDLE (9) / ACT_LISTEN (14) / ACT_YIELD (15)"
    DECISION --> TAG_OR_BODY: "ACT_SPEAK (12) / ACT_BACKCHANNEL (13)"
    note right of DECISION
        IDLE/LISTENING時: ACT_YIELD(15)禁止
        PLAYING時: ACT_SPEAK(12), ACT_BACKCHANNEL(13)禁止
    end note
    TAG_OR_BODY --> TAG_BODY: "TAG_START (16) ※available_tags 非空時のみ許可"
    TAG_BODY --> BODY: "TAG_END (17)"
    TAG_OR_BODY --> BODY: "通常テキスト / <|tool_call> (48)"
    BODY --> TURN_END: "<turn|> ※本文中は ID 6..15 を常時禁止"
    TURN_END --> [*]
```

- `available_tags == []` のとき `TAG_START` (ID `16`) を物理マスク → `<unused6><unused10>` 無限ループを **0%** に封殺。
- `<channel|>` 直後は有効な行動トークンのみ許可 → `q4` の行動トークン欠落を **0%** に封殺。

### 4.2 学習ハイパーパラメータ対照表

| 項目 | v0.7 (`uec_gpu01_v07.yaml`) | **v0.8 (`uec_gpu01_v08.yaml`)** | 変更理由 |
| :--- | :--- | :--- | :--- |
| ベース / 並列 | Gemma 4 12B BF16 / FSDP1 | **維持** | 実音声 ASR 保持の実績あり |
| 凍結 / LoRA | `L0–15`+`embed_audio` 凍結 / `L16–47` `r=16, α=16, lr=5e-5` | **維持** | 耳の保護と必要十分な表現力 |
| 制御トークン学習 | `token_lr=3e-4`, `weight_decay=0.0` | **`token_lr=1.5e-4`, `weight_decay=0.01`** + L2 ノルムログ | ID `6..17` の `lm_head` ノルム膨張防止 |
| Base KL | `kl_beta=0.015` | **`kl_beta=0.02`** | 適度な忘却抑制強化 |
| 損失重み | `decision=2.5`, `yield=2.0, idle=1.5`, `tool_call=1.0` | **`decision=2.0`**, `idle/listen/bc/yield=1.2`, **`tool_call(ID 48)=3.0`** | 過剰 `yield` バイアス解消＆ツール発火強化 |
| Epoch / 保存 | `2.0 ep` (0.25 刻み) | **`1.5 ep`** (`0.5 / 0.75 / 1.0 / 1.25 / 1.5` 全保存) | `1.0 ep` を cosine LR の肩に配置し過学習防止 |
| 系列長ガード | 無言オーディオ→テキスト変換＆末尾切断 (`:293,:313`) | **ビルド時 `len <= 4096`（全音声維持）を強制アサート** | 壊れたターン・切断 `<turn|>` の混入ゼロ化 |
| ASR プロンプト | train のみ `ASR_SYSTEM_PROMPT` 付与 | **train / Gate 1 eval ともに `ASR_SYSTEM_PROMPT` 統一** | 学習・評価のプロンプトズレ解消 |

---

## 5. v0.8 データセット再設計仕様（`train_v08.jsonl`）

目標総量: **約 4,500〜5,500 セッション**（Duplex 80–82% + ReazonSpeech ASR Replay 18–20%）。

| カテゴリ | v0.7 実績 | **v0.8 目標** | 具体的な構築・修正ルール |
| :--- | :---: | :---: | :--- |
| **ReazonSpeech ASR Replay** | `638` sess (`17.0%`) | **`850–1,000` sess (`18–20%`)** | **30% は先頭無音 `<40ms`**（`live_mic_070` 型の先頭欠落対策）、`>=20%` は 8–20 秒長尺、Base 照合で字幕欠損クリップを除外 |
| **`ACT_IDLE`（無音・環境音）** | `1,378` turns (`18.6%`) | **`15–18%`** | 実環境ノイズ（`RMS 0.0005..0.05`）、`>=30%` を発話直後または `EVT_PLAYING` 中に配置 |
| **`ACT_LISTEN`（発話途中）** | `500` turns (`6.7%`) | **`700–950` turns (`10–12%`)** | 盲目 45–62% 切断を廃止。**`0.65–2.40s`・`active_ratio >= 0.50`・`RMS >= 0.025`・`end_sil == 0ms`**＋未完結フレーズ境界のみ採用 |
| **`playing_at + listen`（相槌スルー）** | **`2` turns (`0.39%`)** | **`250–350` turns (`playing` の `>=30%`)** | **100% 2ターン以上（直前に `ACT_SPEAK`）**。実音声短相槌（うん/はい/なるほど等 0.3–1.2s）＋合成短相槌＋`build_v07_dataset.py:456-460` の `if yield ... elif listen` 排他撤廃 |
| **`playing_at + yield`（割込譲歩）** | `243` turns (`3.3%`) | **`400–450` turns (`playing` の `~40%`)** | **100% 2ターン以上**。相槌スルーと 1:1 近くで対比学習させ、過剰 `yield` を防止 |
| **非同期ツール呼び出し** | `305` turns (`4.1%`) | **`500–600` turns (`6–7%`)** | **汎用ペルソナ `>=40%`**（v0.7 は 0%）、**`available_tags=[]` `>=35%`**（v0.7 は 0%）、`available_tools` 付与時の負例希釈を **`76.4% → 40–50%`** へ圧縮（`build_v07_dataset.py:806` の付与率 `0.4 → 0.12`） |
| **汎用ペルソナ & タグ無し Duplex** | 汎用 `37.2%` / タグ無し極少 | **汎用 `>=40%` / `available_tags=[]` `>=35%`** | タグ付きセッションでも `ACT_SPEAK` 冒頭の `TAG_START` 率を `<=30%` に抑え、無条件タグ癖を排除 |

---

## 6. 評価ハーネス改修 & 学習前 Go/No-Go ゲート

### 6.1 評価ハーネス必須修正
1. **`scripts/eval_v07_gates.py:246-262`**: `ev.voice.audio_path` がディスクに存在しない場合は無言フォールバックせず **即 `FileNotFoundError`**。
2. **Gate 2 音声の完全自己完結化**: `gate2_v08.jsonl` から旧 `data/audio/synth-*` 参照を全廃し、全履歴ターン含む WAV を `data/eval/audio_gate2_v08/` 配下にコピー＋sha256 マニフェスト検証。
3. **`gate2_playing_yield` / `gate2_playing_backchannel` の 2 ターン化**: 全件を `[先行発話 -> ACT_SPEAK, playing_at + 音声 -> yield / listen]` の実運用準拠 2 ターンに統一し、`playing_backchannel` は人間相槌 100%・`{"listen"}` 厳格判定に修正。
4. **Gate 1 厳格化（`eval_v07_gates.py` / `real_mic_gate.py`）**:
   - NFKC 正規化導入、`max_avg_cer` デフォルト `0.24` 統一、欠損カナリア即エラー化。
   - **トークン漏れ（ID `6..17`, `<channel|>`, `<|turn>`）**・**反復ループ（4-gram×4 または 2.5×長超過）**・**ペルソナ切替プロトコルエラー**をすべて不合格項目に追加。
   - Held-out の字幕ズレ 4 クリップ（`ho_018/019/042/047`）をクリーン版へ差し替え。

### 6.2 学習前 Go/No-Go チェックリスト（全項目 PASS まで GPU 学習を起動しない）

- [ ] **事前診断 1**: `v0.7-ckpt236` の ID `6..17` Embedding L2 ノルム検査（CPU のみ・1 分）
- [ ] **事前診断 2**: `live_mic_070` 冒頭 0.3s 無音パディング実験で先頭欠落の主因確定（1 分）
- [ ] **事前診断 3**: FSM 文法制約デコーディングを実装し、`v0.7-ckpt236` でペルソナ切替エラー `4/15 → 0/15` ＆ ランダム logits 1,000 回テスト `0` 違反を確認
- [ ] **事前診断 4**: `format_dataset.py --strict-v08-audit` が **終了コード 0**（欠損 WAV `0`、リーク `0`、`len <= 4096` 全音声維持、`playing_at+listen >= 250`、汎用ツール `>= 35%`、`available_tags=[] >= 30%`、負例希釈 `<= 50%`）
- [ ] **事前診断 5**: 修正済み Gate 1+2 ハーネス上で Base Gemma 4 12B の新ベースラインを再計測
- [ ] **ローカル実行準備**: `run_realtime_duplex_bench.py` に `--n-gpu-layers` 引数を追加（WDDM 環境では `40–44` 指定で OOM 回避）

---

## 7. 実行ロードマップ

1. **Phase 0（今夜・v0.7 完走待ち中）**: v0.7 2.0 ep（18:20 ごろ完了）を邪魔せず、上記「事前診断 1〜3」＋「評価ハーネス修正＋`build_v08_dataset.py` 実装」を完了させる。
2. **Phase 1（データ生成＆厳格監査）**: `train_v08.jsonl` / `gate2_v08.jsonl` を構築し、`--strict-v08-audit` と Base 新ベースラインを PASS させる。
3. **Phase 2（v0.8 FSDP1 学習・`gpu01`）**: `uec_gpu01_v08.yaml`（1.5 epoch, 約 3.5〜4 時間）を回し、0.5 / 0.75 / 1.0 / 1.25 / 1.5 ep を `gpu02` で順次 Gate 1+2 評価。
4. **Phase 3（Gate 3 GGUF ＆ Gate 4 実時間 1.0× 耐久）**: 最良チェックポイントを `imatrix` 入り `Q5_K_M + L0–12 Q8_0` 化 → Gate 3 PASS → ローカル RTX 5070 Ti で 562.8s 面接＋雑談実走＆全尺人間聴取 PASS。
