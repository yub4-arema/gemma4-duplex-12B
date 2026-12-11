# Tofu-LLM v0.8 AI生成・商用クリーン全二重データセット構築ブループリント（Rev.2）

- 作成日: 2026-12-10（Rev.2 敵対的監査反映版）
- 統合ソース: `v08 Synthetic Dataset Architect` ＋ `v08 Dataset Adversarial Auditor`（Rev.2 タイミング＆音響分離監査）
- 原則:
  - **商用クリーン最優先**: 30条の4依存データ・`edge-tts`・`J-CHAT`・`ReazonSpeech` は完全除外
  - **完全隔離**: `v08/` 配下から旧 v0.7 コード（`tofu_llm.data.*`, `demo.*`, `eval.*`, `data/audio/synth-*`）を一切 import・参照しない
  - **Zero Shadow VAD**: RMS 無音閾値や Silero VAD による発話判定・ヒステリシスを一切入れない
  - **Gate 0–4 全通過まで非宣言**

---

## 1. 商用クリーンな素材・エンジン構成

| 区分 | 採用アセット | ライセンス | 用途 |
| :--- | :--- | :---: | :--- |
| **主軸 TTS** | **Irodori-TTS v5 Small (INT8)**（`v08/scripts/render_v08_audio.py`） | **MIT** | 64話者（Train 48 / Eval 完全分離 16）の生成 |
| **AI 側話者** | `Irodori-TTS v5 Small` ＋ `voice/tofu-v5.speaker.safetensors` | MIT / 自前 | AI 発話・`EVT_PLAYING` 実音響エコー・デモ再生用 AI 声 |
| **実音声アンカー** | **Mozilla Common Voice JA**（**20–25%**）＋ 自前実マイク録音（**2–5%**, 30–60分） | **CC0** / 自前 | 100% TTS 化による実マイク ASR・境界判定崩壊を防ぐ必須アンカー |
| **音響拡張 DSP** | `v08/scripts/lib_acoustics.py`（16kHz mono クリーンルーム実装） | 自作コード | 対称ランダム閾値エッジ処理・連続ルームトーン・軽度 RIR・帯域/AGC/μ-law 劣化・エコー重畳 |
| **完全除外** | `edge-tts` / ReazonSpeech / J-CHAT / 旧 `data/audio/synth-*` | グレー / 非商用 | 混入ゼロ（`audit_v08_dataset.py` でハードフェイル検査） |

---

## 2. Rev.2 敵対的監査結果：タイミング＆音響分離設計（必須仕様）

合成全二重データで頻発する「無音長ショートカット」「因果逆転ショートカット」「TTS 境界リーク」を根絶するため、以下の 5 項目を全パイプラインの絶対仕様とする。

### 2.1 学習ラベル切り出しタイミング（Training Layer）

| アクション / イベント | 学習データ切り出し窓 | 分布・配分設計 | 設計根拠（敵対的監査） |
| :--- | :---: | :--- | :--- |
| **`ACT_SPEAK`** 発火点 | **80〜250ms** | 対数正規系（中央値 **~150ms**） | 推論時の物理遅延 **250〜350ms** 加算後、体感応答遅延 **330〜600ms**（500ms 狙い）へ収める |
| **`ACT_LISTEN`** ポーズ長 | **80〜800ms** | **80〜280ms 帯に 40〜50% 配分**（残余 280〜800ms） | `ACT_SPEAK` 全域（80〜250ms）と完全重複させ、**無音長ショートカットを破壊**する |
| **`ACT_YIELD`** 発火点 | **80〜200ms** | 対数正規系（中央値 **~130ms**） | **学習データにフェードアウトを一切焼き込まない**（フェード音が原因ではなく結果になる因果逆転ショートカットを防止） |
| **`ACT_CONTINUE`**（相槌継続） | **80〜250ms** 重畳 | `EVT_PLAYING`（Turn >= 1）中の短相槌 | AI 音声継続のまま非遮断を維持（フェードなし） |
| **`ACT_IDLE`**（環境音・独り言） | 任意連続窓 | 無発話 / 非指向発話＋連続ルームトーン | 誤発火抑制（Zero Shadow VAD 前提） |

### 2.2 割り込み停止フェードの完全分離（Training vs Demo/Playback）

- **学習用 WAV（デフォルトモード）**:
  - `ACT_YIELD` 決定点（80〜200ms）まで AI 再生エコーを**減衰させずにそのまま重畳**し、決定点で厳密に切り出す（`playback_fade_ms = 0.0`）。
  - モデルが「AI の声が小さくなったから `ACT_YIELD` を出す」という因果逆転ショートカットを学習することを物理的に不可能にする。
- **デモ／試聴レンダリング層（`--demo-render` 専用）**:
  - 試聴用の連続 2 話者 WAV を生成する際のみ、任意のシミュレート物理遅延（250〜350ms）の後に **40〜80ms のコサイン・フェードアウト**（`apply_playback_yield_fade`）を適用する。
  - 出力先を `demo_renders/` へ物理分離し、学習 JSONL / WAV へは絶対に混入させない。

### 2.3 TTS エッジ処理＆環境マスクの完全対称化（`lib_acoustics.py`）

- **対称ランダム閾値トリム**: `ACT_SPEAK` / `ACT_LISTEN` の双方で完全に同一のエッジ処理関数を適用する。トリム閾値を **-45〜-30 dB** の範囲でサンプルごとにランダム化し、前後余韻マージンを **20〜50ms** 相当でランダム付与する。
- **ポストスライス再処理の義務化**: 言い淀み・途中切断（長文を連続合成して接続助詞・フィラー途中でスライス）を行った直後も、必ず通常発話と同一のエッジ再処理パイプラインを通し、スライス断面固有の音響痕跡を消去する。
- **連続ルームトーン＋軽度 RIR（結合後必須適用）**:
  - 発話・ポーズ・重畳イベントを結合した後、全編にわたる単一の **連続ルームトーン（SNR 15〜35 dB）** を敷き、10ms 超のデジタルゼロフレームをゼロ化する。
  - **軽度 RIR（RT60 100〜300ms）** を必須適用し、TTS 固有の無響エッジおよびスプライス境界を音響的にマスクする。
  - 通信帯域制限（バンドパス）・簡易圧縮劣化（μ-law 量子化＋ソフトニー AGC、外部バイナリ不要の純 NumPy/SciPy 実装）をプロファイルに応じて注入する。

---

## 3. 合成データの追加落とし穴対策

1. **言い淀み韻律と Minimal Pair**:
   - TTS に途中止め文を読ませず、完結文を連続合成してから接続助詞・フィラー途中でスライス＋ポストスライス再処理を行う。
   - 同一テキスト・同一話者・同一音響プロファイルで韻律/ポーズのみを反転させた **Minimal Pair（`ACT_SPEAK` vs `ACT_LISTEN`）** を言い淀み枠の 30% 以上に強制投入する。
2. **話者相関ショートカットの根絶**:
   - 全 64 話者（Train 48 / Eval 16、完全 disjoint）で全アクション比率を均等化し、話者ID × アクションの Cramér's $V \le 0.05$ を強制する。
3. **`EVT_PLAYING` 実音響オーバーラップ**:
   - 100% Turn >= 1 に限定（Turn 0 での `EVT_PLAYING` を禁止）。直前 AI 音声に遅延（15–60ms）＋スピーカー帯域フィルタ＋RIR を掛けてユーザー音声へ物理加算する（70% 実エコー残留 / 30% ヘッドセット完全 AEC）。
4. **実マイク崩壊の早期検知**:
   - 学習中 `live_mic` CER 劣化がベース比 `+1.0pt` を超えたら `embed_audio` / `L0–15` の凍結範囲を見直す。

---

## 4. 目標ボリューム（Train 5,000 + Val 300 + Eval 4層）

### 4.1 `v08/data/train_v08.jsonl`（5,000 セッション / 約 14,500 ターン）
- 短ギャップ 2人雑談・質疑（`ACT_SPEAK` 80–250ms）：`1,100` セッション（`22%`）
- 言い淀み・途中切断 Hard Negative（`ACT_LISTEN` 80–800ms、80–280ms 帯 40–50%、Minimal Pair 含む）：`850` セッション（`17%`）
- 実重なり `EVT_PLAYING`（`ACT_YIELD` 80–200ms フェードなし / `ACT_CONTINUE` 相槌継続）：`900` セッション（`18%`）
- 非同期ツール呼び出し（汎用40%, `tags=[]` >=35%, 負例希釈 <=40%）：`650` セッション（`13%`）
- `ACT_IDLE` 環境音・独り言・無音耐性：`450` セッション（`9%`）
- **実音声アンカー（Mozilla Common Voice JA CC0 ＋ 自前実マイク＋実マイク劣化ミックス）**：`1,050` セッション（**`21%`**）

### 4.2 `v08/eval/`（4層物理分離・全層 AND 条件で Gate 判定）
1. **`eval/synth_ood/`**（約 400 件）：Eval 専用 16 話者・未使用トピック・未使用ノイズ/RIR・学習データと 8-gram 重複除外。
2. **`eval/minimal_pairs/`**（約 150 ペア = 300 件）：同一テキスト・同一ノイズベッドで韻律/ポーズのみ反転。**Pairwise Exact Match（両問正解で1点）**。
3. **`eval/real_mic_golden/`**（50–100 ターン）：実人間生録音（Dev / Final Holdout 分離）。`synth_ood` との乖離が **精度 `> 5.0pt` または遅延 `> 80ms`** なら合成過学習として強制 FAIL。
4. **`eval/external/full_duplex_bench_ja/`**：[llm-jp/full-duplex-bench-ja](https://github.com/llm-jp/full-duplex-bench-ja)（Apache-2.0）を外部ターンテイキング検証用に隔離配置（台本生成プロンプトからの参照禁止）。

---

## 5. `--strict-v08-audit` 強制ハードフェイル条件（`v08/scripts/audit_v08_dataset.py`）

1. **話者・トピック完全分離**: `Train ∩ Eval == ∅`（話者ID重複 `0`、トピック/8-gram リーク `0`）。
2. **ライセンス出自・隔離**: `edge-tts` / `J-CHAT` / `ReazonSpeech` / 旧 `tofu_llm.data` / `data/audio/synth-*` の混入 `0`、全レコード `commercial_clean == true`。
3. **デジタルゼロ検査**: 連続 `>10ms` のデジタルゼロフレーム比率 `> 0.1%` で FAIL。
4. **タイミング＆因果逆転検査**:
   - `ACT_SPEAK` 発火点が `[80, 250]ms` 範囲外、または `ACT_YIELD` が `[80, 200]ms` 範囲外で FAIL。
   - `ACT_LISTEN` の `80–280ms` 帯配分が `35%` 未満（目標 40–50%）で FAIL。
   - 学習データの `ACT_YIELD` にフェードアウト（`playback_fade_ms > 0`）が設定されていたら即 FAIL。
   - `EVT_PLAYING` の Turn 0 出現 `> 0` で FAIL。
5. **末尾無音長 KS 検定＆話者独立性**:
   - `ACT_SPEAK` vs `ACT_LISTEN`（重複帯域・実測末尾無音）の 2標本 KS 検定を計測し、分布乖離・ショートカットを検証。
   - 話者ID × アクションの Cramér's $V > 0.05$ で FAIL。
6. **低次音響・時間ショートカット分類器ゲート**:
   - テキスト抜きの音響・時間特徴量（末尾無音長・RMS・ピーク・SNR・RT60・トリム閾値・話者ID 等）で 5-fold CV（LightGBM、未導入時は scikit-learn フォールバック）を実行し、**ROC-AUC `> 0.55` なら即 FAIL**。

---

## 6. 実装ファイル一覧（`v08/` クリーンルーム構成）

1. `v08/configs/speaker_pool_v08.yaml` — 64 話者（Train 48 / Eval 16 完全分離）＋ AI 話者（`tofu-v5.speaker.safetensors`）＋音響プロファイル定義
2. `v08/src/schema.py` — Protocol v3 独立データスキーマ（標準ライブラリ `dataclass`、JSONL 読み書き＆厳格バリデーション）
3. `v08/scripts/lib_acoustics.py` — 16kHz mono 音響 DSP（対称ランダム閾値トリム `-45〜-30dB`、ポストスライス再処理、連続ルームトーン SNR `15〜35dB`、軽度 RIR RT60 `100〜300ms`、帯域/μ-law/AGC 劣化、デモ再生専用 40〜80ms コサインフェード）
4. `v08/scripts/gen_v08_scripts.py` — 商用クリーン全二重日本語対話スクリプト（JSONL）生成 CLI（シード固定・話者/トピック分離・Minimal Pair・監査済みタイミング分布）
5. `v08/scripts/render_v08_audio.py` — `Irodori-TTS v5 Small` ＋ `lib_acoustics.py` による学習用 WAV レンダリング＆`--demo-render` 分離再生レンダリング CLI
6. `v08/scripts/audit_v08_dataset.py` — `--strict-v08-audit` 強制ゲート検証 CLI（話者リーク・ライセンス出自・デジタルゼロ・KS 検定・LightGBM/sklearn ショートカット分類器 AUC `<= 0.55`）
