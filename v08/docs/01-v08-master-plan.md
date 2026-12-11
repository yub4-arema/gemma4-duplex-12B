# Tofu-LLM v0.8 開発計画書（完全隔離・リアルタイム特化設計 Rev.2）

- 作成日: 2026-12-10（改訂版：内部矛盾・Zero Shadow VAD 違反・検出力不足・データ調達/ラベル導出を反映）
- 対象: Gemma 4 12B VADレス Lv.1 全二重日本語音声対話モデル（Protocol v3）
- 目標応答初音: **&le; 600 ms（狙い 500 ms）**

---

## 1. なぜ一から作り直すのか（v0.7 の 2 大致命傷）

1. **衛星通話ループを生むリアルタイム構造**
   - `train_v07.jsonl`（3,759セッション）に本物の2人連続会話は **0件**（テレビ1人語り ReazonSpeech 53.0%＋合成TTS 17.7%＋環境音 29.3%）。
   - `ACT_SPEAK` に毎回 `450–1,100ms` の人工無音を付与したため、モデルが「0.5秒以上黙るまで返さない」遅いショートカットを学習。
   - さらに `demo/lv1_session.py` の単一 `self._lock` が「PCM取込・LLM生成・全句TTS合成完了」を直列ブロックし、`probe_interval_s=0.6s`＋`ACT_YIELD=0%` と合わさり「1〜2秒無応答 → 人間が話し直す → AIが喋り出して止まれない」ループが発生。
2. **評価・データの 5 大欠陥**
   - `eval_v07_gates.py:246-262` の欠損WAV無音補完（`tool` 18/20、`playing_bc` 11/20 無効化）。
   - `gate2_playing_yield` の 1ターン構造バグ（学習は全511件が Turn >= 1）。
   - `playing_at + listen` が `2/511`（0.39%）のみ。
   - ツール発火が汎用ペルソナ `0/305`・`available_tags=[]` `0/305`・無発火負例 `76.4%`。
   - Persona-Swap `4/15`（26.7%）が `<unused6><unused10>` 無限ループや decision token 欠落で崩壊。

---

## 2. モデル仕様 & 周辺ランタイム設計方針（検証済み vs 要実測を厳密分離）

### 2.1 量子化・VRAM・プローブ設計
- **量子化方針（設計仮説・Phase 1 / Gate 3 で要実測）**: `L0–12 Q8_0`（聴覚層保護）＋ `L13–47 Q4_K_M`（合計 ~7.8–8.2 GiB）で全48層を RTX 5070 Ti（16GB / Windows WDDM）に乗せる案。
  - ※v0.7 では Gate 3 が WDDM OOM で未実施のため、この量子化構成の劣化量と生成速度（推定 80–110 tok/s）は **未検証・Phase 1 & Gate 3 で初実測** とする。
- **`swa_full = True`（検証済み継承）**: KV ロールバック（`llama_memory_seq_rm`）安全保証のため起動時アサート必須。
- **プローブ周期（Zero Shadow VAD 厳守）**: 固定 `0.25–0.30s`。音響的な無音長計測（Shadow VAD）は一切入れない。`ACT_LISTEN` 出力トークンは毎回 `seq_rm` で即時KV破棄し、KV汚染を防ぐ。

### 2.2 3レーン非同期ランタイム（`v08/src/` 独立実装）
- **Lane A (`Audio Ingest & Watermark`, `_ingest_lock`)**: 200ms PCM を非ブロッキング（<0.5ms）でリングバッファ投入。最新の `_playing_state` と `_played_text_watermark` を保持。
- **Lane B (`KV / LLM Engine Worker`, `_kv_lock` + `ThreadPoolExecutor(max_workers=1)`)**: `llama_context` / `mtmd_ctx` の唯一の所有者（スレッド競合0）。`<turn|>` 到達直後に `_kv_lock` を解放し、TTS完了を一切待たない。
- **Lane C (`Persistent Async TTS Worker`, `_kv_lock` の完全外側)**: `SpeechCancelToken(gen_id, event, active_http_task)` で管理。`ACT_YIELD` 発火時は進行中 httpx を即 abort＋キュー破棄し、Lane B で既再生テキスト末尾まで原子的に `rewind_and_recommit_turn` を実行。

### 2.3 TTS 初動設計 & `ProtocolV3FSM`
- **TTS 初動**: 通常文の `SentenceCutter` 初句フラッシュは **10–14文字**（上限20文字、後続32文字）を維持し、短い相槌・フィラー（15–20種）だけ **事前合成キャッシュ（Zero-Latency Filler Bank）** から 0ms 再生する。
- **`ProtocolV3FSM`**: `llama_engine.py` の `sample_next_token` 最終段に `<0.05 ms/token` の NumPy ロジットマスクを挿入。`available_tags=[]` 時は `TAG_START (16)` を物理マスク。Gate 1 ASR パスだけは `fsm=None`（完全無制約）。

---

## 3. データ調達戦略・ラベル導出規則・設計契約

### 3.1 データ調達（3層構成とライセンス管理）
1. **Layer 1（実会話コーパス）**: オープン日本語2人会話（J-CHAT / CSJ / CEJC 等を Phase 2 で選定）。ダウンロード前に商用可否・再配布制限・タイムスタンプ精度を確認し、規約違反の恐れがあるものは除外。
2. **Layer 2（自前収録）**: 実マイク / Discord 2ch 分離通話録音。本番音響（残響・近接効果）と意図的な割り込み・言いさし Hard Negative を収集（参加者同意・eval話者完全分離）。
3. **Layer 3（実タイミング合成）**: Layer 1/2 の実会話タイミング・重なり分布に TTS（Irodori 等）を適用し、ツール発火・汎用ペルソナ・`available_tags=[]` を補完（人工 450–1,100ms 無音パディング禁止）。

### 3.2 実会話からのラベル導出規則（2ch タイムライン基準）
- **`ACT_SPEAK`**: A 発話後に B が実質返答を開始した直前（A 終了後 `0–300ms` の実ギャップ含む）で切り出し。
- **`ACT_LISTEN`**: ① A 発話途中の活性区間（末尾無音0ms）、および ② A の言い淀みポーズ中（`200–400ms` 無音後に A が再開）を切り出し（Hard Negative 重点配分）。
- **`ACT_BACKCHANNEL` / `playing+listen`**: A 発話中の B 短相槌（<=1.0s）を `ACT_BACKCHANNEL`、B 再生中に A が短相槌を打って B が止まらず継続した区間を `EVT_PLAYING → ACT_LISTEN` として切り出し。
- **`ACT_YIELD`**: B 再生中（Turn >= 1）に A が実質発話を被せて B が停止した重なり区間を切り出し。

### 3.3 学習前 5 大契約（`--strict-v08-audit` 強制ブロック）
1. 主食を実2人会話とし、ReazonSpeech は ASR Replay（約15%）に限定。
2. 人工 450–1,100ms 無音パディング廃止（実会話ギャップ＋言い淀み Hard Negative 対比）。
3. `EVT_PLAYING` は必ず Turn >= 1（`ACT_YIELD >= 35%`, `playing+listen >= 25%`）。
4. 汎用ペルソナ＆`available_tags=[]` >= 35%、汎用ツール 40%、無発火負例 <= 40%。
5. 全WAV実在100%・train/eval非重複・Protocol v3純度・`len <= 4096`（1件違反で `exit 1`）。

---

## 4. 学習レシピ & Gate 0–4 合格基準（検出力強化版）

- **事前検証（Phase 0）**: 凍結 `embed_audio` / `L15` の隠れ状態で日本語韻律（`〜けど` 継続 vs 終了）の線形プローブを実測し、凍結範囲を確定。誤割り込み対策は Hard Negative 学習とモデル自身のトークン確信度制御のみで行い、無音計測（Shadow VAD）は禁止。
- **学習環境・レシピ**: UEC `gpu01`（最大 **10× RTX A4000** / 空き状況に応じ 8–10 GPU FSDP1）、BF16 LoRA (`r=16, α=16`), `weight_decay=0.01`, `token_lr=1.5e-4`, `kl_beta=0.02`, `decision_loss_weight=2.0`, `tool_call(ID 48)=3.0`, `1.5 epoch`。
- **Gate 0**: 単体テスト（FSM・ロック分離・監査）100% PASS、Shadow VAD 0件。
- **Gate 1**: Live Mic avg CER <= 0.20（`070` <= 0.25）、未見 Reazon <= Base + 1.5pp、トークン漏れ/ループ 0件、Persona-Swap 15/15 正常＆漏れ0件。
- **Gate 2**: **各カテゴリ >= 100件（合計 >= 700件）＋Wilson 95% 信頼区間併記**で `idle >= 95%`, `listen >= 90%`, `speak_f1 >= 90%`, `playing_bc >= 90%`（厳格 `listen`）, `playing_yield >= 85%`（2ターン）, `tool_json_valid >= 95%`, `protocol_valid >= 99%`。
- **Gate 3**: GGUF（`L0–12 Q8_0 + L13–47 Q4_K_M`）vs BF16 `ΔCER <= +0.5pp`、行動一致率 >= 95%（初実測）。
- **Gate 4**: ローカル 1.0× 実時間連続耐久（562.8s 模擬面接＋ライブ雑談）で **応答初音 <= 600ms（狙い 500ms）**、無音誤発火・被りループ・人格漏れ・TTS破綻 0件＋全尺人間聴取 PASS。

---

## 5. 5フェーズ実行ロードマップ

| Phase | 作業内容（環境） | Go / No-Go 判定 |
| :--- | :--- | :--- |
| **Phase 0**（隔離・診断） | `v08/` 隔離、ID 6..17 L2ノルム、`live_mic_070` 0.3s余白、凍結 `L15` 韻律線形プローブ（CPU） | レガシー参照0件・凍結層の韻律分離能が数値確定 |
| **Phase 1**（ランタイム先行） | `v08/src/` 7モジュール＋Filler Bank＋**Forced-Decision Harness** 実装＋全48層GPU速度/VRAM初実測（ローカル） | 既存 GGUF でスレッド安全・FSM 0エラー・Cancel停止ms・WDDM全層GPU実測 PASS |
| **Phase 2**（データ調達・構築） | コーパス選定 → **入手・ライセンス確認 → 自前収録（2ch実マイク/通話）** → ラベル導出 → 自己完結 `v08/eval/`（>=700件）構築（ローカル＋UEC CPU） | ライセンス問題0件・`--strict-v08-audit` 全項目 PASS |
| **Phase 3**（学習＆Gate 1–3） | UEC `gpu01`（最大 10× A4000 / 8–10 GPU FSDP1）BF16 LoRA 1.5ep → GGUF量子化＆Gate 1–3 検証 | Gate 1・2（>=700件＋95%CI）・3（初実測）全指標 PASS |
| **Phase 4**（Gate 4 耐久） | ローカル RTX 5070 Ti 1.0× 実時間連続耐久＋全尺人間聴取 | 応答初音 <= 600ms（狙い 500ms）・全異常0件で初めてリリース判定 |
