# 開発履歴・実験ログ (`tofu-llm`)

> **最終更新**: 2026-12-12  
> **ステータス**: `v0.7` 実装・データ再構築・学習フェーズ（`v0.6` は未完成・不採用のため HF 削除済み、`gpu04` 全解放済み）

## 現状のまとめ（2026-12-10 時点）

- **HF 保管モデル**: `https://huggingface.co/yub4-arema/duplex-gemma4-12b-v0.5-merged` のみ（`v0.6` は未完成のため HF 削除済み）
- **計算環境**:
  - ローカル PC: Windows / RTX 5070 Ti (16,303 MiB VRAM) / `llama.cpp` build `12207` (`llama.dll` + `mtmd.dll`) / `speech.cpp` (`irodori-tts:q8_0`) & `Irodori-TTS v5`
  - `gpu04`: 退却・`/data/t2511162/` 全解放済み（ログは `outputs/gpu04_archive/` へ退避済み）
  - 学習ノード: UEC `gpu01`（RTX A4000 × 10 空き 0%, `/data` 4.9 TB 空き, `google/gemma-4-12B-it` キャッシュ済み）
- **現在地**: v0.6 崩壊後の全面監査（2026-12-10）により、Protocol v3（`ACT_IDLE` 追加）、2 状態プローブ制御、TTS 安全パラメータ（Gate 0.3 PASS）を確定し、Phase 1（VAD レス Lv.1 ランタイム）から Gate 4 まで順次実装・検証中。

---

## 2026-12-09: v0.5 デプロイ・GGUF パッチ・実マイク診断

### 1. GGUF トークナイザ破壊バグ修正
- `tokenizer.ggml.token_type[6:18]` が `1`（NORMAL）のままだと `<unused0>`〜`<unused11>` がサブワード分割され、Audio-IN が 1/7 まで崩壊することを確認。`scripts/patch_gguf_tokens.py` で `4`（`USER_DEFINED`）へ修正後、ローカル `v0.5-Q4_K_M` は Text 11/12、合成 ASR 2/2、Audio-IN 6/7 を記録。

### 2. 実マイク通話ログ診断 (`20261209-200206-022647.jsonl`)
- `v0.5` は 4-bit NF4 QLoRA ＋ Edge-TTS 偏重 4 epoch ＋ KL 正則化なしで上位層（`layers.16..47`）が合成音声分布へ過学習し、実マイク `064/068/070.wav` で `avg_cer = 0.6818`・幻覚を起こしていた。

---

## 2026-12-09 (夜) 〜 12-10 (深夜): Lv.1 基盤試作・v0.6 学習・崩壊ポストモーテム

### 1. Lv.1 連続ストリーミング基盤の実機検証 (`src/tofu_llm/runtime/llama_lv1.py`, `ae53936`)
- `llama.dll` + `mtmd.dll` build 12207 (`swa_full=True`, FlashAttention, KV `Q8_0`) で、全長一括 vs 200ms 分割の埋め込み差分 `max_abs_diff = 0.0`、ロールバック `0.03〜0.05ms` でビット完全一致、TTFT `18.0〜26.7ms`・生成約 `60 tok/s` を確認。

### 2. v0.6 学習・Gate 1 結果（中間知見）
- `train_v06.jsonl`（計 1,334 セッション、トウフ関連 0 件）で BF16 LoRA (`L0..15` 凍結, `r=16`, `lr=5e-5`, `kl_beta=0.01`, 8× RTX A4000 FSDP1) を 2 epoch 学習。
- **Gate 1 実マイク結果（8-bit）**: `v0.6-ep1` で `avg_cer = 0.2367`・幻覚 0 件と大幅改善を確認。一方 `ep2` (`checkpoint-168`) は `avg_cer = 0.4271` へ悪化。

### 3. v0.6 全尺模擬面接ポストモーテム（`realtime_1x_tofulive_interview_general_v06.mp3`, FAIL・不採用）
- 562.8 秒の 1.0× 実時間テストを全尺聴取＋字幕突合した結果、2 分時点から無音区間での簡易 RMS VAD（`rms >= 0.018`）誤発火、質問丸スルー、「いえいえ、トウフも勉強になります」12 連呼、「はい、どうぞ」7 連打、`speech.cpp (speed=1.2)` の謎言語崩壊を確認し不採用・HF 削除・`gpu04` 撤収とした。

---

## 2026-12-10 (日中): 深掘り監査と v0.7 への抜本修正

### 1. 方針監査で特定した 6 つの追加バグ／設計漏れ
1. **12 連呼ループの真因**: `probe_audio_stream()` が再生中（`playing_at` あり）に `generate_greedy()`（`logit_bias` なし・`repeat_penalty` なし・`max_tokens=48`）で **`ACT_SPEAK` を許可していた** ため、自分の発話再生中に自分で割り込み・再延長して自己増殖していた。→ 2 状態機械（`STATE_PLAYING` では `ACT_SPEAK`/`ACT_BACKCHANNEL` を `-100.0` マスク）へ修正。
2. **無音破棄の欠如**: `ACT_LISTEN` のみでは長時間無音で KV が 25 tok/s 膨張し 30 秒の崖・SWA 窓破壊を起こす。→ `<unused3>` (ID 9) を **`ACT_IDLE`** として再定義し、0.4s ルックバックのみ残して無音スパンを破棄。さらに Gemma 4 の `RMSNorm(640, eps=1e-6)` は微小暗騒音を増幅するため、多様な実環境音（`RMS 0.0005..0.05`）で負例学習する設計に変更。
3. **Lv.1 推論との形式不一致・思考遅延**: ロールバックされる途中プローブに 20〜50 文字思考は不要で遅延悪化の元。`ACT_IDLE` / 非ツール `ACT_LISTEN` 等は **0 トークン思考** を標準とし、学習データも途中ブランチと連続フル発話 `ACT_SPEAK` を直列結合しない分岐マルチプレフィックス形式へ刷新。
4. **Gemma 4 テキスト先行ルール違反**: `render_replay_session` / `AsrRegressionCase` / `evaluate_reazon_asr_hf` で `<|audio|>` がテキストの前に置かれていたバグを発見・修正。
5. **汎用ペルソナ欠落 & `imatrix` 失敗**: `TRAIN_PERSONAS` に一般人・丁寧語ペルソナが 0 件だったため 4 件追加。また `build_gguf_v06.log` で `calib_ja.txt` が 0 行・`llama-imatrix` が CPU ビルドだった失敗を修正（CUDA ビルド＋検証済み非空テキスト）。
6. **TTS 安全設定の検証（Gate 0.3 PASS, `outputs/tts_safety_check/tts_safety_report.json`）**:
   - Qwen3-ASR-1.7B による往復 CER 検証の結果、`speechcpp` `speed=1.1` では語句脱落（`CER=0.1250`）が出た一方、**`speech.cpp (irodori-tts:q8_0)` `speed=1.0, seed=1, steps=16`**（一括 `avg_cer=0.0200, max_cer=0.0600, 420ms` / 38 字分割 `avg_cer=0.0611, max_cer=0.1000, 785ms`）および `Irodori-TTS v5`（`split38 avg_cer=0.0200, max_cer=0.0600`）で崩壊ゼロを確認。`tts_speed=1.0, tts_seed=1, max_clause_chars=38` を標準採用した。

---

## 2026-12-10 (午後): 記録の整理

- v0.7 の計画ガイド（`docs/00-v07-plan-guide.md`）、データ作成・評価と学習設定の更新、インタビュー・YouTube ライブ・v0.6 実行用のスクリプトを commit した（`45777a9`〜`eb2ba8b`）。

---

## 2026-12-11: v0.8 パイプライン

- v0.8 のパイプライン、本番コーパス 17 ファイル、Swarm への引き継ぎ手順（`v08/HANDOFF_SWARM_RUNBOOK.md`）、計画（`docs/05-v08-plan.md`、`v08/docs/`）を追加した（`f7cd964`）。

---

## 2026-12-12: v0.8.1 の Phase 1・2 と、声の構成の決定

### 記録・台本（ブランチ `v081-phase2-save`）
- v0.8.1 の途中成果を保存した（`v08_1/PLAN.md`、`PHASE1.md`、`PHASE2.md`、runtime、台本 v1 の 320 会話）（`cfd0ca6`）。
- 台本 v2: system 空 20%、相槌 30%、割り込み 30%。学習と評価の話題・話者の重なりは 0（`3abd82f`）。
- 台本 v3 は「｜」のあるターンが 60.9%、v4 は AI 側の話者を割り当てた版。
- 判定点の表 2,000 点（SPEAK 500 / LISTEN 940 / YIELD 240 / IDLE 320）、音の加工、検査 1〜4 のスクリプトを作った（`f1757c5`）。強制アラインメント用の `align_lib` は `80ad398`。
- YODAS の実声 282 点（学習 240 / 評価 42、44 動画）を選んだ。音声は未作成（`d1c1842`）。

### 声の構成（経緯は `06-voice-history.md`）
- 配信と Web アプリの声を一度 Irodori-TTS v5 MF にし、その日のうちに v5 Small RF + 学習済み Speaker Inversion に戻した（`a10fa51`、`d1c1842`）。`PLAN.md` の声の指定も v5 Small に変えた。
- これにより、MF で作った声・判定点の音・履歴の合成・ASR・検査の数字はすべて無効にした（`v08_1/PHASE2.md`）。
- v5 Small の実測: 4.36 秒の音声を 0.514 秒で合成（RTFx 8.5）。

### v0.8 の音の漏れ対策
- LISTEN（発話の途中）の無音を 0 ms にする、末尾の自然な減衰、意味の切れ目での切り分け、再生中ターンの上限などを `v08/scripts/` と `v08/src/schema.py` に入れた（`PLAN.md` 3.2(1) に対応）。

### 残っている課題
- トウフ以外の複数話者の声は、Speaker Inversion だけでは作れない（学習用の音声がない）。オーナーの判断待ち（`v08_1/PHASE2.md`）。
