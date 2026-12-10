# 開発履歴・実験ログ (`tofu-llm`)

> **最終更新**: 2026-12-10  
> **ステータス**: `v0.7` 再設計フェーズ（`v0.6` は未完成・不採用のため HF 削除済み、`gpu04` 全解放済み）

## 現状のまとめ（2026-12-10 時点）

- **HF 保管モデル**: `https://huggingface.co/yub4-arema/duplex-gemma4-12b-v0.5-merged` のみ（`v0.6` は未完成のため HF 削除済み）
- **計算環境**:
  - ローカル PC: Windows / RTX 5070 Ti (16,303 MiB VRAM) / `llama.cpp` build `12207` (`llama.dll` + `mtmd.dll`) / `speech.cpp` (`irodori-tts:q8_0`)
  - `gpu04`: 退却・`/data/t2511162/` 全解放済み（約 259 GB 解放、評価 JSON・ログ 31 件は `outputs/gpu04_archive/` へ退避済み）
- **現在の課題**: `docs/02-architecture.md` §4 の未実装ランタイム項目（VAD レス連続プローブ・`repeat_penalty`・KV 巻き戻し・スパン分割・TWL・プロトコル v3 移行）および `docs/03-training-and-eval.md` の v0.7 データ・Gate 0〜4 を順序通りに潰す段階。

---

## 2026-12-09: v0.5 デプロイ・GGUF パッチ・実マイク診断

### 1. GGUF トークナイザ破壊バグ修正
- `tokenizer.ggml.token_type[6:18]` が `1`（NORMAL）のままだと `<unused0>`〜`<unused11>` がサブワード分割され、Audio-IN が 1/7 まで崩壊することを確認。`scripts/patch_gguf_tokens.py` で `4`（`USER_DEFINED`）へ修正後、ローカル `v0.5-Q4_K_M` は Text 11/12、合成 ASR 2/2、Audio-IN 6/7 を記録。

### 2. 実マイク通話ログ診断 (`20261209-200206-022647.jsonl`)
- 71 チャンクの実マイク通話で後半が崩壊した原因を **Whisper medium vs Base Gemma 4 12B vs v0.5-merged** で切り分け。
  - `064.wav`（「私の会話で聞こえますか？」）→ Base 正常 / v0.5「お母さん、今どこにいるの？」
  - `068.wav`（「大丈夫ですか？どうされましたか？」）→ Base 正常 / v0.5「何をおっしゃるんですか。」
  - `070.wav`（「大丈夫ですか？聞こえていますか？」）→ Base 正常 / v0.5「何、それですか。」
- **原因**: `v0.5` は `embed_audio`・`layers.0..15` を凍結していたものの、4-bit NF4 QLoRA ＋ Edge-TTS 偏重 4 epoch ＋ KL 正則化なしで上位層（`layers.16..47`）が合成音声分布へ過学習していた。あわせて旧デモ側のチャンク強制切断・1.5s 重複コピー・非再生時 `ACT_YIELD` 25 回暴発・ツール本文漏れを修正。

---

## 2026-12-09 (夜) 〜 12-10 (深夜): Lv.1 基盤試作・v0.6 学習・Tofulive TTS 連携

### 1. Lv.1 連続ストリーミング基盤の実機検証 (`src/tofu_llm/runtime/llama_lv1.py`, `ae53936`)
- `llama.dll` + `mtmd.dll` build 12207 (`swa_full=True`, FlashAttention, KV `Q8_0`) を `ctypes` で直叩きし、実マイク WAV (`064.wav`) で以下を確認：
  - 全長一括 vs 200ms チャンク分割の埋め込み差分: **`max_abs_diff = 0.000000e+00`**
  - 50% 地点プローブ → `llama_memory_seq_rm` ロールバック（`0.03〜0.05 ms`）後の続き音声投入: **ロールバック無しとビット完全一致**
  - 全層 GPU (`ngl=99`) での速度: 200ms チャンク処理 `14.2〜14.9 ms`、TTFT `18.0〜26.7 ms`、生成約 `60 tok/s`
- `src/tofu_llm/demo/lv1_session.py` と `demo/server.py --backend lv1` に中期自動要約＋KV リセット（`f23eafc`）、および Tofulive 準拠の `SentenceCutter`＋`speech.cpp` 並列合成（`00c1a01`, `pytest` 27/27）を統合。

### 2. v0.6 学習・Gate 1 結果（中間知見）
- `train_v06.jsonl`（計 1,334 セッション = 旧 v0.5 784 ＋ ReazonSpeech ASR 400 ＋ ReazonSpeech 単発返答 150、トウフ関連データ 0 件）で BF16 LoRA (`L0..15` 凍結, `r=16`, `lr=5e-5`, `kl_beta=0.01`, 8× RTX A4000 FSDP1) を 2 epoch（168 step, `eval_loss=1.80`）学習。
- **Gate 1 実マイク結果（`064/068/070.wav`, 8-bit）**:
  - `v0.5-Q4_K_M`: `avg_cer = 0.6818`, 幻覚 1 件
  - `v0.6-ep1`: **`avg_cer = 0.2367`, 幻覚 0 件**（`068.wav` CER `0.0000` 完全一致）
  - `v0.6-ep2` (`checkpoint-168`): **`avg_cer = 0.4271`, 幻覚 0 件**（`ep1` より悪化）
- **FSDP1 運用教訓**: PCIe 環境の NCCL ハングは `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` で回避。また PEFT `trainable_tokens` 保存時の optimizer state 衝突は `save_only_model: true`、学習後 rank-0 専用 `save_pretrained` は FSDP1 バリアでハングするため呼ばないこと。

---

## 2026-12-10: v0.6 全尺模擬面接ポストモーテム（FAIL・不採用）& 仕切り直し

### 1. 実音声聴取で判明した崩壊の事実 (`realtime_1x_tofulive_interview_general_v06.mp3`)
大学入試模擬面接（562.8 秒, 1.0× 実時間, RTX 5070 Ti 共存 VRAM `14,362 / 16,303 MiB`, 初文節 E2E 中央値 `848 ms`）を実行。当初 JSON ログのみを見て「聴取精度 ○・実戦レベル」と過大評価したが、**実音声を全尺聴取し元動画字幕と突き合わせた結果、2 分時点で実用に耐えない崩壊**を確認したため判定を **FAIL（v0.6 未完成・不採用）** へ訂正する。

- **00:50〜01:40 / 02:10〜02:40 / 03:10〜03:40 / 06:05〜06:35**: 面接官が無音の区間で、ベンチに混入していた簡易 RMS VAD（`rms >= 0.018`）が秒針・紙めくり音で何度も誤発火。
- **01:40〜05:37**: 大学選択理由・卒業後の仕事・高校生活で力を入れたことの質問を丸ごとスルー。「サーバーの住所」連呼、04:54〜05:36 は「いえいえ、トウフも勉強になります」を **12 連呼**。06:00 以降は「はい、どうぞ」を **7 連打**。
- **01:49 / 02:34 / 03:30**: `speech.cpp (speed=1.2)` の出力音声が謎言語へ崩壊（「サーノイスズミデイティワ…」等）。さらに文節途中のブツ切りが多発。

### 2. 崩壊の根本原因（6 項目）
1. **プロトコルと実装の矛盾（Shadow VAD 混入）**: VAD を使わない Lv.1 方針にもかかわらず、旧 v2 の `VOICE_*` タグ前提と簡易 RMS VAD をベンチへ残した。
2. **無音・環境音負例および連続マルチプレフィックス学習の欠落**: v0.6 には無音・環境音で `ACT_LISTEN` する負例がなく、ノイズ入力で暴発した。
3. **サンプラ `repeat_penalty` 欠如**: `llama_lv1.py` に反復抑制がなく、3〜12 連呼ループで音声キューが詰まり後続質問を潰した。
4. **割り込み時 KV 巻き戻し・スパン分割・TWL 未実装**: 設計書の必須対策を飛ばしたため、未再生テキストが KV に蓄積して自己増幅した。
5. **評価ゲート省略と誤配備**: Gate 2/3 未実施のまま、`ep1` より悪化した `ep2` を配備し、並列編集競合で `--persona general` も脱落していた。
6. **実音声確認の省略**: ログと速度数値だけで合格判定し、TTS 崩壊と会話破綻を見逃した。

### 3. リセット処置（2026-12-10）
- **HF 整理**: 未完成の `yub4-arema/duplex-gemma4-12b-v0.6-merged` を削除（HF 保管は `v0.5-merged` のみ）。
- **`gpu04` 全解放**: 評価 JSON・ログ 31 件を `outputs/gpu04_archive/` へ退避後、`/data/t2511162/` を全削除（約 259 GB 解放、プロセス 0）。
- **ドキュメント SSOT 一本化**: 旧 `02-training-plan.md`・`04-architecture-v06-lv1.md` の二重管理を廃止し、`README.md`＋`docs/01〜04` を v3（VAD レス Lv.1）・3 列ステータス管理・Gate 0〜4 基準へ統一。
