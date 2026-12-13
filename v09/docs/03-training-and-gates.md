# 03. 学習・量子化・リリースゲート仕様

**結論**: UEC `gpu01`–`gpu04`（投入前に空き確認）上で **BF16 FSDP2 (`fully_shard`) LoRA + 制御トークン埋め込み学習 + Base KL 正則化** を 1.5 epoch 学習し、`Q4_0` と `Q4_K_M` の両方を `imatrix` 付きで生成して、Gate 0–4 を通過した方を本番採用する。

---

## 1. 学習レシピ（UEC `gpu01`–`gpu04`）

| 項目 | 設定 | 根拠（過去失敗の回避） |
| --- | --- | --- |
| ベースモデル | `google/gemma-4-12B-it` (BF16, キャッシュ済み) | `v0.5` の 4-bit QLoRA 単体では合成音声過学習（CER `0.6818`）が起きたため BF16 FSDP2 (`fully_shard`) を採用（FSDP1 `FlatParameter` では凍結 `embed_tokens` 1.88 GiB / `L16..47` 基底重み分の `.grad` が確保され 16 GB A4000 で OOM するため、凍結層勾配 0 B の FSDP2 と FP32 マスタ重みを使用） |
| LoRA | `r=16, alpha=16, dropout=0.05, target_modules=all-linear` | `v0.6`–`v0.8` 検証済み設定 |
| 凍結境界 | 第1候補: `embed_vision`, `vision_tower`, `embed_audio`, `audio_tower`, `layers.0..15` | `embed_audio` と下位層を凍結して生波形音声認識の劣化を防ぐ。Gate 2.5 が不足時のみ `L0..7` 凍結を比較 |
| 制御トークン埋め込み | `trainable_token_indices = [9, 10, 11, 12, 14, 15]`, `semantic_anchor` 初期化, `token_lr = 1.5e-4`, **`weight_decay = 0.01`** | `v0.7`/`v0.8` の `weight_decay=0.0` によるノルム膨張を防止 |
| 損失関数 | **サンプルごとに判定損失 (`weight=1.0`) と応答損失 (`weight=0.5`) を分離平均** | 長い応答・Tofulive SFT が 1 トークンの判定学習を埋もれさせないため |
| Base KL 正則化 | `kl_beta = 0.02`（`disable_adapter()` 利用、判定トークン位置は除外） | 日本語能力・キャラ応答・タグ生成能力の劣化を抑制 |
| 長さ上限 | `max_length = 4096`（超過時はサイレント切り詰め禁止・事前検査で除外） | `v0.7` の音声無言欠落バグの再発防止 |
| エポック・保存 | `epochs = 1.5`、`0.5 / 1.0 / 1.5 ep` ごとに `save_only_model=True` で保存 | `v0.6` で `ep2` が過学習悪化した教訓から、`1.5 ep` までを評価比較して最適点を採る |

---

## 2. マージ・GGUF 変換・4-bit 量子化

UEC ノード上で以下を順に実行する（`llama.cpp` ツールは `/data/t2511162/llama.cpp/build/bin/` 確認済み）。

1. **PEFT マージ＆埋め込み検証**: LoRA をベースモデルへ統合し、タイド `embed_tokens` 行 `9..15` が正しく更新されたこと（`delta > 0.01`）を検証する。
2. **BF16 GGUF 変換**: `convert_hf_to_gguf.py --outtype bf16`。
3. **トークナイザ型パッチ**: `<unused0>..<unused11>`（ID `6..17`）の `tokenizer.ggml.token_type` を `1 (NORMAL)` → `4 (USER_DEFINED)` へパッチし、1 トークン化を検証する（未パッチだと Audio-IN が崩壊する既知バグ対策）。
4. **CUDA `imatrix` 作成**: 空でない日本語会話＋Tofulive プロンプト＋タグ例を含む校正テキストで `llama-imatrix` を実行。
5. **量子化（2 系統出力）**: `--token-embedding-type f16 --imatrix ...` で **`Q4_0`**（約 6.5 GiB、VRAM 余裕最大）と **`Q4_K_M`**（約 8.0 GiB）の両方を出力してローカルへ転送する。

---

## 3. リリースゲート（Gate 0〜4）

すべてコード・実測ログに基づいて合否を判定し、未達のまま「完了」としない。

| Gate | 検証内容 | 合格基準 |
| :--- | :--- | :--- |
| **Gate 0**<br>*推論基盤* | `pytest tests/test_duplex_core.py` ＋ ローカル単体起動 | ① HF/GGUF トークン ID 全単射 ② 学習 collator vs ランタイムトークン列完全一致（`ACT_SPEAK (12)` 含む） ③ 因果一致 ④ FSM・インジェクション遮断全 PASS ⑤ `Q4_0 (n_ctx=8192)`＋`irodori-tts-v5:q8_0` 同時起動で 240ms プローブ中央値 `< 45ms` |
| **Gate 1**<br>*聴取＆タグ非劣化* | Common Voice JA eval 61 件 ＋ Tofulive タグ/コメント 20 件 | 実人声 CER 劣化 `<= +1.5pt`（ベース比）、制御トークン漏れ `0 件`、`[motion:...]`・声タグ・`[skip]` 正常出力 |
| **Gate 2 & 2.5**<br>*連続 240ms 評価* | `val` で量子化別にロジットバイアス調整 → 凍結バイアスで `eval` 連続再生評価（5 分無音/環境音含む） | 発話途中誤割り込み `<= 10%`、発話終了→`SPEAK` 中央値 `<= 480ms`、無音誤発火 `<= 0.2/分`、`YIELD` 再現率 `>= 85%`（停止中央値 `<= 600ms`）、相槌通過率 `>= 85%` |
| **Gate 3**<br>*量子化比較・VRAM* | `Q4_0` vs `Q4_K_M` の Gate 2.5 **クラス別 F1 比較** ＋ OBS・Tofulive・TTS ピーク同居時 `nvidia-smi` 計測 | 全体一致率ではなくクラス別 F1・誤発火率で評価し、16GB VRAM に余裕をもって収まる量子化を採用 |
| **Gate 4**<br>*E2E ＆ 10 分耐久* | `Tofu` (`:3137` + `:8083` + `audio-capture` 16kHz + `speech.exe`) へ擬似発話・割り込み・相槌・コメント・Thinker を 10 分間連続投入 | 割り込み停止 `< 250ms`、クラッシュ・VRAM ドリフト・KV 破綻 `0 件` |
