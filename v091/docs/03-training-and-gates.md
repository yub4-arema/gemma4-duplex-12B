# 03. 学習・プローブ手順・実験履歴・リリースゲート仕様

**結論**: v09 初回モデル（`run_v09_ep15`, Option A LoRA マージ）は Gate 0 / 1 / 2.5 で FAIL し不採用となった。v09.1 は **Option C（凍結純正 12B QAT＋軽量因果プローブ）を第 1 候補**としてローカルで検証・学習し、Gate 0–4 をすべて実測 PASS した構成のみを本番採用する。

---

## 1. v09.1 採用候補と学習・構築手順

### 1.1 第 1 候補: Option C（純正 `gemma-4-12b-it-qat-q4_0.gguf` 凍結＋隠れ状態プローブ）
- **ベースモデル**: 純正 `gemma-4-12b-it-qat-q4_0.gguf` ＋ `mmproj-gemma-4-12B-it-BF16.gguf`（完全凍結、再量子化・UEC 学習不要）。
- **特徴抽出**: `llama.dll` の隠れ状態埋め込み取得ヘルパ（`llama_set_embeddings` / `llama_get_embeddings_ith`）を使い、240ms ティックごとの隠れ状態＋状態特徴をローカル RTX 5070 Ti 上で抽出する（KV に制御トークンを入れない）。
- **プローブ学習**: `train` のみで軽量分類器（MLP / 因果 GRU・1D-Conv）を訓練し、閾値・バイアス・非対称ヒステリシスは **`val` のみで校正・凍結**した上で、`eval` および 5 分無音でブラインド計測する。
- **物理的保証**: ベースモデルの重みを一切変更しないため、Common Voice JA CER `0.2292`・Tofulive タグ/skip `1.0`・会話知能の非劣化が構造的に保証される。

### 1.2 フォールバック候補（Option C が Gate 2.5 未達時のみ）
- **Option B（プローブ時のみ LoRA）**: まずダミー LoRA で `llama_set_adapters_lora` 切替＋デコードの実測レイテンシ（`< 45ms`）を確認し、合格した場合のみ Option C で不足したクラス（主に `YIELD` vs `PLAYING-LISTEN`）に集中して LoRA を学習する。
- **修正版 Option A（最終手段）**: 反テンプレ監査全 PASS データ＋日本語 ASR 保持（10–15%）＋正常な Base KL（ネイティブ列参照・全応答/ASR 適用）＋0.25ep ごとのカナリア監視（CV 61 件 CER 劣化 `> +1.5pt` で即停止）を条件とする。UEC 投入前は必ず投入先 venv で `pytest v09/tests` を通す（[../AGENTS.md](../AGENTS.md)）。

---

## 2. v09 初回実験の確定記録（`run_v09_ep15` / 不採用アーカイブ）

将来の再発防止のため、初回実験の実測値と失敗要因を記録する（成果物は Private HF `yub4-arema/tofu-duplex-gemma4-12b-v09` へ退避済み、UEC `gpu02` から撤収済み）。

- **実施構成**: UEC `gpu02` 4×GPU BF16 FSDP2（`fully_shard`、凍結層勾配 0 B、ピーク 10.8 GiB/GPU）、`L0..15` 凍結・`L16..47` LoRA (`r=16`)・制御トークン埋め込み学習・`kl_beta=0.02`、1.5 ep（249 step）、`imatrix` 付き `Q4_0` / `Q4_K_M` 量子化。
- **検証結果（`Q4_K_M`、val 校正ヒステリシス適用後）**:
  - PASS 項目: 240ms プローブ中央値 `30.69 ms`（`< 45ms`）、TTS 同居 VRAM `14,933 / 16,303 MiB`、Speech-end→SPEAK 中央値 `286.2 ms`、YIELD 停止中央値 `494.9 ms`。
  - **FAIL 項目**:
    - Gate 1 CV JA CER: ベース `0.2292` → **`0.7465` (raw) / `0.8422` (`--duplex-mode`)**（会話知能・音声グラウンディング崩壊）。
    - Gate 2.5: 途中誤割り込み `16.41%`（基準 `<= 10%`）、5 分無音誤発火 `1.0/分`（`<= 0.2/分`）、YIELD 再現率 `82.5%`（`>= 85%`）、相槌通過率 `58.77%`（`>= 85%`）。
    - Gate 0 因果 cosine: `0.998443`（4-bit GEMV/GEMM 量子化丸め差、top1 は `14==14` 完全一致）。
- **確定した失敗要因**:
  1. 機械テンプレ・固定ダミー応答・無関係短文連結 `long20s` の混入（学習応答の 42% が重複）。
  2. Gemma 4 12B は外部音声エンコーダを持たず `L16..47` LoRA が音声理解を直接上書きした。
  3. `disable_adapter()` Base KL が未学習制御トークン埋め込みを参照し、`kl_beta=0.02` かつ SPEAK 応答のみ適用で劣化を止められなかった。
  4. サンプル単位の応答平均が短い固定応答の勾配重みを増幅した。
  5. `idle_playing` に途中切れ AI 履歴・短窓負例が 0 件で、T01 無音誤発火を招いた。

---

## 3. リリースゲート（Gate 0〜4）と監査分離

**監査分離（Maker / Auditor Firewall）**: `v09/tests/`・`v09/scripts/audit_dataset.py`・`v09/scripts/eval_gates.py` は監査専任（Claude）が管理し、実装側が評価基準を緩めたり非公開属性を書き換えて迂回することを禁止する（[../../AGENTS.md](../../AGENTS.md)）。すべての合否は実測ログに基づき判定し、未達のまま完了としない。

| Gate | 検証内容 | 合格基準 |
| :--- | :--- | :--- |
| **Gate 0**<br>*推論基盤* | `pytest v09/tests`（決定論 FSM モデル検査・AST 検査含む）＋ ローカル単体起動 | ① 起動検証・出力禁止マスク 0 リーク ② **因果一致: `top1` 完全一致 かつ 4-bit 量子化 cosine `>= 0.998`（BF16 検証時は `>= 0.999`）** ③ FSM・インジェクション遮断全 PASS ④ `n_ctx=8192` ＋ `irodori-tts-v5:q8_0` 同時起動で 240ms プローブ中央値 `< 45ms` |
| **Gate 1**<br>*聴取＆タグ非劣化* | Common Voice JA eval 61 件 ＋ Tofulive タグ/コメント評価 ＋ 実聴確認 | 実人声 CER 劣化 `<= +1.5pt`（純正ベース `0.2292` 比）、制御トークン漏れ `0 件`、`[motion:...]`・声タグ・`[skip]` 正常出力、**Tofulive 人格/タグリーク `0 件`（`listen` 誤発火時の応答も集計対象に含める）** |
| **Gate 2 & 2.5**<br>*連続 240ms 評価* | `val` のみで閾値・バイアス・ヒステリシス校正 → 凍結設定で `eval` 連続再生（5 分無音含む）＋ **複数ターン音声履歴検査** | ① **複数ターン音声履歴で KV 保持・`AUDIO_PAD` 平文デコード `0 件`** ② 確定アクション採点で: 発話途中誤割り込み `<= 10%`、発話終了→`SPEAK` 中央値 `<= 480ms`、無音誤発火 `<= 0.2/分`、`YIELD` 再現率 `>= 85%`（停止中央値 `<= 600ms`）、相槌通過率 `>= 85%` |
| **Gate 3**<br>*構成比較・VRAM* | 採用候補（Option C / 量子化）の Gate 2.5 **クラス別 F1 比較** ＋ OBS・Tofulive・TTS ピーク同居時 `nvidia-smi` 計測 | 全体一致率ではなくクラス別 F1・誤発火率で評価し、16GB VRAM に余裕をもって収まる構成を採用 |
| **Gate 4**<br>*E2E ＆ 10 分耐久* | `Tofu` (`:3137` + `:8083` + `AudioCapture.cs` 16kHz + `speech.exe`) へ擬似発話・割り込み・相槌・コメント・Thinker を 10 分間連続投入 | 割り込み停止 `< 250ms`、クラッシュ・VRAM ドリフト・KV 破綻 `0 件` |

---

## 4. v0.9.1 の学習と採否

上の 1〜3 は v0.9.0 までの記録。Gate の基準は変えない。Gate 2.5 は必ず `--eval-jsonl v09/data/duplex_v2/eval_v2.jsonl` を付けて測る（既定値は古い `duplex_v1` のまま）。

| ヘッド | 学習スクリプト | 採否 |
| --- | --- | --- |
| 聞き取り（`talks_x4`） | `train/listen_probe_train.py` → `train/listen_talks_train.py` | 採用。[経過](logs/2026-12-16-long-talk-cut-in.md) |
| 再生中の割り込み（`warm_late2`） | `train/play_probe_train.py` | 採用 |
| 再生中の割り込みの再学習（`barge_x3`） | `train/play_talks_train.py` | 不採用。相槌は通しやすくなるが、止まらない割り込みが 5% → 13% に増えた |
| 頷き（`gru`） | `train/backchannel/train_nod.py` | 合格。[経過](logs/2026-12-16-backchannel-criteria.md)、[仕様](04-nod.md) |

合格条件は学習の前に決めて記録し、結果を見てから緩めない。選ぶのは `val`、最後の確認は `test` を 1 回だけ。バンドルは `train/export_bundle.py` で作る。
