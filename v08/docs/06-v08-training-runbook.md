# Tofu-LLM v0.8 学習・評価 運用ランブック（Clean-Room Protocol v3）

- 作成日: 2026-12-10
- 対象モデル: `google/gemma-4-12B-it`（BF16 LoRA + PyTorch FSDP1 + Base KL Anchor）
- 学習設定: `v08/configs/uec_gpu01_v08.yaml`
- 学習ランチャー: `v08/scripts/train_v08_lora.py`（旧 `tofu_llm.*` から完全隔離）
- 厳守原則:
  1. **完全隔離**: `v08/` 配下のみで完結させ、旧 v0.7 パス・コード・`VOICE_*`・`<unused0..2>` を一切混入させない。
  2. **Zero Shadow VAD**: 学習データ・推論ランタイムともに RMS 閾値や Silero VAD、無音長ヒューリスティクスを一切入れない。
  3. **商用クリーン**: ライセンス監査（`--strict-v08-audit`）を通過したデータのみ学習に投入する。

---

## 0. 検証済み事項 vs 要実測（未検証仮説）

本ランブックには、実行前に確定している仕様と、UEC `gpu01` およびローカル実機（RTX 5070 Ti）で **初めて数値が確定する要実測項目** が含まれる。判断を誤らないよう以下を厳密に区別する。

| 項目 | ステータス | 内容・確認フェーズ |
| :--- | :--- | :--- |
| Protocol v3 特殊トークン設計（ID `6..17`、`<unused0..2>` 廃止） | 設計確定・単体検証対象 | `v08/src/protocol.py` + `train_v08_lora.py --dry-run-config` |
| Gemma 4 12B + PEFT + FSDP1 + `kl_beta` の `gpu01` 動作慣習 | 実績ベース（v0.8 で再疎通要） | Step 4（1-step スモークテスト）で v0.8 構成を再検証 |
| **L0..15 凍結境界の妥当性（Phase 0 韻律線形プローブ）** | **要実測（未検証仮説）** | Step 3（`phase0_prosody_probe.py`）の ROC-AUC で凍結層を最終決定 |
| **UEC `gpu01` での 1.5 epoch 実測学習時間・ピーク VRAM** | **要実測（未検証仮説）** | Step 4（1-step）〜 Step 5（本学習）で実測 |
| **量子化構成（`L0–12 Q8_0 + L13–47 Q4_K_M`）の劣化量・VRAM・速度** | **要実測（未検証仮説）** | Step 6（Gate 3）で BF16 との ΔCER・行動一致率・tok/s を初実測 |
| **ローカル実機 1.0× 連続耐久での応答初音（目標 <= 600 ms / 狙い 500 ms）** | **要実測（目標値）** | Step 6（Gate 4）で実測判定 |

---

## 1. ローカル PC：データ生成・厳格監査・フォーマット

すべてのコマンドはリポジトリルート（例: `C:\Users\tsuch\dev\tofu\tofu-llm`）をカレントディレクトリとして実行する。

### 1.1 対話台本 JSONL 生成（Train / Eval 話者・トピック分離）

```bash
# Train 用台本生成（件数は本番規模に応じて --num-sessions を調整）
python v08/scripts/gen_v08_scripts.py \
  --split train \
  --num-sessions 2000 \
  --seed 20261210 \
  --speaker-pool v08/configs/speaker_pool_v08.yaml \
  --output v08/outputs/raw/train_scripts.jsonl

# Eval (OOD) 用台本生成（Train とは別 seed / eval 話者プール）
python v08/scripts/gen_v08_scripts.py \
  --split eval_synth_ood \
  --num-sessions 400 \
  --seed 20261211 \
  --speaker-pool v08/configs/speaker_pool_v08.yaml \
  --output v08/outputs/raw/eval_scripts.jsonl
```

### 1.2 学習用 WAV レンダリング & 聴取確認用デモ生成

```bash
# Train 学習用 WAV レンダリング（因果逆転防止のため yield fade-out は焼き込まない）
python v08/scripts/render_v08_audio.py \
  --input-jsonl v08/outputs/raw/train_scripts.jsonl \
  --output-dir v08/outputs/rendered/train \
  --speaker-pool v08/configs/speaker_pool_v08.yaml \
  --device cuda \
  --num-steps 12

# Eval 学習/評価用 WAV レンダリング
python v08/scripts/render_v08_audio.py \
  --input-jsonl v08/outputs/raw/eval_scripts.jsonl \
  --output-dir v08/outputs/rendered/eval \
  --speaker-pool v08/configs/speaker_pool_v08.yaml \
  --device cuda \
  --num-steps 12

# （任意・推奨）人間聴取チェック用のデモ WAV を数件生成（学習には使わない）
python v08/scripts/render_v08_audio.py \
  --input-jsonl v08/outputs/raw/train_scripts.jsonl \
  --output-dir v08/outputs/rendered/train \
  --demo-render \
  --max-sessions 10
```

### 1.3 厳格監査（`--strict-v08-audit`）

1件でも違反（話者/トピック/8-gram リーク、ショートカットプローブ AUC > 0.55、Cramer's V > 0.05、digital-zero > 0.1%、欠損 WAV、因果逆転フェード、Turn 0 での `EVT_PLAYING`）があれば `exit 1` で停止する。**`STATUS=PASS` を確認するまで次へ進まない。**

```bash
python v08/scripts/audit_v08_dataset.py \
  --train-jsonl v08/outputs/rendered/train/rendered_shard00.jsonl \
  --eval-jsonl v08/outputs/rendered/eval/rendered_shard00.jsonl \
  --strict-v08-audit \
  --check-wavs \
  --report-json v08/outputs/reports/audit_report_v08.json
```

### 1.4 Gemma 4 マルチモーダル SFT フォーマット（`train_v08.jsonl` / `val_v08.jsonl` / `eval_v08.jsonl`）

CC0 実声アンカー JSONL がある場合は `--real-anchor-jsonl` に追加指定する。

```bash
python v08/scripts/format_v08_dataset.py \
  --synth-jsonl \
    v08/outputs/rendered/train/rendered_shard00.jsonl \
    v08/outputs/rendered/eval/rendered_shard00.jsonl \
  --output-dir v08/data \
  --val-ratio 0.05 \
  --seed 42 \
  --report-json v08/outputs/reports/format_report_v08.json
```

### 1.5 ローカル CPU での事前検証（`--dry-run-config`）

GPU やモデル重みのロードなしで、YAML・JSONL・Protocol v3 トークンマッピング（`6..17`）・損失重み・レガシーゼロ検査・WAV 実在確認を一括チェックする。

```bash
python v08/scripts/train_v08_lora.py \
  --config v08/configs/uec_gpu01_v08.yaml \
  --dry-run-config
```

出力 JSON の `"status": "PASS"` と `"legacy_token_hits": 0`、`"missing_wavs_count": 0` を確認する。

---

## 2. UEC `gpu01` への隔離転送 & 環境セットアップ

`v08/` 配下のみを転送し、旧 v0.7 ディレクトリやレガシー資産を学習環境に持ち込まない。

### 2.1 `rsync`（WSL / Linux / Git Bash 推奨）

```bash
# 変数設定（自分の UEC アカウント・作業ディレクトリに合わせて変更）
export UEC_HOST="gpu01"
export REMOTE_DIR="~/tofu-llm-v08"

# リモートディレクトリ作成
ssh "${UEC_HOST}" "mkdir -p ${REMOTE_DIR}/v08"

# v08/ 配下のみ転送（大容量の中間キャッシュ・__pycache__・demo_renders は除外）
rsync -avz --progress \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='outputs/dryrun_check/' \
  --exclude='outputs/pilot_audio/' \
  --exclude='outputs/rendered/*/demo_renders/' \
  --exclude='outputs/duplex-gemma4-12b-v0.8/' \
  v08/ "${UEC_HOST}:${REMOTE_DIR}/v08/"
```

### 2.1b `scp`（Windows PowerShell フォールバック）

```powershell
# PowerShell から v08/ の必要ディレクトリを個別に転送
ssh gpu01 "mkdir -p ~/tofu-llm-v08/v08/outputs/rendered"
scp -r v08\configs v08\src v08\scripts v08\eval v08\data gpu01:~/tofu-llm-v08/v08/
scp -r v08\outputs\rendered\train v08\outputs\rendered\eval gpu01:~/tofu-llm-v08/v08/outputs/rendered/
```

### 2.2 `gpu01` 側での環境変数・GPU 確認・再 Dry-Run

```bash
ssh gpu01
cd ~/tofu-llm-v08

# 1. 空き GPU 確認（8〜10枚の RTX A4000 16GB の空き状況を確認）
nvidia-smi

# 2. 仮想環境有効化（UEC gpu01 の既存 venv / conda 環境に合わせて変更）
source .venv/bin/activate

# 3. 必須環境変数（uec_gpu01_v08.yaml ヘッダ準拠）
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7   # 10枚使える場合は 0,1,2,3,4,5,6,7,8,9
export HF_HUB_ENABLE_HF_TRANSFER=1
# gated モデル取得用（未ログインの場合）
# huggingface-cli login

# 4. gpu01 上でのパス整合 & レガシーゼロ検査（CPU のみ・数秒）
python v08/scripts/train_v08_lora.py \
  --config v08/configs/uec_gpu01_v08.yaml \
  --dry-run-config
```


---

## 3. Phase 0：凍結 L15 韻律線形プローブ（要実測・凍結層確定）

本学習の前に、凍結された Gemma 4 12B の隠れ状態（デフォルト L15、比較用に L8・L12 も同時計測推奨）で `ACT_SPEAK` vs `ACT_LISTEN`（重なり無音帯 80–280ms、Minimal Pairs 優先）の線形分離能（ROC-AUC）を **実測** し、`L0..15` を凍結したままで良いか確定する。

```bash
# まず CPU 合成スモークでスクリプト自体の動作を確認（任意・数秒）
python v08/scripts/phase0_prosody_probe.py --dry-run-synthetic

# gpu01 上で実モデルによる Phase 0 韻律プローブ実行（数分）
python v08/scripts/phase0_prosody_probe.py \
  --input-jsonl v08/outputs/rendered/train/rendered_shard00.jsonl \
  --audio-root v08 \
  --model-id google/gemma-4-12B-it \
  --layers 8,12,15 \
  --pooling last_and_mean \
  --max-samples 400 \
  --cv-folds 5 \
  --report-json v08/outputs/reports/phase0_prosody_probe.json
```

### Phase 0 実測結果に基づく `uec_gpu01_v08.yaml` 調整基準（要実測）

`v08/outputs/reports/phase0_prosody_probe.json` の `layers.L15.roc_auc` と `decision` に従い、`v08/configs/uec_gpu01_v08.yaml` の `freeze_layer_boundary` および `exclude_modules` を更新する。

| L15 プローブ ROC-AUC（要実測） | 判定 (`decision`) | `uec_gpu01_v08.yaml` への反映 |
| :--- | :--- | :--- |
| **AUC >= 0.80** | `KEEP_FREEZE_L0_15` | デフォルト維持（変更不要）：`freeze_layer_boundary: 15`<br>`exclude_modules: '.*(?:embed_vision\|vision_tower\|embed_audio\|audio_tower\|language_model\.layers\.(?:[0-9]\|1[0-5])\.).*'` |
| **0.68 <= AUC < 0.80** | `UNFREEZE_TO_L12` | L12..15 を解凍（L0..11 のみ凍結）：`freeze_layer_boundary: 11`<br>`exclude_modules: '.*(?:embed_vision\|vision_tower\|embed_audio\|audio_tower\|language_model\.layers\.(?:[0-9]\|1[0-1])\.).*'` |
| **AUC < 0.68** | `UNFREEZE_TO_L8_OR_AUDIO_PROJ` | L8..15（および必要に応じ `embed_audio`）を解凍：`freeze_layer_boundary: 7`<br>`exclude_modules: '.*(?:embed_vision\|vision_tower\|audio_tower\|language_model\.layers\.[0-7]\.).*'` |

> **注意**: `uec_gpu01_v08.yaml` を編集した後は、必ず再度 `python v08/scripts/train_v08_lora.py --config v08/configs/uec_gpu01_v08.yaml --dry-run-config` を実行して正規表現構文と整合性を確認すること。

---

## 4. 1-step スモークテスト（FSDP1 + BF16 LoRA + KL Anchor 疎通確認）

本学習を投げる前に、`--max-steps 1` で全 GPU 間の FSDP1 同期・マルチモーダル音声ロード・Protocol v3 特殊トークン（ID `6..17`）部分勾配・KL 正則化・チェックポイント保存がエラー／OOM なく完了することを確認する。

```bash
# GPU 枚数は CUDA_VISIBLE_DEVICES と一致させる（例: 8 GPU の場合は --num_processes 8）
accelerate launch \
  --num_processes 8 \
  --mixed_precision bf16 \
  v08/scripts/train_v08_lora.py \
  --config v08/configs/uec_gpu01_v08.yaml \
  --max-steps 1
```

### スモークテスト合格チェック項目

1. 起動直後のレガシーゼロ検査・テキスト先行 `<|audio|>` 検査がエラーなしで通過すること。
2. Rank 0 ログの `[v0.8] Trainable layer indices` が Phase 0 決定（デフォルトは `16..47` の 32 層）と一致し、`embed_audio` / `audio_tower` / `vision_tower` が意図通り凍結（または Phase 0 判定通り解凍）されていること。
3. `[v0.8] Partial token grad mask info` に `trainable_ids: [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]` が出力されること。
4. 1 step 完了後に `loss` が有限値（`NaN`/`Inf` なし）で、`v08/outputs/duplex-gemma4-12b-v0.8/` 配下にチェックポイントと `processor_config.json` が保存されること。
5. スモーク確認後、本番ログと混ざらないようスモーク出力ディレクトリを退避または削除しておく：
   ```bash
   rm -rf v08/outputs/duplex-gemma4-12b-v0.8
   ```

---

## 5. `accelerate launch` 本学習（UEC `gpu01` 8–10 GPU FSDP1）

SSH 切断対策のため必ず `tmux` セッション内で実行し、標準出力・標準エラーをログファイルに保存する。

```bash
tmux new -s tofu_v08_train
cd ~/tofu-llm-v08
source .venv/bin/activate

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7   # 10枚利用時は 0,1,2,3,4,5,6,7,8,9 に変更
mkdir -p v08/outputs/logs

# 8 GPU の場合（10 GPU の場合は --num_processes 10 に変更）
accelerate launch \
  --num_processes 8 \
  --mixed_precision bf16 \
  v08/scripts/train_v08_lora.py \
  --config v08/configs/uec_gpu01_v08.yaml \
  2>&1 | tee v08/outputs/logs/train_v08_$(date +%Y%m%d_%H%M%S).log
```

### 学習中の監視 & 異常時対処

```bash
# 別ペイン／別 SSH で GPU 使用率・VRAM・温度を監視
watch -n 5 nvidia-smi

# ログのリアルタイム追跡
tail -f v08/outputs/logs/train_v08_*.log
```

- **チェックポイント**: `save_steps: 0.25` / `eval_steps: 0.25` / `epochs: 1.5` により、学習全体を通して等間隔に最大 5 個のチェックポイント（`save_only_model: true`）が `v08/outputs/duplex-gemma4-12b-v0.8/checkpoint-*` に保存される。
- **OOM が発生した場合**:
  1. `uec_gpu01_v08.yaml` の `max_length`（4096）を超過する超長尺セッションがないか確認。
  2. `fsdp_config.activation_checkpointing` は `false` のまま `gradient_checkpointing: true`（HF 非再入型）を使用しているが、さらに VRAM を削る場合は `audio_feature_dtype: bf16` の追加や GPU 枚数増加（8 → 10 GPU）を検討。
- **NCCL タイムアウト／ハングが発生した場合**: `NCCL_P2P_DISABLE=1` と `NCCL_IB_DISABLE=1` が全プロセスに継承されているか再確認する。

---

## 6. `Full-Duplex-Bench-JA` & Gate 0–4 評価・成果物回収

### 6.1 `Full-Duplex-Bench-JA`（Apache-2.0）セットアップ & 評価実行

#### Step 6.1a: FDB-JA リポジトリ準備と統一マニフェスト生成

```bash
# 初回のみセットアップガイドを確認し、公式手順に従って FDB-JA を再構築
python v08/scripts/setup_fdb_ja_eval.py --print-guide

# （任意）外部音声なしで評価パイプライン疎通テストを行う場合
python v08/scripts/setup_fdb_ja_eval.py \
  --generate-smoke-manifest 10 \
  --output v08/eval/fdb_ja_smoke_manifest.jsonl

python v08/eval/run_fdb_ja.py \
  --manifest v08/eval/fdb_ja_smoke_manifest.jsonl \
  --backend mock \
  --mock-profile ideal \
  --output-json v08/outputs/reports/fdb_ja_smoke_mock.json

# 本番 FDB-JA 評価マニフェスト生成（再構築済み data/eval を変換）
python v08/scripts/setup_fdb_ja_eval.py \
  --fdb-dir v08/eval/external/full_duplex_bench_ja \
  --boundaries audio \
  --smooth-tt-roles \
  --output v08/eval/fdb_ja_manifest.jsonl
```

#### Step 6.1b: BF16 学習済みモデルでの FDB-JA 評価（`gpu01`）

```bash
# LoRA アダプタをマージした BF16 モデル（またはチェックポイントパス）を指定して評価
python v08/eval/run_fdb_ja.py \
  --manifest v08/eval/fdb_ja_manifest.jsonl \
  --backend gemma4_bf16 \
  --model-path v08/outputs/duplex-gemma4-12b-v0.8/merged_bf16 \
  --device cuda \
  --max-new-tokens 96 \
  --bootstrap-n 2000 \
  --output-json v08/outputs/reports/fdb_ja_bf16_report.json
```

#### Step 6.1c: 量子化 GGUF（`llama-server`）での FDB-JA 評価（ローカル PC / RTX 5070 Ti）

```bash
# ローカルで llama-server を起動（swa_full=True 相当・Zero Shadow VAD）した状態で実行
python v08/eval/run_fdb_ja.py \
  --manifest v08/eval/fdb_ja_manifest.jsonl \
  --backend llama_cpp \
  --server-url http://127.0.0.1:8080 \
  --model-name tofu-llm-v08 \
  --max-new-tokens 96 \
  --bootstrap-n 2000 \
  --output-json v08/outputs/reports/fdb_ja_gguf_report.json
```

### 6.2 Gate 0–4 合否基準チェックリスト（`01-v08-master-plan.md` 準拠）

| Gate | 検証対象・環境 | 合格基準 | 実測ステータス |
| :--- | :--- | :--- | :--- |
| **Gate 0** | 単体テスト・隔離・監査（ローカル CPU） | `pytest v08/tests/test_v08_core.py` 100% PASS、`--strict-v08-audit` PASS、Shadow VAD 0件、レガシー `VOICE_*` / `<unused0..2>` 0件 | 学習前必須 |
| **Gate 1** | ASR 品質・プロトコル純度・Persona-Swap（`gpu01` BF16） | Live Mic avg CER <= 0.20（`070` <= 0.25）、未見 Reazon <= Base + 1.5pp、トークン漏れ/ループ 0件、Persona-Swap 15/15 正常＆漏れ 0件 | **要実測**（学習後） |
| **Gate 2** | 行動分類・FDB-JA（各カテゴリ >= 100件・合計 >= 700件＋Wilson 95% CI） | `idle >= 95%`, `listen >= 90%`, `speak_f1 >= 90%`, `playing_bc >= 90%`（厳格 `listen`）, `playing_yield >= 85%`（2ターン）, `tool_json_valid >= 95%`, `protocol_valid >= 99%` + FDB-JA `pause_handling` TOR（低いほど良）& `smooth_turn_taking` TOR（高いほど良）95% CI 記録 | **要実測**（学習後） |
| **Gate 3** | GGUF 量子化劣化 & VRAM/速度（ローカル RTX 5070 Ti 16GB WDDM） | `L0–12 Q8_0 + L13–47 Q4_K_M`（仮説構成）vs BF16 で `ΔCER <= +0.5pp`、行動一致率 >= 95%、全48層 GPU オフロードで OOM なし＆生成速度実測 | **要実測**（未検証仮説） |
| **Gate 4** | ローカル 1.0× 実時間連続耐久（562.8s 模擬面接＋ライブ雑談＋全尺人間聴取） | **応答初音 <= 600 ms（狙い 500 ms）**、無音誤発火 0件、被りループ 0件、人格漏れ 0件、TTS 破綻 0件、全尺人間聴取 PASS | **要実測**（目標値） |

### 6.3 `gpu01` からの成果物・レポート回収（ローカル PC で実行）

```bash
export UEC_HOST="gpu01"
export REMOTE_DIR="~/tofu-llm-v08"

# 学習済みチェックポイント・ログ・評価レポートをローカルへ回収
rsync -avz --progress \
  "${UEC_HOST}:${REMOTE_DIR}/v08/outputs/duplex-gemma4-12b-v0.8/" \
  v08/outputs/duplex-gemma4-12b-v0.8/

rsync -avz --progress \
  "${UEC_HOST}:${REMOTE_DIR}/v08/outputs/reports/" \
  v08/outputs/reports/

rsync -avz --progress \
  "${UEC_HOST}:${REMOTE_DIR}/v08/outputs/logs/" \
  v08/outputs/logs/
```
