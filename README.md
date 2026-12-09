# tofu-llm (Text-Only / Audio-IN Duplex Gemma 4)

**Gemma 4 12B**（`Gemma4ForConditionalGeneration`）をベースに、Shizuku-Duplex のフルデュプレックス対話思想を **Audio-IN → Text-OUT** へ移植した、モジュラー・低遅延音声対話 LLM プロジェクト。

- **ASR レス直接音声入力（Audio-IN）**: Gemma 4 ネイティブ `<|audio|>` で相手の声・言い淀み・相づちを直接受け取り、誤変換を排除（完了ターンはテキストへ畳んで 120〜150ms を維持）。
- **TTS・アバター完全自由（Text-OUT）**: 1 トークン行動判断（`ACT_SPEAK` / `ACT_BACKCHANNEL` / `ACT_LISTEN` / `ACT_YIELD`）と、TTS 本文に絶対混入しない演出タグ `<unused10>...<unused11>` を分離出力。`Irodori-TTS` 等を自由に組み込める。
- **Think-While-Listening（聴きながら思考）**: 相手が話している `ACT_LISTEN` の裏で `<|channel>thought` に 1 行メモや先読みツールを済ませ、相手が話し終わった瞬間は 0 トークン思考で即発話する。
- **非同期 Tool Use**: Gemma 4 ネイティブ `<|tool_call>` / `<|tool_response>` を「喋りながら」および「聴きながら先読み」で発火。
- **デュアル出力**: 正本は PEFT LoRA アダプタ（12 トークン `trainable_token_indices` 付き）。マージ＋`--token-embedding-type f16` 量子化で自宅 PC（`llama-server` / RTX 5070 Ti 16GB）向け GGUF も出力。

## ドキュメント

- [プロトコル仕様 (Audio-IN → Text-OUT Duplex Protocol v2)](docs/01-protocol.md)
- [学習・データ・量子化プラン](docs/02-training-plan.md)
- [開発履歴・実験ログ](docs/03-devlog.md)
- [Gemma 4 12B 深掘り設計書 & v0.6 / Lv.1 ロードマップ](docs/04-architecture-v06-lv1.md)

## ディレクトリ構成

```text
tofu-llm/
├── docs/                         # プロトコル・学習仕様書
├── src/tofu_llm/
│   ├── protocol.py               # 12制御トークン + Gemma 4思考/ツール/音声レンダラ・ストリーミングパーサ
│   ├── schema.py                 # セッション/イベント/音声入力/ツール/アクション型定義
│   ├── data/                     # ペルソナ・ツール定義、台本合成、TTS音声レンダリング、Tofuログ抽出
│   ├── eval/                     # エッジケース評価セット・llama-server自動評価
│   └── train/                    # SFTデータ統計/分割、Audio+Text LoRA学習、マージ/GGUF変換、設定
├── scripts/                      # GGUFトークナイザ検証・A4000x8学習ランチャー
└── tests/                        # プロトコル・パーサ・音声レンダラ・マスク構築単体テスト
```

## クイックスタート（自宅 Windows PC）

```powershell
# 依存同期（開発・評価・データ処理用の軽量環境）
uv sync --extra dev

# 単体テスト
uv run pytest -v

# ローカルの Gemma 4 12B GGUF と 12制御トークン + 13ネイティブトークンの整合性チェック
uv run python scripts/verify_gguf_tokenizer.py

# 起動中の llama-server (127.0.0.1:8082) に対して v2 評価を実行
uv run python -m tofu_llm.eval.run_eval --base-url http://127.0.0.1:8082 --model gemma4-12b
```

## データ作成・学習パイプライン（Colab / UEC A4000×8）

```bash
# 学習用依存をインストール
uv sync --extra train

# 1) 台本セッション合成（OpenAI互換APIまたはローカル推論サーバー）
uv run python -m tofu_llm.data.synthesize --count 100 --out data/raw/synth_text.jsonl

# 2) 発話チャンクを 16kHz WAV へ音声レンダリング（例: Irodori-TTS /v1/audio/speech）
uv run python -m tofu_llm.data.render_audio \
  --input data/raw/synth_text.jsonl \
  --out data/raw/synth_audio.jsonl \
  --audio-dir data/audio \
  --tts-url http://127.0.0.1:8081/v1/audio/speech

# 3) 学習用フォーマット検証・統計確認・train/val 分割
uv run python -m tofu_llm.train.format_dataset --input data/raw/synth_audio.jsonl

# 4) Colab QLoRA / A4000x8 でマルチモーダル Audio+Text LoRA 学習
uv run python -m tofu_llm.train.train_lora --config src/tofu_llm/train/configs/colab_qlora.yaml

# 5) マージして HF 保存 + GGUF 量子化コマンド出力（--token-embedding-type f16 付き）
uv run python -m tofu_llm.train.merge_and_export \
  --base-model google/gemma-4-12B-it \
  --adapter-dir outputs/duplex-gemma4-12b-colab \
  --out-dir outputs/merged-duplex-v0.1
```
