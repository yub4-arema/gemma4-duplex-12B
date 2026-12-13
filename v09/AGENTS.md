# v09/AGENTS.md

全体ルールは [../AGENTS.md](../AGENTS.md)、設計・データ・学習の正本は [docs/README.md](docs/README.md) を参照する（重複記載しない）。

## 隔離ルール（Clean-Room Isolation）
- `v09/src/tofu_duplex/` および `v09/scripts/`、`v09/tests/` から `tofu_llm`・`v08`・`v08_1` の Python モジュールを import しない。
- 旧資産から再利用してよいのは、監査・検証対象の生データ（`v08_1/data/scripts_v11.jsonl`、`v08_1/work/tts/`、`v08/data/common_voice_ja/`、`v08_1/models/phoneme_transition_model.onnx`）およびローカルの GGUF / HF モデルのみ。
- 制御トークンは `v09/src/tofu_duplex/protocol.py` で整数 ID を正本とし、文字列 `<unusedN>` のトークナイズに依存しない。

## 実行環境マップ
- ローカル推論・サーバー・pytest（Windows）: `C:\Users\tsuch\dev\tofu\tofu-llm\.venv\Scripts\python.exe`
- ローカル学習・DSP・評価（Windows CUDA）: `C:\Users\tsuch\dev\tofu\Irodori-TTS\.venv\Scripts\python.exe`
- 強制アラインメント（WSL Ubuntu-26.04）: `v08_1/.venv/bin/python`（`pyopenjtalk` + `pydomino`）
- リモート学習（UEC）: `ssh -J sol t2511162@gpu02.ced.cei.uec.ac.jp` ほか `gpu01`–`gpu04`（投入前に `nvidia-smi` で空き GPU を必ず確認し、`/data/t2511162/tofu-llm-v09/` に隔離配置する）
- `llama.cpp` build 12207: `%LOCALAPPDATA%\Programs\llama.cpp\current`
- `speech.cpp` 0.17.0: `%LOCALAPPDATA%\Programs\speech.cpp\current\speech.exe`

## リモート投入とワーカー委任
- リモートで学習・smoke を投入する前に、投入先ノードの venv で `pytest v09/tests` を通す（ローカル Windows での結果で代用しない）。
- ワーカーへの指示には直してよい範囲を明記する。依存ライブラリの API 名・属性名のずれ程度は、修正して続行してよい（修正は別コミットにする）。設計・ハイパーパラメータ・データに関わる変更が必要なときは、止まって報告する。

## レビュー成果物
- ユーザーに音声・出力レビューを依頼する成果物を生成するときは、ブラウザ確認用の最小構成 `review.html` と、Web Gemini Task へそのまま渡せる自己完結 ZIP（`*_for_gemini.zip`、内部に `REVIEW_PROMPT.md` 同梱）の両方を毎回生成する。

