# tofu-llm (`gemma4-duplex-12B`)

> **最終更新**: 2026-12-10  
> **ステータス**: `v0.7` 再設計・ランタイム修正フェーズ（`v0.6` は未完成のため不採用・HF 削除済み）

**Gemma 4 12B（`gemma4_unified`）** の Encoder-Free 40ms 生波形入力と完全 causal 構造を活かし、**Tofulive 配信システム向け Audio-IN → Text/Tag-OUT 全二重対話モデル＋推論ランタイム**を構築するプロジェクト。

## プロジェクトのゴール

1. **VAD 依存の半二重にしない（Lv.1 連続音声流し込み）**: `<|audio>` を閉じずに 40ms 単位で連続 KV 流し込みを行い、`ACT_LISTEN` 時の KV ロールバックによって単語ぶつ切りゼロ・相槌・割り込み停止（`ACT_YIELD`）・非同期ツール・中期会話耐久（自動要約）を RTX 5070 Ti 16GB 上で 1.0× 実時間動作させる。
2. **Tofulive ストリーミング TTS 前提**: 初文節ストリーミング（`SentenceCutter`）＋ `speech.cpp` 連携＋割り込み時の即時キャンセルを標準構成とする。
3. **ペルソナ汎用性**: システムプロンプトを差し替えれば「調咲トウフ」以外の一般人・任意キャラとしても破綻なく会話できること。
4. **コード正本・事実ベース**: 設計（Spec）・実装（Impl）・実音声検証（Verified）を厳密に分離し、すべての必須ゲートを通過するまで「完成」「実戦レベル」と判定しない。

## 現在地（2026-12-10 時点）

- **HF 保管モデル**: `yub4-arema/duplex-gemma4-12b-v0.5-merged` のみ（`v0.6` は未完成・不採用のため削除済み）
- **計算環境**: `gpu04` は退却・全解放済み（評価 JSON・ログ 31 件は `outputs/gpu04_archive/` にローカル退避済み）
- **ローカル推論基盤**: `src/tofu_llm/runtime/llama_lv1.py`（`llama.dll` + `mtmd.dll` build 12207）＋ `src/tofu_llm/demo/lv1_session.py` ＋ `speech.cpp` 連携まで実装済み。ただし VAD レス連続プローブ・`repeat_penalty`・割り込み時 KV 巻き戻し・スパン自動分割などは未実装（詳細は `docs/02-architecture.md`）。

## ドキュメント（責務別 SSOT）

古い方針（`llama-server` 主力前提・VAD チャンク切り出し前提）は廃止済み。各ファイルの責務は重複させない。

- [01-protocol.md](docs/01-protocol.md) — 入出力トークン契約、KV Commit/Rollback 規約、汎用プロンプト分離規約
- [02-architecture.md](docs/02-architecture.md) — Gemma 4 12B 仕様、Lv.1 推論ランタイム設計、Shadow VAD 禁止規定、3 列実装ステータス表
- [03-training-and-eval.md](docs/03-training-and-eval.md) — v0.7 データ設計、学習レシピ、量子化方針、必須リリースゲート（Gate 0〜4）
- [04-devlog.md](docs/04-devlog.md) — 時系列の実験ログ、v0.6 崩壊ポストモーテム、環境変更記録

## 主要コード構成

```text
tofu-llm/
├── docs/                          # 責務別 SSOT ドキュメント（01〜04）
├── src/tofu_llm/
│   ├── protocol.py                # 制御トークン定義・ストリーミングパーサ（※現行 v2、v3 移行待ち）
│   ├── schema.py                  # セッション・イベント・アクション型定義
│   ├── runtime/llama_lv1.py       # Lv.1 連続 KV 流し込み＋KV ロールバックエンジン (ctypes)
│   ├── demo/
│   │   ├── lv1_session.py         # Lv.1 セッション管理・文節ストリーミング TTS・自動要約リセット
│   │   ├── session.py             # SentenceCutter・speech.cpp/Irodori TTS クライアント・互換層
│   │   └── server.py              # WebSocket デモサーバー (`--backend lv1`)
│   ├── eval/                      # 実マイク Gate 1 ハーネス (`real_mic_gate.py`) 等
│   └── train/                     # BF16 LoRA + Base KL 学習スクリプト・設定
└── tests/                         # 単体テスト (`pytest` 27/27)
```

## ローカル基本コマンド（Windows / RTX 5070 Ti）

```powershell
# 単体テスト
.\.venv\Scripts\python.exe -m pytest -v

# Lv.1 デモサーバー起動例
.\.venv\Scripts\python.exe -m tofu_llm.demo.server `
  --backend lv1 `
  --model-path C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf `
  --mmproj-path C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf `
  --ngl 99
```
