# tofu-llm (`gemma4-duplex-12B`)

> **現行作業ディレクトリ**: [`v09/`](v09/)  
> **最終更新**: 2026-12-14  
> **現在地**: v09 初回モデル（LoRA マージ型）の失敗分析を完了し、**純正 Gemma 4 12B QAT 凍結＋軽量隠れ状態プローブ（Option C）** を第 1 候補としてブラインド Gate 2.5 検証中（ランタイム決定論テスト 200/200 PASS）。

ローカル RTX 5070 Ti（16 GB VRAM）上の **単一 Gemma 4 12B（`gemma4_unified`）** で、**元の会話知能・日本語の自然さ・音声聴取力を落とさずに** 240ms 全二重音声対話（聞く・話す・譲る・待機）と Tofulive 配信システム（`C:\Users\tsuch\dev\tofu\Tofu`）向け応答（`:8083`）を両立させるプロジェクトです。

---

## まず読むドキュメント（`v09/docs/`）

GitHub から開発の現状・方針・失敗履歴を追う場合は、まず以下の順に参照してください（コード・決定論テストとドキュメントが食い違う場合はコード・テスト側を正とします）。

1. [v09/docs/README.md](v09/docs/README.md) — **プロジェクト解説**（何を作るか・目指す体験）
2. [v09/docs/plan.md](v09/docs/plan.md) — **開発計画・ロードマップ**（Option C 優先方針、現在地、Maker / Auditor 分離）
3. [v09/docs/logs/README.md](v09/docs/logs/README.md) — **時系列の実験・失敗分析・監査ログ**（どこで失敗し何を直したか）
4. [v09/docs/01-architecture-and-protocol.md](v09/docs/01-architecture-and-protocol.md) — アーキテクチャ・プロトコル・FSM・Tofulive 統合
5. [v09/docs/02-dataset-policy.md](v09/docs/02-dataset-policy.md) — データ作成規約（機械テンプレ禁止）・反テンプレ監査
6. [v09/docs/03-training-and-gates.md](v09/docs/03-training-and-gates.md) — 学習/プローブ手順・v09 実験記録・Gate 0–4 基準
7. [AGENTS.md](AGENTS.md) / [v09/AGENTS.md](v09/AGENTS.md) — 開発規約・機械テンプレ禁止・Maker/Auditor 分離ルール

---

## リポジトリ構成

```text
tofu-llm/
├── v09/                           # 【現行】クリーンルーム実装・ドキュメント・監査・学習コード
│   ├── docs/                      #   5ファイル正本 + logs/（時系列の実験・監査ログ）
│   ├── src/tofu_duplex/           #   Gemma 4 12B 全二重エンジン・FSM・WebSocket/HTTP サーバー (:8083)
│   ├── scripts/                   #   データ監査 (audit_dataset.py)・Gate 0-3 評価 (eval_gates.py) 等
│   ├── train/                     #   FSDP2 学習・マージ・GGUF 量子化スクリプト
│   └── tests/                     #   決定論的 FSM モデル検査・反テンプレ・サーバー回帰テスト
├── docs/                          # 【アーカイブ】v0.5〜v0.7 期の旧ドキュメント
├── src/tofu_llm/                  # 【アーカイブ】旧実装（v09 からの import 禁止）
├── v08/                           # 【アーカイブ】v0.8 実装・ドキュメント（common_voice_ja 生データのみ再利用）
└── v08_1/                         # 【アーカイブ】v0.8.1 実装・記録（音声・台本・アライナ資産のみ再利用）
```

---

## ローカル基本コマンド（Windows / RTX 5070 Ti）

```powershell
# v09 決定論テスト一式（CPU のみで実行可能）
.\.venv\Scripts\python.exe -m pytest v09/tests -v

# データセットの反テンプレ自動監査
.\.venv\Scripts\python.exe v09/scripts/audit_dataset.py --text-only --data-dir v09/data/duplex_v1
```
