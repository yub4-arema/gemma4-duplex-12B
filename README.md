# tofu-llm (`gemma4-duplex-12B`)

> **現行リリース**: **`v0.9.0`**（作業ディレクトリ: [`v09/`](v09/)）  
> **最終更新**: 2026-12-16  
> **現在地**: 凍結純正 Gemma 4 12B QAT（`Q4_0`）＋隠れ状態 GRU プローブ（**Option C v4**）＋全層 AST/FSM 監査済みランタイムで、単体フルデュプレックス音声対話（`/talk`、割り込み込み）が完成（`pytest v09/tests`: **659 passed / 0 failed / 0 xfailed**）。次は **`v0.9.1`**（相槌・自発会話・継続発話＋視覚入力にも対応するシンプルな会話システムモデル）へ進みます。

ローカル RTX 5070 Ti（16 GB VRAM）上の **単一 Gemma 4 12B（`gemma4_unified`）** で、**元の会話知能・日本語の自然さ・音声聴取力を落とさずに** 240ms 全二重音声対話（聞く・話す・譲る・待機）と Tofulive 配信システム（`C:\Users\tsuch\dev\tofu\Tofu`）向け応答（`:8083`）を両立させるプロジェクトです。

---

## モデル構成（3 層分離）

本体を汚さず層ごとに差し替えられる構成を採用しています。

| 層 | 現在の正本 | 役割・更新方針 |
| --- | --- | --- |
| **① Base Backbone（凍結）** | 純正 `gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-BF16.gguf` | 会話知能・生音声理解（無改変凍結。HF から直接取得し SHA256 照合） |
| **② Turn Probe（軽量 GRU）** | **`option_c_v4`**（`LISTENING: v3` / `PLAYING: v4`、純 NumPy 約 50 MB） | 240ms ごとの隠れ状態から `{IDLE, LISTEN, SPEAK, YIELD}` を判定（ヘッド単位で独立改良可） |
| **③ Duplex Runtime + Persona** | `v09/src/tofu_duplex/`（FSM・ガード・ターン跨ぎ反復ペナルティ）＋任意プロンプト | ターン状態管理・割り込み・履歴窓・キャラ切替（モデル非依存） |

---

## まず読むドキュメント（`v09/docs/`）

GitHub から開発の現状・方針・失敗履歴を追う場合は、以下の順に参照してください（コード・決定論テストとドキュメントが食い違う場合はコード・テスト側を正とします）。

1. [v09/docs/README.md](v09/docs/README.md) — **プロジェクト解説**（何を作るか・目指す体験）
2. [v09/docs/plan.md](v09/docs/plan.md) — **開発計画・ロードマップ**（`v0.9.0` 到達点、`v0.9.1` 相槌・自発会話計画、Maker / Auditor 分離）
3. [v09/docs/logs/README.md](v09/docs/logs/README.md) — **時系列の実験・失敗分析・監査ログ（01–22）**
4. [v09/docs/01-architecture-and-protocol.md](v09/docs/01-architecture-and-protocol.md) — アーキテクチャ・プロトコル・FSM・ガード・Tofulive 統合
5. [v09/docs/02-dataset-policy.md](v09/docs/02-dataset-policy.md) — データ作成規約（機械テンプレ禁止）・反テンプレ監査
6. [v09/docs/03-training-and-gates.md](v09/docs/03-training-and-gates.md) — 学習/プローブ手順・v09 実験記録・Gate 0–4 基準
7. [AGENTS.md](AGENTS.md) / [v09/AGENTS.md](v09/AGENTS.md) — 開発規約・機械テンプレ禁止・Maker/Auditor 分離・全層 AST/FSM ルール

---

## リポジトリ構成

```text
tofu-llm/
├── v09/                           # 【現行 v0.9】クリーンルーム実装・ドキュメント・監査・学習コード
│   ├── docs/                      #   正本 5 ファイル + logs/（01–22 の実験・監査ログ）
│   ├── src/tofu_duplex/           #   Gemma 4 12B 全二重エンジン・FSM・WebSocket/HTTP サーバー (:8083)
│   ├── scripts/                   #   start_talk.ps1・audit_dataset.py・eval_gates.py 等
│   ├── train/                     #   FSDP2 学習・プローブ学習・量子化スクリプト
│   └── tests/                     #   全層 AST 防火壁・結合状態空間 FSM 検査・回帰テスト (659 passed)
├── v091/                          # 【開発中 v0.9.1】会話の改良（計画と未達の一覧は v091/docs/plan.md）
├── v092/                          # 【保留 v0.9.2】画像入力の覚え書き（コードは feat/v092-image）
├── docs/                          # 【アーカイブ】v0.5〜v0.7 期の設計書
├── data/                          # 【アーカイブ】v0.5〜v0.7 期の音声データ（git 管理外）
├── v08/                           # 【アーカイブ】v0.8 実装・ドキュメント（common_voice_ja 生データのみ再利用）
└── v08_1/                         # 【アーカイブ】v0.8.1 実装・記録（音声・台本・アライナ資産のみ再利用）
```

### 過去の版を復元する

使わなくなったコードは作業ツリーから消し、git の履歴に残しています。読むだけなら `git show <commit>:<path>`、動かすなら `git worktree add ../tofu-llm-old <commit>` を使います。

| 対象 | commit | 場所 |
| --- | --- | --- |
| v0.5〜v0.7 の実装・テスト | `7448606` | `src/tofu_llm/`、`scripts/`、`tests/` |
| v0.9.1 のテスト一式・テスト検査機・不採用の LoRA 学習 | `7448606` | `v091/tests/`、`v091/scripts/`、`v091/train/` |

設計書（`docs/`、`v08/docs/`、`v09/docs/`、`v091/docs/`）とデータセットは消さずに残します。v0.7 の音声は `data/`（git 管理外）、当時の出力は隣のフォルダ `../tofu-llm-attic/` にあります。

---

## ローカル基本コマンド（Windows / RTX 5070 Ti）

```powershell
# 全層決定論テスト一式（CPU のみで実行可能）
.\.venv\Scripts\python.exe -m pytest v09/tests -q

# /talk 実機起動（TTS 音声あり・既定プローブ option_c_v4）
.\v09\scripts\start_talk.ps1

# /talk 実機起動（テキスト返答のみ・TTS なし）
.\v09\scripts\start_talk.ps1 -NoTts -NoBrowser

# データセットの反テンプレ自動監査
.\.venv\Scripts\python.exe v09/scripts/audit_dataset.py --text-only --data-dir v09/data/duplex_v2
```
