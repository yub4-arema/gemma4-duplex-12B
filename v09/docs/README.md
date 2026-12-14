# tofu-duplex (`v09`) プロジェクト解説

**結論**: ローカル RTX 5070 Ti（16 GB VRAM）上の **単一 Gemma 4 12B** で、**元の会話知能・日本語の自然さ・音声聴取力を一切落とさず**に、リアルタイム全二重音声対話（240ms 周期の「聞く・話す・譲る・待機」）と Tofulive 配信応答（`:8083`）を両立させるプロジェクトです。

---

## 何を作るか

- **対象システム**: 配信統合先 `C:\Users\tsuch\dev\tofu\Tofu`（調咲トウフ / Tofulive）の音声・コメント統合バックエンド `v09/src/tofu_duplex/`（`:8083`）。
- **目指す体験**:
  1. **知的な日本語会話のまま全二重**: 既存 Full-Duplex モデルにありがちな「返答の知能低下・テンプレ化・聴き取り劣化」を起こさず、純正 Gemma 4 12B 相当の自然な受け答えを維持する。
  2. **自然なターン制御**: 発話途中の言いよどみでは割り込まず、話し終わったら 480ms 以内に話し始め、相槌は受け流しつつ明確な割り込みには即座に譲る（`YIELD`）。
  3. **配信ワンストップ統合**: 音声対話（WebSocket `/v1/duplex`）と視聴者コメント・Thinker 応答（HTTP `/v1/judge`、`[motion:*]`・Irodori 声タグ・`[skip]`）を単一 12B KV で処理し、`speech.exe`（`irodori-tts-v5:q8_0`）と同居稼働させる。

---

## ドキュメント構成（5 ファイル）

ドキュメントは人間が全体像と設計意図を把握するための整理です。**コードや決定論テストと食い違いが見つかった場合は、コード・テスト側を正とし、ドキュメントを追従修正します**（[../../AGENTS.md](../../AGENTS.md)）。

| ファイル | 役割 |
| --- | --- |
| [README.md](README.md) | プロジェクト解説（本ファイル：何を作るか・目標・構成） |
| [plan.md](plan.md) | 開発方針・現在地・ロードマップ・体制（Maker / Auditor 分離） |
| [01-architecture-and-protocol.md](01-architecture-and-protocol.md) | Gemma 4 12B 前提、プロトコル方針、2 状態 FSM、VAD ゲート・ヒステリシス、VRAM 予算、Tofulive 統合 |
| [02-dataset-policy.md](02-dataset-policy.md) | データ作成規約（機械テンプレ禁止）、再利用資産、エッジ状態、反テンプレ自動監査ゲート |
| [03-training-and-gates.md](03-training-and-gates.md) | 学習・プローブ手順、v09 初回実験記録、Gate 0–4 リリース合格基準 |
| [logs/README.md](logs/README.md) | 時系列の実験・失敗分析・監査ログ（`v09/docs/logs/`） |

※ 旧版（`docs/`・`v08/`・`v08_1/`）は参照専用アーカイブであり、v09 の方針には使用しません。
