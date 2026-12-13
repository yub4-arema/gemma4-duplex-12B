# v09 ドキュメント索引（SSOT）

**結論**: `v09/` の設計・データ作成・学習・評価はすべてこの `v09/docs/` を正本とし、コードとの食い違いが出た場合は [../AGENTS.md](../AGENTS.md) の「判断の優先順位」に従ってコード側を正とする。

## ドキュメント構成（責務分離・重複禁止）

| ファイル | 責務 |
| --- | --- |
| [01-architecture-and-protocol.md](01-architecture-and-protocol.md) | Gemma 4 12B 仕様、整数トークン契約、2状態 FSM、P0 修正、VRAM 予算、Tofulive (`:8083`) 統合仕様 |
| [02-dataset-policy.md](02-dataset-policy.md) | **データ作成方針**（v0.8.1 の教訓解消、再利用資産、配分、切り位置・音響加工・境界状態、自動監査ゲート） |
| [03-training-and-gates.md](03-training-and-gates.md) | UEC `gpu01`–`gpu04` BF16 FSDP1 LoRA 学習レシピ、マージ・GGUF 量子化、Gate 0–4 合格基準 |

## 実装・検証ステータス

| 領域 | Spec（仕様） | Impl（実装） | Verified（実機検証） |
| --- | --- | --- | --- |
| プロトコル・DSP・Lv.1 エンジン (`src/tofu_duplex/`) | `v09/docs/01` | 未着手 | 未（Gate 0） |
| データセット構築・監査 (`scripts/`, `data/`) | `v09/docs/02` | 未着手 | 未（Audit） |
| 学習・マージ・4bit GGUF 化（UEC） | `v09/docs/03` | 未着手 | 未（Gate 1–3） |
| Tofulive 統合（`Tofu` `:8083` / E2E 耐久） | `v09/docs/01` | 未着手 | 未（Gate 4） |
