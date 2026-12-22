# v093/AGENTS.md

全体ルールは [../AGENTS.md](../AGENTS.md)、v0.9.3 の計画と現在地は [docs/plan.md](docs/plan.md) を参照する。

## 隔離と不可侵ルール
- **`v09/`・凍結済み `v091/`・凍結済み `v092/` には書き込まない**（`v09/data/`・`v09/work/`・`v092/work/` 等の生データ・モデル資産の読み取り参照のみ許可）。
- `v093/src/tofu_duplex/` や `v093/scripts/` から `v092` / `v091` / `v09` / `v08` / `v08_1` の Python モジュールを import しない。
- 機械テンプレート禁止・Maker/Auditor 分離・全層 AST 防火壁はルート [../AGENTS.md](../AGENTS.md) に従う。
