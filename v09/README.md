# tofu-duplex (`v09` / `v0.9.0`)

純正 Gemma 4 12B（`gemma4_unified`・完全凍結）の 40ms 生波形入力と軽量隠れ状態プローブ（**Option C v4**）を組み合わせ、リアルタイム全二重音声対話（`/talk`・WebSocket `/v1/duplex`）と Tofulive 配信応答（HTTP `/v1/judge`）を単一 12B KV で動かすクリーンルーム実装ディレクトリです。

- 開発ルール: [AGENTS.md](AGENTS.md) / ルート [../AGENTS.md](../AGENTS.md)
- プロジェクト解説: [docs/README.md](docs/README.md)
- 開発計画・ロードマップ: [docs/plan.md](docs/plan.md)
- 実験・監査ログ索引（01–22）: [docs/logs/README.md](docs/logs/README.md)
