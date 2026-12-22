# v0.9.3 開発計画（1 秒未満応答＋裏自動テキスト要約メモリ）

**結論**: v0.9.2 の実通話ログと録音音声の聴き取り監査で特定したボトルネックを一掃し、さらにプロバイダ非依存の共通 TTS 制御層（`tts_pipeline.py`）・単一 GPU 競合回避ゲート（`FirstClauseGpuGate`）・第 1 句先行プリフェッチ・120 ms 非破壊プローブピークを `v093/` に実装・結合した。結果、**実 GPU 10 ターン閉ループで True TTFA 中央値 `411 ms`（`< 1,000 ms`: 10/10、`< 500 ms`: 7/10、プリフェッチ命中 10/10）と 10 ターン超の長期記憶保持（主語誤り 0）、P0-3 生成中割り込み 3/3 PASS、単体・結合テスト 47/47 PASS、AST 防火壁 0 違反**を達成した。凍結済み `v09/`・`v091/`・`v092/` は一切変更しない。

---

## 到達メトリクス（v0.9.2 → v0.9.3）

| 指標 | v0.9.2 実通話実測 | v0.9.3 Phase 1 | v0.9.3 Wave 2 最終実測（10 ターン閉ループ） |
|---|---:|---:|---:|
| **True TTFA 中央値** | 2,400〜6,000 ms | 674 ms | **`411 ms`**（最小 `9 ms`・最大 `727 ms`） |
| **1 秒未満達成率** | 0% | 10 / 10 | **10 / 10**（500 ms 未満 **7 / 10**） |
| **第 1 句 TTS 応答 (`tts0`)** | 300〜400 ms + 先頭無音 870 ms | 161〜372 ms + 先頭 40 ms | **`66〜174 ms`**（プリフェッチ命中 **10/10**＋先頭無音 15〜20 ms） |
| **終端検出 (`eos`)** | ~900 ms（低音量時 4,800 ms） | 0〜321 ms | **0〜157 ms**（120 ms 非破壊ピーク） |
| **小音量入力補正（録音 540–560s）** | `-51.7 dBFS`（全件消失） | `-24.8 dBFS`（Bridge AGC） | **`-25.9 dBFS`**（サーバ共通 AGC・無音持ち上げ 0） |
| **10 ターン記憶（Turn 9/10）** | 3 ターン以前全喪失 | 記憶あり（主語混同 1 件） | **Turn 1〜3 全保持・主語誤り 0** |
| **P0-3 生成中割り込み** | 句確定後のみ | 4 トークン常時監視 | **実 GPU 3/3 PASS**・`spokenPrefix` タグ切断 0 |
| **単体・結合テスト / AST 防火壁** | — | 15 PASS / 0 違反 | **47 / 47 PASS** / **0 違反** |

> [!NOTE]
> 生成音声の直接試聴監査により、Irodori-TTS v5 MF で第 1 句に `steps=2` を使うと難読語（「解析学」等）が僅かに訛るケースを検出したため、CLI 既定は明瞭な `--tts-first-clause-steps 4`（`steps=2` 比 +17 ms のみで全音節クリア）とした。超高速重視時は `--tts-first-clause-steps 2` / `3` を指定可能。

---

## Phase 1–3: 完了サマリ
- **共通 TTS 制御・規格層** ([tts_pipeline.py](../src/tofu_duplex/tts_pipeline.py)): `TtsBackend` 統一規格（`IrodoriTtsBackend` / `OpenAICompatTtsBackend` / `VoicevoxTtsBackend`）・第 1 句先行プリフェッチ＋30s TTL キャッシュ・単一 GPU 競合回避ゲート（`FirstClauseGpuGate`）・共通前後無音トリム（15 ms / 55 ms）。
- **120 ms 非破壊プローブピーク** ([probe.py](../src/tofu_duplex/probe.py), [session.py](../src/tofu_duplex/session.py), [server.py](../src/tofu_duplex/server.py)): 複製 GRU 状態での 3 フレーム先読み（240 ms 境界 `max_abs_diff == 0.0` ビット完全一致）。
- **サーバ共通自動音声調整** ([audio_dsp.py](../src/tofu_duplex/audio_dsp.py), [server.py](../src/tofu_duplex/server.py)): ノイズゲート付 `StreamingAGC` を `/v1/duplex` 全クライアント入力へ統合。
- **裏自動テキスト要約メモリ** ([memory.py](../src/tofu_duplex/memory.py), [session.py](../src/tofu_duplex/session.py)): 直近 3 ターン生音声 KV＋枠外ターンの無音時自動箇条書き要約（主語明記・着信発話で 4 トークン即中断）。
- **監査・テスト（Devin SWE-2.1 Max 担当）**: `test_v093_runtime_units.py` (15)・`test_v093_tts_pipeline.py` (14)・`test_v093_probe_peek_and_tags.py` (11)・`test_v093_integration_low_latency.py` (7) の計 **47/47 PASS**。

---

## Phase 4: 配信先 `Tofu` リポジトリへの統合
- `C:\Users\tsuch\dev\tofu\Tofu` 側の音声パイプラインへ v0.9.3（`trim_wav_silence`・タグ正規化・`memory.updated` 表示対応）を配線する。
