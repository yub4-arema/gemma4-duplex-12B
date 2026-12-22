# v0.9.4 開発計画・検証記録

**結論**: v0.9.3 の解説ページ作成と実ログ監査（`20261221_222150`）で判明した 4 つの根本不具合を `v094/` で解消した。単体・結合テスト **84/84 PASS（skipped 1）**、実録音オフライン再生 A/B、およびローカル RTX 5070 Ti での実 GPU 10 ターン閉ループ検証（**サーバ既定 `speed=1.0` のままクライアントが `client.config` で `speed=1.05` を送信**）で **True TTFA 中央値 `440.0 ms`（min `243.0` / max `612.8 ms`、`<1,000 ms`: 10/10、`<500 ms`: 6/10）・初句 `cache_hit` 10/10・簡体字混入 0・主語誤り 0** を確認した。凍結済みの `v09/`・`v091/`・`v092/`・`v093/` は一切変更しない。

## 修正した根本問題（v0.9.3 → v0.9.4）

| 問題 | 原因 | 修正 | 検証結果 |
| --- | --- | --- | --- |
| 沈黙 fallback が約 2.88〜3.8s に倍化（実ログ 4/21 ターン） | `substep_peek=True` でも `guard.decide` は 240ms full step ごとに 1 回しか呼ばれないのに `tick_scale=2` が掛かっていた | `server.py` で `ListeningGuard(..., tick_scale=1)` に固定、`is_silent_peek()` も `ticks()` を統一使用 | 実録音 `20261221_222150` 再生で実効 `silence` **2,880→1,440ms**、`heard` 到達中央 **960→480ms**、4 fallback 全件で **0.5〜2.2s 早期発火** |
| 実 `/talk` で TTS `cache_hit` **0/46** | server 既定 `1.0` と UI 既定 `1.05` の不一致＋`speed` 完全一致キー | UI 既定 `1.0` 化、WS 接続時・スライダー変更時の `client.config`（`tts_speed` 0.5〜2.0 clamp）で両 prefetch 箇所へ同期、キーを `round(speed, 2)` 化、`cache_stats`/`speed_mismatch` 診断追加 | 実ログ再生 sim: 初句 **0/21→21/21**、実 GPU 検証（`client=1.05` vs `server=1.0`）: **10/10 hit** |
| ライブラリ既定値ドリフト・`post_roll_ms` 上書き | `create_app` / `TtsPipeline` に旧既定（`steps=2`, `speed=1.05`, `15/55ms`）が残存。`sentence_post_roll_ms=210` が明示 `post_roll_ms=55` を上書き | 本番既定（`steps=4`, `speed=1.0`, `pre=20`, `post=210`, `comma=100`）へ統一し、`sentence_post_roll_ms=None` へ戻して明示 `post_roll_ms` を尊重 | `test_v094_tts_cache_and_ui` 10/10、`test_v093_tts_pipeline` 14/14 PASS |
| memory 簡体字・上限不一致・Proactive 既定不一致 | `MEMORY_SUMMARY_SYSTEM` に簡体字 `复述`、上限が prompt 220 / cleaner 320、`ProactiveConfig` 既定 `0`（CLI は `1`） | `復唱` へ修正、`MEMORY_SUMMARY_MAX_LINES=4` / `MAX_CHARS=220` 一本化、`clean_memory_summary_detailed` 追加、`max_consecutive_initiatives=1` 統一 | `test_v094_memory_and_proactive` 8/8、実 GPU 簡体字 0・主語誤り 0 |

## 実 GPU 10 ターン検証結果（`v094/work/verify_v094/report.json`）

- 実行条件：ローカル RTX 5070 Ti、実 `speech.exe`（Irodori-TTS v5 MF GPU / Qwen3-ASR CPU）＋ `tofu_duplex.server` v0.9.4（`tts_default_speed=1.0`, `tts_first_clause_steps=4`, `substep_peek=True`, `silence_ticks=6`, probe `v093_duplex_12b` 読取専用参照）、クライアントは接続直後に `client.config` で `tts_speed=1.05` を送信。
- 集計：`True TTFA` min `243.0` / median **`440.0`** / max `612.8 ms`（`<1,000 ms`: **10/10**、`<500 ms`: **6/10**）。`cache_hit`: **10/10**。
- 負の `eos_ms`：Turn 9 の `-18.3 ms` のみ（v0.9.3 `report.json` の `-393.1 ms` / `-25.8 ms` から大幅改善、Turn 1〜8・10 はすべて正）。
- Turn 5 `clause0`：`コンビニのおにぎりと唐揚げは最高のご馳走ですね！`（単語途中切断なし）。
- `memory.updated`：7 回（1,118〜1,956 ms、平均 1,667 ms）。Turn 9 で `モカ`・`北海道へ行って味噌ラーメン` を正しく想起、最終要約に `解析学/線形代数`・`北海道/味噌ラーメン`・`猫モカ(茶トラ)`・`寝不足/早寝予定` を主語誤りなしで保持。

## コミット一覧

- `0b89d1a` `chore(v094): v093 を凍結ベースとして v094 を作成する`
- `c9d5cce` `fix(v094): ListeningGuard の tick_scale=2 倍化バグ修正と client.config 同期を追加する`
- `50ddd09` `fix(v094): TTS prefetch の speed 不一致解消と cache_reason 診断を追加する`
- `3fe5779` `fix(v094): memory 要約プロンプト衛生改善と ProactiveConfig 既定値統一`
- `80cbf01` `feat(v094): 起動スクリプトと実ログ再生比較ハーネスを追加する`

## 残課題・既知の制限

- `comma_post_roll_ms` の既定値は `100.0` のままなので、読点終端テキストで明示 `post_roll_ms` を渡す呼び出しには同じく上書きの余地がある（本番 `server.py` 配線では意図通り `100.0`）。
- Turn 10 はメモリ要約自体は完全だったが、返答は全件列挙ではなく「全部を要約するんですか？…」と会話的にかわした（記憶欠落ではなく応答選択の揺れ）。
- 実 `/talk`（ブラウザ・実マイク）および Discord 経路での v0.9.4 再実測、`eval_v2` 盲検 872 件の再評価は未実施。
- `.venv` に `pytest` がないため、`v092` 以前の pytest 依存テストは未実行（`v094/tests/test_proactive_phase2c.py` / `test_v092_dynamic_bc_and_proactive.py` は `py_compile` と直接シミュレーションで確認済み）。
