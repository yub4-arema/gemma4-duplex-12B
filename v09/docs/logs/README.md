# v09 実験・監査ログ索引 (`v09/docs/logs/`)

開発経緯・失敗要因・実測ベンチマーク・監査結果を時系列で残すアーカイブです。外部の AI や人間が GitHub だけを見て「今どうなっているか・どこで失敗し何を直したか」を正確に追えるように整理しています。

| # | ファイル | 内容・結論 |
| :---: | --- | --- |
| 01 | [01-v09-duplex-v1-audit.md](01-v09-duplex-v1-audit.md) | 初回 `duplex_v1` の従来監査ログ（この時点では機械テンプレ検査が未実装だった） |
| 02 | [02-v09-ep15-gate3-comparison.md](02-v09-ep15-gate3-comparison.md) | 初回学習モデル `run_v09_ep15`（Option A LoRA マージ）の Gate 0–3 実測比較（Gate 1 CER 悪化・Gate 2.5 未達で不採用） |
| 03 | [03-v091-opus-plan-review.md](03-v091-opus-plan-review.md) | Claude Opus による v09 失敗の根本原因分析（機械テンプレ・外部音声エンコーダ不在・Base KL 欠陥・生音声 KV 消失バグ）と Option C → B → A 提言 |
| 04 | [04-claude-runtime-audit-1.md](04-claude-runtime-audit-1.md) | Claude 監査第 1 回: 決定論 FSM モデル検査（11 欠陥固定）・反テンプレ Hard Blocker（T1〜T6・T10・T11）・`eval_gates.py` 非公開属性迂回除去 |
| 05 | [05-claude-runtime-fix.md](05-claude-runtime-fix.md) | Claude 実装ワーカー（Maker）によるランタイム 14 欠陥修正レポート（strict `xfail` 全 14 件 XPASS） |
| 06 | [06-claude-runtime-audit-2.md](06-claude-runtime-audit-2.md) | Claude 監査第 2 回: 修正検証・S7 確定仕様パッチ提示・`xfail` 全解除（統合後 `200 passed / 2 skipped / 0 failed`） |
| 07 | [07-option-c-v1-benchmark.md](07-option-c-v1-benchmark.md) | Option C 初回プロトタイプ（凍結純正 Gemma 4 12B QAT `Q4_0` + 隠れ状態プローブ）の RTX 5070 Ti ブラインド検証（劣化 0%・13.66ms・VRAM 13.3 GB・Macro F1 0.8848・無音 0.00/分・相槌 92.11%） |
| 08 | [08-option-c-v2-benchmark.md](08-option-c-v2-benchmark.md) | Option C v2 ブラインド検証（純 `audio_emb` 5-seed: Macro F1 0.8948・無音 0.00/分・相槌 86.0%・発話遅延 221ms・YIELD 停止 569ms 達成。未達は `mid_speech` 0.1864［`listen_gap_v5` に文末完結 33% 混入、除外診断 0.066］と `yield_recall` 0.825［`yield_barge` / `play_bc_long` 75%］） |
| 09 | [09-option-c-prod-integration.md](09-option-c-prod-integration.md) | Option C 本番ランタイム統合レポート（純 NumPy `probe.py` 誤差 2.9e-6・CPU 0.23–0.71ms・実 GPU 14–15ms・200 passed 維持） |
| 10 | [10-option-c-runtime-audit.md](10-option-c-runtime-audit.md) | Option C 監査＆`eval_gates --probe-dir` 対応（正常系欠陥 0、異常入力 6 件を防御修正・`xfail` 全解除し 359 passed / 0 failed 確定） |
| 11 | [11-option-c-v3-blind-eval-v2.md](11-option-c-v3-blind-eval-v2.md) | **Option C v3（6 フレーム `pool6_mean_last` GRU・多様プロンプト）ブラインド `eval_v2` 結果**: 全体 **Gate 2.5 全 6 項目 PASS**（Macro F1 `0.911`・mid `8.6%`・speak `241ms`・ambient `0.0/分`［未知 11 プロンプトでも 0］・YIELD `89.9%`/`521ms`・相槌 `89.7%`・15.1ms）。注意点: 新規長尺 `listen_gap_clean`/`speak_general` 単体では課題残存 |
| 12 | [12-duplex-v2-audit.md](12-duplex-v2-audit.md) | Web Gemini Task クリーン台本による `duplex_v2` 自動監査ログ（train 5,143 / val 555 / eval_v2 872・全 15 Hard Blocker PASS） |
| 13 | [13-option-c-v3-official-gates.md](13-option-c-v3-official-gates.md) | **Option C v3 公式 Gate 0–3 全 PASS ログ**（無改変 `eval_gates.py`: 因果 cosine `0.999489`・14.2ms・TTS 同居 VRAM 13,171 MiB・CER `0.2292`［劣化 0.00pt］・Gate 2.5 6/6 PASS・Macro F1 `0.911`・41 件音声レビュー ZIP 作成。注意点: 9〜10 秒長尺での早切り・取りこぼし傾向と `duplex_v1` eval での mid_speech 19.85%） |
| 14 | [14-gate4-tofu-integration-and-endurance.md](14-gate4-tofu-integration-and-endurance.md) | **Gate 4 統合・10 分耐久中間ログ（UNCONFIRMED）**: `Tofu` `feat/v09-duplex-option-c` 実装＆115/115 テスト PASS、`server.py` 5 修正で 10 分完走（例外/5xx/切断/KV 破綻すべて 0・VRAM 13,721 MiB 安定）。残課題: 本番 `tofu.md` 長文プロンプト下の短文 SPEAK 取りこぼし（5/30）、再生中無音誤 YIELD、無音 P0-3 による応答遅延 6–11s、最終コード `509ae88` 耐久未実施 |
| 15 | [15-realtime-a-b-comparison.md](15-realtime-a-b-comparison.md) | **実機 A/B 比較（Option C 全二重 vs 現行 Tofu）**: Tofu 流逐次送出（`reply.start`/`reply.delta`/`clause`）・無音 P0-3 スキップ・再生中無音ガード・サンプリング高速化（28ms→3ms）実装後の実音声比較。プローブ反応時は A が `0.95–1.42s` で B（`2.3–2.4s`）より約 1 秒速いが、初発・割り込み直後の取りこぼし（無音保険 2.4s で `3.2–3.6s`）、相槌後の余計な返答、無音時 `speaking` 固着、生音声入力の意味整合低下（B より劣る場面あり）が判明 |
| 16 | [16-audio-grounding-and-probe-diagnosis.md](16-audio-grounding-and-probe-diagnosis.md) | **生音声意味整合・取りこぼし原因切り分け＆無音固着修正**: Gemma 4 Q4_0 の耳と 240ms 細切れエンコードは正常（文字起こし 8/8 一致、mmproj cos >= 0.999999）。意味整合低下の真因は長大 `tofu.md`（約 3,750 字）と生音声の組み合わせ（公式 `llama-server` でも再現；858 字以下に凝縮すると 11/32 → 27–30/32 に回復）。バグ 2（無音 `speaking` 固着）を `ae2e297` で修正、バグ 1（相槌持ち越し）は FSM 仕様衝突のため仕様変更案を提示 |
| 17 | [17-realtime-a-b-v2-and-talk.md](17-realtime-a-b-v2-and-talk.md) | **バグ 1・2 修正後 A/B 再収録＆TTS 原因特定**: 相槌持ち越し返答 0/5・無音固着 0/6 に解消。TTS 文末切れは `speech.cpp` 尺予測不足（話速 1.2 で 38/60 → 1.0＋末尾「、。」で 0/60）、極短チャンク怪音化は `sentences.ts` が声タグ文字数を数える問題と確定。一方、Tofu エンジン経由の実効プロンプト 2,063 字＋プローブ不安定により実聴評価では方式 B（現行 Tofu）が意味整合・割り込み・テンポで圧倒的に優位と判明 |
| 18 | [18-talk-v2-audit.md](18-talk-v2-audit.md) | **監査第 3 回（バグ 1・2 / ストリーミング / `/talk` / サンプリング高速化）**: 新相槌仕様へ `fsm_harness.py` を更新し回帰テスト追加（`438 passed / 0 failed / 4 skipped / 5 xfailed`；xfail 5 件はすべて `onset>=2` や `top_p=0/1.0` の非既定エッジケース） |
| 19 | [19-real-mic-diagnosis.md](19-real-mic-diagnosis.md) | **実マイク会話ログ切り分け診断**: `/talk` 実マイク録音で 13 ターン中 11 ターン崩壊した主因は「実マイク音声そのもの（ブラウザ EC/NS/AGC 全 ON＋小声）」と「`-58 dBFS` comfort floor の悪化（u1・u5 崩壊）」。`session.py` KV バグ 0、`YIELD` 貫通は `PLAYING` ヘッドが発話冒頭 1〜3 ティックしか上がらず `playing_bias` に塞がれる構造問題と確定 |
| 20 | [20-comfort-floor-state-split.md](20-comfort-floor-state-split.md) | **状態別 comfort floor 比較＆実装**: 無音フレームのみの床でも u1 は悪化することが判明。`LISTENING` は厳密ゼロのみ `1e-6` 置換（実マイク生同等）・`PLAYING` は現行床維持（実マイク割り込み 14/51 維持）の状態別設計を採用（`0a53dea`、`eval_v2` Macro F1 `0.9060`・Gate 2.5 全 PASS・`pytest` 439 passed） |
