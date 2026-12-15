# 22. 丸コピーループ・無音張り付き原因特定、全層 AST/FSM 監査修正、実機 `/talk` 確認

日付: 2026-12-15〜2026-12-16
関連ワーク成果物（ローカル・gitignore）: `v09/work/diag_grounding_v2/report.md`, `v09/work/option_c_v5/report.md`, `v09/work/diag_loop_212302/{report.md,code_audit.md}`

## 1. 経緯（前段の知見：`diag_grounding_v2` / `option_c_v5`）

1. **逃避ループ切り分け（`diag_grounding_v2`、`gpu02` 10 GPU 並列）**
   - 現行 632 字プロンプト（AI/演算/通信語彙あり）＋過去 ASR テキスト置換（`H_text`）の組み合わせが、自由走行で逃避率 **88%**（平均 12.2 ターン連続）を起こすことを確認。
   - メタ語彙抜きの `P_clean300`（316 字）＋過去ターン生音声保持（`H_audio`）既定化＋逃避ターン検疫＋KV 一括追い出しを実装（`923c984`, `c5149e9`）。
2. **`option_c_v5`（`LISTENING` ヘッド再学習）は不採用**
   - `PLAYING` は `v4` とビット一致のまま `LISTENING` を再学習したが、blind `eval_v2` Gate 2.5 は **5/6 FAIL**（`ambient` `0.4/分`、`speak recall` `82.7% → 70.0%`、`long20s` 悪化）。現行 **`option_c_v4` を継続**。

## 2. 実機ログ `20261215_212302` で発生した 2 つの異常と原因特定

`P_clean300` + `H_audio` + `option_c_v4` の実機 `/talk`（`20261215_212302`、`conn1` 18 ターン・`conn2` 24 ターン）で以下が発生：
- **`conn1` u7〜u18（12 連続）**および **`conn2` u19〜u24（6 連続）**で、直前ターンの返答を 1 字一句丸コピーし続けるループ。
- 無音中に `option_c_v4` プローブが `ACT_LISTEN`（`raw_decision=14`）に張り付き、`pre_speech_silence` ガード連発とともに無音がスパン先頭へ蓄積。

`gpu02` 10 GPU 並列（`llama.cpp b12207`、318 走行＋公式 `llama-server` 対照）と静的コード監査で原因を確定：

| 現象 | 確定原因 | 決定的根拠 |
|---|---|---|
| 丸コピーループ | **12B 本体の強い in-context コピー癖 × 実機エンジンの `repeat_penalty` 範囲不足（今回生成分 `gen_tokens` のみ）**。KV / SWA / ロールバックのバグではない | 公式 `llama-server` は既定 `repeat_penalty=1.15`（プロンプト末尾 64 テキストトークンに適用）で **0/24（3 局面すべて 0%）** だが、`repeat_penalty=1.0` に切ると **22/24・12/24・7/24** で同様にコピー崩壊。毎ターン新品 KV・FP16 KV・`swa_full=False`・一括再エンコードでも改善せず |
| 無音 `ACT_LISTEN` 張り付き＆蓄積 | プローブがスパン長 18 トークン（約 0.7 秒）以上の純無音を 100% `LISTEN` と返す性質（553/553、履歴なし・新品 KV でも同一）＋ **`pre_speech_silence` が見た目上 `ACT_IDLE` に上書きするだけでスパンを巻き戻さないバグ（B1）** | 隠れ状態に NaN/Inf・崩壊なし。実機ログでも `atok >= 18` の無音は 183/190 (96%) が `raw=LISTEN` |

### 対策比較（`212302` 忠実再現・各 6 seed、`H_text` 不使用）

| 条件 | `conn1` 完全コピー/run | `conn1` 3連続run | `conn2` 完全コピー/run | `conn2` 3連続run |
|---|---:|---:|---:|---:|
| 現行（今回生成分のみ penalty） | 4.3 | 4/6 | 4.8 | 3/6 |
| `B'` 公式同等（直近 64 テキスト tok に `1.15`） | 1.2 | 1/6 | 0.3 | 0/6 |
| `B` ターン跨ぎ（直近 160 tok に `1.15` + `presence 0.5`） | **0.0** | **0/6** | **0.0** | **0/6** |
| **`A3 + B'`（生音声履歴 3 ターン窓 + 公式同等 penalty）** | **0.0** | **0/6** | **0.0** | **0/6** |

## 3. 実装修正・全層監査・テスト強化（13 コミット：`d445f9a..605af7b`）

1. **規約強化（`d445f9a`）**：`AGENTS.md` に全層 AST 防火壁（`v09/src/` 含む）・結合状態空間 FSM 検査・`xfail` 放置禁止を明記。
2. **コピー根絶＆サンプラー修正（`b474340`）**：
   - `session.py`: ターン跨ぎ反復ペナルティ（`cross_turn_repeat_penalty=True`, `presence_penalty` 接続）、`max_audio_history_turns` 上限窓（ASR 置換なし）、高類似丸コピー検疫（`is_repeat_reply`）、`_sample_reply_token` の境界バグ 3 件修正（`top_p=0/1.0`, 4096 位同点タイ）。
   - `server.py`: 実サーブ既定（`SERVING_SESSION_DEFAULTS`）を `max_audio_history_turns=3`・`quarantine_repeat_replies=True` に設定。
3. **ランタイム確定バグ B1〜B8 修正（`c14a9ef`）**：
   - `server.py` から `DuplexSession` の FSM 状態直書き（`speech_seen_in_span = False`）を完全撤廃（AST 確認 0 件）。
   - B1（`pre_speech_silence` で公開メソッド経由の実巻き戻し）、B2（`ListeningGuard` 下位パーセンタイルしきい値・`heard` 保持）、B3（再生→聴取の持ち越し条件と `guard` 整合・`IDLE` で `confirmed` 解除）、B5（有音 tick の `ACT_SPEAK` 保留）、B7（`rollback` 掃除）、B8（観測ログ強化）。
4. **独立監査・全層テスト強化と F1 捕捉・修正（`14bfc67..d45995c`, `2ca6537`, `605af7b`）**：
   - 監査ワーカーが `v09/tests/` に全層 AST 防火壁（`v09/src/tofu_duplex/` 対象拡張）・結合状態空間の決定論的 FSM 全探索（`test_coupled_fsm.py`）・B2/B4/B5/B7 回帰テストを追加し、既存 `5 xfailed` をすべて通常テストへ昇格。
   - `test_coupled_fsm.py` が本体 `c14a9ef` の **P0-4 違反バグ F1**（有音 1 tick の短発話・`YIELD` 持ち越し等で `ListeningGuard.heard=False` のまま `pre_speech_silence` が発話済みスパンを破棄する欠陥）を 19 件の失敗テストで即捕捉。
   - 本体側 `server.py` に `voiced_in_span` を導入して F1 を修正（`2ca6537`）、`docs/01-architecture-and-protocol.md` を完全同期（`025a344`, `605af7b`）。
   - 最終テスト結果：`pytest v09/tests` **`659 passed / 0 failed / 3 skipped / 0 xfailed`**。

## 4. 実機 `/talk` 確認結果

- **`20261215_235924`（`-NoTts`、トウフ 12 ターン＋AI アシスタント 5 ターン）**：
  - トウフ 12/12 ターンが意味整合（丸コピー 0・逃避 0・無音張り付き 0）。u10 では CPU ASR が「ビューポテンシス」と誤認識した音声を直接「微分方程式」と聞き取って回答。
  - `events.jsonl` で B1 修正（`pre_speech_silence` 時に `dropped_idle=true`, `audio_tokens=12` 維持）と F1 修正（u4 立ち上がり 1 tick 有音→2 tick 無音での非破棄）の実機動作を確認。
  - AI アシスタント（65 字・100 文字以内 3 文プロンプト）でも 5/5 ターン正常応答。
- **`20261216_000545`（TTS ON＋実機割り込み、12 ターン）**：
  - `playing_barge_in` **6 回**＋`in_gen_barge_in`（P0-3）**1 回**がすべて正常発火し、直後の話題転換（変分法→スマホ選び→iPhone/Pixel）まで 12/12 ターン正常完走。丸コピー 0・逃避 0。

## 5. 残課題・未特定事項

- **自発会話・継続発話**：単体 `/talk` は 1 発話＝1 返答の受動型であり、プロンプトの「短い 1〜2 文」制限もあって「説明しますね」等の前置き後に自動で続きを話す仕組みは未実装（配信統合時は `Tofu` 側の Thinker → `/v1/judge`＋`playback.started` 経路、または `/talk` 側の無音継続トリガーで対応予定）。
- **未特定事項**：旧ログ `212302` `conn1` の返答に入っていた文節スペース・改行はオフライン再生では再現せず原因未特定（修正後の実機ログ `235924`・`000545` では未発生）。
