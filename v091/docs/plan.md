# v0.9.1 開発計画（再出発版）

**結論**: 旧 `v091/` の失敗要因（測定系の歪み・抽出/実行時ミスマッチ未確認・ガード先行撤廃・バイナリ全目標同時ゲート）を構造から直し、**測定系ファースト＋リーダーボード競争（`railsearch` 連携）＋1 スコープずつ段階突破**で v0.9.1 を構築する。`v09/`（`v0.9.0`）は完全凍結・不可侵とする。

---

## 1. ベースラインと評価資産の棚卸し

| 資産 | 件数 | 音声の有無 | 用途 |
| --- | ---: | --- | --- |
| `v09/work/probe_bundles/option_c_v4` | — | — | `v0.9.0` 現行 champion プローブ |
| `v09/data/duplex_v2/{train,val,eval_v2}.jsonl` | 5,143 / 555 / 872 | **全件ローカル現存**（話者完全分離: 79 / 15 / 17 話者） | 主力学習・話者分離 val・blind 回帰 (`eval_v2`) |
| `v091/data/salvaged/yield_ref.jsonl` | 6 割り込み | **ローカル現存**（`v09/work/talk_logs/20261216_000545/mic_conn1.wav`） | 実マイク変分法ログ割り込み遅延測定 |
| `v091/data/salvaged/{talks_test,interrupts,initiative,continuation}.jsonl` | 208 / 120 / 60 / 60 | メタデータ・台本サルベージ済み（音声は再合成が必要） | G4/G5/G6/G7/G8 拡張評価シナリオ |
| `v091/data/salvaged/blind_scenarios.jsonl` | 40 組 | シナリオサルベージ済み | 最終盲検聴き比べ (G10) |

---

## 2. フェーズ計画

### Phase 0: 測定系の土台確立（完了）
1. **抽出 vs 実行時ミスマッチの定量化**（`scripts/diag_extract_runtime_mismatch.py`）:
   - 旧 v091 で最後まで未確認だった「抽出時（`auto=False, force_decision=ACT_LISTEN`、無音全蓄積） vs 実行時（`auto=True`、`_drop_idle_span` で 480ms 巻き戻し＆GRU リセット）」が隠れ状態・logits・判定へ与える影響を実 GPU で定量化する。
2. **統計的評価器とリーク監査**（`scripts/eval_metrics.py`, `scripts/audit_splits.py`）:
   - n=28 の 1 件差ノイズで判断しないよう、率・中央値すべてに **Bootstrap 95% 信頼区間**（および話者クラスタ Bootstrap）を付与。
   - `railsearch` の新コマンド（`rail check -c <name>` / `rail board` / `rail champion`）へそのまま接続できる `score=` / `metric.<k>=<v>` 出力を標準化。
   - 話者重複・8-gram 重複・長さ AUC・無音/RMS 音響 AUC の自動リーク検査を学習マニフェスト形式に対応させる。
3. **ベースライン計測の固定**:
   - 現行 `option_c_v4` の `eval_v2`（872 件）＋ `yield_ref`（6 件）を新測定系で計測し、champion 基準値として固定する。

### Phase 1: 最初の単独突破（話し終わり検出・抽出整合 — 完了、Gate 2.5 全門突破）
- Phase 0 のミスマッチ計測結果に基づき、抽出経路と実行時経路を一致させた特徴抽出＋35種多様システムプロンプト＋7–12s完結発話＆実環境雑音負例（20–40sラベル衝突129件除外）で `LISTENING` ヘッドを再構築した。
- `v091_p17_v5d_med12s_noise_hw20_ib275_sbneg025_a080` が盲検 `eval_v2` (872件) + `ambient_5min.wav` で Gate 2.5 全 6 項目を PASS し、`mid_speech_interrupt` (8.13%→7.18%)・`speak_recall` (81.36%→82.27%)・`speak_latency` (220.4ms→185.7ms)・`ambient` (0/5分) で現役 `option_c_v4` を上回った（詳細: `logs/04-phase16-17-label-conflict-and-gate25-pass.md`）。

### Phase 2a: 再生中 `YIELD` 遅延短縮（検証完了・現行 PLAYING 維持）
- 3 ラウンド・10 候補（onset マスク・小音量拡張・損失正規化修正）を `gpu02` で検証し、盲検 `eval_v2` で評価した（詳細: `logs/05-phase2a-playing-yield-experiments.md`）。
- 240ms tick 単一ヘッドでは日本語相槌スルー (`bc_pass >= 90%`) とのトレードオフにより発話開始 3 tick 目 (~560ms) が物理下限であることを確認し、共通検出ペアでの有意な短縮は得られなかったため、Phase 1.7 (`v091_p17_v5d`、PLAYING は `option_c_v4` 継承) を防衛・維持して Phase 2b へ移行する。

### Phase 2b: 自動頷き・相槌（独立二値ヘッド — 完了、盲検 Gate 2.5 ALL PASS）
- 既存 3 クラス `listening` / `playing` ヘッドに一切干渉しない独立二値 `backchannel` ヘッド（6 メンバー GRU アンサンブル）を `OptionCProbe` / `DuplexSession` に追加・学習・校正した（詳細: `logs/06-phase2b-backchannel-head.md`）。
- 採択バンドル `v091_p2b_v2strict_t075_a085_m5_c12_k1` は盲検 `eval_v2` (872 件) + `ambient_5min.wav` で Gate 2.5 全 6 項目 ALL PASS（重み SHA256 完全一致）、環境音/無音誤爆 `0`、発声中被せ `0.81%`、文末誤爆 `2.22%`（短文 `0.71%`）、`listen_gap_clean` `65.0%`、`listen_long20s` `84.0%` (`7.77 回/分`)、未知 17 話者 `pause_auc = 0.8870` を達成した。

### Phase 2b.2: `/talk` サーバ・UI への自動相槌イベント配線（完了）
- `server.py` に独立 `type: "backchannel"` イベント配信・事前収録 WAV エンドポイント (`/v1/backchannel/{filename}`)・7 重安全条件、`talk_ui.html` に非割り込み `NOD` 表示＆音声再生、`test_server_backchannel.py`（結合 WebSocket + AST 防火壁）を実装した。

### Phase 2c: 中断後の継続発話・沈黙時の自発会話（完了）
- 既存 240ms 音響プローブ（Gate 2.5）には一切干渉せず、常駐する素の Gemma 4 12B IT による独立 1-token ログ確率判定 (`continuation` AUC `1.0000` / `FPR 0%`, `initiative (model)` AUC `0.9911` / `FPR 0%`, ~100ms) と `ProactiveController`（空履歴 0 発火・1 沈黙 1 回・発話再開で即キャンセル）を `proactive.py` / `session.py` / `server.py` へ統合した（詳細: `logs/07-phase2c-continuation-and-initiative.md`）。

### v0.9.2: 文脈理解のある動的相槌生成・自発会話高度化・正式パッケージ化（完了、盲検 Gate 2.5 ゼロ回帰）
- **正式バンドル**: `v091/work/probe_bundles/v092_duplex_12b`（重み SHA256 は Phase 2b 採択バンドルと完全一致、`/health`・FastAPI メタデータを `0.9.2` へ更新）。
- **モデル主導・自主性重視の動的相槌**: `min_speech_ticks=1`・`cooldown_ticks=1`・`ema_alpha=1.0` で機械的タイマー縛りを撤廃し、素の GRU 確信度 `threshold=0.90` ＋ 立ち上がりエッジ `release_threshold=0.40` のみで動作（盲検 `eval_v2` で無音/雑音/発声中/短文誤発火すべて **`0.0%`**、`listen_long20s` `76.0%`・`3.42 回/分`）。固定セリフへの静的フォールバック・文字数上限・例示テンプレを全面撤廃し、`DuplexSession.generate_live_backchannel()` でライブ音声スパン KV からビット完全一致（`0/663 ticks` 不一致・`max_abs_logit_diff = 0.0`）ロールバック生成する。`/talk` UI へ最小 `.nod` 表示と中断可能 TTS 再生、および `v091/scripts/start_talk_v092.ps1` を配線した。
- **自発会話の高度化**: targeted-negative 判定プロンプト（AUC `0.881→0.926`、実音声負例誤発火 `0/8`）、文脈回収型の自発生成指示（メタ漏れ `0%`）、`max_consecutive_initiatives`（サービング既定 `1`）を追加。
- **検証**: 無改変 `eval_candidate.py` 盲検 `eval_v2` (872 件) + `ambient_5min.wav` で **Gate 2.5 6/6 ALL PASS（全件差分 `+0.000000`）**、ローカル RTX 5070 Ti 閉ループ実音声 MP3 再生検証完了、`pytest v091/tests -q` で **`121 passed`**（詳細: `logs/08-v092-dynamic-backchannel-and-proactive.md`）。

### Phase 3 以降（次段階）
- 実機 `/talk` での `v092_duplex_12b` 試運転（文脈理解相槌＋継続発話＋自発会話＋TTS の体感確認）、配信先 `Tofu` リポジトリへの統合、必要に応じて `PLAYING` 専用 120ms tick 化や `ListeningGuard` 段階撤廃の検討。
