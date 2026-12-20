# Phase 2a: PLAYING / YIELD 遅延短縮の検証と物理下限の確認

## 結論
- 3 ラウンド・計 10 候補の PLAYING ヘッド再学習（onset 1 tick マスク・小音量拡張・35 種多様プロンプト・損失正規化修正）を `gpu02` で検証し、最終 3 候補を盲検 `eval_v2` (872 件) + `ambient_5min.wav` で評価した。
- 最終候補 `v091_p2a3_c2_q000_ib125_ybn110_a090` は Gate 2.5 全 6 項目を PASS (`EVAL_RC=0`) し、実マイク `yield_ref` (6 件) も `4/6 (1,800ms) -> 5/6 (1,200ms)` へ改善したが、盲検 `eval_v2` の `yield_recall` が `90.57% -> 86.16%`（`-4.40pt`, 95% CI `[-6.94, -1.90]`, `verdict=regressed`）と有意に回帰し、共通検出 137 件での遅延差も `faster=2 / same=128 / slower=7`（中央値同率 `565.6ms`）だった。
- 以上より、**Phase 2a の全候補は不採用とし、Phase 1.7 (`v091_p17_v5d`：LISTENING 刷新＋PLAYING は `option_c_v4` 継承) を v0.9.1 ベースラインとして防衛・維持**する。

## 実施した 3 ラウンドの推移

| ラウンド / 候補 | 主な変更点 | `eval_v2` `yield_recall` | `yield_latency_ms` | `bc_pass` | `ambient` | Gate 2.5 | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Champion / Phase 1.7 (`v091_p17_v5d`) | LISTENING 刷新＋PLAYING 継承 (`ib=1.5, yb=-1.25, a=1.0`) | `90.57%` (144/159) | `569.6 ms` | `91.18%` | `0 / 300s` | ALL PASS | **防衛・維持** |
| Phase 2a.1 (`v4_ign240 @ ib=0.0, yb=-1.80, a=0.85`) | onset 240ms ignore + 小音量拡張 + 乗算重み（バグ: 7.0x 暴走） | `78.62%` (125/159) | `541.8 ms` | `94.85%` | `0 / 300s` | FAIL (`yield_rec`) | 不採用 |
| Phase 2a.2 (`w3_ign160 @ ib=1.25, yb=-1.40, a=0.90`) | 代入重み修正 + `idle_acc` 制約 + `hard_bc=2.5` | `84.91%` (135/159) | `536.4 ms` | `91.91%` | `0 / 300s` | FAIL (`yield_rec` 1件差) | 不採用 |
| Phase 2a.3 (`c2_q000 @ ib=1.25, yb=-1.10, a=0.90`) | `(ce*w).sum()/w.sum()` 整合 + `dt<=720ms` + `quiet=0.0` | `86.16%` (137/159) | `565.6 ms` | `89.71%` | `0 / 300s` | ALL PASS | 不採用 (`yield_rec` 有意回帰) |

※ Phase 2a.1 / 2a.2 で見かけ上 `yield_latency_ms` が `536–542ms` へ短縮した主因は、遅く反応していた短尺 `yield_barge` (`<= 600ms`, Champion 遅延中央値 `627.2ms`) を見逃したことによる生存者バイアスであり、共通検出ペア比較（Phase 2a.2: `faster=11 / same=113 / slower=11`, 平均 `-5.3ms`）ではほぼ同速だった。

## 得られた科学的知見
1. **240ms tick 単一ヘッドの物理下限**: 日本語相槌 (`play_bc_short` / `play_bc_long`: 300–600ms) を誤停止しない制約 (`bc_pass >= 90%`) の下では、発話開始 3 tick 目 (~560ms) が情報量の下限となっており、onset ラベルマスク・重み調整・バイアス探索だけでは共通ペアの遅延を有意に縮められない。300ms 級を狙うには「120ms 高頻度 tick 化」または「停止語 (`yield_stop`) の分離」といったアーキテクチャ変更が必要。
2. **現行 PLAYING ヘッドの強さと実マイクギャップの分離**: `option_c_v4` の PLAYING ヘッドは `eval_v2` において既に 240ms tick パレート境界上にある。一方、実マイク `yield_ref` (`-35〜-41 dBFS`, 4/6 検出・中央値 1,800ms) の遅延要因は音声レベル差であり、プローブ学習で通常音量の短尺 recall を犠牲にするより、入力側ゲイン正規化 / AGC で解く方が妥当。
3. **再利用可能な PLAYING 検証基盤**: `v091/train/extract_playing.py`, `v091/train/train_playing_probe.py`, `v091/train/eval_playing_suite.py`, `v091/tests/test_playing_labels.py` (15/15 PASS) を整備した。
