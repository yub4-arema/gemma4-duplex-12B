# Phase 2c: 中断後の継続発話 (continuation) と沈黙時の自発会話 (initiative)

## 結論
- 「話し途中で切られた／引きを残して止まったら続きを話す (`continuation`)」「会話後の沈黙で相手が待っていそうなら軽く声をかけ、考え中・作業中なら黙る (`initiative`)」は音響ではなく談話・意味判断であるため、既存の 240ms 音響プローブ（Gate 2.5）には **1 bit も手を加えず**、常駐する素の **Gemma 4 12B IT による独立 1-token ログ確率判定 (`YES` vs `NO`)**＋通常会話 KV 上での生成として実装した。
- ファインチューニング・LoRA・機械テンプレデータ作成を一切行わないため、**ベース Gemma 4 12B へのダメージ 0、Gate 2.5 への干渉 0** を構造的に保証できる。

## ゼロショット 1-token 判定ベンチマーク（`gpu02`・素の Gemma 4 12B IT QAT GGUF）

`v091/data/salvaged/continuation.jsonl` (60 件) と `initiative.jsonl` (60 件) で、**独立判定器（専用システムプロンプト）** vs **会話 KV 末尾追記（トウフの会話ペルソナ配下）** を A/B 比較した。

| 方式 | `continuation` AUC (`cut_end` のみ) | `continuation` 誤発火 (`FP`, `thr=0.05`) | `initiative` (`last_role=model` 30件) AUC | `initiative` 誤発火 (`FP`, `thr=0.05`) | 判定遅延 (中央値) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **独立判定器（採用）** | **`1.0000` (`1.0000`)** | **`0 / 30 (0.0%)`** (`TPR 90.0%`) | **`0.9911`** | **`0 / 15 (0.0%)`** (`TPR 73.3%`, `thr=0.03` で `93.3%`) | `99–109 ms` |
| 会話 KV 末尾追記 | `0.9667` (`0.9167`) | `0 / 30` (`TPR 70%` 帯) | `0.8444` | `9–11 / 15` (過発火) | `95–116 ms` |

- **なぜ独立判定器が圧倒的に強いか**: 会話ペルソナ配下では「親切に返事する」事前分布に引っ張られ、「ユーザーが考え中だから黙る (`stay`)」での誤発火が急増した。独立した客観判定システムプロンプトで 1-token 判定し、YES 通過時のみ元の会話 KV 上で生成する二段構成で高精度と自然な発話の両立を確認した。
- **生成サンプル確認（素の Gemma 4 12B IT）**:
  - 途中中断「...江戸から京都まで早ければ三日ほどで」→「届いたんですよ。驚くようなスピードですよね。」（重複ゼロ）
  - 句点止めの引き「...実は驚きの計算が隠されています。」→「実は、わずか数センチの傾斜を数キロにわたって正確に維持するっていう、ものすごい精密な測量技術を使っていたんです。」
  - なぞなぞ後の沈黙 →「どうかな？ちょっと難しい？」

## ランタイム統合と安全不変条件
1. `v091/src/tofu_duplex/proactive.py`: `ProactiveConfig`・決定論的 `ProactiveController`・判定/生成プロンプトを隔離。
   - **空履歴 0 発火**: 起動直後や環境音放置 (`has_history=False`) では判定モデルを 1 回も呼ばない。
   - **1 沈黙 1 回・クールダウン**: 同じ沈黙中に連投せず、発話検知 (`speech_seen=True`) で即キャンセル。
   - **既存 `yield_followup` 非干渉**: 音声割り込み (`triggeredByYield=True`) でユーザー発話が引き継がれた場合は既存の `YIELD_FOLLOWUP_ALLOWED`（割り込み発話への応答）が優先され、途中停止・未完中断後の無音で `continuation` が作動する。
2. `v091/src/tofu_duplex/session.py`: `recent_dialogue_turns`（ASR 無効環境でも `ai_text` を保持）・`score_binary_judge`（KV / ライブ音声スパン / FSM ラッチ完全復元）・`generate_proactive_reply`・`reopen_listening`（`[skip]`・空応答時に履歴を汚さず LISTENING 復帰）を公開 API として追加。既存 `step_audio` は無改変。
3. `v091/src/tofu_duplex/server.py` + `v091/tests/test_proactive_phase2c.py`: `/v1/duplex`・`/health`・CLI フラグ (`--continuation`, `--initiative` 等) を統合し、全 40 テスト（AST 防火壁含む）PASS を確認。
