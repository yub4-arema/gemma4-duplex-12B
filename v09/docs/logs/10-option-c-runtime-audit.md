# Option C 監査報告（049d037..01b6133）

**結論**: 監査で出した欠陥は `11cd97b`（バンドルのロード時検証）と `deef44e`（非有限スコアのフェイルセーフ）で解消した。`eval_gates.py` は `--probe-dir` に対応したが、**実モデルでは一度も実行していない**。Option C の Gate 判定は未取得。

`pytest v09/tests`: 358 passed / 4 skipped / 0 xfailed（監査開始前は 199 passed / 3 skipped）。

## 修正の監査（`11cd97b`、`deef44e`）

- 変更は `probe.py` と `session.py` だけで、不変条件の緩和はない。
- strict xfail 6 ケースは通常の回帰テストに戻した。分岐ごとのテストを 4 件追加した（発話後、再生中、生成中プローブ、制御トークン経路）。生成中プローブの 1 件は修正前でも通る（旧コードは `ACT_LISTEN` を選び、割り込まなかった）。残りは修正前のコードで失敗する。
- 実バンドル `A_audio_primary` は新しい検証を通る。PyTorch との差は最大 1.4e-6 のまま。
- 残る挙動: 発話後に非有限が続くと `ACT_LISTEN` のままになり、無音フォールバックでの応答も出ない（黙る側に倒れる）。非有限の間は KV が伸び続ける。
- 軽微: TCN の dilation 数はグループ先頭のメンバーで検査する。後続メンバーの余分な畳み込みは無視される（現行の export では起きない）。

## 確認できたこと（`test_option_c_runtime.py`）

- KV に制御トークンもリテラル `AUDIO_PAD` も入らない（FSM の全到達状態、ランダム歩行、サーバー経由）。
- プローブ状態は `start()`、idle 破棄、再生開始、再生終了、text turn で作り直され、前のスパンを持ち越さない。
- P0-3 の生成中プローブは、KV 位置を元に戻す。実クラス `Gemma4AudioEngine` を偽 DLL で動かし、応答の logits 取得時に embeddings が無効であることも確認した。
- NumPy の MLP / GRU / TCN / アンサンブル / 3 特徴モード / 4 正規化が、層定義から書いた参照実装と一致。PyTorch との比較は Irodori venv（CPU）で別途実行し、最大差 1.4e-6。
- 状態別バイアスと EMA は両モードで同じ規則。`probe=None` の既定値は従来どおり。

## `eval_gates.py --probe-dir`

```
python v09/scripts/eval_gates.py --mode gate0|gate1|gate2 --probe-dir <bundle> --model <stock.gguf> --mmproj <mmproj> [--ambient-wav <5分の実録音>] --out <report.json>
```

- Gate 0: bijection 検査を省き、バンドル読込、NumPy 計算時間、因果一致（4-bit は cosine 0.998）、通常ティックと idle 破棄ティックの両方の中央値 45ms 未満、禁止マスクを判定する。
- Gate 1: 素の 12B で CER（既定の基準 0.2292 + 1.5pt）と Tofulive の漏れを判定する。`listen` クリップの誤発火で出た応答も数える。
- Gate 2/2.5: 公開 API の `DuplexSession` で再生する。較正はバンドルの凍結値だけを使い、6 閾値は変えていない。対象クリップが 0 件の指標や、300 秒未満の ambient は不合格。
- `--probe-dir` なしの gate1 と gate2 再生は、偽エンジンで変更前と出力・デコード列が一致した。

## 判定を読むときの注意

- `--ambient-wav` が無い場合、ambient は eval の idle クリップの PCM を連結して繰り返したもの（`ambient_unique_s` が実質の長さ）。実録音の 5 分ではない。
- eval のブラインド評価は一度使われている。同じ eval を見て直した後の再実行はブラインドではない。
- 実装ログ(09)の Gate 2.5 は FAIL（mid_speech 0.186、yield_recall 0.825）。この値は再検証していない。同ログの idle 破棄ティック中央値 42ms は 45ms に対する余裕が小さい。
- `create_app` に `session_cfg` と `probe` を両方渡すと、バンドルの較正は適用されない（`server.main` は正しく合成する）。
- `--listening-bias` / `--playing-bias` は、その状態のバンドル bias 全体を置き換える。
- 制御トークン経路の gate2 は ambient と mid_speech が対象 0 件でも合格し、gate1 は `--baseline-json` なしで CER が合格する。互換のため変えていない。

## ドキュメントとコードの食い違い

1. `docs/01` §2.1 はプローブ入力に再生状態フラグを含むとするが、実装は音声の隠れ状態だけで、状態はヘッドの選択に使う。
2. `docs/01` §3.1 は RMS / CPU VAD 前段ゲートを「v09.1 正式採用」とするが、`v09/src` に無い（`docs/plan.md` の併用前提も同じ）。
3. `docs/03` §3 は 4-bit の因果 cosine を 0.998 以上とするが、制御トークン経路の Gate 0 は 0.999 固定（Option C 経路は文書どおり）。
4. `docs/plan.md` のプローブ 13.66ms は実験値で、実装ログの本番経路は 14–15ms（idle 破棄時 42ms）。
5. `docs/plan.md` のテスト件数（200 passed / 2 skipped / 0 xfailed）は現状と違う。
6. `docs/01` は Option C を「検証完了後に確定」のままで、CLI フラグとバンドル形式の記載が無い。
