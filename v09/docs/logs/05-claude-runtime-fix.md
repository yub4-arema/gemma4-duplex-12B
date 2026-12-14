# v09 ランタイム欠陥修正レポート（Maker）

## 結論

- 監査の strict xfail 14 件は、すべてアサーションを満たした。
- S7 は `3d7ba9a` で確定仕様に合わせた。監査ブランチ `c9785b8` のテストに重ねると 199 passed / 3 skipped / 0 failed。
- CPU のみで確認した。実モデル・GPU では実行していない。push はしていない。

ブランチ `yub4-arema/claude-fix-runtime`（`yub4-arema/claude-audit-tests` から分岐）。

| コミット | 内容 |
| --- | --- |
| `8f552e0` | refactor(session): プローブ後のスパン再開を関数化 |
| `a59b8aa` | fix(session): S1〜S8、音声キャッシュのキー、`start(playing=True)` |
| `e817ab1` | fix(server): V1〜V3、§5.3、ASR 音声の分離 |
| `d6704b5` | fix(eval): レビューパックの非公開属性の迂回を除去 |
| `3d7ba9a` | fix(session): S7 の確定仕様 |

変更は `session.py`、`server.py`、`build_eval_review_pack.py` の 3 ファイルだけ。

## 検証

下の表は `d6704b5` の時点。`3d7ba9a` を監査の更新前テストで走らせると、古い参照モデルのため 23 件（モデル検査 18、ランダムウォーク 5）が失敗する。

| 実行 | 結果 |
| --- | --- |
| `pytest v09/tests -v` | 14 failed / 165 passed / 3 skipped。failed は 14 件とも strict XPASS |
| `pytest v09/tests -v --runxfail` | 179 passed / 3 skipped / 0 failed |

skip は torch 未導入 2 件と `val.jsonl` 不在 1 件。

XPASS の内訳: S1、S2、S3、S4、S5×2、S6×2、S7×2、S8、V1、V2、V3。
xfail マーカーの除去は監査側の作業。

## 残っている点

1. **S7: 監査側が仕様を確定し、`3d7ba9a` で対応した。**
   未確定の単発は最初の IDLE で失効する。停止時に継続中の連続は `_listen_onset_streak` に引き継ぐ。
2. **S3: `session.history` をその場で書き換えた場合**（`append` やスライス代入）は、次の `start()` まで検査されない。
   `test_eval_and_merge.py` の否定対照がこの経路の PAD デコードに依存している。
   フレームの無い音声ターンは空の user ターンになり、AI の応答は残る。
3. **clause は今も生成完了後にまとめて送る。**
   このため生成中の割り込みではクライアントに何も届かず、`spokenPrefix` は空で確定する。
   逐次配信を入れる場合は、`playback.stopped` の `spokenPrefix` で履歴を後から直す処理が要る。
4. **Tofu 側に影響する挙動**
   - 生成中の割り込みでは `clause` を送らず、`yield`（`in_gen_barge_in`）だけを送る。
   - その後の `playback.stopped` は何も変えず、`carryover_tokens: 0` を返す。
   - 再生中の `yield` は 1 回の再生につき 1 回だけ送る。`playback.stopped` が来なければ再生状態のまま音声を受け続ける。
5. **テキストターン後はライブ音声を KV に積み直す。** 音声の再エンコードが起きる。実機の遅延は未計測。
6. **新しいサーバー経路のテストはリポジトリに無い。** 生成中の割り込み、区切りに合わない PCM、生成中の切断は、使い捨てスクリプトで確認した。監査側で追加するとよい。
7. `eval_gates.py` の `_probe_playing_without_history` は、`start(playing=True)` に置き換えられる（監査側の担当）。
8. レビューパックの音声履歴は、ランタイムと同じ並び（`ACT_SPEAK` あり）になった。

## ドキュメントとコードの食い違い

- `docs/01` P0-4 は「`ACT_LISTEN` 1 回以上で `speech_seen_in_span`」。コードは `speech_onset_confirm_ticks` 回の連続を要求し、今回から再生中にも適用する。
- `docs/01` P0-3 は「第 1 文節を TTS へ送出した後」にプローブする。サーバーは生成完了まで clause を送らない。
- `docs/01` のキャリーオーバーは「`speech_seen_in_playing_span` なら再投入」。コードは onset が確定した場合だけ発話扱いにする。
- `docs/01` には `yield_confirm_ticks` などのヒステリシスの記載が無い。
