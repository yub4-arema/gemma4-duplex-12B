# v09 ランタイム修正の監査レポート（Claude）

## 結論

- Maker の 4 コミットのうち、**直すべき欠陥は 1 件（S7 が未修正）**。修正パッチは `v09/work/claude_s7_session.patch`。
- 現在のブランチは 28 failed / 171 passed / 3 skipped / 0 xfailed。失敗はすべて S7。
- パッチを当てたコピーでは **199 passed / 3 skipped / 0 failed / 0 xfailed**。
- ワークツリーの `src/` は編集していない。実モデル・GPU は未実行。push なし。

## 対応の判断（コーディネーター不在）

質問 `msg_f38d1f862547` に回答が無く、判断は監査側に任された。**`src/` は編集せず、欠陥の報告で締める。** 「`src/` を編集しない。欠陥を見つけたら止めて報告する」という指示は解除されていないため。

残る作業（Maker またはユーザー）:

1. `yub4-arema/claude-fix-runtime` で `git apply C:/Users/tsuch/orca/workspaces/tofu-llm/claude-audit-tests/v09/work/claude_s7_session.patch` を実行してコミットする。
2. 監査ブランチへマージし、`pytest v09/tests` が 0 failed であることを確認する。
3. `docs/01` に S7 の規則を追記する。

パッチは git 管理外（`v09/work/`）にあるため、このワークツリーを消す前に適用すること。

## S7 の欠陥

`session.py:871` の `heard_speech` は、直後の無音が `post_speech_idle_fallback_ticks`（10 tick）未満なら単発も発話扱いにする。`onset=2` で実測した結果は次のとおり。

| 再生中の入力 | 停止後の挙動 |
| --- | --- |
| 単発 + IDLE 0〜9 tick | 約 2.4 秒後に AI が勝手に返答する |
| 単発 + IDLE 10 tick 以上 | 返答しない |

以前の S7 テストは IDLE が fallback と同数の場合しか見ておらず、この経路を通していなかった（監査側の漏れ）。

決定した規則（聴取中と同じ）:

1. onset に満たない連続は、最初の IDLE で失効する。
2. 再生終了時に続いている連続は、それだけでは発話にしない。`_listen_onset_streak` へ持ち越し、次の 1 tick で確定できるようにする。

パッチは `transition_playing_to_listening` を直し、不要になる `_playing_idle_run` と `_LiveState.idle_run` を削除する。`git apply v09/work/claude_s7_session.patch` で適用できる。

影響範囲: サーバー CLI の既定は `speech_onset_confirm_ticks=1` なので、**今の既定設定では発生しない**。Gate 2 で調整した `onset=2` を使うと発生する。

## その他の Maker 修正の監査

S1〜S6、S8、V1〜V3、§5.3、ASR 音声の分離は、下記のテストで確認した。`8f552e0` は挙動を変えていない。`d6704b5` の非公開属性の除去も確認した。

欠陥とはしないが、知っておくとよい点:

- 生成中に制御メッセージ（JSON）が届くと、それ以降の音声はその生成の P0-3 に渡らない。
- `session.history` をその場で書き換えると、次の `start()` まで音声の有無を検査しない（本番の経路は代入なので該当しない）。
- サーバー CLI に、Gate 2 の調整値を渡す手段が無い（以前から）。
- `build_eval_review_pack.py:245` は `engine.close_audio_span` を直接呼び、セッションの KV ミラーを飛ばす。採点も 1 tick 方式のまま（どちらも以前から）。
- 再生中の相槌が onset を満たすと、再生終了後に無音でも fallback 返答する。`docs/01` のキャリーオーバーの記述どおりだが、意図した挙動か確認したい。

## 今回追加したコミット

| コミット | 内容 |
| --- | --- |
| `4ec56c7` | xfail 14 件を回帰テスト化。参照モデルに S7 の規則、テキストターン、重複停止、YIELD 後の音声を追加 |
| `d2b995f` | サーバー経路のテスト 7 件（うち 6 件は修正前の `src/` で失敗することを確認） |
| `389012d` | 評価の `_probe_playing_without_history` を `start(playing=True)` に置換 |
| `c9785b8` | 再生中クリップの採点にも onset 確認を適用（Gate 2.5 の合否は変わらない） |

実データ確認: eval 828 件と val 466 件を fake エンジンで通し、KV 違反と PAD 平文デコードは 0。

## ドキュメントとコードの食い違い

いずれも `docs/01-architecture-and-protocol.md` とコードの差。

1. P0-4 は「`ACT_LISTEN` 1 回以上」で発話扱い。コードは `speech_onset_confirm_ticks` 回の連続を要求し、再生中にも適用する（既定 1 では一致）。
2. P0-3 は第 1 文節を TTS へ送った後にプローブする。サーバーは生成完了まで clause を送らない。
3. P0-3 のプローブ位置は「文節境界ごと」。コードは文節境界に加えて 8 トークンごとにも行う。
4. キャリーオーバーは `speech_seen_in_playing_span` なら onset「以降」を再投入する。コードは onset の 480ms 前から再投入し、発話扱いするかは別の条件で決める。
5. `yield_confirm_ticks` などのヒステリシスは記載が無い。
