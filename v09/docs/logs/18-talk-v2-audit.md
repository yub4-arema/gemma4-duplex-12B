# /talk・逐次送出・無音ガードの監査（2026-12-15）

## 結論

- `pytest v09/tests -v`: **438 passed / 0 failed / 4 skipped / 5 xfailed**。元の 60 failed は参照モデルの更新で解消した。
- 欠陥を 5 件見つけ、strict xfail で固定した。既定設定（`option_c_v3` は `onset_confirm_ticks=1`）で通常の会話に出るものはない。
- ロック漏れと XSS は見つからなかった。`talk_ui.html` は `textContent` だけを使う。
- コミット: `99d8574`（参照モデル）、`e92b1ec`（回帰テスト）。push していない。`v09/src/` と `start_talk.ps1` は変更していない。

## 欠陥（`v09/tests/test_talk_v2_regressions.py` の xfail）

| # | 重さ | 条件 | 内容 | テスト |
| --- | --- | --- | --- | --- |
| 1 | 中 | `onset >= 2` | 再生終了をまたぐ発話が消える。再生中の有音 1 ティック＋再開後の有音 1 ティックで session は発話確定になるが、`598a87c` の `guard.reset()` が `voiced_ticks` を消すため `heard` が立たず、`ae2e297` の抑止がラッチを下ろす。`voiced_ticks` を残すと通ることを確認した。 | `test_speech_straddling_the_end_of_playback_is_not_lost` |
| 2 | 低〜中 | `onset >= 2` | 終わった相槌の後に 1 ティックの物音があると、相槌がラッチされる。`_playing_speech_confirmed` が再生中ずっと残るため。承認済みの式 `confirmed and play_run > 0` のとおりの実装なので、直すなら式の見直しが要る（確定を「いま継続中のラン」で判定する）。 | `test_blip_after_an_ended_backchannel_does_not_latch` |
| 3 | 低 | 4096 番目の logit の同値が nucleus 内 | `argpartition` が同値のどれを残すかは任意で、全語彙ソートと違うトークンを選ぶ。 | `test_candidate_sampling_with_ties_at_the_cut` |
| 4 | 低 | `top_p = 1.0`、尖った分布 | 候補の和が全体の和を 1 ulp 上回り、候補側の経路に入る。分布は同じでも同じ乱数で違うトークンになる。 | `test_candidate_sampling_with_top_p_one_in_a_peaked_distribution` |
| 5 | 低 | `top_p = 0.0` | 全語彙側は打ち切りなし、候補側は 4096 件内に限られる。 | `test_candidate_sampling_with_top_p_zero` |

既定の `top_p = 0.9`、実数の logits では、3〜5 を除く比較はすべて一致した。`d416523` の「同じ乱数なら選ぶトークンは変わらない」は、上の 3 条件では成り立たない。

## コミット別の判定

| コミット | 判定 |
| --- | --- |
| `308ac76` 再生中の無音ガード | 問題なし |
| `3f383b0` 生成中の無音は確認を省く | 問題なし |
| `6f75bbe` 逐次送出 | 問題なし。`SentenceCutter` は `sentences.ts` の移植とランダム分割 2000 件で一致 |
| `d416523` 上位 4096 候補 | 欠陥 3〜5 |
| `ae2e297` LISTEN→IDLE | 単独では問題なし。欠陥 1 に関与 |
| `02518af` 相槌を持ち越さない | 欠陥 2 |
| `598a87c` ガードのリセット | 欠陥 1 |
| `0cab02a` / `945d8bd` /talk | 問題なし（下の注意点を参照） |

## テストの追加と確認

- 追加した内容: 相槌持ち越し、無音前の LISTEN 抑止、`SentenceCutter`、逐次送出と生成中割り込み、無音ガード 2 種、サンプリング比較、`/talk`・`/v1/talk/default-prompt`・`/v1/tts`（ローカルの代役 TTS サーバー）。
- 検出力: `308ac76`・`3f383b0`・`ae2e297`・`02518af`・`598a87c` と `amend_interrupted_reply` 呼び出しを `src` のコピー上で 1 つずつ無効化し、6 件とも新テストが失敗することを確認した。
- 参照モデル: 変えたのはラッチ条件だけで、他の不変条件は緩めていない。

## 欠陥にしなかった注意点

- 相槌と判定した発話の**音声**は、今も聞き取りスパンへ再投入される（ラッチしないだけ）。「持ち越さない」が音声も含む意味なら実装と参照モデルの両方の変更が要る。
- 再生終了の直前 240ms が無音だと、返事に重ねて言い終えた発話も「終わった相槌」扱いになる（承認済み仕様どおり）。
- 生成中割り込みの後、クライアントの `playback.stopped` より先に次の返答が始まると、聞こえた部分は履歴に入らない（`ai_text` は空のまま）。
- `/v1/tts` は `[calm, dry]` のような声タグだけの文字列を TTS へ送る。実 TTS が 400 を返すかは未確認（CPU のみのため）。
- `/v1/tts` の `text` に長さ上限がない。`/v1/duplex` は Origin を確認しない（今回より前から）。既定の bind は 127.0.0.1。
- 非有限の logit があると `session.py:179` で RuntimeWarning が出る（選ぶトークンは一致）。

## ドキュメントとの食い違い（コードに従った）

1. `v09/docs/01` §3-3 は「`server.py` は生成完了後に clause を送出する」とあるが、CLI 起動では逐次送出（`reply.start` / `reply.delta`）。
2. §3「PCM キャリーオーバー」は「発話が確定していた場合に引き継ぐ」とあるが、実装は非 IDLE が 1 ティックでもあれば音声を引き継ぎ、ラッチは YIELD か継続中の確定発話だけ。
3. §3 に `pre_speech_silence`・`playing_silence_guard`・`in_gen_silence_skip` の記載がない。
4. `/talk`・`/v1/talk/default-prompt`・`/v1/tts` と、生成中割り込みの `yield.playback_id` は `v09/docs/` のプロトコル記載にない（`server.py` の docstring にはある）。

## 保管

このレポートは `.gitignore` の `v09/work/` に入るため、コミットしていない。この worktree を消すと失われる。
