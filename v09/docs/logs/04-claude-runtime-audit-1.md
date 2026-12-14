# v09 テスト・監査レポート（Claude）

## 結論

- `6f177c8` はサーバーの通常経路（§5.1 / §5.2）では直っている。ただし履歴トリム時の**音声取り違え（BUG-S1）**など、下記の欠陥が残る。
- 現行の `duplex_v1` と `build_duplex_dataset.py` は反テンプレ監査で **FAIL**。このままでは学習に進めない。
- テストは CPU のみで **165 passed / 3 skipped / 14 xfailed / 0 failed**。実モデル・GPU では何も実行していない。
- skip 3 件: torch 未導入 2 件、ワークツリーに `val.jsonl` が無い 1 件。
- xfail 14 件はすべて `strict` で、下記の欠陥の再現テスト。直すと XPASS で落ちるので、その時点でマーカーを外す。

ブランチ `yub4-arema/claude-audit-tests`（push なし）。`v09` の `671fcc8` まで fast-forward した上に 7 コミット。

```
74d1be1 feat(audit)   反テンプレ Hard Blocker
7d2c33e test(fsm)     厳密KVの有界モデル検査と欠陥の固定
952dd15 test(engine)  llama.cpp 未導入ノードで skip
5303e83 refactor(eval) FSM 遷移規則の切り出し
323b538 fix(eval)     確定した結果で採点
e1524a3 fix(eval)     公開 API だけでリプレイ + AST 検査
6d9a0a2 feat(eval)    複数ターン音声履歴を Gate 2 の条件に追加
```

## 残っている欠陥（`6f177c8` / session.py / server.py）

| ID | 内容 | 場所 |
| --- | --- | --- |
| S1 | 履歴トリム後、KV の一致判定がフレーム番号しか見ないため、捨てたターンの音声が次のターンの音声として残る | `session.py:316`, `:351` |
| S2 | 聴取スパンを開いたまま `enter_playing` を呼ぶと RuntimeError | `session.py:668` |
| S3 | フレーム未保持の音声履歴（`session.start` の history、`/v1/judge` の上書き）が PAD の平文になる（§5.1 の残り） | `session.py:357`, `server.py:143` |
| S4 | テキストターン（`/v1/judge`）後、聴取スパンが閉じたままになる | `session.py:794` |
| S5 | LISTENING 中の `playback.stopped`（サーバーが自分で遷移した後にクライアントが送る分を含む）で、引き継いだ発話が消える | `session.py:729` |
| S6 | 生成中プローブが `yield_confirm_ticks` を無視し、1 tick で中断する | `session.py:519` |
| S7 | 再生中の LISTEN / 未確定 YIELD が 1 tick あるだけで発話扱いになり、後で fallback SPEAK する | `session.py:415`（`step_audio`）, `:729` |
| S8 | 生成中プローブ後、`audio_span_tokens` が 0 のまま（現状は実害なし） | `session.py:519` |
| V1 | YIELD 確定後、`playback.stopped` より先に PCM が届くと WebSocket が落ちる | `server.py:295` 周辺 |
| V2 | 非同期 ASR の結果が別のターンに入る（常に最新の音声ターンを置換） | `server.py:214`, `session.py:713` |
| V3 | `in_gen_pcm_queue` に何も追加されず、P0-3 がサーバーでは動かない | `server.py:193`, `:230` |

テストを書いていない指摘:

- §5.3 は未修正（`server.py:338` が生成全文を `spoken_prefix` にする）。
- ASR に渡す `utterance_pcm` に、再生中の音声も混ざる。
- `id()` をキーにした音声キャッシュは、履歴差し替え後に衝突し得る（未再現）。

`38f5c6e`（埋め込みヘルパ）は実モデル未実行のため、次の 2 点は未確認。

- `decode_tokens` は `compute_last_logits` のときだけ出力を要求するので、それ以外では埋め込みが取れない可能性がある。
- モデルの `n_embd_out` が `n_embd` と違うと、読み出し長が合わない。

## 反テンプレ監査の結果（`duplex_v1` 6,712 件、応答 1,946 件）

| 検査 | 判定 | 実測 |
| --- | :---: | --- |
| T1 完全一致 | FAIL | ユニーク率 0.672、最大 60 回 |
| T2 ダミー文 | FAIL | 60 件（`なるほど、そうなんですね。`） |
| T3 文の使い回し | FAIL | 232 文 |
| T4 骨格テンプレ | FAIL | 113 骨格 |
| T5 近似重複 | PASS | 0.42%（基準 0.5%） |
| T6 頭尾の定型 | FAIL | 末尾 6.1%、先頭 3.8% |
| T10 long20s | FAIL | 193 / 193 |
| T11 ビルダー静的検査 | FAIL | `build_duplex_dataset.py` の 238, 664, 677, 686, 694, 999, 1045, 1065, 1207, 1420, 1438 行（計 14 件） |

従来の 7 ブロッカー（WAV・分離・KS・音響 AUC・長さ AUC・Cramér's V・トークン長）はすべて PASS。

実行: `python v09/scripts/audit_dataset.py --text-only --data-dir <duplex_v1>`

次のビルダーで必要なこと:

- `*_long20s` の行には `script_id` を書く。無いと単一台本を確認できないため FAIL にする。
- 独話の `full_text` で、日本語の間に空白を入れない（連結の痕跡として FAIL）。

監査の限界:

- T4 は形態素解析なし（引用・数字・カタカナ・入力との共有部分だけを伏せる）。
- T11 は、JSON などから読み込んだ定型文は追えない（T1・T3・T4・T6 が受ける）。
- 意味整合（レビューの T7・T8）、出所の必須化（T9）、分布検査（T12）、tick ラベル監査は未実装。

## `eval_gates.py` の変更で、実験側に影響する点

- 音声履歴はランタイムと同じ積み方になり、model ターンに `ACT_SPEAK` の思考チャンネルが入る。学習データの history には `ai_action_id` が無いため、**学習時とランタイムの履歴レイアウトが違う**。Gate 0 の完全一致の想定と合わせて、どちらに揃えるか決める必要がある。
- Gate 1、`_collect_val_decision_logits`、`build_eval_review_pack.py` は旧レイアウトのまま。
- 履歴の無い PLAYING（eval 32 件）は公開 API で到達できないため、エンジンを直接使う（`replay_path: engine`）。`start(playing=True)` 相当があれば不要になる。
- `build_eval_review_pack.py` 233〜240 行に、同じ非公開属性の迂回が残っている（担当外のため未修正）。
- Gate 2.5 の閾値は変えていない。クラス別 F1 と格子探索の目的関数は、採点変更の影響を受ける。
- `gate2_pass` に複数ターン検査を AND した（条件は厳しくなるだけ）。

実データ確認: eval の 828 音声レコードと val の 466 音声レコードを fake エンジンで通し、KV 違反と PAD 平文デコードは 0。

## ドキュメントとコードの食い違い

1. `docs/01` §3 P0-4 は「`ACT_LISTEN` 1 回以上で `speech_seen_in_span`」。コードは `speech_onset_confirm_ticks` 回の連続を要求する。
2. onset の確認は LISTENING だけで、PLAYING には無い（S7）。
3. `docs/02` §2 は tofu.md を「生成テンプレート」に使うとしており、`AGENTS.md` の機械テンプレ禁止と合わない。
4. `docs/01` の想定と違い、ランタイムの音声履歴には `ACT_SPEAK` が入り、学習データには入らない。
5. 複数ターン検査は `docs/03` の Gate 2 に記載が無い。
