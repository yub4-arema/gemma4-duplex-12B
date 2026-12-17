# 04. 頷き（nod）の仕様

利用者が話している間に、AI が聞いていることを動きで示す。声は出さない。いつ頷くかは、Gemma の内部状態を読む「頷きヘッド」だけが決める。経過時間・音量・無音・乱数・言葉の一覧は使わない。

## 1. バンドル（`probe.py`）
- `probe_config.json` の `heads` に `nod` が**あってもなくてもよい**。ないときは、いまと完全に同じ動きをする。
- `heads.nod`: `classes` は `["NOD"]`、`members` は `listening` と同じ書式。重みは `probe_weights.npz` の `nod.<i>.*`。最終層の出力は 1 つ。
- `nod_threshold`（数値）は `heads.nod` があるとき必須。欠けている、有限でない、`classes` が違う、最終層の出力が 1 つでない場合は、読み込み時に `ValueError`。`heads.nod` がないのに `nod_threshold` だけがある場合も `ValueError`。
- `OptionCProbe.nod_threshold: float | None`。ヘッドがなければ `None`。
- `OptionCProbe.step_nod(emb_frames) -> float | None`: 1 tick 分の隠れ状態を受け取り、全メンバーの出力（softmax をかけない値）の平均を返す。ヘッドがなければ `None`。入力に NaN か Inf があれば `nan` を返し、ヘッドの内部状態を変えない。
- `reset_state("listening")` と `reset_state()` は、頷きヘッドの内部状態も戻す。`reset_state("playing")` は触らない。
- `step(...)` の戻り値は、頷きヘッドの有無で変わらない。
- `export_torch_probe_to_npz(..., nod_threshold=None)`: `members.pt` に `nod` があれば書き出す。`nod` と `nod_threshold` の片方だけなら `ValueError`。

## 2. セッション（`session.py`）
- `ProbeResult.nod: bool = False`。
- 聞き取り中の各 tick で、聞き取りヘッドに渡すのと同じ隠れ状態を、同じ区切りで `step_nod` に 1 回だけ渡す。再生中・生成中の割り込み判定では呼ばない。
- `nod` が真になるのは、次をすべて満たす tick だけ。
  1. 聞き取り中で、返す `decision` が `ACT_LISTEN`
  2. その tick の値が `nod_threshold` 以上
  3. 同じスパンの直前の tick の値が `nod_threshold` 未満か、直前の tick がない
- 3 は「超えた瞬間に 1 回」の意味で、値が高いままなら続けて頷かない。一度下回れば、すぐ次に超えたときも頷く。**最短間隔は設けない。**
- 2 の比較は `decision` に関係なく毎 tick 記録する。たとえば `ACT_IDLE` を返した tick で超え、次の tick も超えたままなら、次の tick では頷かない。
- 値が `nan` の tick は「下回った」と扱う。
- 1 の `decision` は、確認待ちや読み替えで `ACT_LISTEN` になったものも含む。
- 1 回の `step_audio` が複数の tick に分かれたときは、最後の tick だけを見て決める。3 の「直前の tick」は、その 1 つ前の tick を指す。
- 聞き取りヘッドの値が有限でなく、聞き取りの内部状態を戻す tick では、直前の値も「直前の tick がない」状態に戻し、`nod` は偽とする。
- スパンを開き直す処理（`ACT_IDLE` による破棄、新しいターン、再生への移行、復旧）では「直前の tick がない」状態に戻る。`_drop_idle_span` が残した音声を聞き直すときは、聞き直した最後の tick の値を直前の値とする。再生中に出た利用者の声を持ち越して聞き直すときも同じ。聞き直しそのものでは頷かない。
- `forget_oldest_span_audio` による作り直しでは頷かない。作り直しのあとの直前の値は、残した音声の最後の tick の値とする。
- 音声スパンの退避と復元（P0-3 など）では、直前の値も一緒に戻す。

## 3. 変えてはいけないもの
頷きヘッドがあるバンドルと、同じバンドルから `heads.nod` を除いたものに、同じ入力と seed を与える。次がすべての tick で一致すること。
- `decision`、`raw_decision`、`logits_summary`、`dropped_idle`、`audio_tokens_in_turn`
- エンジンへの呼び出しの列（KV の追記・巻き戻し・生成）、履歴、持ち越す音声
- サーバーが送る `nod` 以外のメッセージとその順番

頷きヘッドが `nan` を返し続けても、会話は止まらない。

## 4. サーバー（`server.py`）と画面（`talk_ui.html`）
- `ProbeResult.nod` が真のとき、その tick の `decision` の直後に `{"type": "nod"}` を 1 つ送る。返答・`yield`・TTS は始めない。
- 記録が有効なら、`events.jsonl` に種類 `nod` を 1 行書く。
- 画面は `nod` を受けて、短く頷く動きを 1 回見せる。文字やラベルは出さない。返答中に届いた分は無視する。
