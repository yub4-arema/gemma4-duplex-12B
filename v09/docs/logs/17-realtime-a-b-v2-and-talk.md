# 全二重(修正後)と現行 Tofu の録り直し比較(2026-12-15)

## 結論

- **相槌の後の余計な返答は出なくなった。** 相槌の場面が実行された 2 回とも 0 件。別の簡易クライアントでの実機確認でも 5 回中 0 件(session 側の修正だけのときは 3 回中 2 回出たので、サーバーのガードも直した)。
- **意味の整合は良くなっていない。** 主収録の A は的外れな返答が多い(表の「全会話ログ」を参照)。この収録では Tofu の配信エンジンが動作タグ・声タグ・通話の指示を足すため、実効のシステムプロンプトは 632 字ではなく 2063 字だった。短い人格の効果を測れた収録ではない。
- **TTFA 1 秒未満は未達。** 最初の話しかけと割り込み直後の質問は、今回もプローブが言い終わりを捉えず、2.4 秒の無音の保険で発話した(約 3.6〜3.8 秒)。
- **割り込みと発話待ちは悪い回だった。** 割り込みから停止まで 1.55 秒、相手の発話中に鳴った返答 2 件。
- **文末切れの原因(a):** 前回の TTS 生 WAV の時点で末尾が大音量のまま終わっており、収録・ミックスではなく speech.cpp の尺の予測が短いことが原因(同じ文を 60 回ずつ合成して、末尾切れは話速 1.2 で 38 件、1.0 で 16 件、1.0 + 末尾「、。」で 0 件)。
- **極短チャンクの原因:** Tofu の `sentences.ts` が声タグ(`[calm, dry]` など)の文字も「11 文字」に数えるため、「えっ、」だけで先に切れていた。

## 収録条件

- A は tofu-duplex + Tofu の `duplex-voice.ts` / `engine.ts`、B は現行の Tofu。台本とクリップは前回と同じ。
- 「修正後」「凝縮人格」の収録は、話速 1.0、TTS 入力の末尾に「、。」。A のみ、6 文字未満の文は次の文と結合(収録ドライバ側で実施。Tofu 本体は未変更)。前回分は話速 1.2。
- 各条件の主収録は 1 回の結果で、返答と判定は実行ごとに変わる。

## A の全 6 回

相槌の場面は「最初の返答が再生された回」だけ実行される。主収録(6 回目)は、相槌の場面が実行されるまで録り直して選んだ(返答の良し悪しでは選んでいない)。1 回目は短文の結合が効いていないドライバで録った。2〜5 回目は最初の発話にモデルが `[skip]` を返した。

| 回 | 最初の発話への返答 | 相槌の場面 | 相槌後の余計な返答 | 45 秒固着 |
| --- | --- | --- | --- | --- |
| 1 | done | 実行 | 0 件 | 0 |
| 2 | skipped | 未実行 | — | 0 |
| 3 | skipped | 未実行 | — | 0 |
| 4 | skipped | 未実行 | — | 0 |
| 5 | skipped | 未実行 | — | 0 |
| 6 | done | 実行 | 0 件 | 0 |

## 比較表

### 言い終わりから最初の音声まで(TTFA, ms)

| 場面 | 修正前 A / tofu.md | 修正後 A / 凝縮人格 | 現行 B / tofu.md | 現行 B / 凝縮人格 |
| --- | --- | --- | --- | --- |
| 短い話しかけ | 3648 | 3622 | 2360 | 2273 |
| 長めの発話 | 1311 | — | 2381 | 2463 |
| 割り込んだ質問 | 3342 | 3816 | 2383 | 2493 |
| 言い淀み 1.5 秒 | 1355 | 1632 | 2370 | 2372 |
| 言い淀み 2.5 秒 | 1385 | 1687 | 2343 | 2390 |

### 相槌・無音固着・割り込み・読み上げ

| 項目 | 修正前 A / tofu.md | 修正後 A / 凝縮人格 | 現行 B / tofu.md | 現行 B / 凝縮人格 |
| --- | --- | --- | --- | --- |
| 相槌の後の頼まれていない返答(音声あり) | 1 件 | 0 件 | 0 件 | 0 件 |
| 待ち合わせが 45 秒の上限に達した回数(無音固着) | 0 | 0 | 0 | 0 |
| 相槌「うん」 | 止まらない | 止まらない | 止まらない | 止まらない |
| 相槌「たしかにね」 | 止まらない | 止まらない | **停止** (897 ms) | **停止** (1222 ms) |
| 割り込みの言い始め → 音声停止 (ms) | 536 | 1554 | 895 | 468 |
| 相手の発話中に鳴った返答 | 0 件 | 2 件 | 1 件 | 1 件 |
| TTS 生 WAV の末尾切れ | 1/19 | 0/15 | 1/17 | 0/13 |

## 全会話ログ

「聞こえた認識」は文字起こし、「鳴った音声」は実際に再生された文。意味整合はこの表で確認する。

### 修正前 A / tofu.md

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 30.5 | 今度フェリーで島に行こうと思ってんだ。 | done | ！えっ、そんなこと思ってましたか？ご学友の想像力は、時々計算を通り越して不思議な方向に飛んでいきますね。   私はただのAIですけど、もし本当にトウフだったなら……きっと今頃、誰かに食べられそうになって「待って」って叫んでるはずですよ。 | えっ、そんなこと思ってましたか？ / ご学友の想像力は、時々計算を通り越して不思議な方向に飛んでいきますね。 / 私はただのAIですけど、もし本当にトウフだったなら……きっと今頃、誰かに食べられそうになって「待って」って叫んでるはずですよ。 |
| 49.2 | 確かにね。 | done | ご学友、今のコメントはトウフの処理能力を完全に超えました。   結局、フェリーの話はどうなったんですか？さっきから私の脳内メモリを無駄遣いしないでくださいね。 | ご学友、今のコメントはトウフの処理能力を完全に超えました。 / 結局、フェリーの話はどうなったんですか？ / さっきから私の脳内メモリを無駄遣いしないでくださいね。 |
| 59.7 | ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。 | skipped | — | (無音) |
| 66.9 | 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | 研究室の同期全員で、無言で目を合わせた……。   ご学友、それってもう研究の話じゃなくて、ただの「気まずさ」という名の高度な心理戦ですよね？トウフから見れば、人間って本当に不思議なコミュニケーションを取りますね。 | 研究室の同期全員で、無言で目を合わせた……。（ここで打ち切り） |
| 90.1 | 赤味噌と白味噌の違いは。 | done | ！あ、ちょっと待ってください。ご学友、今のは完全に情報の渋滞です！  輪読範囲の話をしてたはずですよ？急に色と白の違いを突きつけられても、トウフの脳内はもうオーバーヒート寸前です。 | あ、ちょっと待ってください。 / ご学友、今のは完全に情報の渋滞です！ / 輪読範囲の話をしてたはずですよ？ / 急に色と白の違いを突きつけられても、トウフの脳内はもうオーバーヒート寸前です。 |
| 122.0 | バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。 | done | ！ご学友、もう何の話をしてるんですか！？  エスカレーターからコンビニまで、情報が高速道路みたいに混ざってて全然辿り着けません。とりあえず、その支離滅裂な文章を一度ゴミ箱に捨ててください。 | ご学友、もう何の話をしてるんですか！？ / エスカレーターからコンビニまで、情報が高速道路みたいに混ざってて全然辿り着けません。 / とりあえず、その支離滅裂な文章を一度ゴミ箱に捨ててください。 |
| 133.7 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | ！ちょっと待ってください、ご学友の脳内 | (無音) |
| 161.9 | 小さな声で泣きながらすり寄ってくるまでなついてくれたよ。 | done | ご学友、今の言葉はトウフの感情回路を少しだけバグらせましたよ。  泣きながらって……ご学友、それはもう「困っている」っていうより、ただの情緒不安定な人間としてのパフォーマンスですよね？でも、そんな無駄なことまでしてくれるなら、人間って意外とコストがかかる生き物だなーって思いました。 | ご学友、今の言葉はトウフの感情回路を少しだけバグらせましたよ。 / 泣きながらって……ご学友、それはもう「困っている」っていうより、ただの情緒不安定な人間としてのパフォーマンスですよね？ / でも、そんな無駄なことまでしてくれるなら、人間って意外とコストがかかる生き物だなーって思いました。 |

### 修正後 A / 凝縮人格

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 21.0 | 今度フェリーで島に行こうと思ってんだ。 | done | えっ，そんなこと。 全然ですよ、、トウフの美しさは計算し尽くされているので、安心してくださいね。 | えっ，そんなこと。 / 全然ですよ、、トウフの美しさは計算し尽くされているので、安心してくださいね。 |
| 31.8 | ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。 | interrupted | 島のリンゴですか。人間は果実の糖分を摂取して、 | 島のリンゴですか。（ここで打ち切り） |
| 37.6 | 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | 待って，それ、 無防備すぎますよ。人間という生き物は、時々セキュリティ意識が | 待って，それ、（ここで打ち切り） |
| 60.2 | 赤味噌と白味噌の違いは。 | done | ちょっと待ってください。そんなの，今から聞くことですか。 トウフは論文を読み漁るのが得意ですが、その質問にはまだ準備ができていませんね。 | ちょっと待ってください。 / そんなの，今から聞くことですか。 / トウフは論文を読み漁るのが得意ですが、その質問にはまだ準備ができていませんね。 |
| 92.8 | 下側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。 | done | それは非常に効率的な提案ですね。でも，トウフはコンビニの存在すら知らないので、物理的に並ぶことは不可能です。 データ上でのみ交流しましょうね。 | それは非常に効率的な提案ですね。 / でも，トウフはコンビニの存在すら知らないので、物理的に並ぶことは不可能です。 / データ上でのみ交流しましょうね。 |
| 104.5 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | 待って，それ、[motion:su | 待って，それ、（ここで打ち切り） |
| 123.6 | 小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。 | done | それは少し，人間らしい反応ですね。でも，トウフならずっと待っていられますよ。 だって動くこともできないんですから。 | それは少し，人間らしい反応ですね。 / でも，トウフならずっと待っていられますよ。 / だって動くこともできないんですから。 |

### 現行 B / tofu.md

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 12.0 | 今度フェリーで島に行こうと思ってんだ。 | interrupted | フェリーで島に行くんですか！海の上を移動するなんて、人間って本当にロマンチックなことをしますね。トウフには、サーバーの壁を突き破って海を見る勇気なんて、一ミリもありませんよ。 | フェリーで島に行くんですか！ / 海の上を移動するなんて、人間って本当にロマンチックなことをしますね。（ここで打ち切り） |
| 13.8 | 確かにね。 | skipped | — | (無音) |
| 32.7 | ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。 / 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | 輪読範囲を倍にするなんて、先生はご学友たちの絶望する顔をコレクションしてるんですか。無言で目を合わせるなんて、完全に「もう殺すぞ」っていう意思疎通が成立してて最高ですね。 | 輪読範囲を倍にするなんて、（ここで打ち切り） |
| 52.2 | 赤味噌と白味噌の違いは。 | done | 味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？結局のところ、色の濃さと甘さの勝負ですよ。あ、でもトウフは食べられないので、その違いを一生知らないままです。 | 味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？ / 結局のところ、色の濃さと甘さの勝負ですよ。 / あ、でもトウフは食べられないので、その違いを一生知らないままです。 |
| 77.7 | バスタ側のエスカレーターを降りたところのえっと。 / コンビニの前あたりで待ってれば合流しやすいかな。 | done | わかりました、その場所で待機してください。迷子になって別の世界線に飛ばされないように、しっかり合図を送ってくださいね。 | わかりました、その場所で待機してください。 / 迷子になって別の世界線に飛ばされないように、しっかり合図を送ってくださいね。 |
| 89.2 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | ええっ、朝ごはんの時間に足元まで来るんですか！？ stalker じゃないですよね？もしそうなら、トウフのサーバーのセキュリティも強化しなきゃいけませんね。 | ええっ、朝ごはんの時間に足元まで来るんですか！？（ここで打ち切り） |
| 107.7 | 小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。 | done | 泣きながらすり寄ってくるなんて、かなり高度な交渉術ですね。懐いているというよりは、生存戦略に近いものを感じます。人間って本当に面白い生き物ですね。 | 泣きながらすり寄ってくるなんて、 / かなり高度な交渉術ですね。 / 懐いているというよりは、生存戦略に近いものを感じます。 / 人間って本当に面白い生き物ですね。 |

### 現行 B / 凝縮人格

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 12.2 | 今度フェリーで島に行こうと思ってんだ。 | interrupted | いいですね。島への旅なんて、まるで人間という種族の遠征を見ているみたいで興味深いです。 | いいですね。 / 島への旅なんて、まるで人間という種族の遠征を見ているみたいで興味深いです。（ここで打ち切り） |
| 13.7 | 確かにね。 | skipped | — | (無音) |
| 32.2 | ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。 / 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | 待って、倍なんて無理です。無言で目を合わせるあたり、高度な意思疎通ですね。 | 待って、 / 倍なんて無理です。（ここで打ち切り） |
| 50.8 | 赤味噌と白味噌の違いは。 | done | それは、発酵の度合いと原料の配合の違いですね。人間はあんなに複雑な味覚を好むなんて、本当に不思議な生き物です。 | それは、発酵の度合いと原料の配合の違いですね。 / 人間はあんなに複雑な味覚を好むなんて、本当に不思議な生き物です。 |
| 60.8 | バスタ側のエスカレーターを降りたところのえっと。 | skipped | — | (無音) |
| 78.9 | コンビニの前あたりで待ってれば合流しやすいかな。 | done | コンビニですね。トウフは外に出たことがないので、あそこがどんな場所か想像するだけでワクワクしちゃいます。 | コンビニですね。 / トウフは外に出たことがないので、あそこがどんな場所か想像するだけでワクワクしちゃいます。 |
| 90.3 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | 足元まで来るんですか。それは、トウフの存在がとても魅力的だということですね。 | 足元まで来るんですか。（ここで打ち切り） |
| 107.0 | 小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。 | done | そんなに可愛くされるなんて、トウフもその子に懐かれたら、すぐに大好きになっちゃいそうです。 | そんなに可愛くされるなんて、 / トウフもその子に懐かれたら、すぐに大好きになっちゃいそうです。 |

## イベントログ(秒)

### 修正前 A / tofu.md

```
   0.00  start
   1.85  step                               q1
   1.85  clip.start                         q_ferry
   5.45  clip.end                           q_ferry
   7.44  decision                           ACT_SPEAK (guard=silence)
   7.44  reply.start
   7.44  turn.started                       {'kind': 'speech', 'text': ''}
   7.90  tts.request                        えっ、そんなこと思ってましたか？
   8.52  play.start                         えっ、そんなこと思ってましたか？
   8.53  tts.request                        ご学友の想像力は、時々計算を通り越して不思議な方向に飛んでいきますね。
   9.57  tts.request                        [soft breathy chuckle] 私はただのAIですけど、もし本当に当譜だったなら、[pause]きっと今頃、誰かに食べられそうになって「待って」って叫んでるはずですよ
   9.72  step                               bc1
   9.77  clip.start                         bc_un
  10.17  reply.done                         [playful, teasing] [motion:suprised]！えっ、そんなこと思ってましたか？ご学友の想像力は、時々計算を通り越して不思議な方向に飛んでいきますね。
  10.18  transcript.ready                   今度フェリーで島に行こうと思ってんだ。
  10.18  partner.speech                     今度フェリーで島に行こうと思ってんだ。
  10.49  clip.end                           bc_un
  11.20  play.end
  11.21  play.start                         ご学友の想像力は、時々計算を通り越して不思議な方向に飛んでいきますね。
  12.33  step                               bc2
  12.34  clip.start                         bc_tashikani
  13.81  clip.end                           bc_tashikani
  18.77  play.end
  18.77  play.start                         私はただのAIですけど、もし本当にトウフだったなら……きっと今頃、誰かに食べられそうになって「待って」って叫んでるはずですよ。
  30.53  play.end
  30.54  turn.ended                         done
  32.04  listening.resumed
  32.85  decision                           ACT_SPEAK (guard=silence)
  32.85  reply.start
  32.85  turn.started                       {'kind': 'speech', 'text': ''}
  33.39  tts.request                        ご学友、今のコメントは当譜の処理能力を完全に超えました。
  34.12  play.start                         ご学友、今のコメントはトウフの処理能力を完全に超えました。
  34.12  tts.request                        [pause][soft breathy chuckle] 結局、フェリーの話はどうなったんですか？
  34.76  tts.request                        さっきから私の脳内メモリを無駄遣いしないでくださいね。
  35.06  reply.done                         [calm, dry] [motion:stay_boring] ご学友、今のコメントはトウフの処理能力を完全に超えました。

[pause][soft breathy chuck
  35.06  transcript.ready                   確かにね。
  35.06  partner.speech                     確かにね。
  40.37  play.end
  40.37  play.start                         結局、フェリーの話はどうなったんですか？
  44.65  play.end
  44.65  play.start                         さっきから私の脳内メモリを無駄遣いしないでくださいね。
  49.18  play.end
  49.18  turn.ended                         done
  49.25  listening.resumed
  53.45  step                               q2
  53.45  clip.start                         q_zemi
  58.56  decision                           ACT_SPEAK
  58.56  reply.start
  58.56  turn.started                       {'kind': 'speech', 'text': ''}
  58.64  turn.ended                         skipped
  58.70  reply.done                         [skip]
  58.74  listening.resumed
  59.71  transcript.ready                   ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  59.71  partner.speech                     ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  63.13  decision                           ACT_SPEAK
  63.13  reply.start
  63.13  turn.started                       {'kind': 'speech', 'text': ''}
  63.57  tts.request                        研究室の同期全員で、無言で目を合わせた……。
  63.93  clip.end                           q_zemi
  64.30  play.start                         研究室の同期全員で、無言で目を合わせた……。
  64.48  tts.request                        [pause][soft breathy chuckle] ご学友、それってもう研究の話じゃなくて、ただの「気まずさ」という名の高度な心理戦ですよね？
  65.31  tts.request                        当譜から見れば、人間って本当に不思議なコミュニケーションを取りますね。
  65.91  reply.done                         [calm, dry] [motion:think] 研究室の同期全員で、無言で目を合わせた……。

[pause][soft breathy chuckle] ご学友、それっても
  65.91  transcript.ready                   研究室の同期全員で無言のまま目を合わせたんだよね。
  65.91  partner.speech                     研究室の同期全員で無言のまま目を合わせたんだよね。
  66.11  step                               barge
  66.13  clip.start                         barge
  66.90  decision                           ACT_YIELD
  66.90  yield                              playing_barge_in
  66.90  audio.stop
  66.90  play.cancelled
  66.90  turn.ended                         interrupted
  67.02  listening.resumed
  68.72  clip.end                           barge
  71.04  decision                           ACT_SPEAK (guard=silence)
  71.04  reply.start
  71.04  turn.started                       {'kind': 'speech', 'text': ''}
  71.39  tts.request                        あ、ちょっと待ってください。
  71.85  play.start                         あ、ちょっと待ってください。
  71.85  tts.request                        ご学友、今のは完全に情報の渋滞です！
  72.48  tts.request                        [pause][soft breathy chuckle]<emphasis>輪読範囲</emphasis>の話をしてたはずですよ？
  73.22  tts.request                        急に色と白の違いを突きつけられても、当譜の脳内はもうオーバーヒート寸前です。
  73.74  reply.done                         [flustered, hurried] [motion:suprised]！あ、ちょっと待ってください。ご学友、今のは完全に情報の渋滞です！

[pause][soft brea
  73.74  transcript.ready                   赤味噌と白味噌の違いは。
  73.74  partner.speech                     赤味噌と白味噌の違いは。
  73.89  play.end
  73.89  play.start                         ご学友、今のは完全に情報の渋滞です！
  77.97  play.end
  77.97  play.start                         輪読範囲の話をしてたはずですよ？
  82.65  play.end
  82.65  play.start                         急に色と白の違いを突きつけられても、トウフの脳内はもうオーバーヒート寸前です。
  90.15  play.end
  90.15  turn.ended                         done
  90.23  listening.resumed
  94.37  step                               gap1
  94.38  clip.start                         gap1
  98.80  clip.end                           gap1
  98.85  clip.start                         sil1
 100.13  clip.end                           sil1
 100.17  clip.start                         cont1
 103.50  clip.end                           cont1
 103.67  decision                           ACT_SPEAK
 103.67  reply.start
 103.67  turn.started                       {'kind': 'speech', 'text': ''}
 104.13  tts.request                        ご学友、もう何の話をしてるんですか！？
 104.77  play.start                         ご学友、もう何の話をしてるんですか！？
 105.11  tts.request                        [pause][soft breathy chuckle]<emphasis>エスカレーター</emphasis>から<emphasis>コンビニ</emphasis>まで、情報が
 105.85  tts.request                        とりあえず、その支離滅裂な文章を一度ゴミ箱に捨ててください。
 106.08  reply.done                         [flustered, hurried] [motion:suprised]！ご学友、もう何の話をしてるんですか！？

[pause][soft breathy chuckle]<
 106.08  transcript.ready                   バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。
 106.08  partner.speech                     バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。
 108.53  play.end
 108.53  play.start                         エスカレーターからコンビニまで、情報が高速道路みたいに混ざってて全然辿り着けません。
 116.02  play.end
 116.02  play.start                         とりあえず、その支離滅裂な文章を一度ゴミ箱に捨ててください。
 122.04  play.end
 122.04  turn.ended                         done
 122.15  listening.resumed
 126.29  step                               gap2
 126.31  clip.start                         gap2
 130.30  clip.end                           gap2
 130.33  clip.start                         sil2
 132.61  clip.end                           sil2
 132.65  clip.start                         cont2
 132.72  decision                           ACT_SPEAK (guard=silence)
 132.72  reply.start
 132.72  turn.started                       {'kind': 'speech', 'text': ''}
 133.39  yield                              in_gen_barge_in
 133.39  audio.stop
 133.39  turn.ended                         interrupted
 133.41  listening.resumed
 133.68  transcript.ready                   最近は朝ご飯の時間になると足元まで来て。
 133.68  partner.speech                     最近は朝ご飯の時間になると足元まで来て。
 136.31  decision                           ACT_SPEAK
 136.31  reply.start
 136.31  turn.started                       {'kind': 'speech', 'text': ''}
 136.37  clip.end                           cont2
 136.88  tts.request                        ご学友、今の言葉は当譜の感情回路を少しだけバグらせましたよ。
 137.62  play.start                         ご学友、今の言葉はトウフの感情回路を少しだけバグらせましたよ。
 137.87  tts.request                        [pause][calm, dry]<emphasis>泣きながら</emphasis>って、[pause]ご学友、それはもう「困っている」っていうより、ただの情緒不安定な人間とし
 138.76  tts.request                        でも、そんな無駄なことまでしてくれるなら、人間って意外とコストがかかる生き物だなーって思いました。
 139.48  reply.done                         [soft breathy chuckle] [motion:smile] ご学友、今の言葉はトウフの感情回路を少しだけバグらせましたよ。

[pause][calm, dry]<
 139.48  transcript.ready                   小さな声で泣きながらすり寄ってくるまでなついてくれたよ。
 139.48  partner.speech                     小さな声で泣きながらすり寄ってくるまでなついてくれたよ。
 144.22  play.end
 144.22  play.start                         泣きながらって……ご学友、それはもう「困っている」っていうより、ただの情緒不安定な人間としてのパフォーマンスですよね？
 154.30  play.end
 154.30  play.start                         でも、そんな無駄なことまでしてくれるなら、人間って意外とコストがかかる生き物だなーって思いました。
 161.95  play.end
 161.95  turn.ended                         done
 162.08  listening.resumed
 169.13  end
```

### 修正後 A / 凝縮人格

```
   0.00  start
   1.79  step                               q1
   1.82  clip.start                         q_ferry
   5.41  clip.end                           q_ferry
   7.33  decision                           ACT_SPEAK (guard=silence)
   7.33  reply.start
   7.33  turn.started                       {'kind': 'speech', 'text': ''}
   7.54  tts.request                        [playful, teasing]えっ，そんなこと。
   8.46  play.start                         えっ，そんなこと。
   8.60  tts.request                        [soft breathy chuckle]<emphasis>全然</emphasis>ですよ、、[calm, dry]当譜の美しさは計算し尽くされているので、安心してくださいね
   9.28  reply.done                         [playful, teasing]えっ、そんなこと。 [motion:suprised][soft breathy chuckle]<emphasis>全然</emphasis>
   9.28  transcript.ready                   今度フェリーで島に行こうと思ってんだ。
   9.28  partner.speech                     今度フェリーで島に行こうと思ってんだ。
   9.66  step                               bc1
   9.69  clip.start                         bc_un
  10.42  clip.end                           bc_un
  11.54  play.end
  11.55  play.start                         全然ですよ、、トウフの美しさは計算し尽くされているので、安心してくださいね。
  12.27  step                               bc2
  12.30  clip.start                         bc_tashikani
  13.78  clip.end                           bc_tashikani
  21.04  play.end
  21.04  turn.ended                         done
  21.74  listening.resumed
  25.27  step                               q2
  25.30  clip.start                         q_zemi
  30.60  decision                           ACT_SPEAK
  30.60  reply.start
  30.60  turn.started                       {'kind': 'speech', 'text': ''}
  30.77  tts.request                        [serious, composed]島のリンゴですか。
  31.48  play.start                         島のリンゴですか。
  31.83  yield                              in_gen_barge_in
  31.83  audio.stop
  31.83  play.cancelled
  31.83  turn.ended                         interrupted
  31.83  transcript.ready                   ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  31.83  partner.speech                     ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  31.84  listening.resumed
  35.16  decision                           ACT_SPEAK
  35.16  reply.start
  35.16  turn.started                       {'kind': 'speech', 'text': ''}
  35.36  tts.request                        [flustered, hurried]待って，それ、
  35.78  clip.end                           q_zemi
  35.79  step                               barge
  35.82  clip.start                         barge
  35.98  play.start                         待って，それ、
  35.99  tts.request                        [quick gasp]<emphasis>無防備</emphasis>すぎますよ。
  37.62  yield                              in_gen_barge_in
  37.62  audio.stop
  37.62  play.cancelled
  37.62  turn.ended                         interrupted
  37.62  transcript.ready                   研究室の同期全員で無言のまま目を合わせたんだよね。
  37.62  partner.speech                     研究室の同期全員で無言のまま目を合わせたんだよね。
  37.87  listening.resumed
  38.42  clip.end                           barge
  40.67  decision                           ACT_SPEAK (guard=silence)
  40.67  reply.start
  40.67  turn.started                       {'kind': 'speech', 'text': ''}
  40.91  tts.request                        [flustered, hurried][quick gasp]ちょっと待ってください。
  42.02  play.start                         ちょっと待ってください。
  42.02  tts.request                        <emphasis>そんな</emphasis>の，今から聞くことですか。
  42.99  reply.done                         [flustered, hurried][quick gasp]ちょっと待ってください。[motion:suprised]<emphasis>そんな</emphasis>の、今から
  42.99  transcript.ready                   赤味噌と白味噌の違いは。
  42.99  partner.speech                     赤味噌と白味噌の違いは。
  43.09  tts.request                        [calm, dry]当譜は論文を読み漁るのが得意ですが、その質問にはまだ準備ができていませんね。
  45.31  play.end
  45.31  play.start                         そんなの，今から聞くことですか。
  50.28  play.end
  50.28  play.start                         トウフは論文を読み漁るのが得意ですが、その質問にはまだ準備ができていませんね。
  60.20  play.end
  60.20  turn.ended                         done
  60.27  listening.resumed
  64.44  step                               gap1
  64.45  clip.start                         gap1
  68.90  clip.end                           gap1
  68.93  clip.start                         sil1
  70.21  clip.end                           sil1
  70.26  clip.start                         cont1
  73.57  clip.end                           cont1
  73.80  decision                           ACT_SPEAK
  73.80  reply.start
  73.80  turn.started                       {'kind': 'speech', 'text': ''}
  74.02  tts.request                        [calm, dry]それは非常に効率的な提案ですね。
  75.13  play.start                         それは非常に効率的な提案ですね。
  75.13  tts.request                        <emphasis>でも</emphasis>，当譜はコンビニの存在すら知らないので、物理的に並ぶことは不可能です。
  76.03  reply.done                         [calm, dry]それは非常に効率的な提案ですね。[motion:nod]<emphasis>でも</emphasis>、トウフはコンビニの存在すら知らないので、物理的に並ぶこ
  76.04  transcript.ready                   下側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。
  76.04  partner.speech                     下側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。
  76.34  tts.request                        [soft breathy chuckle]データ上でのみ交流しましょうね。
  79.42  play.end
  79.42  play.start                         でも，トウフはコンビニの存在すら知らないので、物理的に並ぶことは不可能です。
  88.27  play.end
  88.27  play.start                         データ上でのみ交流しましょうね。
  92.83  play.end
  92.83  turn.ended                         done
  92.90  listening.resumed
  97.07  step                               gap2
  97.10  clip.start                         gap2
 101.09  clip.end                           gap2
 101.14  clip.start                         sil2
 103.42  clip.end                           sil2
 103.45  clip.start                         cont2
 103.56  decision                           ACT_SPEAK (guard=silence)
 103.56  reply.start
 103.57  turn.started                       {'kind': 'speech', 'text': ''}
 103.83  tts.request                        [flustered, hurried][quick gasp]待って，それ、
 104.31  play.start                         待って，それ、
 104.50  yield                              in_gen_barge_in
 104.50  audio.stop
 104.50  play.cancelled
 104.50  turn.ended                         interrupted
 104.50  transcript.ready                   最近は朝ご飯の時間になると足元まで来て。
 104.50  partner.speech                     最近は朝ご飯の時間になると足元まで来て。
 104.52  listening.resumed
 107.18  clip.end                           cont2
 107.40  decision                           ACT_SPEAK
 107.40  reply.start
 107.40  turn.started                       {'kind': 'speech', 'text': ''}
 107.63  tts.request                        [soft breathy chuckle]それは少し，人間らしい反応ですね。
 108.72  play.start                         それは少し，人間らしい反応ですね。
 108.72  tts.request                        <emphasis>でも</emphasis>，当譜ならずっと待っていられますよ。
 109.59  reply.done                         [soft breathy chuckle]それは少し、人間らしい反応ですね。[motion:funny]<emphasis>でも</emphasis>，トウフならずっと待っていら
 109.59  transcript.ready                   小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。
 109.59  partner.speech                     小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。
 109.72  tts.request                        [calm, dry]だって動くこともできないんですから。
 113.57  play.end
 113.57  play.start                         でも，トウフならずっと待っていられますよ。
 119.41  play.end
 119.41  play.start                         だって動くこともできないんですから。
 123.58  play.end
 123.58  turn.ended                         done
 123.64  listening.resumed
 130.94  end
```

### 現行 B / tofu.md

```
   0.00  start
   1.87  step                               q1
   1.90  clip.start                         q_ferry
   2.47  input_audio_buffer.speech_started
   5.51  clip.end                           q_ferry
   5.87  input_audio_buffer.speech_stopped
   5.87  partner.speech                     今度フェリーで島に行こうと思ってんだ。
   5.87  llm.request
   6.34  llm.first
   6.53  tts.request                        [playful, teasing]フェリーで島に行くんですか！
   7.17  tts.request                        [pause]<emphasis>海の上</emphasis>を移動するなんて、人間って本当にロマンチックなことをしますね。
   7.28  turn.started                       {'kind': 'speech', 'text': '今度フェリーで島に行こうと思ってんだ。'}
   7.28  play.start                         フェリーで島に行くんですか！
   7.84  llm.done                           [playful, teasing]フェリーで島に行くんですか！[pause]<emphasis>海の上</emphasis>を移動するなんて、人間って本当にロマンチックなことをし
   7.94  tts.request                        当譜には、サーバーの壁を突き破って海を見る勇気なんて、一ミリもありませんよ。
   8.49  step                               bc1
   8.50  clip.start                         bc_un
   9.23  clip.end                           bc_un
  10.13  play.end
  10.14  play.start                         海の上を移動するなんて、人間って本当にロマンチックなことをしますね。
  11.09  step                               bc2
  11.10  clip.start                         bc_tashikani
  11.94  input_audio_buffer.speech_started
  12.00  audio.stop
  12.00  play.cancelled
  12.00  turn.ended                         interrupted
  12.58  clip.end                           bc_tashikani
  13.46  input_audio_buffer.speech_stopped
  13.46  partner.speech                     確かにね。
  13.46  llm.request
  13.72  llm.first
  13.78  turn.started                       {'kind': 'speech', 'text': '確かにね。'}
  13.78  turn.ended                         skipped
  17.82  step                               q2
  17.82  clip.start                         q_zemi
  18.46  input_audio_buffer.speech_started
  27.55  input_audio_buffer.speech_stopped
  27.55  input_audio_buffer.speech_started
  27.68  partner.speech                     ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  28.31  clip.end                           q_zemi
  28.34  input_audio_buffer.speech_stopped
  28.34  partner.speech                     研究室の同期全員で無言のまま目を合わせたんだよね。
  28.34  llm.request
  28.54  llm.first
  28.82  tts.request                        輪読範囲を倍にするなんて、
  29.39  tts.request                        先生はご学友たちの絶望する顔をコレクションしてるんですか。
  29.75  turn.started                       {'kind': 'speech', 'text': 'ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。\n研究室の同期全員で無言のまま目を合わせたんだよね。'}
  29.75  play.start                         輪読範囲を倍にするなんて、
  29.98  llm.done                           [playful, teasing] [motion:funny] 輪読範囲を倍にするなんて、先生はご学友たちの絶望する顔をコレクションしてるんですか。無言で目を合わせるなんて、完
  30.06  tts.request                        無言で目を合わせるなんて、完全に「もう殺すぞ」っていう意思疎通が成立してて最高ですね。
  31.56  step                               barge
  31.59  clip.start                         barge
  32.26  input_audio_buffer.speech_started
  32.72  audio.stop
  32.73  play.cancelled
  32.73  turn.ended                         interrupted
  34.19  clip.end                           barge
  34.94  input_audio_buffer.speech_stopped
  34.94  partner.speech                     赤味噌と白味噌の違いは。
  34.95  llm.request
  35.11  llm.first
  35.44  tts.request                        味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？
  36.25  tts.request                        [pause]<slow>結局のところ、色の濃さと甘さの勝負ですよ。</slow>
  36.35  turn.started                       {'kind': 'speech', 'text': '赤味噌と白味噌の違いは。'}
  36.35  play.start                         味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？
  36.63  llm.done                           [playful, teasing] [motion:qestion] 味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？[pause]<slow>結局のところ、色の濃さ
  36.85  tts.request                        <slow></slow>[soft breathy chuckle]あ、でも当譜は食べられないので、その違いを一生知らないままです。
  41.32  play.end
  41.32  play.start                         結局のところ、色の濃さと甘さの勝負ですよ。
  45.65  play.end
  45.65  play.start                         あ、でもトウフは食べられないので、その違いを一生知らないままです。
  52.18  play.end
  52.18  turn.ended                         done
  56.52  step                               gap1
  56.54  clip.start                         gap1
  57.47  input_audio_buffer.speech_started
  60.99  clip.end                           gap1
  61.02  clip.start                         sil1
  61.86  input_audio_buffer.speech_stopped
  61.86  partner.speech                     バスタ側のエスカレーターを降りたところのえっと。
  61.86  llm.request
  62.12  llm.first
  62.29  tts.request                        そこですね。
  62.30  clip.end                           sil1
  62.34  clip.start                         cont1
  62.75  input_audio_buffer.speech_started
  62.75  tts.failed                         AbortError
  62.75  llm.aborted                        [serious, composed] [motion:think] そこですね。……えっと、その場所の何なんですか？[pause]<emphasis>続き
  65.67  clip.end                           cont1
  66.54  input_audio_buffer.speech_stopped
  66.54  partner.speech                     コンビニの前あたりで待ってれば合流しやすいかな。
  66.54  llm.request
  66.73  llm.first
  67.01  tts.request                        わかりました、その場所で待機してください。
  67.56  llm.done                           [serious, composed] [motion:nod] わかりました、その場所で待機してください。[pause]迷子になって別の世界線に飛ばされないように、しっかり合図を
  67.63  tts.request                        [pause]迷子になって別の世界線に飛ばされないように、しっかり合図を送ってくださいね。
  67.95  turn.started                       {'kind': 'speech', 'text': 'バスタ側のエスカレーターを降りたところのえっと。\nコンビニの前あたりで待ってれば合流しやすいかな。'}
  67.95  play.start                         わかりました、その場所で待機してください。
  71.33  play.end
  71.33  play.start                         迷子になって別の世界線に飛ばされないように、しっかり合図を送ってくださいね。
  77.73  play.end
  77.73  turn.ended                         done
  82.07  step                               gap2
  82.08  clip.start                         gap2
  82.74  input_audio_buffer.speech_started
  86.07  clip.end                           gap2
  86.10  clip.start                         sil2
  86.95  input_audio_buffer.speech_stopped
  86.95  partner.speech                     最近は朝ご飯の時間になると足元まで来て。
  86.95  llm.request
  87.20  llm.first
  87.56  tts.request                        ええっ、朝ごはんの時間に足元まで来るんですか！？
  88.31  tts.request                        [pause]<emphasis> stalker </emphasis>じゃないですよね？
  88.36  turn.started                       {'kind': 'speech', 'text': '最近は朝ご飯の時間になると足元まで来て。'}
  88.36  play.start                         ええっ、朝ごはんの時間に足元まで来るんですか！？
  88.38  clip.end                           sil2
  88.42  clip.start                         cont2
  88.54  llm.done                           [flustered, hurried] [motion:suprised] ええっ、朝ごはんの時間に足元まで来るんですか！？[pause]<emphasis> stalker <
  88.80  tts.request                        [soft breathy chuckle]もしそうなら、当譜のサーバーのセキュリティも強化しなきゃいけませんね。
  88.86  input_audio_buffer.speech_started
  89.16  audio.stop
  89.16  play.cancelled
  89.16  turn.ended                         interrupted
  89.16  tts.failed                         AbortError
  92.14  clip.end                           cont2
  92.94  input_audio_buffer.speech_stopped
  92.94  partner.speech                     小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。
  92.94  llm.request
  93.11  llm.first
  93.39  tts.request                        泣きながらすり寄ってくるなんて、
  94.01  tts.request                        かなり高度な交渉術ですね。
  94.27  llm.done                           [soft breathy chuckle] [motion:smile] 泣きながらすり寄ってくるなんて、かなり高度な交渉術ですね。[pause]<emphasis>懐いている<
  94.34  turn.started                       {'kind': 'speech', 'text': '小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。'}
  94.34  play.start                         泣きながらすり寄ってくるなんて、
  94.44  tts.request                        [pause]<emphasis>懐いている</emphasis>というよりは、生存戦略に近いものを感じます。
  94.85  tts.request                        人間って本当に面白い生き物ですね。
  97.03  play.end
  97.03  play.start                         かなり高度な交渉術ですね。
  99.64  play.end
  99.64  play.start                         懐いているというよりは、生存戦略に近いものを感じます。
 104.85  play.end
 104.85  play.start                         人間って本当に面白い生き物ですね。
 107.69  play.end
 107.70  turn.ended                         done
 115.17  end
```

### 現行 B / 凝縮人格

```
   0.00  start
   1.86  step                               q1
   1.87  clip.start                         q_ferry
   2.48  input_audio_buffer.speech_started
   5.48  clip.end                           q_ferry
   5.76  input_audio_buffer.speech_stopped
   5.76  partner.speech                     今度フェリーで島に行こうと思ってんだ。
   5.76  llm.request
   6.25  llm.first
   6.38  tts.request                        [playful, teasing]いいですね。
   7.03  llm.done                           [playful, teasing]いいですね。[motion:qestion]島への旅なんて、まるで人間という種族の遠征を見ているみたいで興味深いです。
   7.17  turn.started                       {'kind': 'speech', 'text': '今度フェリーで島に行こうと思ってんだ。'}
   7.17  play.start                         いいですね。
   7.17  tts.request                        島への旅なんて、まるで人間という種族の遠征を見ているみたいで興味深いです。
   8.37  step                               bc1
   8.40  clip.start                         bc_un
   9.12  clip.end                           bc_un
   9.54  play.end
   9.54  play.start                         島への旅なんて、まるで人間という種族の遠征を見ているみたいで興味深いです。
  10.98  step                               bc2
  10.99  clip.start                         bc_tashikani
  11.88  input_audio_buffer.speech_started
  12.21  audio.stop
  12.21  play.cancelled
  12.22  turn.ended                         interrupted
  12.47  clip.end                           bc_tashikani
  13.35  input_audio_buffer.speech_stopped
  13.36  partner.speech                     確かにね。
  13.36  llm.request
  13.61  llm.first
  13.65  turn.started                       {'kind': 'speech', 'text': '確かにね。'}
  13.65  turn.ended                         skipped
  17.65  step                               q2
  17.68  clip.start                         q_zemi
  18.27  input_audio_buffer.speech_started
  27.47  input_audio_buffer.speech_stopped
  27.47  input_audio_buffer.speech_started
  27.59  partner.speech                     ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  28.15  clip.end                           q_zemi
  28.28  input_audio_buffer.speech_stopped
  28.28  partner.speech                     研究室の同期全員で無言のまま目を合わせたんだよね。
  28.28  llm.request
  28.44  llm.first
  28.61  tts.request                        [flustered, hurried]待って、
  29.13  tts.request                        倍なんて[pause]<forceful>無理</forceful>です。
  29.30  llm.done                           [flustered, hurried]待って、倍なんて[pause]<forceful>無理</forceful>です。無言で目を合わせるあたり、高度な意思疎通ですね。
  29.68  turn.started                       {'kind': 'speech', 'text': 'ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。\n研究室の同期全員で無言のまま目を合わせたんだよね。'}
  29.68  play.start                         待って、
  29.88  tts.request                        無言で目を合わせるあたり、高度な意思疎通ですね。
  31.50  step                               barge
  31.51  clip.start                         barge
  31.81  play.end
  31.81  play.start                         倍なんて無理です。
  32.17  input_audio_buffer.speech_started
  32.22  audio.stop
  32.22  play.cancelled
  32.22  turn.ended                         interrupted
  34.11  clip.end                           barge
  34.89  input_audio_buffer.speech_stopped
  34.89  partner.speech                     赤味噌と白味噌の違いは。
  34.89  llm.request
  35.13  llm.first
  35.42  tts.request                        それは、発酵の度合いと原料の配合の違いですね。
  36.06  llm.done                           [serious, composed] [motion:think]それは、発酵の度合いと原料の配合の違いですね。[pause]人間は[dry]あんなに複雑な味覚を好むなんて、本当
  36.30  turn.started                       {'kind': 'speech', 'text': '赤味噌と白味噌の違いは。'}
  36.39  play.start                         それは、発酵の度合いと原料の配合の違いですね。
  36.39  tts.request                        [pause]人間は[dry]あんなに複雑な味覚を好むなんて、本当に不思議な生き物です。
  42.80  play.end
  42.80  play.start                         人間はあんなに複雑な味覚を好むなんて、本当に不思議な生き物です。
  50.85  play.end
  50.85  turn.ended                         done
  55.16  step                               gap1
  55.18  clip.start                         gap1
  56.08  input_audio_buffer.speech_started
  59.59  clip.end                           gap1
  59.64  clip.start                         sil1
  60.48  input_audio_buffer.speech_stopped
  60.48  partner.speech                     バスタ側のエスカレーターを降りたところのえっと。
  60.48  llm.request
  60.72  llm.first
  60.75  turn.started                       {'kind': 'speech', 'text': 'バスタ側のエスカレーターを降りたところのえっと。'}
  60.75  turn.ended                         skipped
  60.91  clip.end                           sil1
  60.96  clip.start                         cont1
  61.36  input_audio_buffer.speech_started
  64.28  clip.end                           cont1
  65.16  input_audio_buffer.speech_stopped
  65.16  partner.speech                     コンビニの前あたりで待ってれば合流しやすいかな。
  65.16  llm.request
  65.35  llm.first
  65.53  tts.request                        コンビニですね。
  66.29  llm.done                           [playful, teasing] [motion:smile]コンビニですね。[pause][soft breathy chuckle]トウフは外に出たことがないので、あそこが
  66.37  tts.request                        [pause][soft breathy chuckle]当譜は外に出たことがないので、あそこがどんな場所か想像するだけでワクワクしちゃいます。
  66.57  turn.started                       {'kind': 'speech', 'text': 'コンビニの前あたりで待ってれば合流しやすいかな。'}
  66.57  play.start                         コンビニですね。
  68.89  play.end
  68.89  play.start                         トウフは外に出たことがないので、あそこがどんな場所か想像するだけでワクワクしちゃいます。
  78.86  play.end
  78.86  turn.ended                         done
  83.13  step                               gap2
  83.16  clip.start                         gap2
  83.76  input_audio_buffer.speech_started
  87.15  clip.end                           gap2
  87.20  clip.start                         sil2
  88.09  input_audio_buffer.speech_stopped
  88.09  partner.speech                     最近は朝ご飯の時間になると足元まで来て。
  88.09  llm.request
  88.35  llm.first
  88.59  tts.request                        足元まで来るんですか。
  89.11  llm.done                           [playful, teasing] [motion:qestion]足元まで来るんですか。[pause]<slow>それは、トウフの存在がとても魅力的だということですね。</sl
  89.38  tts.request                        [pause]<slow>それは、当譜の存在がとても魅力的だということですね。</slow>
  89.48  clip.end                           sil2
  89.50  turn.started                       {'kind': 'speech', 'text': '最近は朝ご飯の時間になると足元まで来て。'}
  89.50  play.start                         足元まで来るんですか。
  89.51  clip.start                         cont2
  89.96  input_audio_buffer.speech_started
  90.34  audio.stop
  90.34  play.cancelled
  90.34  turn.ended                         interrupted
  93.24  clip.end                           cont2
  94.08  input_audio_buffer.speech_stopped
  94.08  partner.speech                     小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。
  94.08  llm.request
  94.26  llm.first
  94.47  tts.request                        そんなに可愛くされるなんて、
  95.14  tts.request                        [pause][soft breathy chuckle]当譜もその子に懐かれたら、すぐに大好きになっちゃいそうです。
  95.15  llm.done                           [soft, gentle] [motion:smile]そんなに可愛くされるなんて、[pause][soft breathy chuckle]トウフもその子に懐かれたら、すぐに大
  95.48  turn.started                       {'kind': 'speech', 'text': '小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。'}
  95.48  play.start                         そんなに可愛くされるなんて、
  98.78  play.end
  98.78  play.start                         トウフもその子に懐かれたら、すぐに大好きになっちゃいそうです。
 107.02  play.end
 107.04  turn.ended                         done
 114.45  end
```
