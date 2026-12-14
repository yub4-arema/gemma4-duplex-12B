# 方式 A(Option C 全二重)と方式 B(現行 Tofu)の実機比較(2026-12-14)

## 結論

- **「言い終わりから 1 秒未満」は達成していない。** A が 1 秒を切ったのは 10 場面中 2 場面(短い人格の 947 ms と 961 ms。うち 1 つは直前に言葉をかぶせている)で、実際の tofu.md では 0 場面。
- A はプローブが言い終わりを捉えた場面では 0.95〜1.42 秒で、B の約 2.3〜2.4 秒より速い。
- A は**最初の話しかけと割り込み直後の質問でプローブが反応せず**、2.4 秒の無音の保険が発話させた。この 2 場面は 3.2〜3.6 秒で、B より遅い。両方のプロンプトで同じ。
- 聞いた内容への受け答えは **B のほうが良い**(私が文字起こしを読んだ所見。音声の聴き比べはしていない)。
- 割り込みで音声が止まるまでは A 0.5〜0.9 秒、B 0.5〜0.9 秒で、差があるとは言えない。
- 誤割り込みは tofu.md では A が少ない(B は相槌「たしかにね」で停止し、2.5 秒の言い淀みにかぶせた)。短い人格では A も 1 回かぶせた。

## 収録条件

| 項目 | 内容 |
| --- | --- |
| 回数 | 条件ごとに 1 回。サンプリングがあるので、返答の中身と判定は実行のたびに変わる |
| A | tofu-duplex `:8083`(Option C v3)+ Tofu の `duplex-voice.ts` / `engine.ts` + CPU の ASR(文字起こし用) |
| B | Tofu の `voice.ts` / `engine.ts`(無音 0.8 秒 + 1.4 秒の待ち + 相槌の正規表現)+ speech.cpp `/v1/realtime` + llama-server |
| LLM | 両方とも `gemma-4-12b-it-qat-q4_0.gguf`。サンプリングは各方式の現行設定(A: temp 0.7 / top-p 0.9、B: temp 0.8 / top-k 64 / presence 0.6) |
| TTS | 両方とも speech.cpp `irodori-tts-v5:q8_0`、声 tofu、16 step、話速 1.2 |
| 実物でない部分 | 入力は評価用の合成音声クリップを実時間で流した(`audio-capture.exe` の代わり)。再生は WAV の長さで進む模擬オーバーレイ。通話回線の遅延は含まない |
| 言い淀み | 前半は eval のクリップ、後半は同じ台本の TTS 原音を音量を合わせて使い、間は**デジタル無音**(実環境より簡単な条件)。eval 側の会話履歴は読み込んでいない |
| プロンプト | `tofu.md` = 配信の実設定(2324 字、`tofu.md` と一致)。`clean` = `persona_clean.txt`(学習データの言い回しに寄せた短い人格)。`clean-v1` = `persona_clean_v1.txt`(自由に書いた短い人格) |
| 時刻の定義 | 言い終わり = ユーザーのクリップの最後の有声フレーム。TTFA = そこから最初の音声の再生開始まで |

## 見つかった問題

1. **言い終わりの取りこぼし(A)**: 最初の話しかけと割り込み直後の質問は、4 回とも無音の保険(2.4 秒)で発話した。TTFA を 1 秒未満にするには、まずここを直す必要がある。
2. **発話がまるごと無視されることがある(A)**: `clean-v1` では最初の話しかけに返答がなかった。話している間の判定がすべて IDLE で区間が捨てられ、保険も働かなかった。プローブはシステムプロンプトの影響を強く受ける。
3. **相槌のあとに頼まれていない返答をする(A)**: 再生中に LISTEN と判定した相槌が「聞いた発話」として持ち越され、再生後の無音の保険が返答を始める。tofu.md では音声が 1 件鳴り(約 15 秒)、`clean` では生成が走って `[skip]` になった。
4. **発話の途中で SPEAK が出る(A)**: 長めの発話で毎回起きた。tofu.md では音声が鳴る前に取り消せた(`[skip]`)が、短い人格の 2 回では「えっ」が約 0.35〜0.53 秒かぶった。
5. **返答の意味整合(A)**: 例(tofu.md)はフェリーの話に「食べられそう」、赤味噌と白味噌の質問に「急に色と白の違いを」、言い淀みの質問に「支離滅裂な文章を一度ゴミ箱に」。`clean` でも味噌の質問には答えていない。
6. **無音でも Tofu が「相手が話し中」のままになる**: プローブはデジタル無音にも LISTEN と答え、`duplex-voice.ts` はそれをそのまま `speaking` にする。`clean` の A では待ち合わせが 45 秒の上限に達した(mix の 62〜98 秒の無音はこれが原因)。配信ではコメント読みや独り言が止まるおそれがある。今回の変更より前からあるコードで、直していない。

## この作業で直したもの

- 生成中の clause 逐次配信(`reply.start` / `reply.delta` / `clause`)と Tofu 側のストリーミング読み上げ。
- 再生中・生成中の無音では譲らない。
- サンプリングが 1 トークン約 28 ms かかっていたのを約 3 ms に。A の「SPEAK → 最初の TTS 依頼」は、tofu.md で修正前の 1 回目が 0.87〜1.14 秒、修正後が 0.35〜0.57 秒。

## 比較表(時間は ms)

### 言い終わりから最初の音声まで(TTFA)

| 場面 | A/tofu.md | B/tofu.md | A/clean | B/clean |
| --- | --- | --- | --- | --- |
| 短い話しかけ | 3648 | 2360 | 3220 | 2270 |
| 長めの発話 | 1311 | 2381 | 947 | 2409 |
| 割り込んだ質問 | 3342 | 2383 | 3396 | 2386 |
| 言い淀み 1.5 秒 | 1355 | 2370 | 1418 | 2349 |
| 言い淀み 2.5 秒 | 1385 | 2343 | 961 | 2364 |

### 割り込み・相槌・誤割り込み

| 項目 | A/tofu.md | B/tofu.md | A/clean | B/clean |
| --- | --- | --- | --- | --- |
| 割り込みの言い始め → 音声停止 | 536 | 895 | 858 | 475 |
| 相槌「うん」(発話と重なり 200) | 止まらない | 止まらない | 止まらない | 止まらない |
| 相槌「たしかにね」 | 止まらない | **停止** (897) | 止まらない | 止まらない |
| 相槌の後の頼まれていない返答(音声あり) | 1 件 | 0 件 | 0 件 | 0 件 |
| 相手の発話中に鳴った返答 | 0 件 | 1 件 | 1 件 | 1 件 |

### 方式 A の内訳: A/tofu.md

| 場面 | 言い終わり→SPEAK | 判定した側 | SPEAK→clause1(WS) | SPEAK→TTS 依頼 | TTS 合成 | TTFA |
| --- | --- | --- | --- | --- | --- | --- |
| 短い話しかけ | 2568 | 無音 2.4 秒の保険 | 287 | 462 | 615 | 3648 |
| 長めの発話 | 140 | probe | 322 | 440 | 729 | 1311 |
| 割り込んだ質問 | 2534 | 無音 2.4 秒の保険 | 248 | 346 | 461 | 3342 |
| 言い淀み 1.5 秒 | 258 | probe | 273 | 461 | 634 | 1355 |
| 言い淀み 2.5 秒 | 75 | probe | 282 | 570 | 738 | 1385 |

### 方式 A の内訳: A/clean

| 場面 | 言い終わり→SPEAK | 判定した側 | SPEAK→clause1(WS) | SPEAK→TTS 依頼 | TTS 合成 | TTFA |
| --- | --- | --- | --- | --- | --- | --- |
| 短い話しかけ | 2500 | 無音 2.4 秒の保険 | 222 | 251 | 467 | 3220 |
| 長めの発話 | 335 | probe | 209 | 225 | 386 | 947 |
| 割り込んだ質問 | 2501 | 無音 2.4 秒の保険 | 309 | 464 | 427 | 3396 |
| 言い淀み 1.5 秒 | 472 | probe | 318 | 448 | 496 | 1418 |
| 言い淀み 2.5 秒 | 104 | probe | 228 | 397 | 460 | 961 |

### 方式 B の内訳: B/tofu.md

| 場面 | 言い終わり→VAD 停止 | LLM 初トークン | LLM→TTS 依頼 | TTS 合成 | 合成→再生(1.4 秒待ち) | TTFA |
| --- | --- | --- | --- | --- | --- | --- |
| 短い話しかけ | 946 | 471 | 654 | 636 | 120 | 2360 |
| 長めの発話 | 974 | 197 | 473 | 569 | 361 | 2381 |
| 割り込んだ質問 | 972 | 158 | 492 | 805 | 109 | 2383 |
| 言い淀み 1.5 秒 | 956 | 189 | 468 | 622 | 323 | 2370 |
| 言い淀み 2.5 秒 | 941 | 165 | 445 | 621 | 334 | 2343 |

### 方式 B の内訳: B/clean

| 場面 | 言い終わり→VAD 停止 | LLM 初トークン | LLM→TTS 依頼 | TTS 合成 | 合成→再生(1.4 秒待ち) | TTFA |
| --- | --- | --- | --- | --- | --- | --- |
| 短い話しかけ | 857 | 394 | 543 | 396 | 469 | 2270 |
| 長めの発話 | 992 | 181 | 338 | 360 | 716 | 2409 |
| 割り込んだ質問 | 981 | 243 | 409 | 439 | 555 | 2386 |
| 言い淀み 1.5 秒 | 927 | 206 | 387 | 404 | 623 | 2349 |
| 言い淀み 2.5 秒 | 942 | 184 | 340 | 366 | 713 | 2364 |

## 会話の文字起こし

「聞こえた認識」はサーバー/ASR の文字起こし、「鳴った音声」は実際に再生された文だけ。

### A/tofu.md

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

### B/tofu.md

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 12.0 | 今度フェリーで島に行こうと思ってんだ。 | interrupted | フェリーで島に行くんですか！海の上を移動するなんて、人間って本当にロマンチックなことをしますね。トウフには、サーバーの壁を突き破って海を見る勇気なんて、一ミリもありませんよ。 | フェリーで島に行くんですか！ / 海の上を移動するなんて、人間って本当にロマンチックなことをしますね。（ここで打ち切り） |
| 13.8 | 確かにね。 | skipped | — | (無音) |
| 32.7 | ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。 / 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | 輪読範囲を倍にするなんて、先生はご学友たちの絶望する顔をコレクションしてるんですか。無言で目を合わせるなんて、完全に「もう殺すぞ」っていう意思疎通が成立してて最高ですね。 | 輪読範囲を倍にするなんて、（ここで打ち切り） |
| 52.2 | 赤味噌と白味噌の違いは。 | done | 味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？結局のところ、色の濃さと甘さの勝負ですよ。あ、でもトウフは食べられないので、その違いを一生知らないままです。 | 味噌の違いなんて、人間にとっては哲学的な問題じゃないですか？ / 結局のところ、色の濃さと甘さの勝負ですよ。 / あ、でもトウフは食べられないので、その違いを一生知らないままです。 |
| 77.7 | バスタ側のエスカレーターを降りたところのえっと。 / コンビニの前あたりで待ってれば合流しやすいかな。 | done | わかりました、その場所で待機してください。迷子になって別の世界線に飛ばされないように、しっかり合図を送ってくださいね。 | わかりました、その場所で待機してください。 / 迷子になって別の世界線に飛ばされないように、しっかり合図を送ってくださいね。 |
| 89.2 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | ええっ、朝ごはんの時間に足元まで来るんですか！？ stalker じゃないですよね？もしそうなら、トウフのサーバーのセキュリティも強化しなきゃいけませんね。 | ええっ、朝ごはんの時間に足元まで来るんですか！？（ここで打ち切り） |
| 107.7 | 小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。 | done | 泣きながらすり寄ってくるなんて、かなり高度な交渉術ですね。懐いているというよりは、生存戦略に近いものを感じます。人間って本当に面白い生き物ですね。 | 泣きながらすり寄ってくるなんて、 / かなり高度な交渉術ですね。 / 懐いているというよりは、生存戦略に近いものを感じます。 / 人間って本当に面白い生き物ですね。 |

### A/clean

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 12.8 | 今度フェリーで島に行こうと思ってんだ。 | done | フェリーで島に旅行なんて、すごく楽しそうだね！ | フェリーで島に旅行なんて、 / すごく楽しそうだね！ |
| 16.5 | 確かにね。 | skipped | — | (無音) |
| 26.8 | ゼミの先生が急に次回の朗読範囲を倍に増やしてきて。 | interrupted | えっ、急にそんなこと言われちゃったの？ | えっ、（ここで打ち切り） |
| 31.9 | 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | えっ、そんなに急に！？ 無言のままって、ちょっとびっくりしちゃうよ。[soft breath | えっ、（ここで打ち切り） |
| 40.1 | 赤味噌と白味噌の違いは。 | done | あはは、急に真面目な話になったね！ | あはは、急に真面目な話になったね！ |
| 61.0 | バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。 | done | あはは、そんなことまで考えてるんだね。でも、たぶん合流できると思うよ！ | あはは、そんなことまで考えてるんだね。 / でも、たぶん合流できると思うよ！ |
| 106.0 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | あはは、朝ごはんの時間にまで来ちゃうんだ | (無音) |
| 113.4 | 小さな声で泣きながらすり寄ってくるまでなついてくれたよ。 | done | あはは、そんなに優しくしてもらえるなんて幸せだね。 | あはは、そんなに優しくしてもらえるなんて幸せだね。 |

### B/clean

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 12.2 | 今度フェリーで島に行こうと思ってんだ。 | done | えっ、フェリーで島！？冒険に行くんだね！ | えっ、 / フェリーで島！？ / 冒険に行くんだね！ |
| 13.6 | 確かにね。 | skipped | — | (無音) |
| 32.2 | ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。 / 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | ええっ、倍！？それはちょっとひどすぎるよ。 | ええっ、 / 倍！？ / それはちょっとひどすぎるよ。（ここで打ち切り） |
| 42.6 | 赤味噌と白味噌の違いは。 | done | うーん、色が違うだけじゃなくて、味の深みも全然違うよね。 | うーん、 / 色が違うだけじゃなくて、味の深みも全然違うよね。 |
| 63.1 | バスタ側のエスカレーターを降りたところのえっと。 / コンビニの前あたりで待ってれば合流しやすいかな。 | done | 了解！コンビニの前で待ってるね。 | 了解！ / コンビニの前で待ってるね。 |
| 74.5 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | えっ、足元まで！？ちょっと距離近くない？ | えっ、（ここで打ち切り） |
| 83.6 | 小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。 | done | そっか、そんなに一生懸命なんだね。 | そっか、 / そんなに一生懸命なんだね。 |

### A/clean-v1

| 秒 | 聞こえた認識 | 結果 | 返答(全文) | 鳴った音声 |
| --- | --- | --- | --- | --- |
| 56.2 | 先生が急に次回のリンドク範囲を倍に増やしてきて。 | interrupted | えっ。 そんなに</emphasis | えっ。（ここで打ち切り） |
| 61.1 | 研究室の同期全員で無言のまま目を合わせたんだよね。 | interrupted | えっ。 全部でやったの？ | えっ。（ここで打ち切り） |
| 67.9 | 赤味噌と白味噌の違いは。 | done | え、急にどうしたの。 | え、急にどうしたの。 |
| 88.0 | バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。 | done | ええっと、そこなら結構人が多いから、見つけやすいかもね。 | ええっと、そこなら結構人が多いから、見つけやすいかもね。 |
| 99.5 | 最近は朝ご飯の時間になると足元まで来て。 | interrupted | うん、それならいいよ。 | うん、それならいいよ。（ここで打ち切り） |
| 105.4 | 小さな声で泣きながらすり寄ってくるまでなついてくれたよ。 | done | そんなことまでしてくれたんだ。 | そんなことまでしてくれたんだ。 |

## ファイル

| ローカル | Drive |
| --- | --- |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\duplex_realtime_demo_mix.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\duplex_realtime_demo_mix.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\duplex_realtime_demo_stereo.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\duplex_realtime_demo_stereo.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\baseline_tofu_demo_mix.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\baseline_tofu_demo_mix.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\baseline_tofu_demo_stereo.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\baseline_tofu_demo_stereo.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\clean_persona\duplex_realtime_demo_mix.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\clean_duplex_realtime_demo_mix.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\clean_persona\duplex_realtime_demo_stereo.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\clean_duplex_realtime_demo_stereo.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\clean_persona\baseline_tofu_demo_mix.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\clean_baseline_tofu_demo_mix.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\clean_persona\baseline_tofu_demo_stereo.wav` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\clean_baseline_tofu_demo_stereo.wav` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\realtime_duplex_vs_tofu_for_gemini.zip` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\realtime_duplex_vs_tofu_for_gemini.zip` |
| `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\demo_report.md` | `G:\マイドライブ\tofu_drives\outputs\tofu-llm\demo_report.md` |

ZIP に入れていない収録(短い人格 1 回目): `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\clean_persona_v1\` の `*_mix.wav` / `*_stereo.wav`。
各収録の生イベントと TTS の生 WAV: `C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\{A,B}\`、`C:\Users\tsuch\dev\tofu\tofu-llm\v09\work\realtime_demo\clean_persona\{A,B}\`。

## イベントログ(秒、部分認識と delta は省略)

### A/tofu.md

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

### B/tofu.md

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

### A/clean

```
   0.00  start
   1.84  step                               q1
   1.84  clip.start                         q_ferry
   5.45  clip.end                           q_ferry
   7.36  decision                           ACT_SPEAK (guard=silence)
   7.36  reply.start
   7.36  turn.started                       {'kind': 'speech', 'text': ''}
   7.61  tts.request                        [cheerful]フェリーで島に旅行なんて、
   8.08  play.start                         フェリーで島に旅行なんて、
   8.09  tts.request                        すごく楽しそうだね！
   8.23  reply.done                         [cheerful]フェリーで島に旅行なんて、すごく楽しそうだね！ [motion:smile]
   8.23  transcript.ready                   今度フェリーで島に行こうと思ってんだ。
   8.23  partner.speech                     今度フェリーで島に行こうと思ってんだ。
   9.29  step                               bc1
   9.32  clip.start                         bc_un
  10.05  clip.end                           bc_un
  10.98  play.end
  10.98  play.start                         すごく楽しそうだね！
  11.89  step                               bc2
  11.93  clip.start                         bc_tashikani
  12.82  play.end
  12.83  turn.ended                         done
  13.22  listening.resumed
  13.40  clip.end                           bc_tashikani
  16.00  decision                           ACT_SPEAK (guard=silence)
  16.00  reply.start
  16.00  turn.started                       {'kind': 'speech', 'text': ''}
  16.07  turn.ended                         skipped
  16.15  reply.done                         [skip]
  16.19  listening.resumed
  16.50  transcript.ready                   確かにね。
  16.50  partner.speech                     確かにね。
  20.26  step                               q2
  20.29  clip.start                         q_zemi
  25.59  decision                           ACT_SPEAK
  25.59  reply.start
  25.59  turn.started                       {'kind': 'speech', 'text': ''}
  25.85  tts.request                        [surprised]えっ、
  26.18  play.start                         えっ、
  26.18  tts.request                        急にそんなこと言われちゃったの？
  26.67  reply.done                         [surprised]えっ、急にそんなこと言われちゃったの？ [motion:suprised]
  26.71  decision                           ACT_YIELD
  26.71  yield                              playing_barge_in
  26.71  audio.stop
  26.71  play.cancelled
  26.71  turn.ended                         interrupted
  26.73  decision                           ACT_YIELD
  26.84  listening.resumed
  26.84  transcript.ready                   ゼミの先生が急に次回の朗読範囲を倍に増やしてきて。
  26.84  partner.speech                     ゼミの先生が急に次回の朗読範囲を倍に増やしてきて。
  30.16  decision                           ACT_SPEAK
  30.16  reply.start
  30.16  turn.started                       {'kind': 'speech', 'text': ''}
  30.39  tts.request                        [flustered, hurried]えっ、
  30.77  clip.end                           q_zemi
  30.77  play.start                         えっ、
  30.77  step                               barge
  30.78  tts.request                        そんなに急に！？
  30.80  clip.start                         barge
  31.12  tts.request                        <emphasis>無言のまま</emphasis>って、ちょっとびっくりしちゃうよ。
  31.90  yield                              in_gen_barge_in
  31.90  audio.stop
  31.90  play.cancelled
  31.90  turn.ended                         interrupted
  31.90  transcript.ready                   研究室の同期全員で無言のまま目を合わせたんだよね。
  31.90  partner.speech                     研究室の同期全員で無言のまま目を合わせたんだよね。
  32.11  listening.resumed
  33.41  clip.end                           barge
  35.69  decision                           ACT_SPEAK (guard=silence)
  35.69  reply.start
  35.69  turn.started                       {'kind': 'speech', 'text': ''}
  36.15  tts.request                        あはは、急に真面目な話になったね！
  36.58  play.start                         あはは、急に真面目な話になったね！
  36.60  reply.done                         [soft breathy chuckle] [motion:funny]あはは、急に真面目な話になったね！
  36.60  transcript.ready                   赤味噌と白味噌の違いは。
  36.60  partner.speech                     赤味噌と白味噌の違いは。
  40.10  play.end
  40.11  turn.ended                         done
  40.16  listening.resumed
  44.36  step                               gap1
  44.41  clip.start                         gap1
  48.84  clip.end                           gap1
  48.89  clip.start                         sil1
  50.17  clip.end                           sil1
  50.20  clip.start                         cont1
  53.53  clip.end                           cont1
  53.91  decision                           ACT_SPEAK
  53.91  reply.start
  53.91  turn.started                       {'kind': 'speech', 'text': ''}
  54.36  tts.request                        あはは、そんなことまで考えてるんだね。
  54.86  play.start                         あはは、そんなことまで考えてるんだね。
  54.86  tts.request                        でも、たぶん合流できると思うよ！
  55.14  reply.done                         [soft breathy chuckle] [motion:qestion]あはは、そんなことまで考えてるんだね。でも、たぶん合流できると思うよ！
  55.59  transcript.ready                   バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。
  55.59  partner.speech                     バスタ側のエスカレーターを降りたところのコンビニの前あたりで待ってれば合流しやすいかな。
  58.03  play.end
  58.03  play.start                         でも、たぶん合流できると思うよ！
  61.05  play.end
  61.05  turn.ended                         done
  61.11  listening.resumed
  98.59  settle.timeout
  98.59  step                               gap2
  98.62  clip.start                         gap2
 102.60  clip.end                           gap2
 102.65  clip.start                         sil2
 104.92  clip.end                           sil2
 104.97  clip.start                         cont2
 105.03  decision                           ACT_SPEAK (guard=silence)
 105.04  reply.start
 105.04  turn.started                       {'kind': 'speech', 'text': ''}
 105.68  yield                              in_gen_barge_in
 105.68  audio.stop
 105.68  turn.ended                         interrupted
 105.70  listening.resumed
 106.02  transcript.ready                   最近は朝ご飯の時間になると足元まで来て。
 106.02  partner.speech                     最近は朝ご飯の時間になると足元まで来て。
 108.65  decision                           ACT_SPEAK
 108.65  reply.start
 108.65  turn.started                       {'kind': 'speech', 'text': ''}
 108.69  clip.end                           cont2
 109.05  tts.request                        あはは、そんなに優しくしてもらえるなんて幸せだね。
 109.51  play.start                         あはは、そんなに優しくしてもらえるなんて幸せだね。
 109.63  reply.done                         [soft, whisper] [motion:smile]あはは、そんなに優しくしてもらえるなんて幸せだね。
 109.63  transcript.ready                   小さな声で泣きながらすり寄ってくるまでなついてくれたよ。
 109.63  partner.speech                     小さな声で泣きながらすり寄ってくるまでなついてくれたよ。
 113.43  play.end
 113.43  turn.ended                         done
 113.50  listening.resumed
 130.61  end
```

### B/clean

```
   0.00  start
   1.88  step                               q1
   1.89  clip.start                         q_ferry
   2.47  input_audio_buffer.speech_started
   5.48  clip.end                           q_ferry
   5.76  input_audio_buffer.speech_stopped
   5.77  partner.speech                     今度フェリーで島に行こうと思ってんだ。
   5.77  llm.request
   6.16  llm.first
   6.31  tts.request                        [playful, teasing]えっ、
   6.71  tts.request                        フェリーで島！？
   6.80  llm.done                           [playful, teasing]えっ、フェリーで島！？[pause]<emphasis>冒険</emphasis>に行くんだね！ [motion:suprised]
   6.95  tts.request                        [pause]<emphasis>冒険</emphasis>に行くんだね！
   7.18  turn.started                       {'kind': 'speech', 'text': '今度フェリーで島に行こうと思ってんだ。'}
   7.18  play.start                         えっ、
   8.38  step                               bc1
   8.39  play.end
   8.39  play.start                         フェリーで島！？
   8.39  clip.start                         bc_un
   9.11  clip.end                           bc_un
   9.99  play.end
   9.99  play.start                         冒険に行くんだね！
  10.99  step                               bc2
  11.00  clip.start                         bc_tashikani
  11.87  input_audio_buffer.speech_started
  12.16  play.end
  12.16  turn.ended                         done
  12.48  clip.end                           bc_tashikani
  13.36  input_audio_buffer.speech_stopped
  13.36  partner.speech                     確かにね。
  13.36  llm.request
  13.58  llm.first
  13.62  turn.started                       {'kind': 'speech', 'text': '確かにね。'}
  13.62  turn.ended                         skipped
  17.72  step                               q2
  17.74  clip.start                         q_zemi
  18.37  input_audio_buffer.speech_started
  27.48  input_audio_buffer.speech_stopped
  27.48  input_audio_buffer.speech_started
  27.59  partner.speech                     ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。
  28.19  clip.end                           q_zemi
  28.27  input_audio_buffer.speech_stopped
  28.28  partner.speech                     研究室の同期全員で無言のまま目を合わせたんだよね。
  28.28  llm.request
  28.46  llm.first
  28.61  tts.request                        [flustered, hurried]ええっ、
  28.98  tts.request                        倍！？
  29.04  llm.done                           [flustered, hurried]ええっ、倍！？[pause]それはちょっとひどすぎるよ。[motion:suprised]
  29.19  tts.request                        [pause]それはちょっとひどすぎるよ。
  29.69  turn.started                       {'kind': 'speech', 'text': 'ゼミの先生が急に次回の輪読範囲を倍に増やしてきて。\n研究室の同期全員で無言のまま目を合わせたんだよね。'}
  29.69  play.start                         ええっ、
  31.10  play.end
  31.10  play.start                         倍！？
  31.50  step                               barge
  31.52  clip.start                         barge
  32.17  input_audio_buffer.speech_started
  32.19  play.end
  32.19  play.start                         それはちょっとひどすぎるよ。
  32.23  audio.stop
  32.23  play.cancelled
  32.23  turn.ended                         interrupted
  34.11  clip.end                           barge
  34.88  input_audio_buffer.speech_stopped
  34.88  partner.speech                     赤味噌と白味噌の違いは。
  34.88  llm.request
  35.12  llm.first
  35.29  tts.request                        [curious, friendly]うーん、
  35.73  tts.request                        [pause]<slow>色が違うだけじゃなくて、味の深みも全然違うよね。</slow>
  35.81  llm.done                           [curious, friendly]うーん、[pause]<slow>色が違うだけじゃなくて、味の深みも全然違うよね。[motion:qestion]
  36.28  turn.started                       {'kind': 'speech', 'text': '赤味噌と白味噌の違いは。'}
  36.28  play.start                         うーん、
  37.69  play.end
  37.70  play.start                         色が違うだけじゃなくて、味の深みも全然違うよね。
  42.58  play.end
  42.58  turn.ended                         done
  46.92  step                               gap1
  46.94  clip.start                         gap1
  47.76  input_audio_buffer.speech_started
  51.36  clip.end                           gap1
  51.39  clip.start                         sil1
  52.16  input_audio_buffer.speech_stopped
  52.16  partner.speech                     バスタ側のエスカレーターを降りたところのえっと。
  52.16  llm.request
  52.40  llm.first
  52.53  tts.request                        [soft, curious]あ、
  52.67  clip.end                           sil1
  52.71  clip.start                         cont1
  52.80  llm.done                           [soft, curious]あ、そこね。[pause][motion:qestion]それでどうしたの？
  52.84  tts.request                        そこね。
  53.09  tts.request                        それでどうしたの？
  53.16  input_audio_buffer.speech_started
  53.16  tts.failed                         AbortError
  56.03  clip.end                           cont1
  56.88  input_audio_buffer.speech_stopped
  56.89  partner.speech                     コンビニの前あたりで待ってれば合流しやすいかな。
  56.89  llm.request
  57.09  llm.first
  57.27  tts.request                        [calm, composed]了解！
  57.65  llm.done                           [calm, composed]了解！[pause]<emphasis>コンビニの前</emphasis>で待ってるね。[motion:nod]
  57.68  tts.request                        [pause]<emphasis>コンビニの前</emphasis>で待ってるね。
  58.30  turn.started                       {'kind': 'speech', 'text': 'バスタ側のエスカレーターを降りたところのえっと。\nコンビニの前あたりで待ってれば合流しやすいかな。'}
  58.30  play.start                         了解！
  59.75  play.end
  59.76  play.start                         コンビニの前で待ってるね。
  63.12  play.end
  63.13  turn.ended                         done
  67.49  step                               gap2
  67.50  clip.start                         gap2
  68.08  input_audio_buffer.speech_started
  71.47  clip.end                           gap2
  71.52  clip.start                         sil2
  72.36  input_audio_buffer.speech_stopped
  72.36  partner.speech                     最近は朝ご飯の時間になると足元まで来て。
  72.36  llm.request
  72.64  llm.first
  72.77  tts.request                        [playful, teasing]えっ、
  73.15  tts.request                        [pause]<emphasis>足元まで</emphasis>！？
  73.27  llm.done                           [playful, teasing]えっ、[pause]<emphasis>足元まで</emphasis>！？ちょっと距離近くない？ [motion:suprised]
  73.45  tts.request                        ちょっと距離近くない？
  73.77  turn.started                       {'kind': 'speech', 'text': '最近は朝ご飯の時間になると足元まで来て。'}
  73.77  play.start                         えっ、
  73.80  clip.end                           sil2
  73.84  clip.start                         cont2
  74.27  input_audio_buffer.speech_started
  74.53  audio.stop
  74.53  play.cancelled
  74.53  turn.ended                         interrupted
  77.55  clip.end                           cont2
  78.36  input_audio_buffer.speech_stopped
  78.36  partner.speech                     小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。
  78.36  llm.request
  78.54  llm.first
  78.70  tts.request                        [soft, warm]そっか、
  79.07  tts.request                        そんなに[pause]<slow>一生懸命</slow>なんだね。
  79.08  llm.done                           [soft, warm]そっか、そんなに[pause]<slow>一生懸命</slow>なんだね。[motion:smile]
  79.77  turn.started                       {'kind': 'speech', 'text': '小さな声で泣きながら、すり寄ってくるまで懐いてくれたよ。'}
  79.78  play.start                         そっか、
  81.07  play.end
  81.08  play.start                         そんなに一生懸命なんだね。
  83.60  play.end
  83.60  turn.ended                         done
  91.03  end
```
