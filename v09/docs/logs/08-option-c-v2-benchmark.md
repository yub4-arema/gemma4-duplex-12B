# Option C プローブ v2 — blind Gate 2.5 結果

## 結論

- **Gate 2.5 は blind `eval` で不合格**。凍結した 5 候補すべてが落ちた。
- 本命 A（`audio_emb` のみ）の不合格は `mid_speech` 0.1864（≤0.10）と `yield_recall` 0.825（≥0.85）の 2 項目。残り 4 項目は合格。
- `val→eval` の過学習ギャップは**解消していない**。LISTENING 側の `mid_speech` は val 0.072 → eval 0.186。
- `mid_speech` の悪化は `listen_gap_v5` に集中している。このサブタイプを除くと eval 0.066（診断値であり、公式の Gate 値ではない）。
- 音響 4 特徴（`+ac`）を足すと eval は悪化した。`audio_emb` 単独を推す。
- プローブ遅延は、A の PLAYING 側が CPU 中央値 1.18 ms で **1 ms 未満を満たさない**。

## 1. Gate 2.5（6 指標）

候補は `eval` を開く前に固定した。`eval` の実行は 1 回だけ。

| 候補 | split | mid_speech ≤0.10 | speak_med ≤480 | ambient ≤0.2 | yield_recall ≥0.85 | yield_med ≤600 | play_listen ≥0.85 | Macro F1 | 合否 |
|---|---|---:|---:|---:|---:|---:|---:|---:|:-:|
| **A** audio・プール校正（本命） | val | 0.0719 | 200 | 0.00 | 0.8769 | 561 | **0.8125** | 0.9216 | ✗ |
| | eval | **0.1864** | 221 | 0.00 | **0.8250** | 569 | 0.8596 | 0.8948 | ✗ |
| **B** audio+ac・プール校正 | val | 0.0719 | 206 | 0.00 | 0.8769 | 541 | **0.7812** | 0.9157 | ✗ |
| | eval | **0.2161** | 235 | 0.00 | **0.8417** | 572 | **0.8246** | 0.8727 | ✗ |
| **C** A と同じモデル・val のみ校正 | val | 0.0791 | 153 | 0.00 | 0.8769 | 537 | 0.8594 | 0.9320 | ✓ |
| | eval | **0.2246** | 159 | 0.00 | **0.7917** | 520 | 0.8684 | 0.8829 | ✗ |
| **D** 旧 GRU-256・プール校正 | val | 0.0863 | 200 | 0.00 | 0.8923 | 560 | **0.7500** | 0.9089 | ✗ |
| | eval | **0.1949** | 244 | 0.00 | **0.8333** | 529 | **0.8070** | 0.8794 | ✗ |
| **E** 診断: `play_ambig` を除いて校正 | eval | **0.1864** | 221 | 0.00 | **0.8250** | 569 | 0.8596 | 0.8982 | ✗ |

参考（前回プロトタイプ、`step2c`）:

| モデル | split | mid_speech | speak_med | ambient | yield_recall | yield_med | play_listen | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `audio_emb_gru` | val | 0.0863 | 247 | 0.00 | 0.7846 | 594 | 0.9062 | 0.9008 |
| | eval | 0.1822 | 259 | 0.00 | 0.7500 | 567 | 0.9211 | 0.8848 |
| `audio_emb+ac_gru` | val | 0.0863 | 167 | 0.00 | 0.8615 | 538 | 0.8594 | 0.9195 |
| | eval | 0.2076 | 145 | 0.00 | 0.7583 | 504 | 0.8684 | 0.8808 |

- プール校正の候補の val 値は、val 455 クリップが校正集合 5,200 に含まれるので完全な未見ではない。C の val 値は完全な in-sample。
- プール校正集合（話者分割 OOF + val）での A: mid 0.089 / yield_recall 0.854 / play_listen 0.856 / yield_med 567。eval との差は PLAYING 側で −0.029 / +0.004 / +2 ms、LISTENING 側の mid は +0.098。
- val のみの校正（C）は val で全合格するが、eval の yield_recall が 0.877 → 0.792 に落ちる。

## 2. 手順

- 学習の勾配更新は `train` のみ。early stopping は `val`。
- 閾値は `train` の話者分割 5-fold OOF と `val` を合わせて校正した（どの予測も、その話者を学習していないモデルのもの）。
- 校正の範囲: bias −3.0〜+2.0（0.25 刻み、状態ごと）、logit EMA α ∈ {1.0, 0.7, 0.5}、onset / speak / yield の確認 tick ∈ {1, 2}。
- 目的関数: 6 指標の正規化マージンの最小値を最大化し、同点は確認済み行動の Macro F1。
- 判定は `eval_gates.py` の FSM（`_run_streaming_fsm` / `_confirmed_action`、S7 onset 規則込み）をそのまま呼んだ。校正用の numba 版との差は全候補で 0。
- 1 tick ずつのストリーミング出力とバッチ出力の差は最大 0.0007（数値誤差の範囲）で、因果性を確認した。

### 選定規則の弱点（eval 実行後に気づいた。直して再実行はしていない）

最小マージンを LISTENING と PLAYING の全体で取ったため、律速の PLAYING（A で 0.12）より良い LISTENING 設定はすべて同格になり、F1 で選ばれた。その結果 A の校正時 `mid_speech` は 0.089 で、目安の ≤0.06 より基準の近くにある。LISTENING 単独のアンサンブル評価では 0.057 の設定があった。ヘッドごとに独立してマージンを最大化すべきだった。これで eval が通るかは未検証。

## 3. 比較実験（`train` / `val` のみ）

単独 seed の 41 条件と `gru` を比較した。全数値は `option_c_v2_results.json` の `screening_train_oof_plus_val`。

| 構成（LISTENING acc / PLAYING yield_recall） | CE | 境界重み+LS | +ac | 境界+ac |
|---|---|---|---|---|
| MLP（時系列なし） | 0.862 / 0.851 | 0.883 / 0.841 | 0.862 / 0.854 | 0.878 / 0.851 |
| Delta-EMA（指定どおり 4×3840） | 0.877 / 0.825 | 0.898 / 0.820 | 0.906 / 0.837 | 0.903 / 0.843 |
| Delta-EMA（射影後に差分、約 0.56M） | 0.888 / 0.837 | 0.908 / 0.824 | 0.893 / 0.842 | 0.909 / 0.820 |
| GRU-128 | 0.911 / 0.838 | 0.907 / 0.808 | 0.924 / 0.835 | 0.929 / 0.828 |
| TCN-128 | 0.902 / 0.831 | 0.908 / 0.831 | 0.901 / 0.851 | 0.912 / 0.835 |

- **境界重み+label smoothing**: LISTENING は概ね改善、PLAYING は悪化。2 つは分離して試していない条件が多い。
- **noise 増強**: PLAYING では入れない方が良かった（yield_recall は MLP 0.851→0.854、TCN 0.831→0.847、GRU 0.838→0.842）。
- **正規化・dropout・bottleneck 幅・weight decay**: 差は小さい。per-dim z-score はやや悪い。yield 765 クリップの標準誤差は約 0.013 で、多くの差はその範囲内。
- **5-seed アンサンブル**: PLAYING で校正集合の 3 指標（yield_recall ≥0.85、yield_med ≤600、play_listen ≥0.85）を満たしたのは、混成（MLP×2 + TCN×2 + GRU×1、noise なし）だけだった。余裕は小さい（0.854 / 567 / 0.856）。

## 4. 凍結した候補と遅延

| 候補 | LISTENING | PLAYING | パラメータ計 | CPU 中央値 ms（L / P、4 threads） | p99 ms（L / P） |
|---|---|---|---:|---|---|
| A | `gru_bnd` ×5 | 混成 ×5 | 5.73M | 0.72 / **1.18** | 1.22 / 1.52 |
| B | `gru_bnd_ac` ×5 | `mlp_bnd_ac` ×5 | 5.46M | 0.73 / 0.58 | 1.07 / 0.92 |
| D | GRU-256 単体 | GRU-256 単体 | 2.76M | 0.16 / 0.15 | 0.29 / 0.32 |

- 未最適化の PyTorch で 5 モデルを順に実行した値。llama.cpp / TTS と同居させた状態では測っていない。
- 外部 VAD は使っていない。

## 5. サブタイプ別（blind `eval`、候補 A と B）

| subtype（正解） | n | A 正解率 | A の誤り内訳 | B 正解率 | A の val 正解率（n） |
|---|---:|---:|---|---:|---|
| listen_mid_tts（LISTEN） | 126 | 0.960 | SPEAK 4, IDLE 1 | 0.960 | 0.984 (64) |
| listen_gap_slice（LISTEN） | 45 | 0.822 | SPEAK 8 | 0.733 | 0.955 (22) |
| **listen_gap_v5（LISTEN）** | 55 | **0.418** | **SPEAK 32** | 0.382 | 0.771 (35) |
| speak_tts（SPEAK） | 146 | 0.973 | LISTEN 4 | 0.980 | 0.962 (78) |
| tofu_audio_sft（SPEAK） | 30 | 1.000 | — | 1.000 | 1.000 (18) |
| yield_resume（LISTEN / SPEAK） | 10 / 10 | 1.000 / 1.000 | — | 1.000 / 1.000 | 1.000 / 1.000 (6 / 6) |
| idle_listening（IDLE） | 96 | 1.000 | — | 1.000 | 1.000 (55) |
| idle_playing（IDLE） | 32 | 1.000 | — | 1.000 | 0.944 (18) |
| play_bc_short（LISTEN） | 40 | 0.950 | IDLE 2 | 0.750 | 0.909 (22) |
| **play_bc_long（LISTEN）** | 56 | **0.750** | YIELD 14 | 0.714 | 0.781 (32) |
| play_ambig（LISTEN） | 18 | 0.889 | YIELD 2 | 0.611 | 0.600 (10) |
| yield_stop（YIELD） | 35 | 1.000 | — | 1.000 | 0.950 (20) |
| **yield_barge（YIELD）** | 85 | **0.753** | LISTEN 20, IDLE 1 | 0.777 | 0.844 (45) |

`speak_cv` と `listen_mid_cv` は `eval` に存在しない。

### `play_ambig` の有無（診断のみ。公式の Gate 2.5 ではない）

| 候補 A | play_listen | yield_recall | yield_precision | yield_F1 | yield_med |
|---|---:|---:|---:|---:|---:|
| `play_ambig` あり（n=114） | 0.8596 | 0.825 | 0.861 | 0.843 | 569 |
| `play_ambig` なし（n=96） | 0.8542 | 0.825 | 0.876 | 0.850 | 569 |

`play_ambig` はボトルネックではない。除いて校正しても（E）、Gate の 6 指標は A と同じだった。

### `listen_gap_v5` の診断（eval 実行後。モデルにも閾値にも反映していない）

| split | n | 聞こえる部分の平均字数 | 文末らしい形で切れる割合（簡易な正規表現判定） |
|---|---:|---:|---:|
| train | 280 | 11.8 | 10% |
| val | 35 | 12.1 | 6% |
| eval | 55 | 17.5 | 33% |

- eval で文末らしい 18 件中 14 件が誤 SPEAK、その他は 37 件中 18 件。
- 例: 「最近さ、スマホのバッテリーがすぐ減るんだよね」「そうしてみるわね」。後ろに続きがあることは、因果的な入力だけでは分からないと考えられる。
- 文末らしくない件も半分近く誤るので、これだけでは説明できない。未知話者の影響との切り分けはできていない。
- 同じ判定を `listen_gap_slice` に使うと、文末らしい 3 件はすべて誤 SPEAK、その他は 42 件中 5 件。

## 6. `step2c_train_eval.py` / `eval_gates.py` / ランタイムの食い違い

1. `step2c` は確認済み行動の採点をしていない。tick 列に LISTEN があればクリップを LISTEN とする。`eval_gates` は speech latch で判定する。影響は Macro F1 とクラス別 F1 で、Gate の 6 指標には出ない。
2. `step2c` には S7 の playing onset 規則（`_playback_speech_confirmed`）がない。影響範囲は 1 と同じ。
3. 校正の探索が違う。`eval_gates` は onset / speak / yield が 1〜3 で、IDLE bias を両状態で共有する。`step2c` と v2 は状態ごとに別の bias を使う。**ランタイムの `SessionConfig.decision_bias` は 1 組なので、統合には状態ごとの bias が必要。**
4. ambient はキャッシュ済みクリップ特徴を並べた擬似ストリームで、連続音声をエンコーダに通していない。実セッションは発火後に `start()` し直すが、プローブの状態は持ち越して評価している。
5. ランタイムは発話前の IDLE tick で音声 span を破棄する（`_drop_idle_span`）。特徴抽出はクリップ全体を 1 span で読むため、実機の埋め込みは異なる。**この条件での再評価が必要。**
6. `step2b` の `idle_playing` 履歴の補正は train / val だけに適用され、eval には適用されていない。

## 7. blind の扱いと残作業

- 今回の課題設定は、前回プロトタイプの eval 結果を踏まえて作られている。
- 凍結前に eval のメタデータ（サブタイプ件数、話者の重なり）を表示した。特徴量、ラベル別の挙動、予測は見ていない。
- 凍結と 1 回の実行の後に、eval の本文と予測を診断した。**今後この知見を使うなら、この eval は開発セット扱いになり、新しい holdout が必要。**

次に判断が要る点:

1. `listen_gap_v5` の eval 側で、文として完結している切れ目を LISTEN 正解にするのが仕様どおりか。
2. 校正規則をヘッドごとのマージン最大化に変えるか（新しい holdout で検証する）。
3. `yield_barge` の recall（0.75）と `play_bc_long` の誤 YIELD（25%）の改善。閾値ではトレードオフになる。

## ファイル（すべて `v09/work/option_c_exp/`、追跡外）

- `v2_common.py` / `v2_search.py` / `v2_ensemble.py` / `v2_finalize.py` / `v2_eval.py`（再実行を拒否する） / `v2_latency.py` / `v2_diag.py` / `v2_build_results.py`
- `candidates.json`、`best_probe_v2/<候補>/{members.pt, calibration.json}`
- `option_c_v2_results.json`、`option_c_v2_eval_raw.json`
