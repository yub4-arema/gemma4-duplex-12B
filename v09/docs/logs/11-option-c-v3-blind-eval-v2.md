# Option C v3 レポート(duplex_v2 + blind eval_v2)

## 結論

- 凍結バンドル `v09/work/probe_bundles/option_c_v3` は、blind eval_v2(872 クリップ、1 回だけ実行)の全体集計で **Gate 2.5 の 6 指標をすべて通過**した。
- **ただし新規データ(v091_gemini、265 クリップ)だけでは mid_speech が 17.6% で不合格**(上限 10%)。全体の合格は再利用した v1 eval クリップが支えている。
- 新規データでは SPEAK の取りこぼしと早切りも多い(speak recall 68.8%、80 件中 19 件は話し終わる前に発火)。これを測るゲートはない。
- eval_v2 の system prompt は全部、学習で使った 5 種と同じ。未知プロンプトへの汎化は、クリップ側では検証できていない。

## blind eval_v2(実 `DuplexSession` + `OptionCProbe`)

| 指標 | 基準 | 全体 (872) | 新規 v091_gemini (265) | 再利用 v1 eval (607) |
|---|---|---|---|---|
| mid_speech 誤割込み | ≤10% | **8.6%** ✓ | **17.6%** ✗ (15/85) | 2.4% (3/124) |
| speak 遅延中央値 | ≤480ms | **241ms** ✓ | 218ms | 243ms |
| ambient 誤発火 | ≤0.2/分 | **0.0** ✓ (300秒) | 共通 | 共通 |
| yield recall | ≥85% | **89.9%** ✓ | 90.0% (36/40) | 89.9% (107/119) |
| yield 遅延中央値 | ≤600ms | **521ms** ✓ | 586ms | 509ms |
| play_listen 通過 | ≥85% | **89.7%** ✓ | 90.0% (36/40) | 89.6% (86/96) |
| (参考)speak recall | なし | 84.1% | 68.8% (55/80) | 92.9% (130/140) |

確定行動の accuracy 90.0%、macro F1 0.911。speak 遅延は早切りを 0ms として数えた中央値。

### サブタイプ別(正解率)

| 新規 | n | 正解 | 再利用 | n | 正解 |
|---|---|---|---|---|---|
| listen_gap_clean | 60 | 78.3% | listen_mid_tts | 124 | 96.0% |
| listen_long20s | 25 | 92.0% | speak_tts | 140 | 92.9% |
| speak_general | 40 | 65.0% | idle_listening | 96 | 100% |
| tofulive_audio | 40 | 72.5% | idle_playing | 32 | 96.9% |
| play_bc_long | 40 | 87.5% | play_bc_long | 56 | 85.7% |
| yield_barge | 40 | 90.0% | play_bc_short | 40 | 95.0% |
| idle_playing | 20 | 100% | yield_barge / yield_stop | 84 / 35 | 85.7% / 100% |

途切れた AI 発話履歴を持つ idle_playing は 95.2% (20/21)。

### ambient

harness のプロンプトで 0 発火。val 用の未知プロンプト 11 種でも、それぞれ 0 発火。音源は 2〜8 秒の無音・環境音クリップを連結した `ambient_5min.wav`。

### レイテンシと VRAM

| 項目 | 値 |
|---|---|
| プローブ 1 ティック(単体 CPU) | listening 中央値 0.32ms / p95 0.68ms、playing 0.31 / 0.67ms |
| プローブ 1 ティック(eval 中、エンジン同居) | 中央値 0.84ms / **p95 1.29ms**(1ms を超える) |
| `step_audio` 240ms ティック | 中央値 15.1ms / p95 47.4ms |
| VRAM | 1706 → 最大 11251 MiB |
| PyTorch と NumPy の最大差 | listening 7.2e-7、playing 4.8e-7 |

## 凍結した構成

- 特徴量 `pool6_mean_last`([mean6, last6] = 7680 次元)、GRU、ボトルネック 128。
- 各ヘッド 6 本の平均(`bndshift` seed 1–3 + `bnd` seed 1–3)。1 本 1,082,883 パラメータ、重み 52MB。外部 VAD と音響特徴は使わない。
- 学習は train のみ(early stopping に val)。データは多様プロンプト版と初回版の両方(初回版のうち harness の文に似たプロンプトのクリップは除外)。
- SHA-256 は `frozen_sha256.txt`。eval_v2 実行後も一致。

### ヘッド別キャリブレーション(train 話者分割 OOF + val)

| | listening | playing |
|---|---|---|
| bias | IDLE 2.75 / SPEAK 0.0 | IDLE 1.5 / YIELD −1.5 |
| EMA α / confirm | 0.7 / onset 1, speak 1 | 1.0 / yield 1 |
| ゲート指標 | mid 9.6% / 231ms / ambient 0 | recall 88.8% / 567ms / 通過 86.8% |
| 追加ガード | speak recall 89.8%(目標 90%)、早切り 10.7%(目標 10%) | 無音での誤 YIELD 0.17%(目標 5%) |

### 凍結前の live val(未知プロンプト)

mid 7.8%、213ms、ambient 0、yield 88.4% / 579ms、通過 **85.1% (80/94、余裕は 0 件)**、speak recall 85.1%。6 指標とも合格。

## 経緯: system prompt への依存

初回版は学習に 5 種の system prompt しかなく、live val で次の挙動になった。

- 未知の短いプロンプトや空プロンプトで、無音 1250 ティック中 1248 が LISTEN。
- harness の ambient プロンプトで 5 分に 14 回の誤発火。

コーディネーターの承認を得て次を実施した。

1. Claude がプロンプトを手書き(train 34 種 + 空、val 10 種 + 空。harness の文は含めない)。各クリップに無作為に割り当て。
2. train / val の特徴量を再抽出。
3. プロンプトによる平均ずれを学習中に加える augmentation を追加。

### 比較結果

| 比較 | 結果 |
|---|---|
| last1 と pool6(初回版、5 seed) | listening の mid 13.4% と 8.2%。playing の recall 85.5% と 87.1%。pool6 が上 |
| 差分特徴(`h_t−h_{t−1}`、`last−mean`)の追加(多様版) | 改善せず(mid 12.1% / 12.8%、pool6 は 10.1%)。`probe.py` は変更していない |
| GRU と TCN(多様版) | GRU が上(mid 10.1% と 13.5%) |

last1 と MLP は多様プロンプト版では再比較していない。全スクリーニング値は `option_c_v3_results.json`。

## 仕様にない判断(確認してほしい点)

1. **キャリブレーションにガードを追加した。** 3 ゲートだけだと、SPEAK をほぼ出さないか早切りするヘッドが「合格」する。speak recall ≥90%、早切り ≤10%、無音再生中の誤 YIELD ≤5% を加えた。
2. **listening の IDLE bias を 2.75 に固定した。** 2.0 では未知プロンプト `Reply in Japanese.` で 5 分に 21 回誤発火した。値と候補 `H` は live val を見て選んだので、val の未知プロンプトはもう中立な指標ではない。
3. **mmap で常駐する GGUF ページを解放した。** 抽出中にメモリ不足で停止したため、`runtime.py` で解放している。サーバーは未対応で、この PC では約 6GB 多く常駐する。

## duplex_v2 と監査

- 件数: train 5143 / val 555 / eval_v2 872。TTS 820/820(失敗 0)、アラインメント 422 件(失敗 0)。
- `audit_dataset.py` の Hard Blocker はすべて PASS。話者・話題・8-gram の重複 0、KS p=0.337、AC AUC 0.544 / 0.530、長さ AUC 0.531、Cramér's V 0.069(train)/ 0.077(全体)、T1–T6・T10・T11 違反 0。
- データ側の判断:
  - 文末で終わる v1 の gap 行を除外(train 31、val 2)。
  - 話者ごとの LISTEN 比率を上限 53% に調整(train の listen_mid_tts 355、val の long20s 切片 27 を削減)。
  - 話題が重なる val 10 行を除外。
  - eval_v2 は play_ambig / yield_resume / gap_v5 / gap_slice / tofu_audio_sft を含まない。
  - ペアの履歴は Gemini の `topic` をユーザー発話にした。

## 限界

- eval_v2 の再利用分(v1 eval)は、過去のワーカーが診断結果を見ている。
- 音声はすべて TTS か既存コーパスで、実マイクでは未確認。
- 取りこぼした SPEAK が実運用で 2.4 秒の fallback に救われるかは未確認。

## 食い違い(ドキュメント・指示と実コード)

1. `audit_dataset.py` に `--eval-split` はなく `eval.jsonl` しか読まない。eval_v2 を `eval.jsonl` にコピーした作業用ビューで監査した。出力先は `duplex_v1_audit.*` 固定なので、退避して復元した。
2. 監査の KS 検定は `listen_gap_v5/slice` だけを数え、`listen_gap_clean` を含まない。
3. eval の声は 15 ではなく 16(`spk_ev_001`–`016`)。
4. `eval_gates.py` の live replay はプローブを渡せない。`eval_live.py` で同じ手順を再現した(Auditor 側の対応が必要)。
5. `docs/logs/09` に記載済みの不一致(`docs/01` の状態フラグ入力と RMS ゲートは未実装、バンドル形式の記載なし)は残っている。

## 次にやること(提案)

新規データの失敗は `listen_gap_clean`(文の途中の無音で SPEAK)と、新しい話し方の SPEAK 取りこぼしに集中する。どちらも学習データ側の追加が必要。eval_v2 は結果を見たので、改善後の判定には新しい blind セットが要る。

## 成果物(`v09/work/option_c_v3/`、git 追跡外)

`option_c_v3_results.json`、`live_val_H275.json`、`live_eval_v2.json`、`features_{train,val,eval_v2}.npz`、`system_prompts.json`、`extract.py` / `runtime.py` / `v3_common.py` / `v3_search.py` / `finalize.py` / `eval_live.py`。
コミットは `v09/scripts/build_duplex_v2.py` のみ(push していない)。
