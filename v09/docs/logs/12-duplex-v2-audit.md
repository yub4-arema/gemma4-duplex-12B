# v09 duplex_v1 自動監査ゲート結果

- **総合判定**: **PASS**
- 件数: `train=5143` / `val=555` / `eval=872`

## Hard Blockers

| 項目 | 判定 | 実測値 | 基準 |
| --- | :---: | --- | --- |
| WAV 整合・デジタルゼロ | PASS | missing=0, bad=0, zeros=0 (max=0.0) | すべて `0` |
| Train/Val/Eval 分離 | PASS | spk=0, dom=0, 8gram=0 | すべて `0` |
| SPEAK vs LISTEN_gap KS検定 | PASS | D=0.049952, p=0.337424 | `p >= 0.05` |
| 音響リーク AUC (5-fold CV) | PASS | speak/gap=0.54381, yield/play=0.53038 | `<= 0.55` |
| 長さリーク AUC (YIELD vs PLAY) | PASS | 0.53108 | `<= 0.62` |
| 話者×ラベル Cramér's V | PASS | train=0.06928, all=0.07733 | `<= 0.08` |
| トークン長・制御ID整合 | PASS | max_len=2435, over=0, bad_ctrl=0, inj=0 | `<= 3800`, 異常 `0` |

## 反テンプレ Hard Blockers

| 項目 | 判定 | 実測値 |
| --- | :---: | --- |
| `T1_exact_duplicates` | PASS | n_responses=0, unique_ratio=1.0, max_count=0 |
| `T2_dummy_strings` | PASS | response_hits=0, history_hits=0 |
| `T3_sentence_reuse` | PASS | n_reused_sentences=0 |
| `T4_slot_skeletons` | PASS | n_repeated_skeletons=0 |
| `T5_near_duplicates` | PASS | dup_pairs=0, pair_ratio=0.0 |
| `T6_affix_boilerplate` | PASS | n_responses=0, prefix10={'text': '', 'count': 0, 'share': 0.0}, suffix10={'text': '', 'count': 0, 'share': 0.0} |
| `T10_long20s_single_script` | PASS | n_long20s=333, n_violations=0 |
| `T11_builder_static_scan` | PASS | n_violations=0 |

## サブタイプ別診断

| Subtype | Count | Speech ms (med) | Pause ms (med) | SNR dB (med) |
| --- | ---: | ---: | ---: | ---: |
| `idle_listening` | 751 | 0.0 | 4292.3 | 28.9 |
| `idle_playing` | 382 | 0.0 | 1998.1 | 28.4 |
| `listen_gap_clean` | 119 | 4840.0 | 440.0 | 29.9 |
| `listen_gap_slice` | 340 | 1402.5 | 420.0 | 29.7 |
| `listen_gap_v5` | 282 | 1782.5 | 420.0 | 28.9 |
| `listen_long20s` | 333 | 22155.0 | 330.0 | 28.1 |
| `listen_mid_cv` | 59 | 1302.8 | 0.0 | 31.8 |
| `listen_mid_tts` | 530 | 1372.6 | 0.0 | 28.8 |
| `play_ambig` | 115 | 230.0 | 0.0 | 28.7 |
| `play_bc_long` | 688 | 1020.0 | 70.0 | 28.9 |
| `play_bc_short` | 307 | 300.0 | 70.0 | 29.1 |
| `speak_cv` | 59 | 2470.0 | 510.0 | 27.6 |
| `speak_general` | 40 | 7955.0 | 945.0 | 30.4 |
| `speak_tts` | 1065 | 2570.0 | 530.0 | 29.1 |
| `tofu_audio_sft` | 194 | 3530.0 | 485.0 | 29.4 |
| `tofulive_audio` | 40 | 7677.5 | 935.0 | 30.9 |
| `yield_barge` | 869 | 615.0 | 10.0 | 29.0 |
| `yield_resume` | 132 | 1909.8 | 210.0 | 29.1 |
| `yield_stop` | 265 | 760.0 | 310.0 | 28.8 |
