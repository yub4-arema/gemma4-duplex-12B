# v09 duplex_v1 自動監査ゲート結果

- **総合判定**: **PASS**
- 件数: `train=5315` / `val=499` / `eval=898`

## Hard Blockers

| 項目 | 判定 | 実測値 | 基準 |
| --- | :---: | --- | --- |
| WAV 整合・デジタルゼロ | PASS | missing=0, bad=0, zeros=0 (max=0.0) | すべて `0` |
| Train/Val/Eval 分離 | PASS | spk=0, dom=0, 8gram=0 | すべて `0` |
| SPEAK vs LISTEN_gap KS検定 | PASS | D=0.049546, p=0.31271 | `p >= 0.05` |
| 音響リーク AUC (5-fold CV) | PASS | speak/gap=0.54643, yield/play=0.51898 | `<= 0.55` |
| 長さリーク AUC (YIELD vs PLAY) | PASS | 0.55512 | `<= 0.62` |
| 話者×ラベル Cramér's V | PASS | train=0.0668, all=0.07329 | `<= 0.08` |
| トークン長・制御ID整合 | PASS | max_len=2164, over=0, bad_ctrl=0, inj=0 | `<= 3800`, 異常 `0` |

## サブタイプ別診断

| Subtype | Count | Speech ms (med) | Pause ms (med) | SNR dB (med) |
| --- | ---: | ---: | ---: | ---: |
| `idle_listening` | 751 | 0.0 | 4292.3 | 28.9 |
| `idle_playing` | 250 | 0.0 | 2972.8 | 28.1 |
| `listen_gap_slice` | 387 | 1415.0 | 420.0 | 29.4 |
| `listen_gap_v5` | 370 | 2045.6 | 420.0 | 28.9 |
| `listen_long20s` | 115 | 21392.2 | 0.0 | 29.1 |
| `listen_mid_cv` | 60 | 1311.9 | 0.0 | 31.5 |
| `listen_mid_tts` | 888 | 1421.4 | 0.0 | 29.1 |
| `play_ambig` | 133 | 230.0 | 0.0 | 28.9 |
| `play_bc_long` | 438 | 800.0 | 40.0 | 28.9 |
| `play_bc_short` | 307 | 300.0 | 70.0 | 29.1 |
| `speak_cv` | 60 | 2510.0 | 510.0 | 28.0 |
| `speak_long20s` | 78 | 22407.7 | 420.0 | 29.7 |
| `speak_tts` | 1072 | 2570.0 | 490.0 | 29.1 |
| `tofu_audio_sft` | 231 | 3560.0 | 490.0 | 29.1 |
| `tofu_text_chat` | 293 | 0.0 | 0.0 | 0.0 |
| `tofu_text_sc` | 47 | 0.0 | 0.0 | 0.0 |
| `tofu_text_skip` | 106 | 0.0 | 0.0 | 0.0 |
| `tofu_text_thinker` | 89 | 0.0 | 0.0 | 0.0 |
| `yield_barge` | 620 | 570.0 | 0.0 | 29.0 |
| `yield_resume` | 152 | 1940.0 | 220.0 | 29.0 |
| `yield_stop` | 265 | 760.0 | 310.0 | 28.8 |
