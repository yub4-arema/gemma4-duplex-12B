# トウフの声の採用履歴

2026-12-12 時点。`voice/` と `voice/compare-20261212/` はこのリポジトリの外（`dev/tofu/voice/`）にある。記録で確かめられないことは「不明」と書く。

## 現在の決定（2026-12-12、オーナー）

- 配信と Discord のトウフの声は、**Irodori-TTS v5 Small (RF) + 学習済み Speaker Inversion**（`irodori-tts-v5:q8_0`、steps 16、`voice/tofu-v5.voice.gguf`）。
- **学習データの素材づくりはゼロショット可。**
- `v08_1/PHASE2.md` の同日の記録には「ゼロショットは使わない」とある。上の決定が配信・Discord の声と素材づくりを分けたもの。

## 学習に使った音声

| 音声 | 中身 | 出どころ |
|---|---|---|
| `voice/script.tsv`（2026-11-08） | 読み上げる台詞 | — |
| Drive `tofu_drives/voice/materials/ver0.0.0/`（44 本、48 kHz、2026-11-08） | **元の音源**（2026-12-12 にオーナーが場所を指定） | 誰が何を使って作ったかは不明 |
| `voice/sample/*.m4a`（30 本、2026-11-08） | 台詞ごとの録音。ファイルに Android の版の情報がある。番号は `dataset` と対応するが、全部はそろっていない | 誰の声か、何で作った声かは不明 |
| `voice/dataset/`（44 本、16 kHz、計 311.2 秒） | 学習用の音声と文字起こし | 上の Drive の音源と番号・長さ・波形がほぼ一致（3 本を照合、相関 0.93〜0.97）。16 kHz に変換したものとみられるが、手順の記録はない |
| `voice/source-a-sidon/`（44 本、48 kHz） | Sidon (`sarulab-speech/sidon-v0.1`) で復元した音声 | `dataset` と同じ台詞 |

## Speaker Inversion の学習（どれも 3000 step、batch 16、lr 1e-2、seed 0）

| 日付 | 学習データ | できた声 | 扱い |
|---|---|---|---|
| 2026-11-08 | `voice/train/`（44 件） | `tofu.voice.gguf` | 2026-12-07 より前の版。作り方との対応はファイル日時からの推定 |
| 2026-11-08 | ノイズを消した音源（詳細は不明） | `tofu-enhanced.voice.gguf` | 聞き比べてノイズが消えたので採用（Tofu `a72aa91`）。ファイルは今はない |
| 2026-12-07 | a-sidon の 44 件 | `tofu-a-sidon.voice.gguf`（speech.cpp、v4.1） | 採用（Tofu `6844399`）。`tofu-llm` の v0.6 用スクリプトは今もこれを指す |
| 2026-12-08 | a-sidon の 44 件（v5 Small RF） | `tofu-v5.speaker.safetensors` → `tofu-v5.voice.gguf`（md5 `72fb3419…`、変換は 12-12） | **現在の声** |

## 音の復元・ノイズ除去の比較（2026-12-04〜05、`voice/v0.1.0/`）

| 方式 | 結果 |
|---|---|
| a-sidon | 採用（上の表） |
| b-reuse-sidon、apbwe-raw、apbwe-reuse、mossformer-raw、mossformer-reuse、resemble-raw、resemble-reuse | 不採用。理由は不明（残っているのは `metadata.csv` だけ） |

## 合成の方式の移り変わり

| 時期 | 方式 | 扱いと理由 |
|---|---|---|
| 2026-11 | speech.cpp の irodori-tts（v4.1）+ 学習済みの声 | 2026-12-09 に Python の v5 へ |
| 2026-12-09 | Irodori-TTS v5 Small（Python、INT8、`scripts/irodori_server.py`）+ SI | 2026-12-12 に speech.cpp へ。スクリプトは残している |
| 2026-12-12 | speech.cpp の v5 MF（ゼロショット、参照音声から声を作る） | **不採用**。同じ日にオーナーが「全部 v5 Small にする」と決めた（Tofu `4de3d6d` → `398ae82`） |
| 2026-12-12〜 | speech.cpp の v5 Small RF + 学習済み SI | **採用** |

VM の Discord bot は CPU で動くので、Python の v5 Small（`irodori_v5_server.py`、INT8、10 step）のまま。speech.cpp は CPU では遅かったため統一していない。

## MF の比較で分かったこと（`voice/compare-20261212/`）

- 速さ（`RESULT.md`）: 旧 v5 Small (INT8、16 step) 0.73〜0.77 秒、v5 MF は 16 step で 0.13〜1.14 秒、4 step で 0.11〜0.42 秒。この比較では人が聞いて評価していない。
- ノイズ（`FIX_RESULT.md`）: 16 kHz の `dataset` の音声から声を作ると、50〜150 Hz のうなり（約 -31 dBFS）が出た。48 kHz の a-sidon から作ると -62〜-66 dBFS まで下がった。モデル・GPU・精度・step は原因ではなかった。
- SI は公式には RF 用で、MF の公式の使い方は参照音声（ゼロショット）。SI を MF 用に変換した `tofu-v5-mf.voice.gguf` は公式外の組み合わせで、戻し用に残している。
- MF の参照音声の候補（a-sidon から作った F1・F2）は使わなかった。
- `tofu-mf-v41.voice.gguf` と `tofu-v5-mf-20261212.voice.gguf` は中身が同じ（md5 `11a401aa…`）。そうなった理由は不明。

## v5 Small + SI の実測（`voice/compare-20261212/si-v5small/RESULT.md`）

- steps 16、seed 2、`GGML_VK_DISABLE_COOPMAT2=1`: 9 字 0.15 秒、31 字 0.50 秒、36 字 0.53 秒。VRAM は約 2.0 GB 増。無音部の床は -60〜-66 dBFS。
