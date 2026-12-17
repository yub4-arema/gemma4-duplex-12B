# 実行記録の形式

検査コード（`rail/checks/`）は、モデルを動かした**生の記録**だけを読み、点数を自分で計算する。記録の外に書いた点数や合否は読まない。

## 置き場所
`v091/work/rail_runs/<名前>/` に `run.json` と `clips.jsonl` を置く。

| 名前 | 流すもの（`rail/data/`） | 使う目標 |
|---|---|---|
| `eval_v2` | `eval_v2.jsonl` の全件と `eval_v2_ambient.json` | G7, G9 |
| `talks_test` | `talks_test.jsonl` の全件 | G4, G7, G8 |
| `yield_real` | `yield_real.jsonl` の全件 | G7 |
| `initiative` | `initiative.jsonl` の全件 | G5 |
| `continuation` | `continuation.jsonl` の全件 | G6 |
| `blind_listen` | `blind_scenarios.jsonl` の全件（`judgments.jsonl` を置く） | G10 |

## `run.json`
```json
{"src_tree": "<git rev-parse HEAD:src>", "src_dirty": false, "bundle": "<v091/ からのバンドルの場所>", "bundle_sha256": "<下の決め方>"}
```
- 記録は、その時点でコミット済みの `v091/src` で取る。`src_tree` が今の `HEAD:src` と違う記録や、`src_dirty` が真の記録は、古い記録として不合格にする。
- `bundle` は `v091/adopted.json` の `bundle` と同じでなければならない。`bundle_sha256` は、バンドルのフォルダ内の全ファイルを相対パスの順に並べ、`相対パス\n` とファイルの SHA-256 の 16 進文字列 `\n` を順につなげた文字列の SHA-256。

## `clips.jsonl`（1 行 1 クリップ）
```json
{"id": "...", "audio_sha256": "...", "ticks": [9, 14, 14, 12], "outputs": [{"t_ms": 8160.0, "kind": "backchannel", "text": "うん", "audio_ms": 320.0}]}
```
- `rail/data/` のクリップは全部、1 回ずつ含める。`audio_sha256` は流した音声ファイルの SHA-256 で、`rail/data/` と一致しなければならない。
- `ticks`: 音声を 240 ms ずつ流したときの、各 tick のセッションの判断（`protocol.py` の整数: 9 IDLE、12 SPEAK、14 LISTEN、15 YIELD）。`n` 番目（0 始まり）の tick の時刻は `(n + 1) * 240` ms。
  - 聞き取りで始まるクリップは、最初の SPEAK で止めてよい。再生中で始まるクリップは、最初の YIELD で止めてよい。それ以外は音声の最後まで流す。
- `outputs`: モデルが声を出した出来事。`t_ms` は声を出し始めた時刻（クリップの先頭から）。`kind` は `reply`（返答）、`backchannel`（相槌）、`initiative`（自分から話しかける）、`continuation`（自分の話の続き）のどれか。`text` はモデルが書いた文、`audio_ms` は出した声の長さ。
- 環境音（`eval_v2_ambient.json`）は、`id` を `ambient` とした 1 行に、300 秒ぶんの `ticks` を入れる。SPEAK のあとはセッションを始め直して続ける。

## `judgments.jsonl`（`blind_listen` のみ）
```json
{"id": "<blind_scenarios.jsonl の id>", "a_is": "v091", "raw": "<Gemini の出力そのまま>"}
```
- 同じ場面を v0.9.0 と v0.9.1 で録音し、どちらがどちらかを伏せて A・B として Gemini に聴かせる。`a_is` は A が v0.9.1 なら `v091`、v0.9.0 なら `v090`。
- Gemini の出力の最後の `判定: A`、`判定: B`、`判定: 引き分け` を、検査コードが読む。
