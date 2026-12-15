# v09 開発計画・ロードマップ (`plan.md`)

**結論**: **`v0.9.0`（単体フルデュプレックス音声対話基盤）を完了**。純正 Gemma 4 12B QAT（`Q4_0`）を完全凍結し、隠れ状態 GRU プローブ **Option C v4**（`LISTENING: v3` / `PLAYING: v4`）＋全層 AST/FSM 監査済みランタイム（**`659 passed / 0 failed / 0 xfailed`**）で、実機 `/talk` の自然会話・連続割り込み（`playing_barge_in` / `in_gen_barge_in`）を確立した。次は **`v0.9.1`（相槌・自発会話・継続発話もできるシンプルな会話システムモデル）** へ進む。

---

## 1. モデル構成・採用方針（3 層分離）

純正 `gemma-4-12b-it-qat-q4_0.gguf` は素のままで Common Voice JA CER `0.2292`、Tofulive タグ/skip `1.0`・リーク `0` を達成している。一方、初回 v09（Option A：LoRA マージ）は音声理解が劣化したため不採用とし、**Option C（凍結 12B＋隠れ状態プローブ）を本番採用**した。

| 層 | 現在の正本（`v0.9.0`） | 採用・更新方針 |
| :--- | :--- | :--- |
| **① Base Backbone（凍結）** | 純正 `gemma-4-12b-it-qat-q4_0.gguf` + `mmproj-BF16.gguf` | 完全凍結（知能・聴取・Tofulive 無劣化）。HF 直接取得＋SHA256 照合 |
| **② Turn Probe（軽量 GRU）** | **`option_c_v4`**（`LISTENING: v3` / `PLAYING: v4`、6-member 純 NumPy GRU） | `eval_v2` Gate 2.5 全 6 項目 PASS（F1 `0.9096`）。`v5` は 5/6 FAIL で不採用、`v4` を継続 |
| **③ Duplex Runtime + Persona** | `v09/src/tofu_duplex/`（FSM・`ListeningGuard`・ターン跨ぎ反復ペナルティ・生音声 3 ターン窓・丸コピー/逃避検疫） | キャラはプロンプト差替のみ（モデル非依存）。全層 AST 防火壁・結合 FSM 全探索で不変条件を機械検証 |

---

## 2. 現在の実装・検証ステータス（`v0.9.0` 完了時点）

| 領域 | 正本 | 実装状態 | 検証状態 | 残課題 |
| --- | --- | --- | --- | --- |
| ランタイム・FSM・サーバー (`src/tofu_duplex/`) | `01` | Option C v4 本番統合・ターン跨ぎ反復ペナルティ・生音声 3 ターン窓・丸コピー/逃避検疫・B1〜B8/F1 修正・`/talk` UI（`-NoTts` 自動ミュート、EC/NS/AGC トグル）完了 | **CPU 659 passed / 0 failed / 3 skipped / 0 xfailed**（全層 AST 防火壁＋結合 FSM 全探索） | `v0.9.1`: 相槌・自発会話・継続発話の追加 |
| Turn Probe (`option_c_v4`) | `01`, `03`, `logs/21` | `LISTENING: v3` / `PLAYING: v4` 凍結済み（`v5` は不採用で `v4` 継続） | **公式 Gate 0–3 全 PASS**（`eval_v2` 6/6 PASS、F1 `0.9096`、連続割り込み `57/60`、相槌誤停止 `0/40`） | 将来、実録長文・実咳データ調達による `LISTENING` 強化 |
| 実機 `/talk` 検証 | `logs/22` | ヘッドホン加工 OFF・`-NoTts` および TTS ON 実機動作確認済み | `-NoTts` 12+5 ターン、TTS ON 割り込み 7 回込み 12 ターンともコピー 0・逃避 0・無音暴走 0 で完走 | 前置き後の自動継続・無音時の自発会話（`v0.9.1`） |
| データ構築・監査 (`scripts/audit_dataset.py`) | `02` | 反テンプレ Hard Blocker（T1〜T6, T10, T11）実装済み・`duplex_v2` 完備 | `duplex_v2` 全 15 Hard Blocker PASS（5,143 / 555 / 872） | `v0.9.1` 用の相槌・自発会話データ設計 |
| Tofulive 統合（`Tofu` `:8083`） | `01`, `03`, `logs/14` | `Tofu` `feat/v09-duplex-option-c` 実装済み（115/115 PASS） | `v0.9.0` 修正反映後の最終統合耐久は未実施 | `v0.9.1` 完了後に配信統合へ接続 |

---

## 3. ロードマップ

1. **`v0.9.0`（完了・タグ固定）**: 凍結 Gemma 4 12B + Option C v4 + 全層 AST/FSM 監査済みランタイムによる単体フルデュプレックス音声対話基盤の完成（`659 passed / 0 xfailed`、実機割り込み完走）。※重みの外部公開（GitHub Release）は `v0.9.1` 以降に実施。
2. **`v0.9.1`（次マイルストーン：相槌・自発会話・継続発話＋視覚入力）**:
   - **相槌（Backchannel）**: ユーザーの長話中や区切りに自然な短い相槌を入れられるシンプルな機構（`ACT_BACKCHANNEL` または軽量判定＋非破壊割り込み設計）。
   - **自発会話・継続発話**: 「説明しますね」等の前置きで止まらず中身まで話し切る制御、および無音が続いたときに自分から続きを話す／話題を振る自発トリガー。
   - **視覚入力（マルチモーダル拡張）**: 凍結 Gemma 4 12B＋`mmproj` のネイティブ画像入力を活かし、画面／カメラ映像を見ながら音声会話・自発反応できる構成。
   - **公開可能なシンプル会話システムモデル**としてパッケージ・プローブ重みのリリース準備。
3. **`v0.10`（配信統合・長尺/実咳強化）**:
   - `C:\Users\tsuch\dev\tofu\Tofu` 本番統合（Thinker・コメント `/v1/judge`・`speech.exe`・16kHz 音声同居での最終 Gate 4 10 分耐久）。
   - 実録長文＋実咳コーパスを用いた `LISTENING` プローブ刷新。

---

## 4. 開発・監査体制（Maker / Auditor 分離）

- **設計・方針判断**: モデル方針・アーキテクチャ決定と進捗統括。
- **実装（Maker）**: `v09/src/`・`v09/train/`・データ生成スクリプトを担当。`v09/tests/`・`v09/scripts/audit_dataset.py`・`v09/scripts/eval_gates.py` は原則編集しない。
- **監査・テスト（Auditor）**: テストコード・反テンプレ監査・評価ハーネスを専任管理し、**全層 AST 防火壁（`v09/src/` 含む）**・**結合状態空間の決定論的 FSM モデル検査**・`xfail` 放置禁止で回帰や仕様迂回を機械的に遮断する（詳細は [../../AGENTS.md](../../AGENTS.md)）。
