# v09 開発計画・ロードマップ (`plan.md`)

**結論**: 初回 v09（LoRA マージ型・Option A）の検証で「会話知能・実人声 CER の崩壊」と「ランタイム／データ欠陥」が確定したため、v09.1 では **純正 Gemma 4 12B QAT モデルの完全凍結＋軽量因果プローブ（Option C）を第 1 候補** とし、未達時のみ段階的に Option B → 修正版 Option A へ進む。

---

## 1. モデル方針（優先順と分岐条件）

純正 `gemma-4-12b-it-qat-q4_0.gguf` は素のままで Common Voice JA CER `0.2292`、Tofulive タグ/skip `1.0`・リーク `0` を達成している。一方、Gemma 4 12B は外部音声エンコーダを持たず全 48 層で音声意味を処理するため、`L0..15` を凍結しても `L16..47` の LoRA マージで音声理解が劣化した（v09 実測 CER `0.7465 / 0.8422`）。

| 優先順 | 方式 | 概要 | 採否・次の分岐 |
| :---: | :--- | :--- | :--- |
| **1（最優先）** | **Option C（凍結 12B＋隠れ状態プローブ）** | 純正 `gemma-4-12b-it-qat-q4_0.gguf` を **完全凍結**（知能・聴取・Tofulive 100% 無劣化、KV に制御トークンを入れない）。240ms ごとの隠れ状態から軽量因果プローブで `{IDLE, LISTEN, SPEAK, YIELD}` を判定 | **現在 RTX 5070 Ti でブラインド検証中**。Gate 2.5 を満たせば本番採用し、応答 SFT なしで Gate 4 へ進む |
| **2（C 未達時）** | **Option B（プローブ時のみ LoRA）** | 判定プローブ時のみ軽量 LoRA を適用し、応答生成時は LoRA を外す（生成知能を完全保持） | Option C が `YIELD` / `PLAYING-LISTEN` 等で天井に当たった場合のみ、まず `llama_set_adapters_lora` の実レイテンシ（`< 45ms`）を検証してから検討 |
| **3（最終手段）** | **修正版 Option A（単一マージ再学習）** | 機械テンプレ全廃・ASR 保持 SFT・正常な Base KL・0.25ep カナリア監視付きで再学習 | Option C・B ともに不採用となった場合のみ実行 |

※ まず実用上確実に動くベースライン（軽量 RMS/CPU VAD ゲート＋非対称ヒステリシス併用）で Gate 0–4 を通し、その実績・データをもとに将来的に純モデル側へ寄せる。

---

## 2. 現在の実装・検証ステータス

| 領域 | 正本 | 実装状態 | 検証状態 | 残課題 |
| --- | --- | --- | --- | --- |
| ランタイム・FSM・サーバー (`src/tofu_duplex/`) | `01` | Option C 本番統合＋異常入力防御 6 件修正完了 | **CPU 359 passed / 3 skipped / 0 failed / 0 xfailed** | 実機 Gate 0–4（Option C v3） |
| データ構築・監査 (`scripts/audit_dataset.py`) | `02` | 反テンプレ Hard Blocker（T1〜T6, T10, T11）実装済み・`build_duplex_v2.py` コミット済み | **`duplex_v2` 全 15 Hard Blocker PASS**（5,143 / 555 / 872） | 必要時、長尺 8 秒発話・言いよどみ学習補強 |
| v09 初回モデル (`run_v09_ep15`) | `03` | 学習・量子化・HF 退避・`gpu02` 撤収完了 | Gate 0/1/2.5 **FAIL**（不採用確定） | 履歴として保持 |
| v09.1 Option C v3 (`probe_bundles/option_c_v3`) | `01`, `03` | `pool6_mean_last` 純 NumPy バンドル凍結完了（52MB・CPU 0.34ms） | **公式 Gate 0 / 1 / 2・2.5 / 3 全 PASS**（cosine `0.999489`・14.2ms・TTS 同居 13.2 GB・CER 劣化 `0.00pt`・F1 `0.911`・実聴 ZIP 作成済み） | Gate 4（`Tofu` `:8083` 統合・10 分耐久） |
| Tofulive 統合（`Tofu` `:8083` / Gate 4） | `01`, `03` | `Tofu` `feat/v09-duplex-option-c` 4 コミット（115/115 PASS）・`server.py` 5 修正完了 | **UNCONFIRMED（未確定）**: 3 回目 10 分完走（例外/5xx/切断/KV 破綻 0・VRAM 13.7 GB 安定）、4 回目は低 RAM 停止 | 再生中無音 YIELD 抑止・無音 P0-3 スキップ・本番 `tofu.md` プロンプト対応（v4）→ 最終 10 分耐久＆`:3137` 実機確認 |

---

## 3. ロードマップ

1. **ランタイム確定（完了）**: Maker/Auditor 分離で 14 件のランタイム欠陥修正＋FSM/サーバー回帰テスト（200 passed / 0 failed）を `v09` へ統合済み。
2. **Option C 採否判定（進行中）**: 凍結 Gemma 4 12B QAT 隠れ状態プローブのブラインド Gate 2.5 結果で Option C 本番採用か Option B 検証かを確定し、`01` のプロトコル正本を固定。
3. **データ刷新と監査通過**: 機械テンプレを全廃し、LLM（コスト効率の高い Web Gemini Task を主力候補とし、作成元は限定しない）または人間・実コーパスで `listen_long20s`・`idle_playing`・対照 `EVT_PLAYING` 等を刷新、`audit_dataset.py` 全 Hard Blocker PASS を確認。
4. **Gate 0–3 合格＆音声実聴レビュー**: 採用モデルで Gate 0–3 を全 PASS させ、音声実聴レビューパックで人間感覚の自然さを最終確認。
5. **Gate 4（Tofulive 統合・10 分耐久）**: `C:\Users\tsuch\dev\tofu\Tofu` へ統合し、`speech.exe`・`AudioCapture.cs`（16kHz）同居で 10 分連続耐久試験を実施。
6. **v09.2（将来拡張）**: 現行 4 クラスで Gate 0–4 を完走した後、「うなずき・相槌生成（`ACT_BACKCHANNEL` 等）」を拡張実装する。

---

## 4. 開発・監査体制（Maker / Auditor 分離）

- **設計・方針判断**: モデル方針・アーキテクチャ決定と進捗統括。
- **実装（Maker）**: `v09/src/`・`v09/train/`・データ生成スクリプトを担当。`v09/tests/`・`v09/scripts/audit_dataset.py`・`v09/scripts/eval_gates.py` は原則編集しない。
- **監査・テスト（Auditor）**: テストコード・反テンプレ監査・評価ハーネスを専任管理し、決定論的な状態空間検査・AST 静的検査で回帰や仕様迂回を機械的に遮断する（詳細は [../../AGENTS.md](../../AGENTS.md)）。
