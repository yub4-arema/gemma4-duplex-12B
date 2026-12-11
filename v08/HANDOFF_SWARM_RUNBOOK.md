# Tofu-LLM v0.8 引き継ぎ兼 Web Gemini Task Swarm 運用ランブック

最終更新: 2026-12-11 (JST)  
リポジトリルート: `C:\Users\tsuch\dev\tofu\tofu-llm`

このドキュメントは、別の Web Gemini Task モード AI（または OpenCode 経由の新しいセッション）が **これまでの設計原則・Swarm 運用ルール・独立監査体制・反省点をそのまま維持して** Tofu-LLM v0.8 本番データセット構築を再開するための運用憲法兼ハンドオフ手順書です。

---

## 1. プロジェクト前提と絶対制約（Tofu-LLM v0.8）

- **目標**: Gemma 4 12B・VADレス Lv.1 全二重日本語音声対話モデル（Protocol v3、初回発話レイテンシ目標 `<= 600ms` / `500ms` 狙い）の本番規模データセット構築・監査・学習準備。
- **完全隔離ルール（`v08/README.md` 準拠）**:
  - `tofu_llm_imported: false`（v0.1〜v0.7 の `tofu_llm.*`・旧データ・`scripts/*v07*` を一切 import / 参照しない）
  - `zero_shadow_vad: true`（RMS しきい値・Silero VAD 等の影の VAD を一切入れない）
  - レガシー `<unused0..2>` / `VOICE_*` トークン完全禁止
  - Gate 0–4 全通過＋再現ログ＋全尺人間聴取が完了するまで「完成」「実用可能」「実戦レベル」と宣言しない
- **監査・テスト基準の絶対厳守**:
  - `v08/scripts/audit_v08_dataset.py` のゲート基準（`max_auc=0.55`, `ks_alpha=0.01`, `max_cramers_v=0.05`, `eval_8gram_leak_turns=0`, `digital_zero=0`）は **絶対に緩めない**。
  - `v08/tests/test_v08_core.py`（15/15 PASS）を壊さない。
  - ゲートが FAIL した場合は、基準や特徴量を削って誤魔化さず、必ずデータ生成／音響処理側の非対称性を根本修正する。

---

## 2. 現在地スナップショット（2026-12-11 時点）

### 2.1 パイプライン検証済み（独立監査 PASS 済み）
- `v08/tests/test_v08_core.py`: **15/15 PASS**
- **CPU ドライラン**（`v08/outputs/v08_verified_dryrun_v4/`、Train 200 / Eval 60）:
  - 全ゲート PASS（`passed: true`, `ACT_SPEAK vs ACT_LISTEN AUC=0.5044`, `ACT_YIELD vs ACT_CONTINUE AUC=0.4646`, `eval_8gram_leak_turns: 0`）
- **実 Irodori-TTS CUDA ミニバッチ**（`v08/outputs/v08_real_minibatch_v2/`、Train 40 / Eval 16、`--device cuda`）:
  - 全ゲート PASS（`passed: true`, `wavs_checked: 62`, 両ショートカットプローブ `AUC=0.5000`）
  - `format_v08_dataset.py` PASS、`train_v08_lora.py --dry-run-config`（実 WAV 読み込み込み）PASS
  - 実行後の GPU 残留プロセス 0 件確認済み

### 2.2 本番外部コーパス（`v08/data/llm_corpus/`）— 全 17 ファイル（4,560 行）書き出し完了
すべてディスク保存・Git 管理対象。

| Split | ファイル群 | ファイル数 | 総行数 | 状態 |
| --- | --- | --- | --- | --- |
| Train (Batch 01–02) | `train_speak_01..02.jsonl`, `train_listen_yield_01..02.jsonl`, `train_tool_01..02.jsonl` | 6 | 1,160 | 監査＆修正完了（`llm_corpus_01_02_merged.jsonl` あり） |
| Train (Batch 03) | `train_speak_03..04.jsonl`, `train_listen_yield_03.jsonl`, `train_tool_03.jsonl` | 4 | 1,360 | 機械検証＋独立品質監査＋全指摘修正完了（`train_listen_yield_03.jsonl` 117 件修正済み） |
| **Train (Batch 04 / Wave 2)** | `train_speak_05.jsonl` (420), `train_speak_06.jsonl` (420), `train_listen_yield_04.jsonl` (420), `train_tool_04.jsonl` (200) | 4 | 1,460 | **書き出し完了・未監査（次回ここから着手）** |
| Eval (Batch 01–03) | `eval_all_01.jsonl` (200), `eval_all_02.jsonl` (240), `eval_all_03.jsonl` (140) | 3 | 580 | 品質監査＆修正完了（`eval_all_03.jsonl` 11 件修正済み）。**Train 全 14 ファイル確定後の 8-gram 重複解消のみ未実施** |

#### `--preset prod` 目標件数との充足状況
- **Train（目標: 3,950 セッション → 4,172 レコード / 実績: 3,980 ユニーク行）**:
  - `short_gap_speak`: **1,520**（目標 1,502）
  - `hesitation_listen`: **530**（目標 523）
  - `minimal_pair`: **175**（目標 173）
  - `playing_yield`: **515**（目標 513）
  - `playing_continue`: **160**（目標 395；Turn 0 がユニークな `short_gap_speak` のため Turn 1 の相槌は循環使用可）
  - `idle_ambient`: **440**（目標 434、約 20% 無音 `""`）
  - `tool_call`: **640**（目標 632、`generic_tool` 40% / `empty_tags_tool` 38% / `negative_dilution` 22%）
- **Eval（目標: `eval_synth_ood` 400 + `eval_minimal_pairs` 300 → 573 レコード / 実績: 580 ユニーク行）**:
  - `short_gap_speak`: **155**（目標 152）
  - `hesitation_listen`: **55**（目標 54）
  - `minimal_pair`: **167**（目標 167）
  - `playing_yield`: **55**（目標 52）
  - `playing_continue`: **40**（目標 40）
  - `idle_ambient`: **44**（目標 44、約 20% 無音 `""`）
  - `tool_call`: **64**（目標 64、40/38/22%）

---

## 3. Web Gemini Task モード Swarm 運用憲法（必ず維持するルール）

1. **Wave 並列上限は最大 5 サブエージェントまで**
   - 6 本以上を同時起動すると MCP 側の `node.exe` メモリ圧迫やタイムアウトを招く。必ず 1 Wave ≤ 5 本に抑える。
2. **役割分離と権限最小化**
   - **コーパス生成・修正・定性品質監査サブエージェント**: ファイル操作（`read_file` / `write_file` / `edit_block` / `list_directory`）のみ許可し、**シェル実行（`start_process` / `shell`）は明示的に禁止**する。
   - **シェル実行サブエージェント（検証・レンダリング・Git 等）**: 必ず `shell: "cmd"` を使い、**1 回につき 1 コマンドずつ直列実行**する（同一サブエージェント内での並列シェル起動は禁止）。
3. **全工程・独立監査の徹底（Adversarial / Independent Audit）**
   - コーパス生成・監査指摘の修正・スクリプト改変・パイプライン実行の **すべての作業に対し、作業担当とは別の独立サブエージェントに監査させる**。
   - 自己申告の「確認済み」を鵜呑みにせず、**機械検証（Python 全数チェック）＋定性品質監査（日本語の自然さ・レジスタ一致・論理整合・OOD 重複チェック）** の二段構えを必ず通す。
4. **リソース衛生（「立つ鳥跡を濁さず」）**
   - **Wave 間のゾンビ `node.exe` 掃除**（Web Gemini Task + Desktop Commander MCP 利用時）:
     - サブエージェントが起動した `@wonderwhy-er/desktop-commander/dist/index.js` の `node.exe` が蓄積して RAM を圧迫する（実績: 58 個蓄積 → 掃除で 56 個終了、空き RAM +1.68 GB 回復）。
     - **必ず全サブエージェント完了後の Wave 間** に下記 PowerShell で掃除する（他サブエージェント稼働中に実行すると MCP セッションが切断されるため厳禁）。
     ```powershell
     $procs = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, Name, CommandLine
     $byPid = @{}; foreach ($p in $procs) { $byPid[$p.ProcessId] = $p }
     $keep = New-Object System.Collections.Generic.HashSet[int]
     $cur = $PID
     while ($cur -and $byPid.ContainsKey($cur)) { [void]$keep.Add($cur); $cur = $byPid[$cur].ParentProcessId }
     $targets = $procs | Where-Object {
       $_.Name -eq 'node.exe' -and $_.CommandLine -like '*desktop-commander*dist*index.js*' -and
       $_.CommandLine -notlike '*supergateway*' -and -not $keep.Contains($_.ProcessId)
     }
     foreach ($t in $targets) { Stop-Process -Id $t.ProcessId -Force -ErrorAction SilentlyContinue }
     ```
   - **単一 GPU（RTX 5070 Ti）直列原則**:
     - `--device cuda` での Irodori-TTS レンダリングは **絶対に並列起動しない**。
     - 必ず `--num-shards` / `--shard-id` / `--resume` で直列実行し、完了後に以下で GPU 残留プロセス 0 件を確認する:
       `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`

---

## 4. 環境・コマンド定型とこれまでの反省・教訓

### 4.1 2 つの Python venv の使い分け（超重要）
| venv パス | 入っている主要パッケージ | 用途 |
| --- | --- | --- |
| `C:\Users\tsuch\dev\tofu\tofu-llm\.venv\Scripts\python.exe` | `pytest`, `torch`, `transformers`, `yaml`（**`scipy` / `scikit-learn` なし**） | `pytest`, `gen_v08_scripts.py`, `train_v08_lora.py`, 軽量 JSONL 検証 |
| `C:\Users\tsuch\dev\tofu\Irodori-TTS\.venv\Scripts\python.exe` | `scipy`, `scikit-learn 1.8.0`, Irodori-TTS CUDA | `render_v08_audio.py`, `audit_v08_dataset.py`, `format_v08_dataset.py` に必須 |

### 4.2 Windows `cmd` 実行の定型プレフィックス
相対 WAV パス解決失敗（`--check-wavs`）や日本語標準出力の文字化けを防ぐため、常に以下を先頭に付ける:
```cmd
cd /d C:\Users\tsuch\dev\tofu\tofu-llm && set PYTHONIOENCODING=utf-8 && ...
```

### 4.3 反省・踏んだ罠と対策リスト
1. **Eval–Train 8-gram 衝突は Train 全件確定後に一括解消する**
   - `gen_v08_scripts.py` の `_char_ngrams` は空白除去後の 8 文字スライディングウィンドウで Eval と Train（外部コーパス＋内蔵プール）を照合し、1 件でも衝突すると `ValueError` で停止する。
   - Train 4,000 件規模では定型句（「を教えてください」「てもらえますか？」「ているんですが、」「のがコツです。」等）が大量衝突する（Batch 03 時点で 214/580 Eval 行・657 件衝突を検出）。途中バッチごとに直すのは二度手間になるため、**Train 全 14 ファイル確定後に衝突一覧を JSON 出力し、Eval 3 ファイルを並列で一括言い換えする**のが最短。
2. **コーパス品質で頻出した 7 大欠陥（生成・修正プロンプトに必ず明記すること）**
   - **算用数字混入**: 発話テキスト内の `0-9`, `０-９` は完全ゼロ（漢数字・カナ表記のみ。算用数字は `tool_calls[].arguments` 内のみ許可）。
   - **`hesitation_listen` の読点直後止め偏り**: 50% 以上は末尾読点なしの文節途中・助詞止め・修飾語途中・接続詞・フィラー（「えっと」「なんか」等）にする。
   - **`playing_yield` のレジスタ不整合＆冒頭偏り**: ユーザー敬語×AI敬語 / ユーザータメ口×AIタメ口を 50/50 厳守（常体×敬語の混在厳禁）。`u_barge` の冒頭を「あ、」に偏らせず分散し、`u_barge` の訂正対象と `a_recover` の受け直しを 100% 論理一致させる。
   - **`tool_call` のスキーマ逸脱＆先走り回答**: 統一 11 ツール（`set_timer`, `set_alarm`, `get_weather(location, date)`, `calculate_math(expression)`, `convert_unit`, `convert_currency`, `add_schedule`, `create_memo`, `get_time`, `add_reminder`, `web_search`）を厳守し、ツール実行前に答えを言い切らない。
   - **`slice_ratio` 不一致**: `hesitation_listen` / `minimal_pair` は `round(len(sub) / len(user_full_text_for_slice), 3)` かつ `user_full_text_for_slice.startswith(sub)` を 100% 一致させる。
   - **`idle_ambient` の無音偏り**: 約 20% の空文字 `""` を均等に分散配置する。
   - **Eval の OOD ドメイン重複**: 実際に金魚・キャンプ・防災・フィルムカメラ・ロードバイク・漆器が Train と重複し差し替えが発生した。Eval は完全未出の専門領域（活版印刷・和菓子・パイプオルガン調律・鷹狩り・養蜂等）で構成する。
3. **音響ショートカット AUC リークの再発防止**
   - `lib_acoustics.py` / `render_v08_audio.py` の対称化修正により実 Irodori-TTS で両プローブ `AUC=0.5000` を達成済み。既存の対称化ロジック（`trail_ms`・減衰カーブ・クリップ長分布等）を不用意に変更しないこと。
4. **`.gitignore` とデータ管理**
   - ルート `.gitignore` の `/data/` と `outputs/` により大容量 WAV・生成物は除外しつつ、`v08/data/llm_corpus/` のテキスト JSONL のみ Git 管理対象にしている。`v08/outputs/` や `v08/data/synth_*` 等の大容量音声は絶対にコミットしないこと。

---

## 5. 次回再開ランブック（Step 1〜Step 5）

### Step 1: Wave 2 独立品質監査 ＋ 全 17 ファイル機械検証＆8-gram 衝突抽出（2 並列サブエージェント）
- **サブエージェント A（品質監査・`start_process` 禁止）**:
  - Batch 04 の 4 ファイル（`train_speak_05.jsonl`, `train_speak_06.jsonl`, `train_listen_yield_04.jsonl`, `train_tool_04.jsonl`）の定性品質監査＋Batch 03 修正済み箇所（`eval_all_03.jsonl`, `train_listen_yield_03.jsonl`）のスポット確認。
- **サブエージェント B（機械検証・`shell: "cmd"` 直列・読み取り専用）**:
  - 全 17 ファイル（4,560 行）の JSON 構文・`topic_id` 一意性・算用数字ゼロ・`slice_ratio`/`startswith`・`tool_call` スキーマ＆サブタイプ比率・`idle_ambient` 無音比率を検証。
  - 同時に、全 14 Train ファイル＋`gen_v08_scripts.py` 内蔵 Train プールに対する Eval 3 ファイルの 8-gram 衝突全件を `v08\data\llm_corpus\_eval_8gram_collisions.json` へ書き出す（一時ファイルのため後で削除または未追跡のまま処理）。

### Step 2: ゾンビ掃除 → Wave 2 修正＆Eval 8-gram 重複解消 → 本番マージ＆再監査
1. Wave 間ゾンビ `node.exe` 掃除。
2. Step 1 で Wave 2 の品質指摘があれば修正。並行して `eval_all_01.jsonl` / `eval_all_02.jsonl` / `eval_all_03.jsonl` の 8-gram 衝突レコードを **Eval ファイルごとに最大 3 並列サブエージェント** で自然な別表現へ言い換え（OOD ドメイン・レジスタ・算用数字ゼロ・`slice_ratio` 維持）。
3. 全 17 ファイルを `v08\data\llm_corpus\llm_corpus_prod_merged.jsonl`（4,560 行）へマージし、一時ファイル `_eval_8gram_collisions.json` を削除。
4. 機械検証（エラー 0 件 & Eval–Train 8-gram 衝突 **0 件** 確認）＋言い換えた Eval 行の独立品質再監査。

### Step 3: ゾンビ掃除 → 本番台本生成（`v08\outputs\v08_prod_v1\`）
1. Wave 間ゾンビ `node.exe` 掃除。
2. `tofu-llm\.venv\Scripts\python.exe` で `gen_v08_scripts.py --preset prod --external-corpus-jsonl v08\data\llm_corpus\llm_corpus_prod_merged.jsonl` を実行し、Train（3,950 セッション）・`eval_synth_ood`（400）・`eval_minimal_pairs`（300）を `v08\outputs\v08_prod_v1\` へ生成。

### Step 4: RTX 5070 Ti での実 Irodori-TTS CUDA 直列シャードレンダリング
- `Irodori-TTS\.venv\Scripts\python.exe v08\scripts\render_v08_audio.py --device cuda` を `--num-shards` / `--shard-id` / `--resume` で **必ず直列実行**（並列 CUDA 起動厳禁）。
- 完了後、`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader` で GPU 残留プロセス 0 件を確認。

### Step 5: 全ゲート最終検証 → 学習フォーマット生成 → 独立最終監査
1. `Irodori-TTS\.venv\Scripts\python.exe v08\scripts\audit_v08_dataset.py --strict-v08-audit --check-wavs`（全ゲート PASS・基準緩和ゼロ）。
2. `Irodori-TTS\.venv\Scripts\python.exe v08\scripts\format_v08_dataset.py` で `train_v08.jsonl` / `val_v08.jsonl` / `eval_v08.jsonl` 生成。
3. `tofu-llm\.venv\Scripts\python.exe v08\scripts\train_v08_lora.py --dry-run-config`（実 WAV 読み込み込み）PASS 確認。
4. 独立監査サブエージェントで最終レポート・全ゲート数値を監査 → 最終 `nvidia-smi` 0 件確認＋ゾンビ `node.exe` 掃除。

---

## 6. 次回チャット冒頭で貼れる再開用プロンプト例

```text
C:\Users\tsuch\dev\tofu\tofu-llm\v08\HANDOFF_SWARM_RUNBOOK.md を最初に読み、記載された Web Gemini Task Swarm 運用憲法（Wave上限5並列・全工程独立監査・監査基準の絶対厳守・Wave間ゾンビnode.exe掃除・単一GPU直列原則）と2つのvenvの使い分けを厳守して、Step 1（Wave 2 独立品質監査＋全17ファイル機械検証＆Eval 8-gram衝突抽出）から最後まで自律で再開して。
```
