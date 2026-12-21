# v0.9.3 開発計画（1 秒未満応答＋裏自動テキスト要約メモリ）

**結論**: v0.9.2 の実通話ログと録音音声の聴き取り監査で特定したボトルネック（低音量 4.8 秒二重フォールバック・TTS WAV の前後無音 0.87s+1.02s・`_TTS_TAIL_PAD` による合成遅延＆ゴミ音節・`<...>` タグ誤分割＆タグ途中切断・機械的な保留ガード＆手動マイナスバイアス・3 ターン枠超過による記憶喪失）を `v093/` で一掃し、**実 GPU 閉ループで True TTFA 中央値 `674 ms`（最小 `414 ms`・最大 `930 ms`、10/10 ターン 1 秒未満）と 10 ターン超の長期記憶保持**を達成した。凍結済み `v09/`・`v091/`・`v092/` は一切変更しない。

---

## Phase 1: コア実装＆実 GPU 検証（完了）

### 1-A. サブ秒低遅延化（目標: True TTFA < 1,000 ms）
| 段階 | v0.9.2 実測 | v0.9.3 実測（10 ターン閉ループ） | 実施内容 |
|---|---:|---:|---|
| 入力音量・終端検出 | ~900 ms（低音量時 4,800 ms） | **0〜321 ms** | `StreamingAGC`（ノイズゲート付＋ソフトリミッタ、`-24 dBFS` 目標）、機械的保留 `--hold-speak-on-voice` 既定 OFF、`ACT_SPEAK` 手動マイナスバイアス撤廃（`-0.25 → 0.0`）、生成開始直後からの連続 P0-3（4 トークン間隔）、`ListeningGuard` 二重待ち解消、`--pad-ms 20` |
| LLM 第 1 句生成 | ~290 ms | **154–367 ms** | 冒頭タグ多重スタック抑止、`<quick gasp>` / `<soft breathy chuckle>` 等の非スコープ山括弧タグ正規化（極短早切り根絶） |
| TTS 合成 | ~300–400 ms | **161–372 ms**（単体 72–108 ms） | Irodori v5 MF で不要な `_TTS_TAIL_PAD = "、。"` を撤廃（ゴミ音節「うい」「えと」解消＋約 2.5 倍高速化）、HTTP keep-alive 接続再利用、`speed=1.05` |
| WAV 先頭・末尾無音 | 先頭 **870 ms**・末尾 **1,020 ms** | 先頭 **40–50 ms**・末尾 **60 ms** | `trim_wav_silence()` を `/v1/tts` に組込（中央値 2.7 ms 処理、42 WAV 合計 182.6s→109.8s で 72.8 秒の無音削減）、語尾フェード到達（残 80 ms）で `LISTENING` 即時復帰 |
| **True TTFA 合計** | **2,400〜6,000 ms** | **中央値 `674 ms`（最小 `414 ms`・最大 `930 ms`、10/10 ターン < 1,000 ms）** | [verify_v093_latency_and_memory.py](../scripts/verify_v093_latency_and_memory.py) で実 GPU 計測＋トリム済み WAV を直接試聴確認 |

### 1-B. 裏自動テキスト要約メモリ（長期記憶）
- **構造** ([memory.py](../src/tofu_duplex/memory.py), [session.py](../src/tofu_duplex/session.py), [server.py](../src/tofu_duplex/server.py)):
  - 直近 `max_audio_history_turns = 3` ターンは従来どおり生音声 KV で維持（ループ防止・韻律グラウンディング維持）。
  - 3 ターン枠から押し出されたターン（ASR テキスト＋タグ除去済み AI 発話）をキューへ積み、**無音アイドル時（`ACT_IDLE`, `quiet_run >= 2`, 非発話中）に裏で自動的に短い箇条書き（最大 4 行・220 文字以内）へ増分要約**して `effective_system_text()` へ反映する。
  - **割り込み即中断（`should_abort`）**: 要約生成中にユーザー音声が来たら 4 トークン（~50 ms）以内に即中断・KV ロールバックし、キューを保持したまま着信 PCM を 1 フレームも落とさず応答へ回るため、応答クリティカルパス遅延増 0。
  - **履歴汚染防止**: [discord_duplex_bridge.py](../scripts/discord_duplex_bridge.py) と [talk_ui.html](../src/tofu_duplex/talk_ui.html) の `spokenPrefix` をタグ境界対応にし、`[sympat` 等のタグ途中切断をゼロ化。
- **実 GPU 検証結果**:
  - 10 ターン連続音声会話で 7 回の自動要約更新（`memory.updated`）が正常発火。
  - 3 ターン枠から完全に押し出された序盤の事実（Turn 1 解析学・線形代数 / Turn 2 北海道の味噌ラーメン / Turn 3 茶トラの猫「モカ」）を **Turn 9（773 ms）・Turn 10（697 ms）で正確に記憶・回答**、全 10 ターンで脱線 0・ループ 0。

---

## Phase 2: 実 Discord 通話試運転＆テール遅延詰め（次ステップ）
1. **実通話検証**: `.\v093\scripts\start_discord_v093.ps1` で Discord 実通話ログを取得し、以下を確認する：
   - `StreamingAGC` による小音量発話（前回消失した `-50 dBFS` 帯）の 100% 拾い上げと通知音リミット動作。
   - 無音トリム後の句間テンポ・割り込み（yield）・動的相槌の自然さ。
   - 長時間通話での自動要約メモリの更新頻度と記憶精度。
2. **p95 テール遅延（Turn 2 の `eos=1647ms` 等）の短縮**:
   - 実通話ログを計測し、必要なら `silence_ticks` / 語尾ポーズ検出や `steps=3` の音質・速度比較（さらに ~15–20 ms 短縮）を詰める。
   - 要約更新の KV 再構築を複数ターン一括（例: 2 ターンごと）や再生末尾タイミングへ逃がせるか検討する。

---

## Phase 3: 監査テスト追加＆回帰ゲート（Claude 監査担当）
- `AGENTS.md` の Maker/Auditor 分離規約に従い、テスト改修・新規テスト追加は監査担当（Claude）側で実施：
  - `v093/tests/` へ `memory.py`・`trim_wav_silence`・`StreamingAGC`・`<...>` タグ正規化・タグ安全 `spokenPrefix`・`should_abort` 即中断不変条件のテストを追加し、旧 v0.9.2 バージョン文字列アサーション（`test_v092_dynamic_bc_and_proactive.py`）を v0.9.3 へ整合させる。
  - 盲検 `eval_v2` Gate 2.5（プローブ精度）ゼロ回帰を最終確認。

---

## Phase 4: 配信先 `Tofu` リポジトリへの統合
- `C:\Users\tsuch\dev\tofu\Tofu` 側の音声パイプラインへ v0.9.3（`trim_wav_silence`・タグ正規化・`memory.updated` 表示対応）を配線する。
