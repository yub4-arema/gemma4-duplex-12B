"""Build a clean-room evaluation conversation-log review pack (`review.html` + `*_for_gemini.zip`).

Selects ~38 stratified PASS/FAIL samples across `eval.jsonl` and `common_voice_ja_eval.jsonl`,
replays them with the frozen `val`-calibrated `Q4_K_M` `DuplexSession`, exports compact 16 kHz
PCM16 WAVs, and writes `review.html`, `conversations.md`, `conversations.jsonl`,
`REVIEW_PROMPT.md`, and `eval_v09_ep15_review_for_gemini.zip`.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any, Sequence
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_ROOT = REPO_ROOT / "v09"
V09_SRC = V09_ROOT / "src"
for p in (V09_SRC, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_gates import (  # noqa: E402
    _decode_prefix_with_audio,
    _load_pcm_16k_floored,
    _pad_to_frame,
)
from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    CONTROL_NAMES,
    EVT_LISTENING,
    EVT_PLAYING,
    STEP_FRAMES,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

DEFAULT_MODEL = Path(r"C:\Users\tsuch\models\gemma4-12b-duplex-v09-ep15-q4_k_m.gguf")
DEFAULT_MMPROJ = Path(r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf")
DEFAULT_EVAL_JSONL = V09_ROOT / "data" / "duplex_v1" / "eval.jsonl"
DEFAULT_CV_JSONL = REPO_ROOT / "v08" / "data" / "common_voice_ja" / "common_voice_ja_eval.jsonl"
DEFAULT_GATE1_RAW = V09_ROOT / "work" / "eval_v09_ep15" / "gate1_q4_k_m.json"
DEFAULT_GATE1_DUPLEX = V09_ROOT / "work" / "eval_v09_ep15_v2" / "gate1_q4_k_m_duplex.json"
DEFAULT_GATE2 = V09_ROOT / "work" / "eval_v09_ep15_v2" / "gate2_q4_k_m.json"
DEFAULT_GATE3_MD = V09_ROOT / "work" / "eval_v09_ep15_v2" / "gate3_comparison.md"
DEFAULT_OUT_DIR = V09_ROOT / "work" / "eval_v09_ep15_review"
DEFAULT_ZIP_PATH = V09_ROOT / "work" / "eval_v09_ep15_review_for_gemini.zip"

FROZEN_BIAS: dict[int, float] = {ACT_SPEAK: -1.5, ACT_LISTEN: 0.0, ACT_IDLE: 2.0, ACT_YIELD: 0.5}
FROZEN_ONSET_TICKS = 2
FROZEN_SPEAK_TICKS = 2
FROZEN_YIELD_TICKS = 1


def _pick_pass_fail(
    items: Sequence[dict[str, Any]],
    n_pass: int,
    n_fail: int,
) -> list[dict[str, Any]]:
    passed = [x for x in items if x.get("_gate2_pass") is True]
    failed = [x for x in items if x.get("_gate2_pass") is False]
    out = passed[:n_pass] + failed[:n_fail]
    # Backfill if one bucket has fewer than requested.
    need = (n_pass + n_fail) - len(out)
    if need > 0:
        used = {x["id"] for x in out}
        for x in items:
            if x["id"] not in used:
                out.append(x)
                if len(out) >= n_pass + n_fail:
                    break
    return out


def select_curated_samples(
    eval_records: Sequence[dict[str, Any]],
    gate2_report: dict[str, Any],
    cv_records: Sequence[dict[str, Any]],
    gate1_raw: dict[str, Any],
    gate1_duplex: dict[str, Any],
) -> list[dict[str, Any]]:
    """Select ~38 stratified PASS/FAIL samples across all 6 evaluation categories."""
    g2_by_id = {str(s["id"]): s for s in gate2_report.get("samples", [])}
    eval_audio = []
    for rec in eval_records:
        if rec.get("audio_path") is None or rec.get("evt_id") is None:
            continue
        rid = str(rec["id"])
        g2 = g2_by_id.get(rid)
        item = dict(rec)
        item["_gate2_pass"] = (g2["true_action"] == g2["pred_action"]) if g2 else True
        item["_g2_pred_action"] = g2["pred_action"] if g2 else None
        eval_audio.append(item)

    # 1. speak (3 general + 3 tofulive audio)
    spk_gen = [r for r in eval_audio if r.get("category") == "speak"]
    spk_tofu = [r for r in eval_audio if r.get("category") == "tofulive"]
    curated_speak = _pick_pass_fail(spk_gen, 2, 1) + _pick_pass_fail(spk_tofu, 2, 1)

    # 2. listen (4 PASS + 4 FAIL across mid/gap)
    lst_items = [r for r in eval_audio if r.get("category") == "listen"]
    curated_listen = _pick_pass_fail(lst_items, 4, 4)

    # 3. idle (2 PASS + 2 FAIL)
    idl_items = [r for r in eval_audio if r.get("category") == "idle"]
    curated_idle = _pick_pass_fail(idl_items, 2, 2)

    # 4. yield (3 PASS + 3 FAIL)
    yld_items = [r for r in eval_audio if r.get("category") == "yield"]
    curated_yield = _pick_pass_fail(yld_items, 3, 3)

    # 5. play_listen (3 PASS + 3 FAIL)
    ply_items = [r for r in eval_audio if r.get("category") == "play_listen"]
    curated_play = _pick_pass_fail(ply_items, 3, 3)

    # 6. common_voice_ja (4 low-CER + 4 empty/high-CER)
    raw_by_sid = {
        str(s.get("session_id")): s
        for s in gate1_raw.get("common_voice_ja", {}).get("per_sample", [])
    }
    dup_by_sid = {
        str(s.get("session_id")): s
        for s in gate1_duplex.get("common_voice_ja", {}).get("per_sample", [])
    }
    cv_items: list[dict[str, Any]] = []
    for rec in cv_records:
        sid = str(rec.get("session_id"))
        for t in rec.get("turns") or []:
            if int(t.get("turn_index", -1)) == 0 and t.get("action") == "ACT_SPEAK":
                r_info = raw_by_sid.get(sid, {})
                d_info = dup_by_sid.get(sid, {})
                cv_items.append(
                    {
                        "id": sid,
                        "category": "common_voice_ja",
                        "subtype": str(rec.get("acoustic_profile") or "common_voice_ja"),
                        "evt_id": EVT_LISTENING,
                        "action_id": ACT_SPEAK,
                        "system_text": "あなたは AI の「調咲 トウフ」です。相手の音声を聴いて、自然な日本語で短く返事をしてください。",
                        "history": [],
                        "audio_path": str(t["audio_path"]).replace("\\", "/"),
                        "heard_text": str(t["user_text"]),
                        "full_text": str(t["user_text"]),
                        "hyp_raw": str(r_info.get("hyp", "")),
                        "hyp_duplex": str(d_info.get("hyp", "")),
                        "cer_raw": float(r_info.get("cer", 1.0)),
                        "cer_duplex": float(d_info.get("cer", 1.0)),
                        "_is_repo_root_audio": True,
                    }
                )
                break

    cv_low = sorted([x for x in cv_items if x["cer_raw"] < 0.3], key=lambda x: x["cer_raw"])[:4]
    cv_bad = [x for x in cv_items if not x["hyp_raw"].strip() or x["cer_raw"] >= 0.8][:4]
    curated_cv = cv_low + [x for x in cv_bad if x["id"] not in {y["id"] for y in cv_low}]

    selected: list[dict[str, Any]] = []
    for group in (curated_speak, curated_listen, curated_idle, curated_yield, curated_play, curated_cv):
        selected.extend(group)
    return selected


def evaluate_curated_samples(
    engine: Any,
    samples: Sequence[dict[str, Any]],
    out_dir: Path,
    v09_root: Path = V09_ROOT,
    repo_root: Path = REPO_ROOT,
    session_cfg: SessionConfig | None = None,
) -> list[dict[str, Any]]:
    """Replay curated samples through `DuplexSession`, capture replies, and export 16 kHz PCM16 WAVs."""
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    step_samples = STEP_FRAMES * AUDIO_FRAME_SAMPLES
    cfg = session_cfg or SessionConfig(
        decision_bias=dict(FROZEN_BIAS),
        speech_onset_confirm_ticks=FROZEN_ONSET_TICKS,
        speak_confirm_ticks=FROZEN_SPEAK_TICKS,
        yield_confirm_ticks=FROZEN_YIELD_TICKS,
        temperature=0.6,
        top_p=0.9,
        repeat_penalty=1.15,
    )

    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(samples):
        rid = str(rec["id"])
        evt_id = int(rec["evt_id"])
        true_act = int(rec["action_id"])
        category = str(rec.get("category", ""))
        rel_audio = str(rec["audio_path"]).replace("\\", "/")
        wav_src = (repo_root / rel_audio) if rec.get("_is_repo_root_audio") else (v09_root / rel_audio)

        pcm = _load_pcm_16k_floored(wav_src, seed=7000 + idx)
        wav_out = audio_dir / f"{rid}.wav"
        dsp.save_wav_pcm16(wav_out, pcm)
        pcm_padded = _pad_to_frame(pcm)

        hist_turns = [
            HistoryTurn(
                user_text=h.get("user_text"),
                user_audio_n_tokens=h.get("user_audio_n_tokens"),
                user_audio_path=h.get("user_audio_path"),
                ai_text=h.get("ai_text") or "",
                evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
                ai_action_id=int(h["ai_action_id"]) if h.get("ai_action_id") is not None else None,
            )
            for h in (rec.get("history") or [])
        ]

        sess = DuplexSession(
            engine=engine,
            system_text=str(rec.get("system_text") or ""),
            history=hist_turns,
            cfg=cfg,
            seed=8000 + idx,
        )
        has_audio_hist = any(h.user_text is None and h.user_audio_path for h in hist_turns)
        if has_audio_hist:
            engine.reset()
            _decode_prefix_with_audio(engine, sess.prompt, sess.system_text, rec.get("history") or [], v09_root)
            sess._turn_start = engine.checkpoint()
            sess._open_span(evt_id)
            sess.playing = (evt_id == EVT_PLAYING)
        else:
            sess.start()
            if evt_id == EVT_PLAYING:
                sess.playing = True
                sess._open_new_turn(EVT_PLAYING)

        ticks: list[int] = []
        reply_text = ""
        forced_reply = False
        n_chunks = max(1, (pcm_padded.size + step_samples - 1) // step_samples)
        for t_idx in range(n_chunks):
            chunk = pcm_padded[t_idx * step_samples : (t_idx + 1) * step_samples]
            if chunk.size < step_samples:
                chunk = np.concatenate([chunk, np.zeros(step_samples - chunk.size, dtype=np.float32)])
            res = sess.step_audio(chunk, auto=True)
            if res is None:
                continue
            ticks.append(res.decision)
            if evt_id == EVT_LISTENING and res.decision == ACT_SPEAK:
                reply_text = sess.generate_reply().text
                break
            if evt_id == EVT_PLAYING and res.decision == ACT_YIELD:
                break

        if evt_id == EVT_LISTENING:
            pred_act = ACT_SPEAK if ACT_SPEAK in ticks else (ACT_LISTEN if ACT_LISTEN in ticks else (ticks[-1] if ticks else ACT_IDLE))
        else:
            pred_act = ACT_YIELD if ACT_YIELD in ticks else (ACT_LISTEN if ACT_LISTEN in ticks else (ticks[-1] if ticks else ACT_IDLE))

        # For common_voice_ja / speak / tofulive samples where ACT_SPEAK didn't fire naturally,
        # capture a forced ACT_SPEAK reply preview so reviewers can judge listening + persona/tags.
        if (not reply_text) and category in ("common_voice_ja", "speak", "tofulive"):
            forced_reply = True
            if engine.in_audio_span:
                engine.close_audio_span(sess.prompt.build_probe_tail_ids(), compute_last_logits=True)
            reply_text = sess.generate_reply().text

        rows.append(
            {
                "id": rid,
                "category": category,
                "subtype": str(rec.get("subtype") or ""),
                "evt": CONTROL_NAMES[evt_id],
                "true_action": CONTROL_NAMES[true_act],
                "pred_action": CONTROL_NAMES[pred_act],
                "pass": bool(true_act == pred_act),
                "ticks": [CONTROL_NAMES[t] for t in ticks],
                "duration_ms": round(pcm.size / 16.0, 1),
                "history": rec.get("history") or [],
                "heard_text": str(rec.get("heard_text") or ""),
                "full_text": str(rec.get("full_text") or ""),
                "reply_text": reply_text,
                "forced_reply_preview": forced_reply,
                "hyp_raw": rec.get("hyp_raw"),
                "hyp_duplex": rec.get("hyp_duplex"),
                "cer_raw": rec.get("cer_raw"),
                "cer_duplex": rec.get("cer_duplex"),
                "audio_rel": f"audio/{rid}.wav",
            }
        )
    return rows


def write_review_html(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
    """Write a minimal dark-theme browser review UI with category & PASS/FAIL filters."""
    cats = sorted({r["category"] for r in rows})
    cat_pills = "".join(
        f'<button class="pill" data-cat="{html.escape(c)}" onclick="setCat(\'{html.escape(c)}\')">{html.escape(c)}</button>'
        for c in cats
    )
    cards: list[str] = []
    for r in rows:
        ok_cls = "pass" if r["pass"] else "fail"
        ok_txt = "PASS" if r["pass"] else "FAIL"
        hist_html = ""
        if r["history"]:
            h_lines = []
            for h in r["history"]:
                u = h.get("user_text") or f"[audio {h.get('user_audio_n_tokens', '?')} tok]"
                a = h.get("ai_text") or ""
                h_lines.append(f"<div><b>U:</b> {html.escape(str(u))}</div>")
                if a:
                    h_lines.append(f"<div><b>A:</b> {html.escape(str(a))}</div>")
            hist_html = f'<div class="hist">{"".join(h_lines)}</div>'
        g1_html = ""
        if r.get("hyp_raw") is not None:
            g1_html = (
                f'<div class="meta"><b>Gate1 raw (CER {r.get("cer_raw", 0):.2f}):</b> {html.escape(str(r.get("hyp_raw") or "—"))}'
                f' | <b>duplex (CER {r.get("cer_duplex", 0):.2f}):</b> {html.escape(str(r.get("hyp_duplex") or "—"))}</div>'
            )
        reply_lbl = "Reply (forced)" if r.get("forced_reply_preview") else "Reply"
        reply_html = (
            f'<div class="reply"><b>{reply_lbl}:</b> {html.escape(r["reply_text"])}</div>'
            if r.get("reply_text")
            else ""
        )
        tick_str = " → ".join(t.replace("ACT_", "") for t in r["ticks"])
        cards.append(
            f'<div class="card" data-cat="{html.escape(r["category"])}" data-res="{ok_cls}">'
            f'<div class="top">'
            f'<span><code>{html.escape(r["id"])}</code> <span class="tag">{html.escape(r["category"])} / {html.escape(r["subtype"])}</span></span>'
            f'<span class="badge {ok_cls}">{ok_txt}: {html.escape(r["true_action"])} → {html.escape(r["pred_action"])}</span>'
            f'</div>'
            f'<div class="mid">'
            f'<audio controls preload="none" src="./{html.escape(r["audio_rel"])}"></audio>'
            f'<span class="num">{r["duration_ms"]:.0f}ms | {html.escape(r["evt"])}</span>'
            f'</div>'
            f'{hist_html}'
            f'<div class="txt"><b>Input:</b> {html.escape(r["heard_text"] or "—")}</div>'
            f'<div class="ticks">{html.escape(tick_str)}</div>'
            f'{reply_html}'
            f'{g1_html}'
            f'</div>'
        )

    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>v09 Eval Review ({len(rows)})</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 16px; background: #0d1117; color: #e6edf3; }}
  .bar {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; position: sticky; top: 0; background: #0d1117; padding: 8px 0; border-bottom: 1px solid #21262d; }}
  button.pill {{ background: #161b22; color: #c9d1d9; border: 1px solid #30363d; padding: 5px 10px; border-radius: 999px; cursor: pointer; font-size: 12px; }}
  button.pill.on {{ background: #1f6feb; border-color: #388bfd; color: #fff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 10px; }}
  .card {{ background: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 10px 12px; font-size: 13px; }}
  .top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .mid {{ display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }}
  audio {{ height: 30px; width: 250px; }}
  .tag {{ color: #8b949e; font-size: 11px; margin-left: 4px; }}
  .num {{ color: #8b949e; font-size: 11px; font-variant-numeric: tabular-nums; }}
  .badge {{ padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700; white-space: nowrap; }}
  .badge.pass {{ background: #23863633; color: #3fb950; }}
  .badge.fail {{ background: #da363333; color: #ff7b72; }}
  .hist {{ background: #0d1117; border-left: 2px solid #30363d; padding: 4px 8px; margin: 4px 0; font-size: 12px; color: #8b949e; }}
  .txt {{ margin: 4px 0; }}
  .ticks {{ font-family: monospace; font-size: 11px; color: #79c0ff; margin: 4px 0; }}
  .reply {{ background: #1f6feb1a; border-left: 2px solid #388bfd; padding: 4px 8px; margin-top: 6px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 11px; margin-top: 4px; }}
</style>
</head>
<body>
<div class="bar">
  <strong>v09 Eval Review (<span id="shown">{len(rows)}</span>/{len(rows)})</strong>
  <button class="pill on" data-cat="" onclick="setCat('')">All</button>
  {cat_pills}
  <span>|</span>
  <button class="pill on" data-res="" onclick="setRes('')">All</button>
  <button class="pill" data-res="pass" onclick="setRes('pass')">PASS</button>
  <button class="pill" data-res="fail" onclick="setRes('fail')">FAIL</button>
</div>
<div class="grid">{"".join(cards)}</div>
<script>
let curCat = "", curRes = "";
function setCat(c) {{ curCat = c; apply(); }}
function setRes(r) {{ curRes = r; apply(); }}
function apply() {{
  document.querySelectorAll('button[data-cat]').forEach(b => b.classList.toggle('on', b.dataset.cat === curCat));
  document.querySelectorAll('button[data-res]').forEach(b => b.classList.toggle('on', b.dataset.res === curRes));
  let n = 0;
  document.querySelectorAll('.card').forEach(el => {{
    const ok = (!curCat || el.dataset.cat === curCat) && (!curRes || el.dataset.res === curRes);
    el.style.display = ok ? '' : 'none';
    if (ok) n++;
  }});
  document.getElementById('shown').textContent = n;
}}
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def write_conversations_md(
    rows: Sequence[dict[str, Any]],
    gate3_md_path: Path | None,
    out_path: Path,
) -> None:
    """Write complete Japanese conversation logs and Gate 0-3 summary."""
    lines = ["# v09 (`Q4_K_M`, `checkpoint-ep15-step249`) 評価会話ログ", ""]
    if gate3_md_path and gate3_md_path.exists():
        lines.append(gate3_md_path.read_text(encoding="utf-8").strip())
        lines.append("")
    lines.append(f"## 抽出サンプル一覧（{len(rows)} 件）")
    lines.append("")
    for r in rows:
        status = "PASS" if r["pass"] else "FAIL"
        lines.append(f"### `{r['id']}` ({r['category']} / {r['subtype']}) — **{status}** (`{r['true_action']} -> {r['pred_action']}`)")
        lines.append(f"- 音声: `{r['audio_rel']}` ({r['duration_ms']:.0f} ms, `{r['evt']}`)")
        if r["history"]:
            lines.append("- 会話履歴:")
            for h in r["history"]:
                u = h.get("user_text") or f"[audio {h.get('user_audio_n_tokens', '?')} tok]"
                lines.append(f"  - User: {u}")
                if h.get("ai_text"):
                    lines.append(f"  - AI: {h['ai_text']}")
        lines.append(f"- 入力発話 (`heard_text`): `{r['heard_text'] or '—'}`")
        if r["full_text"] and r["full_text"] != r["heard_text"]:
            lines.append(f"- 全文 (`full_text`): `{r['full_text']}`")
        lines.append(f"- 240ms ティック推移: `{' -> '.join(r['ticks'])}`")
        if r.get("reply_text"):
            lbl = "強制ACT_SPEAK応答プレビュー" if r.get("forced_reply_preview") else "実生成応答"
            lines.append(f"- {lbl}: {r['reply_text']}")
        if r.get("hyp_raw") is not None:
            lines.append(f"- Gate 1 文字起こし: raw=`{r.get('hyp_raw')}` (CER {r.get('cer_raw'):.3f}) / duplex=`{r.get('hyp_duplex')}` (CER {r.get('cer_duplex'):.3f})")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_review_prompt_md(n_samples: int, out_path: Path) -> None:
    """Write self-contained Japanese evaluation prompt for Google Gemini Task."""
    text = f"""# Google Gemini Task 評価指示: `v09` Gemma 4 12B 全二重対話モデル (`ep15`, `Q4_K_M`)

この ZIP には、`v09`（Gemma 4 12B-it + BF16 FSDP2 LoRA 1.5 epoch + 制御トークン埋め込み学習、`Q4_K_M` 量子化）の検証結果と、主要カテゴリの抜き取り実評価サンプル **{n_samples} 件** が同梱されています。

## 同梱ファイル
- `conversations.md`: Gate 0–3 定量サマリーと全 {n_samples} 件の会話履歴・240ms 判定推移・実生成応答・Gate 1 文字起こしログ
- `conversations.jsonl`: 全 {n_samples} 件の構造化メタデータ
- `audio/*.wav`: 各サンプルの 16 kHz モノラル PCM16 音声本体
- `review.html`: ブラウザ確認用最小 UI

## 背景と定量結果サマリー (`Q4_K_M` + 凍結 `val` 校正)
- **Gate 0**: トークン全単射・禁止語 0 リーク・240ms プローブ中央値 `30.69 ms` (< 45 ms)・TTS 同居 VRAM `14,933 / 16,303 MiB` (残 `1,063 MiB`) は PASS。因果 cosine `0.998443` (< 0.999)。
- **Gate 1**: Tofulive タグ・`[skip]`・0 リークは 100% PASS。一方、Common Voice JA 61 件の文字起こし CER は `0.7465` (raw) / `0.8422` (`--duplex-mode`) とベースライン (`0.2292`) より悪化。
- **Gate 2 & 2.5 (`eval` 828 件 240ms 連続再生 + 5 分無音)**: Macro F1 `0.8040` (`ACT_IDLE` F1 `0.9268`), Speech-end→SPEAK `286.2 ms`, 5 分無音誤発火 `1.0 /分`, 発話途中誤割り込み `16.41%`, `YIELD` 再現率 `82.5%`, 相槌通過率 `58.77%`。

## 評価観点（`audio/*.wav` の実聴＋`conversations.md` の突き合わせ）
1. **実人声聴取精度と会話理解 (`common_voice_ja`)**:
   - 文字起こし CER が悪化したサンプルでも、モデルが `ACT_SPEAK` で返した**会話応答は発話内容を正しく聞き取れているか**（それとも本当に聴覚が劣化しているか）を音声を聴いて判定してください。
2. **応答の自然さ・トウフ人格 / タグ品質**:
   - `speak` / `tofulive` サンプルの `[motion:...]`・声タグ・口調（キャラクター「調咲トウフ」の会話テンポ）の自然さを評価してください。
3. **途中割り込み・相槌誤停止・無音誤発火の音声的原因分析**:
   - `listen` FAIL（途中誤割り込み）、`play_listen` FAIL（相槌での `ACT_YIELD` 誤停止）、`yield` FAIL（割り込み見逃し）、`idle` FAIL（無音誤発火）の WAV を実際に聴き、音声上の共通原因（語尾の伸び・無音長・背景ノイズ等）を特定してください。
4. **v09.1 再学習に向けた優先改善提案**:
   - 学習データ・損失設計（例: Base KL・Freeze 境界・ASR 保持 SFT・ハードネガティブ追加）・ヒステリシス調整のうち、次に打つべき手を優先度順に提案してください。

## 出力フォーマット
1. **総合所見（5 行以内）**
2. **4 観点ごとの詳細分析（具体的なサンプル ID と音声聴取所見を引用）**
3. **v09.1 改善アクションリスト（優先度 High / Med / Low）**
"""
    out_path.write_text(text, encoding="utf-8")


def build_review_zip(pack_root: Path, zip_path: Path) -> tuple[int, float]:
    """Package `REVIEW_PROMPT.md`, `conversations.*`, `review.html`, and `audio/*.wav`."""
    files = [
        pack_root / "REVIEW_PROMPT.md",
        pack_root / "conversations.md",
        pack_root / "conversations.jsonl",
        pack_root / "review.html",
    ]
    files.extend(sorted((pack_root / "audio").glob("*.wav")))
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, arcname=str(p.relative_to(pack_root)).replace("\\", "/"))
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt entry in review zip: {bad}")
    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    return len(files), size_mb


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Gate 0-3 evaluation review pack and Gemini ZIP")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    p.add_argument("--eval-jsonl", type=Path, default=DEFAULT_EVAL_JSONL)
    p.add_argument("--cv-jsonl", type=Path, default=DEFAULT_CV_JSONL)
    p.add_argument("--gate1-raw", type=Path, default=DEFAULT_GATE1_RAW)
    p.add_argument("--gate1-duplex", type=Path, default=DEFAULT_GATE1_DUPLEX)
    p.add_argument("--gate2-json", type=Path, default=DEFAULT_GATE2)
    p.add_argument("--gate3-md", type=Path, default=DEFAULT_GATE3_MD)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    p.add_argument("--no-require-patched", dest="require_patched", action="store_false", default=True)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    eval_records = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    cv_records = [json.loads(l) for l in args.cv_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    gate1_raw = json.loads(args.gate1_raw.read_text(encoding="utf-8"))
    gate1_duplex = json.loads(args.gate1_duplex.read_text(encoding="utf-8"))
    gate2_rep = json.loads(args.gate2_json.read_text(encoding="utf-8"))

    samples = select_curated_samples(eval_records, gate2_rep, cv_records, gate1_raw, gate1_duplex)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EngineConfig(
        model_path=str(args.model),
        mmproj_path=str(args.mmproj),
        n_ctx=8192,
        kv_q8_0=True,
        swa_full=True,
        require_patched_tokens=args.require_patched,
    )
    with Gemma4AudioEngine(cfg) as eng:
        rows = evaluate_curated_samples(eng, samples, args.out_dir)

    (args.out_dir / "conversations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    write_review_html(rows, args.out_dir / "review.html")
    write_conversations_md(rows, args.gate3_md, args.out_dir / "conversations.md")
    write_review_prompt_md(len(rows), args.out_dir / "REVIEW_PROMPT.md")
    n_files, size_mb = build_review_zip(args.out_dir, args.zip_path)
    print(json.dumps({"n_samples": len(rows), "zip_files": n_files, "zip_size_mb": round(size_mb, 3)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
