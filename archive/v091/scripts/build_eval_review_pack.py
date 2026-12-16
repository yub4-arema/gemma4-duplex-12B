"""Build a clean-room evaluation conversation-log review pack (`review.html` + `*_for_gemini.zip`).

Selects ~38 stratified PASS/FAIL samples across `eval.jsonl` and `common_voice_ja_eval.jsonl`,
replays them with the frozen `val`-calibrated `Q4_K_M` `DuplexSession`, exports compact 16 kHz
PCM16 WAVs, and writes `review.html`, `conversations.md`, `conversations.jsonl`,
`REVIEW_PROMPT.md`, and `eval_v09_ep15_review_for_gemini.zip`.

`--probe-dir <bundle>` builds the pack for Option C (stock GGUF + hidden-state probe) instead: the
bundle's frozen calibration drives `DuplexSession` through its public API only, clips are seeded as
in `eval_gates` so the replayed decisions are the gated ones, and no control token may reach the KV.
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
# Frozen assets: read-only. Nothing in v091 writes below this directory (`tests/test_v09_frozen.py`).
V09_ROOT = REPO_ROOT / "v09"
V091_ROOT = REPO_ROOT / "v091"
V09_SRC = V091_ROOT / "src"
for p in (V09_SRC, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_gates import (  # noqa: E402
    DEFAULT_MODEL as STOCK_MODEL,
    _KvAudit,
    _confirmed_action,
    _load_pcm_16k_floored,
    _option_c_engine_config,
    _pad_to_frame,
    _playback_speech_confirmed,
    _prime_session,
    _probe_session_config,
    _step_chunks,
)
from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402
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
DEFAULT_OUT_DIR = V091_ROOT / "work" / "eval_v09_ep15_review"
DEFAULT_ZIP_PATH = V091_ROOT / "work" / "eval_v09_ep15_review_for_gemini.zip"

FROZEN_BIAS: dict[int, float] = {ACT_SPEAK: -1.5, ACT_LISTEN: 0.0, ACT_IDLE: 2.0, ACT_YIELD: 0.5}
FROZEN_ONSET_TICKS = 2
FROZEN_SPEAK_TICKS = 2
FROZEN_YIELD_TICKS = 1

CV_SYSTEM_PROMPT = "あなたは AI の「調咲 トウフ」です。相手の音声を聴いて、自然な日本語で短く返事をしてください。"
TICK_MS = STEP_FRAMES * AUDIO_FRAME_SAMPLES / 16.0
# Why: CV clips stop right after the words. A live mic keeps sending silence, long enough here for
# the 2.4 s fallback to fire, so the replay does too.
CV_TRAILING_SILENCE_TICKS = 11
# (subtype, PASS count, FAIL count, record filter); a short bucket is backfilled from the other.
PROBE_QUOTAS: tuple[tuple[str, int, int, str], ...] = (
    ("tofulive_audio", 2, 2, "no_history"),
    ("tofulive_audio", 2, 2, "history"),
    ("speak_general", 2, 2, ""),
    ("speak_tts", 2, 1, ""),
    ("listen_long20s", 2, 1, ""),
    ("listen_gap_clean", 2, 2, ""),
    ("play_bc_long", 2, 1, ""),
    ("yield_barge", 2, 2, ""),
    ("idle_listening", 1, 1, ""),
    ("idle_playing", 1, 1, "truncated"),
)
# Ranks by CER: (lowest, around the median, highest).
PROBE_CV_QUOTA = (3, 2, 3)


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

        system_text = str(rec.get("system_text") or "")
        history = rec.get("history") or []
        if evt_id == EVT_PLAYING and not history:
            sess = DuplexSession(engine=engine, system_text=system_text, cfg=cfg, seed=8000 + idx)
            sess.start(playing=True)
        else:
            sess = _prime_session(engine, system_text, history, v09_root, evt_id == EVT_PLAYING, cfg, 8000 + idx)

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


def _matches(rec: dict[str, Any], flt: str) -> bool:
    if flt == "history":
        return bool(rec.get("history"))
    if flt == "no_history":
        return not rec.get("history")
    if flt == "truncated":
        return bool((rec.get("meta") or {}).get("truncated_ai_history"))
    return True


def select_probe_samples(
    eval_records: Sequence[dict[str, Any]],
    gate2_report: dict[str, Any],
    cv_records: Sequence[dict[str, Any]],
    gate1_report: dict[str, Any],
    seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Stratify eval clips by the official Gate 2 verdict and CV clips by the Gate 1 CER."""
    g2_by_id = {str(s["id"]): s for s in gate2_report.get("samples", [])}
    audio_recs = [r for r in eval_records if r.get("audio_path") is not None and r.get("evt_id") is not None]
    items: list[dict[str, Any]] = []
    for idx, rec in enumerate(audio_recs):
        g2 = g2_by_id.get(str(rec["id"]))
        if g2 is None:
            continue
        # The index among audio records seeds the comfort noise and session exactly as Gate 2 does.
        items.append(
            {
                **rec,
                "_audio_idx": idx,
                "_gate2_pass": g2["true_action"] == g2["pred_action"],
                "_g2_pred_action": g2["pred_action"],
            }
        )
    order = np.random.default_rng(seed).permutation(len(items))
    items = [items[i] for i in order]

    selected: list[dict[str, Any]] = []
    for subtype, n_pass, n_fail, flt in PROBE_QUOTAS:
        pool = [r for r in items if r.get("subtype") == subtype and _matches(r, flt)]
        selected.extend(_pick_pass_fail(pool, n_pass, n_fail))

    gate1_by_sid = {
        str(s.get("session_id")): s for s in gate1_report.get("common_voice_ja", {}).get("per_sample", [])
    }
    cv_items: list[dict[str, Any]] = []
    for rec in cv_records:
        sid = str(rec.get("session_id"))
        info = gate1_by_sid.get(sid)
        turn = next(
            (
                t
                for t in rec.get("turns") or []
                if int(t.get("turn_index", -1)) == 0 and t.get("action") == "ACT_SPEAK"
            ),
            None,
        )
        if info is None or turn is None:
            continue
        cv_items.append(
            {
                "id": sid,
                "category": "common_voice_ja",
                "subtype": str(rec.get("acoustic_profile") or "common_voice_ja"),
                "evt_id": EVT_LISTENING,
                "action_id": ACT_SPEAK,
                "system_text": CV_SYSTEM_PROMPT,
                "history": [],
                "audio_path": str(turn["audio_path"]).replace("\\", "/"),
                "heard_text": str(turn["user_text"]),
                "full_text": str(turn["user_text"]),
                "hyp_raw": str(info.get("hyp", "")),
                "cer_raw": float(info.get("cer", 1.0)),
                "_is_repo_root_audio": True,
            }
        )
    cv_items.sort(key=lambda x: (x["cer_raw"], x["id"]))
    n_low, n_mid, n_high = PROBE_CV_QUOTA
    mid_start = max(n_low, len(cv_items) // 2 - n_mid // 2)
    picked = cv_items[:n_low] + cv_items[mid_start : mid_start + n_mid] + cv_items[-n_high:]
    selected.extend({x["id"]: x for x in picked}.values())
    return selected


def _reply_to_whole_clip(sess: DuplexSession, pcm: np.ndarray) -> str:
    """Hear every 240 ms chunk without letting the FSM end the turn early, then answer."""
    chunks = _step_chunks(pcm)
    for i, chunk in enumerate(chunks):
        sess.step_audio(chunk, force_decision=ACT_SPEAK if i == len(chunks) - 1 else ACT_LISTEN)
    return sess.generate_reply().text


def evaluate_probe_samples(
    engine: Any,
    probe: OptionCProbe,
    samples: Sequence[dict[str, Any]],
    out_dir: Path,
    v09_root: Path = V09_ROOT,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Replay samples under Option C with the server's own `SessionConfig`.

    `reply_text` is what the runtime says when it decides to speak (also on a false interrupt).
    For speech that should be answered but was cut or missed, `full_reply_text` is the answer to
    the whole clip.
    """
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    cfg = _probe_session_config(probe)

    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(samples):
        rid = str(rec["id"])
        evt_id = int(rec["evt_id"])
        true_act = int(rec["action_id"])
        category = str(rec.get("category", ""))
        is_cv = bool(rec.get("_is_repo_root_audio"))
        root = repo_root if is_cv else v09_root
        audio_idx = rec.get("_audio_idx")
        pcm_seed = 7 if audio_idx is None else 2000 + int(audio_idx)
        sess_seed = 8000 + idx if audio_idx is None else 3000 + int(audio_idx)
        meta = rec.get("meta") or {}

        pcm = _load_pcm_16k_floored(root / str(rec["audio_path"]).replace("\\", "/"), seed=pcm_seed)
        dsp.save_wav_pcm16(audio_dir / f"{rid}.wav", pcm)
        clip_ms = pcm.size / 16.0
        pcm = _pad_to_frame(pcm)
        fed = pcm
        if is_cv:
            silence = np.zeros(CV_TRAILING_SILENCE_TICKS * STEP_FRAMES * AUDIO_FRAME_SAMPLES, dtype=np.float32)
            fed = np.concatenate([pcm, dsp.ensure_comfort_floor(silence, np.random.default_rng(pcm_seed))])

        history = rec.get("history") or []
        system_text = str(rec.get("system_text") or "")

        def prime() -> DuplexSession:
            return _prime_session(
                engine, system_text, history, v09_root, evt_id == EVT_PLAYING, cfg, sess_seed, probe=probe
            )

        sess = prime()
        turn_change = ACT_YIELD if evt_id == EVT_PLAYING else ACT_SPEAK
        ticks: list[int] = []
        reply_text = ""
        fire_ms: float | None = None
        for chunk in _step_chunks(fed):
            res = sess.step_audio(chunk, auto=True)
            if res is None:
                continue
            ticks.append(res.decision)
            if res.decision == turn_change:
                fire_ms = len(ticks) * TICK_MS
                if turn_change == ACT_SPEAK:
                    reply_text = sess.generate_reply().text
                break
        latched = (
            _playback_speech_confirmed(ticks, cfg.speech_onset_confirm_ticks)
            if evt_id == EVT_PLAYING
            else sess.speech_seen_in_span
        )
        pred_act = _confirmed_action(evt_id, ticks, latched)

        lead = float(meta.get("lead_in_ms") or 0.0)
        speech = float(meta.get("speech_dur_ms") or 0.0)
        speech_end_ms = clip_ms if is_cv else (lead + speech if speech > 0.0 else None)
        cut_early = fire_ms is not None and speech_end_ms is not None and fire_ms < speech_end_ms
        full_reply = ""
        if evt_id == EVT_LISTENING and true_act == ACT_SPEAK and (fire_ms is None or cut_early):
            full_reply = _reply_to_whole_clip(prime(), pcm)

        rows.append(
            {
                "id": rid,
                "category": category,
                "subtype": str(rec.get("subtype") or ""),
                "source": "common_voice_ja (human)" if is_cv else str(rec.get("source") or ""),
                "evt": CONTROL_NAMES[evt_id],
                "true_action": CONTROL_NAMES[true_act],
                "pred_action": CONTROL_NAMES[pred_act],
                "pass": bool(true_act == pred_act),
                "gate2_pred_action": (
                    None if rec.get("_g2_pred_action") is None else CONTROL_NAMES[int(rec["_g2_pred_action"])]
                ),
                "ticks": [CONTROL_NAMES[t] for t in ticks],
                "duration_ms": round(clip_ms, 1),
                "fire_ms": fire_ms,
                "speech_end_ms": None if speech_end_ms is None else round(speech_end_ms, 1),
                "cut_early": bool(cut_early),
                "history": history,
                "truncated_ai_history": bool(meta.get("truncated_ai_history")),
                "system_text": system_text,
                "heard_text": str(rec.get("heard_text") or ""),
                "full_text": str(rec.get("full_text") or ""),
                "reply_text": reply_text,
                "full_reply_text": full_reply,
                "forced_reply_preview": False,
                "hyp_raw": rec.get("hyp_raw"),
                "cer_raw": rec.get("cer_raw"),
                "audio_rel": f"audio/{rid}.wav",
            }
        )
    return rows


def write_system_prompts_md(rows: Sequence[dict[str, Any]], out_path: Path) -> None:
    """List each distinct system prompt once and tag every row with its `prompt_id`."""
    ids: dict[str, str] = {}
    users: dict[str, list[str]] = {}
    for r in rows:
        pid = ids.setdefault(r["system_text"], f"P{len(ids) + 1}")
        r["prompt_id"] = pid
        users.setdefault(pid, []).append(r["id"])
    lines = ["# System prompts", ""]
    for text, pid in ids.items():
        lines += [f"## {pid}", "", f"使用サンプル: {', '.join(users[pid])}", "", "````text", text, "````", ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_probe_review_prompt_md(
    rows: Sequence[dict[str, Any]],
    gate1_report: dict[str, Any],
    gate2_report: dict[str, Any],
    bundle_name: str,
    out_path: Path,
) -> None:
    """Write the Gemini prompt for an Option C pack; every number comes from the gate reports."""
    cv = gate1_report["common_voice_ja"]
    tofu = gate1_report["tofulive"]
    fire = tofu.get("listen_false_fire", {})
    cls = gate2_report["classification"]
    g25 = gate2_report["gate2_5"]

    def verdict(ok: Any) -> str:
        return "PASS" if ok else "FAIL"

    checks = (
        ("発話途中の誤割り込み率 (<=0.10)", "mid_speech_false_interrupt_rate", "mid_speech_false_interrupt_pass"),
        ("発話終了→SPEAK 中央値 ms (<=480)", "speak_latency_median_ms", "speak_latency_pass"),
        ("5 分環境音の誤発火 /分 (<=0.2)", "ambient_false_fire_per_min", "ambient_false_fire_pass"),
        ("YIELD 再現率 (>=0.85)", "yield_recall", "yield_recall_pass"),
        ("YIELD 停止 中央値 ms (<=600)", "yield_stop_latency_median_ms", "yield_stop_latency_pass"),
        ("相槌の通過率 (>=0.85)", "playing_listen_passthrough_rate", "playing_listen_passthrough_pass"),
    )
    table = "\n".join(f"| {label} | {g25[key]} | {verdict(g25[ok])} |" for label, key, ok in checks)
    text = f"""# Google Gemini Task 評価指示: Gemma 4 12B 全二重対話 Option C (`{bundle_name}`)

素の `gemma-4-12b-it-qat-q4_0`（LoRA・追加学習なし）の音声フレーム隠れ状態を、小さな判定プローブが
240 ms ごとに読んで「聴き続ける / 返事をする / 再生を止める」を決める構成です。
返事の文章は素のベースモデルが system prompt と会話履歴だけから生成しています。
主要カテゴリから層化抽出した実評価サンプル **{len(rows)} 件** を同梱しています。

## 同梱ファイル
- `conversations.md`: Gate 0–3 の表と全 {len(rows)} 件の履歴・240 ms 判定推移・生成応答・文字起こし
- `conversations.jsonl`: 同じ内容の構造化データ
- `system_prompts.md`: 各サンプルの system prompt（`prompt_id` で対応）
- `audio/*.wav`: 16 kHz モノラル PCM16
- `review.html`: ブラウザ確認用

## 読み方
- **PASS / FAIL はターン判定だけ**の正誤です。応答文の質は含みません。層化抽出なので PASS 率は母集団の値ではありません。
- `実生成応答` はランタイムが「返事をする」と判定した時点までの音声への応答です。発話途中の誤割り込みでも、実際に話す内容がそのまま載ります。
- `全文聴取後の応答` は、判定が早すぎた・出なかったサンプルについて、音声を最後まで聴かせて生成した参考値です。
- `common_voice_ja` は実際の人の声、それ以外は TTS か合成した環境音です。実マイクでの検証はしていません。
- `common_voice_ja` は、実マイクと同じようにクリップの後ろに無音を続けて再生しています（WAV は元の長さ）。
- `conversations.md` 冒頭の Gate 3 の表は、比較対象とそろえた別の評価集合の値です。下の定量結果と違う数字があります（表の注記を参照）。
- `文字起こし` は応答とは別に、文字起こし専用の system prompt で取った Gate 1 の結果です。

## 定量結果
- Common Voice JA {cv['n_samples']} 件 CER: **{cv['cer']:.4f}**（ベースライン {cv['baseline_cer']:.4f}、差 {cv['cer_delta_pt']:+.2f} pt、{verdict(cv['pass'])}）
- Tofulive {tofu['n_samples']} 件: 制御トークン等のリーク {tofu['total_leaks']}、`[motion:*]` 付与率 {tofu['motion_tag_rate']:.3f}、声タグ付与率 {tofu['voice_tag_rate']:.3f}
- `listen` クリップ {fire.get('n_listen_clips')} 本中の誤発話 {fire.get('n_false_fires')} 件
- `eval_v2` {cls['n_samples']} 件の 240 ms 連続再生: accuracy {cls['accuracy']:.4f} / macro F1 {cls['macro_f1']:.4f}

| Gate 2.5 指標 | 値 | 判定 |
| --- | ---: | --- |
{table}

## 評価観点（`audio/*.wav` を実際に聴いて `conversations.md` と突き合わせる）
1. **実人声の聴き取りと会話理解 (`common_voice_ja`)**: 文字起こしが音声と一字一句合っているか。応答が発話内容を正しく踏まえているか。
2. **トウフ人格とタグ (`tofulive_audio`、音声のみ・履歴あり)**: 「調咲トウフ」として自然な口調・テンポか。`[motion:*]` と声タグが system prompt の指定どおりか。
   system prompt 内の例や決まり文句の丸写し、サンプル間で同じ型の繰り返し（テンプレ暗記）があれば該当 ID を挙げてください。
3. **ターン判定の失敗原因**: `speak_*` の早切り・取りこぼし、`listen_long20s` / `listen_gap_clean` の途中割り込み、
   `play_bc_long` の誤停止、`yield_barge` の見逃し、`idle_*` の誤発火について、音声上の共通原因を特定してください。
4. **次の改善**: データ追加・プローブ再学習・ヒステリシス調整・system prompt のうち、打つべき手を優先度順に提案してください。

## 出力フォーマット
1. **総合所見（5 行以内）**
2. **4 観点ごとの分析（サンプル ID と聴取所見を引用）**
3. **改善アクションリスト（High / Med / Low）**
"""
    out_path.write_text(text, encoding="utf-8")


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
            )
            if r.get("cer_duplex") is not None:
                g1_html += f' | <b>duplex (CER {r["cer_duplex"]:.2f}):</b> {html.escape(str(r.get("hyp_duplex") or "—"))}'
            g1_html += "</div>"
        reply_lbl = "Reply (forced)" if r.get("forced_reply_preview") else "Reply"
        reply_html = (
            f'<div class="reply"><b>{reply_lbl}:</b> {html.escape(r["reply_text"])}</div>'
            if r.get("reply_text")
            else ""
        )
        if r.get("full_reply_text"):
            reply_html += f'<div class="reply"><b>Reply (whole clip):</b> {html.escape(r["full_reply_text"])}</div>'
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
    title: str = "v09 (`Q4_K_M`, `checkpoint-ep15-step249`) 評価会話ログ",
) -> None:
    """Write complete Japanese conversation logs and Gate 0-3 summary."""
    lines = [f"# {title}", ""]
    if gate3_md_path and gate3_md_path.exists():
        lines.append(gate3_md_path.read_text(encoding="utf-8").strip())
        lines.append("")
    lines.append(f"## 抽出サンプル一覧（{len(rows)} 件）")
    lines.append("")
    for r in rows:
        status = "PASS" if r["pass"] else "FAIL"
        lines.append(f"### `{r['id']}` ({r['category']} / {r['subtype']}) — **{status}** (`{r['true_action']} -> {r['pred_action']}`)")
        lines.append(f"- 音声: `{r['audio_rel']}` ({r['duration_ms']:.0f} ms, `{r['evt']}`)")
        if r.get("prompt_id"):
            lines.append(f"- system prompt: `{r['prompt_id']}` / 出所: {r['source']}")
        if r.get("fire_ms") is not None:
            # Why not call it speech end for CV: only the end of the recording is known there.
            is_cv = r["category"] == "common_voice_ja"
            end_label = "クリップ終端" if is_cv else "発話終了"
            end = f"、{end_label} {r['speech_end_ms']:.0f} ms" if r.get("speech_end_ms") is not None else ""
            early = ("（終端より前）" if is_cv else "（早切り）") if r.get("cut_early") else ""
            lines.append(f"- 判定が出た時刻: {r['fire_ms']:.0f} ms{end}{early}")
        if r["history"]:
            lines.append("- 会話履歴:")
            for h in r["history"]:
                u = h.get("user_text") or f"[audio {h.get('user_audio_n_tokens', '?')} tok]"
                lines.append(f"  - User: {u}")
                if h.get("ai_text"):
                    cut = "（途中で打ち切り）" if r.get("truncated_ai_history") and h is r["history"][-1] else ""
                    lines.append(f"  - AI: {h['ai_text']}{cut}")
        lines.append(f"- 入力発話 (`heard_text`): `{r['heard_text'] or '—'}`")
        if r["full_text"] and r["full_text"] != r["heard_text"]:
            lines.append(f"- 全文 (`full_text`): `{r['full_text']}`")
        lines.append(f"- 240ms ティック推移: `{' -> '.join(r['ticks'])}`")
        if r.get("reply_text"):
            lbl = "強制ACT_SPEAK応答プレビュー" if r.get("forced_reply_preview") else "実生成応答"
            lines.append(f"- {lbl}: {r['reply_text']}")
        if r.get("full_reply_text"):
            lines.append(f"- 全文聴取後の応答: {r['full_reply_text']}")
        if r.get("hyp_raw") is not None:
            line = f"- Gate 1 文字起こし: raw=`{r.get('hyp_raw')}` (CER {r.get('cer_raw'):.3f})"
            if r.get("cer_duplex") is not None:
                line += f" / duplex=`{r.get('hyp_duplex')}` (CER {r['cer_duplex']:.3f})"
            lines.append(line)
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
    """Package `REVIEW_PROMPT.md`, `conversations.*`, `review.html`, and `audio/*.wav`.

    `system_prompts.md` is included when the pack has one.
    """
    files = [
        pack_root / "REVIEW_PROMPT.md",
        pack_root / "conversations.md",
        pack_root / "conversations.jsonl",
        pack_root / "review.html",
    ]
    if (pack_root / "system_prompts.md").exists():
        files.append(pack_root / "system_prompts.md")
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
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    p.add_argument("--eval-jsonl", type=Path, default=None)
    p.add_argument("--cv-jsonl", type=Path, default=DEFAULT_CV_JSONL)
    p.add_argument("--gate1-raw", type=Path, default=None)
    p.add_argument("--gate1-duplex", type=Path, default=DEFAULT_GATE1_DUPLEX)
    p.add_argument("--gate2-json", type=Path, default=None)
    p.add_argument("--gate3-md", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--zip-path", type=Path, default=None)
    p.add_argument("--no-require-patched", dest="require_patched", action="store_false", default=True)
    p.add_argument("--probe-dir", type=Path, default=None, help="Build the pack for Option C with this probe bundle.")
    probe_dir = p.parse_known_args(argv)[0].probe_dir

    if probe_dir is None:
        defaults = {
            "model": DEFAULT_MODEL,
            "eval_jsonl": DEFAULT_EVAL_JSONL,
            "gate1_raw": DEFAULT_GATE1_RAW,
            "gate2_json": DEFAULT_GATE2,
            "gate3_md": DEFAULT_GATE3_MD,
            "out_dir": DEFAULT_OUT_DIR,
            "zip_path": DEFAULT_ZIP_PATH,
        }
    else:
        name = probe_dir.resolve().name
        gates = V09_ROOT / "work" / f"eval_{name}"
        defaults = {
            "model": STOCK_MODEL,
            "eval_jsonl": V09_ROOT / "data" / "duplex_v2" / "eval_v2.jsonl",
            "gate1_raw": gates / "gate1.json",
            "gate2_json": gates / "gate2.json",
            "gate3_md": gates / "gate3_comparison.md",
            "out_dir": V091_ROOT / "work" / f"eval_{name}_review",
            "zip_path": V091_ROOT / "work" / f"eval_{name}_review_for_gemini.zip",
        }
    p.set_defaults(**defaults)
    return p.parse_args(argv)


def _build_probe_pack(args: argparse.Namespace, eval_records: list, cv_records: list) -> int:
    probe = OptionCProbe(args.probe_dir)
    gate1 = json.loads(args.gate1_raw.read_text(encoding="utf-8"))
    gate2 = json.loads(args.gate2_json.read_text(encoding="utf-8"))
    samples = select_probe_samples(eval_records, gate2, cv_records, gate1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Why clear: clips left by an earlier selection would be zipped along with this one.
    for stale in (args.out_dir / "audio").glob("*.wav"):
        stale.unlink()

    with Gemma4AudioEngine(_option_c_engine_config(args)) as eng, _KvAudit(eng) as audit:
        rows = evaluate_probe_samples(eng, probe, samples, args.out_dir)
    if not audit.clean:
        raise RuntimeError(f"A control token or literal PAD reached the KV: {audit.summary()}")

    write_system_prompts_md(rows, args.out_dir / "system_prompts.md")
    (args.out_dir / "conversations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    name = args.probe_dir.resolve().name
    write_review_html(rows, args.out_dir / "review.html")
    write_conversations_md(
        rows, args.gate3_md, args.out_dir / "conversations.md", title=f"v09 Option C (`{name}`) 評価会話ログ"
    )
    write_probe_review_prompt_md(rows, gate1, gate2, name, args.out_dir / "REVIEW_PROMPT.md")
    n_files, size_mb = build_review_zip(args.out_dir, args.zip_path)
    replayed = [r for r in rows if r["gate2_pred_action"] is not None]
    print(
        json.dumps(
            {
                "n_samples": len(rows),
                "zip_files": n_files,
                "zip_size_mb": round(size_mb, 3),
                "gate2_replay_matches": sum(r["gate2_pred_action"] == r["pred_action"] for r in replayed),
                "gate2_replayed": len(replayed),
                "kv_audit": audit.summary(),
            },
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    eval_records = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    cv_records = [json.loads(l) for l in args.cv_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.probe_dir is not None:
        return _build_probe_pack(args, eval_records, cv_records)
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
