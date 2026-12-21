"""Verify the merged production `DuplexSession.generate_live_backchannel` on eval_v2 clips.

The generation pass uses the production method exactly as the v0.9.2 server does
(`recent_phrases=..., max_tokens=16, temperature=0.0`) and compares its later probe
decisions/scores with an untouched baseline twin session.
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
import hashlib
import inspect
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import (
    ACT_LISTEN,
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    EVT_LISTENING,
    STEP_FRAMES,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig


def load_default_talk_prompt() -> str:
    try:
        from tofu_duplex.server import DEFAULT_TALK_PROMPT as prompt

        return prompt
    except ModuleNotFoundError:
        pass
    server_path = ROOT / "src" / "tofu_duplex" / "server.py"
    tree = ast.parse(server_path.read_text(encoding="utf-8"), filename=str(server_path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT_TALK_PROMPT" for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "DEFAULT_TALK_PROMPT":
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise RuntimeError(f"DEFAULT_TALK_PROMPT not found in {server_path}")


DEFAULT_TALK_PROMPT = load_default_talk_prompt()
STEP = STEP_FRAMES * AUDIO_FRAME_SAMPLES
_BC_PARAMS = inspect.signature(DuplexSession.generate_live_backchannel).parameters
BC_DEFAULT_TOP_P = float(_BC_PARAMS["top_p"].default)
BC_DEFAULT_MAX_CHARS = int(_BC_PARAMS["max_chars"].default)

SELECT_COUNTS: tuple[tuple[str, int], ...] = (
    ("listen_gap_clean", 10),
    ("listen_long20s", 6),
    ("tofulive_audio", 4),
    ("speak_general", 4),
)

_REPEAT_STRIP_RE = re.compile(r"[\s、。，．,.!?！？…・「」『』（）()\[\]~〜ー-]+")
_PLACEHOLDER_CHARS = ("〇", "◯", "○", "●")
_QUESTION_ENDINGS = ("ですか", "ますか", "でしょうか", "かな", "かしら", "ですかね")


def normalize_repeat(text: str) -> str:
    return _REPEAT_STRIP_RE.sub("", text)


def question_like(text: str) -> bool:
    body = text.rstrip("。！？!?ー〜~")
    return "?" in text or "？" in text or body.endswith(_QUESTION_ENDINGS)


def reject_reasons(raw: str, cleaned: str, max_chars: int = BC_DEFAULT_MAX_CHARS) -> list[str]:
    first = raw.strip().replace("\r", "\n").splitlines()[0].strip() if raw.strip() else ""
    reasons: list[str] = []
    if not first:
        reasons.append("empty")
    if "?" in raw or "？" in raw:
        reasons.append("question")
    if any(ch in first for ch in _PLACEHOLDER_CHARS):
        reasons.append("placeholder")
    if len(first.strip("「」『』\"'（）() ")) > max_chars:
        reasons.append("too_long")
    if first and not cleaned and not reasons:
        reasons.append("cleaner_reject")
    return reasons


def transcript_excerpt_at(transcript: str, t_ms: float, total_ms: float, window: int = 120) -> str:
    if not transcript:
        return ""
    if len(transcript) <= window:
        return transcript
    frac = min(1.0, max(0.0, float(t_ms) / max(float(total_ms), 1.0)))
    cut = int(round(len(transcript) * frac))
    if cut <= 0:
        return transcript[:window]
    return transcript[max(0, cut - window) : cut]


def history_from_row(row: dict[str, Any]) -> list[HistoryTurn]:
    out: list[HistoryTurn] = []
    for item in row.get("history") or []:
        user_text = item.get("user_text")
        user_audio_n_tokens = item.get("user_audio_n_tokens")
        if user_text is None and user_audio_n_tokens is None:
            user_text = ""
        out.append(
            HistoryTurn(
                user_text=user_text,
                user_audio_n_tokens=user_audio_n_tokens,
                user_audio_path=item.get("user_audio_path"),
                ai_text=item.get("ai_text") or "",
                evt_id=int(item.get("evt_id") or EVT_LISTENING),
                ai_action_id=item.get("ai_action_id"),
            )
        )
    return out


def score_snapshot(sess: DuplexSession, result: Any) -> dict[int, float]:
    scores = getattr(sess, "_span_scores", None)
    if isinstance(scores, dict) and scores:
        return {int(k): float(v) for k, v in scores.items()}
    return {int(k): float(v) for k, v in (result.logits_summary or {}).items()}


def make_session(
    eng: Gemma4AudioEngine,
    probe_dir: str,
    system_text: str,
    history: Sequence[HistoryTurn],
    seed: int,
) -> DuplexSession:
    probe = OptionCProbe(probe_dir)
    cfg = SessionConfig(**probe.session_config_overrides())
    sess = DuplexSession(eng, system_text=system_text, history=list(history), cfg=cfg, seed=seed, probe=probe)
    sess.start(playing=False)
    return sess


def run_baseline_pass(
    eng: Gemma4AudioEngine,
    probe_dir: str,
    system_text: str,
    history: Sequence[HistoryTurn],
    pcm: np.ndarray,
    n_ticks: int,
    seed: int,
) -> list[dict[str, Any]]:
    sess = make_session(eng, probe_dir, system_text, history, seed)
    records: list[dict[str, Any]] = []
    for t in range(n_ticks):
        result = sess.step_audio(pcm[t * STEP : (t + 1) * STEP], auto=True)
        if result is None:
            continue
        records.append(
            {
                "tick": t,
                "decision": int(result.decision),
                "raw_decision": int(result.raw_decision),
                "scores": score_snapshot(sess, result),
                "dropped_idle": bool(result.dropped_idle),
            }
        )
        if result.decision == ACT_SPEAK:
            break
    return records


def run_generation_pass(
    eng: Gemma4AudioEngine,
    probe_dir: str,
    system_text: str,
    history: Sequence[HistoryTurn],
    pcm: np.ndarray,
    n_ticks: int,
    seed: int,
    clip_id: str,
    subtype: str,
    transcript: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sess = make_session(eng, probe_dir, system_text, history, seed)
    records: list[dict[str, Any]] = []
    fires: list[dict[str, Any]] = []
    recent_phrases: deque[str] = deque(maxlen=4)
    total_ms = float(pcm.size) / 16000.0 * 1000.0

    for t in range(n_ticks):
        result = sess.step_audio(pcm[t * STEP : (t + 1) * STEP], auto=True)
        if result is None:
            continue
        records.append(
            {
                "tick": t,
                "decision": int(result.decision),
                "raw_decision": int(result.raw_decision),
                "scores": score_snapshot(sess, result),
                "dropped_idle": bool(result.dropped_idle),
            }
        )
        if (
            result.backchannel
            and result.decision == ACT_LISTEN
            and not result.speak_held
            and not result.muted
            and not result.dropped_idle
        ):
            bc = sess.generate_live_backchannel(
                recent_phrases=tuple(recent_phrases),
                max_tokens=16,
                temperature=0.0,
            )
            raw = str(bc.raw_text or "")
            cleaned = str(bc.text or "")
            t_ms = round((t + 1) * 240.0, 1)
            reasons = reject_reasons(raw, cleaned)
            fires.append(
                {
                    "clip_id": clip_id,
                    "subtype": subtype,
                    "transcript_excerpt": transcript_excerpt_at(transcript, t_ms, total_ms),
                    "tick": t,
                    "t_ms": t_ms,
                    "backchannel_prob": round(float(result.backchannel_prob), 4),
                    "raw_text": raw,
                    "cleaned": cleaned,
                    "latency_ms": round(float(bc.latency_ms), 2),
                    "reject_reasons": reasons,
                    "question_like_leak": bool(cleaned and question_like(cleaned)),
                    "anti_repeat_context": list(recent_phrases),
                    "dynamic": bool(bc.dynamic),
                }
            )
            if cleaned:
                recent_phrases.append(cleaned)
        if result.decision == ACT_SPEAK:
            break
    return records, fires


def score_diff(a: dict[int, float], b: dict[int, float]) -> float:
    worst = 0.0
    for key in sorted(set(a) | set(b)):
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            worst = max(worst, 1.0e30)
            continue
        af = float(av)
        bf = float(bv)
        if not (math.isfinite(af) and math.isfinite(bf)):
            same_nan = math.isnan(af) and math.isnan(bf)
            same_inf = af == bf
            if not (same_nan or same_inf):
                worst = max(worst, 1.0e30)
            continue
        worst = max(worst, abs(af - bf))
    return worst


def compare_records(
    base: list[dict[str, Any]],
    gen: list[dict[str, Any]],
    first_fire_tick: int | None,
) -> dict[str, Any]:
    same_len = min(len(base), len(gen))
    decision_mismatches = abs(len(base) - len(gen))
    max_abs_logit_diff_all = 0.0
    max_abs_logit_diff_post = 0.0
    post_ticks = 0
    for i in range(same_len):
        if int(base[i]["decision"]) != int(gen[i]["decision"]):
            decision_mismatches += 1
        diff = score_diff(base[i]["scores"], gen[i]["scores"])
        max_abs_logit_diff_all = max(max_abs_logit_diff_all, diff)
        if first_fire_tick is not None and i > first_fire_tick:
            post_ticks += 1
            max_abs_logit_diff_post = max(max_abs_logit_diff_post, diff)
    return {
        "decision_mismatches": int(decision_mismatches),
        "ticks_compared": int(same_len),
        "n_ticks_baseline": len(base),
        "n_ticks_generated": len(gen),
        "max_abs_logit_diff": max_abs_logit_diff_post,
        "max_abs_logit_diff_all_ticks": max_abs_logit_diff_all,
        "post_rollback_ticks_checked": int(post_ticks),
    }


def select_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for subtype, count in SELECT_COUNTS:
        selected.extend([r for r in rows if r.get("subtype") == subtype][:count])
    return selected


def transcript_of(row: dict[str, Any]) -> str:
    return row.get("heard_text") or row.get("full_text") or (row.get("meta") or {}).get("transcript") or row.get("text") or ""


def audio_path_of(row: dict[str, Any]) -> str:
    path = row.get("audio_path") or row.get("audio")
    if not path:
        raise ValueError(f"Dataset row {row.get('id')!r} has no audio_path/audio")
    return str(path)


def summarize_clips(clips: list[dict[str, Any]]) -> dict[str, Any]:
    fires = [f for clip in clips for f in clip["fires"]]
    latencies = [float(f["latency_ms"]) for f in fires]
    total = len(fires)
    non_empty = sum(1 for f in fires if f.get("cleaned"))
    question_leaks = sum(1 for f in fires if f.get("question_like_leak"))
    raw_question_rejects = sum(1 for f in fires if "question" in (f.get("reject_reasons") or []))
    valid_total = 0
    repeat_total = 0
    all_norms: list[str] = []
    per_clip_unique_rates: list[float] = []
    for clip in clips:
        seen: set[str] = set()
        clip_norms: list[str] = []
        for fire in clip["fires"]:
            norm = normalize_repeat(fire.get("cleaned") or "")
            if not norm:
                continue
            valid_total += 1
            clip_norms.append(norm)
            all_norms.append(norm)
            if norm in seen:
                repeat_total += 1
            seen.add(norm)
        if clip_norms:
            per_clip_unique_rates.append(len(set(clip_norms)) / len(clip_norms))
    return {
        "clips": len(clips),
        "total_fires": total,
        "non_empty_cleaned": non_empty,
        "non_empty_cleaned_rate": (non_empty / total) if total else None,
        "question_like_leaks": question_leaks,
        "question_like_leak_rate": (question_leaks / total) if total else None,
        "raw_question_rejects": raw_question_rejects,
        "repeat_within_clip": repeat_total,
        "repeat_rate_within_clip": (repeat_total / valid_total) if valid_total else None,
        "prior_A_repeat_rate_within_clip": 0.20,
        "prior_B_repeat_rate_within_clip": 0.40,
        "unique_phrase_count": len(set(all_norms)),
        "unique_phrase_rate": (len(set(all_norms)) / len(all_norms)) if all_norms else None,
        "mean_unique_within_clip_rate": (float(np.mean(per_clip_unique_rates)) if per_clip_unique_rates else None),
        "median_latency_ms": round(float(np.median(latencies)), 2) if latencies else None,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
        "max_latency_ms": round(float(np.max(latencies)), 2) if latencies else None,
        "within_240ms_rate": (sum(1 for x in latencies if x <= 240.0) / len(latencies)) if latencies else None,
        "total_decision_mismatches": int(sum(int(c["decision_mismatches"]) for c in clips)),
        "clips_with_decision_mismatches": int(sum(1 for c in clips if int(c["decision_mismatches"]))),
        "total_ticks_checked": int(sum(int(c["ticks_compared"]) for c in clips)),
        "post_rollback_ticks_checked": int(sum(int(c["post_rollback_ticks_checked"]) for c in clips)),
        "max_abs_logit_diff": max([float(c["max_abs_logit_diff"]) for c in clips] or [0.0]),
        "max_abs_logit_diff_all_ticks": max([float(c["max_abs_logit_diff_all_ticks"]) for c in clips] or [0.0]),
    }


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_provenance() -> dict[str, Any]:
    files = {
        "session_py": ROOT / "src" / "tofu_duplex" / "session.py",
        "proactive_py": ROOT / "src" / "tofu_duplex" / "proactive.py",
        "server_py": ROOT / "src" / "tofu_duplex" / "server.py",
        "probe_py": ROOT / "src" / "tofu_duplex" / "probe.py",
    }
    return {
        "root": str(ROOT),
        "sha256": {name: sha256_file(path) for name, path in files.items()},
        "default_talk_prompt_sha256": hashlib.sha256(DEFAULT_TALK_PROMPT.encode("utf-8")).hexdigest(),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = select_rows(rows)
    if args.max_clips is not None:
        selected = selected[: args.max_clips]
    if not selected:
        raise RuntimeError("No eval_v2 clips selected")

    eng = Gemma4AudioEngine(
        EngineConfig(
            model_path=args.model,
            mmproj_path=args.mmproj,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            require_patched_tokens=False,
        )
    )
    clips: list[dict[str, Any]] = []
    try:
        for selection_index, row in enumerate(selected):
            wav_path = Path(args.audio_root) / audio_path_of(row)
            pcm = dsp.read_wav_16k(wav_path)
            n_ticks = int(pcm.size // STEP)
            if n_ticks <= 0:
                continue
            transcript = transcript_of(row)
            history = history_from_row(row)
            base = run_baseline_pass(
                eng,
                args.probe_dir,
                DEFAULT_TALK_PROMPT,
                history,
                pcm,
                n_ticks,
                args.seed,
            )
            gen_ticks = len(base)
            gen, fires = run_generation_pass(
                eng,
                args.probe_dir,
                DEFAULT_TALK_PROMPT,
                history,
                pcm,
                gen_ticks,
                args.seed,
                str(row.get("id")),
                str(row.get("subtype")),
                transcript,
            )
            first_fire_tick = min((int(f["tick"]) for f in fires), default=None)
            comparison = compare_records(base, gen, first_fire_tick)
            clips.append(
                {
                    "clip_id": row.get("id"),
                    "selection_index": selection_index,
                    "subtype": row.get("subtype"),
                    "audio_path": audio_path_of(row),
                    "transcript": transcript,
                    "duration_ms": round(float(pcm.size) / 16000.0 * 1000.0, 1),
                    **comparison,
                    "first_fire_tick": first_fire_tick,
                    "fires": fires,
                }
            )
            print(
                f"[{selection_index + 1}/{len(selected)}] {row.get('id')} done ({gen_ticks} ticks, {len(fires)} fires)",
                file=sys.stderr,
                flush=True,
            )
    finally:
        eng.close()

    summary = summarize_clips(clips)
    nonempty_fires = [f for clip in clips for f in clip["fires"] if f.get("cleaned")]
    return {
        "benchmark": "v092_prod_bc_verify",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "production_call": {
            "method": "DuplexSession.generate_live_backchannel",
            "recent_phrases": "tuple(recent_phrases), server-style deque(maxlen=4)",
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": BC_DEFAULT_TOP_P,
            "max_chars": BC_DEFAULT_MAX_CHARS,
            "system_prompt": "DEFAULT_TALK_PROMPT",
        },
        "unique_phrase_rate_definition": "distinct normalized non-empty cleaned phrases / all non-empty cleaned phrases across the 24 clips",
        "seed": args.seed,
        "probe_dir": str(args.probe_dir),
        "dataset": str(args.dataset),
        "audio_root": str(args.audio_root),
        "selected_counts": {subtype: count for subtype, count in SELECT_COUNTS},
        "selected_clip_ids": [row.get("id") for row in selected],
        "source_provenance": source_provenance(),
        "summary": summary,
        "examples": [
            {
                "clip_id": f["clip_id"],
                "subtype": f["subtype"],
                "t_ms": f["t_ms"],
                "raw_text": f["raw_text"],
                "cleaned": f["cleaned"],
                "latency_ms": f["latency_ms"],
                "transcript_excerpt": f["transcript_excerpt"],
            }
            for f in nonempty_fires[:15]
        ],
        "clips": clips,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--dataset", default="v09/data/duplex_v2/eval_v2.jsonl")
    ap.add_argument("--audio-root", default="v09")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    args = ap.parse_args()

    data = evaluate(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(data["summary"], ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
