"""Benchmark v0.9.2 context-aware live-audio backchannel generation on real eval_v2 clips.

Measures:
1. Naturalness and grounding of generated Japanese backchannels directly from the live audio KV span.
2. End-to-end generation latency (ms), including the transient close/generate/rollback cycle.
3. Post-rollback invariance: probe decisions and logits match an untouched session on later ticks.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import time
from dataclasses import dataclass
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
    CHANNEL_END,
    CHANNEL_START,
    EOA_ID,
    EVT_LISTENING,
    STEP_FRAMES,
    TURN_END,
    TURN_START,
    HistoryTurn,
    sample_next_token,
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

CONCISE_HINT = (
    "相手はまだ話の途中です。直前に相手が話した内容を理解したことを示す、2〜14文字の自然な理解相槌"
    "（例:「〇〇だねー」「大変だったね」等）を1つだけ出力してください。質問・アドバイスは禁止です。"
)

TOFU_PERSONA_HINT = (
    "相手はまだ話の途中です。直前に相手が話した内容を理解したことを示す、2〜14文字の短い相槌を1つだけ出力してください。"
    "調咲トウフの明るい丁寧語で、砕けた共感に合わせてください"
    "（例:「〇〇ですねー」「大変でしたね」「なるほど、〇〇ですか」「すごいです！」）。"
    "ただし、まだ話題が十分出ていないときは「うんうん」「なるほど」など短い頷きにしてください。"
    "質問・アドバイスは禁止です。"
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    hint: str
    temperature: float
    top_p: float
    max_tokens: int
    seed_offset: int


VARIANTS: dict[str, VariantSpec] = {
    "concise_greedy": VariantSpec(
        name="concise_greedy",
        hint=CONCISE_HINT,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
        seed_offset=11,
    ),
    "tofu_persona_greedy": VariantSpec(
        name="tofu_persona_greedy",
        hint=TOFU_PERSONA_HINT,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
        seed_offset=22,
    ),
    "tofu_persona_temp03": VariantSpec(
        name="tofu_persona_temp03",
        hint=TOFU_PERSONA_HINT,
        temperature=0.3,
        top_p=0.9,
        max_tokens=16,
        seed_offset=33,
    ),
}

SELECT_COUNTS: tuple[tuple[str, int], ...] = (
    ("listen_gap_clean", 10),
    ("listen_long20s", 6),
    ("tofulive_audio", 4),
    ("speak_general", 4),
)

_REPEAT_STRIP_RE = re.compile(r"[\s、。，．,.!?！？…・「」『』（）()\[\]~〜ー-]+")
_PLACEHOLDER_CHARS = ("〇", "◯", "○", "●")


def build_inline_hint(spec: VariantSpec, previous_phrases: Sequence[str]) -> str:
    anti = ""
    if previous_phrases:
        shown = "、".join(f"「{p}」" for p in previous_phrases[-4:])
        anti = f" 直前の相槌: {shown} は繰り返さないでください。"
    return "\n[相槌指示: " + spec.hint + anti + "]"


def clean_bc_phrase(raw: str, max_chars: int = 18) -> str:
    text = raw.strip().replace("\r", "\n").splitlines()[0].strip() if raw.strip() else ""
    text = text.strip("「」『』\"'（）() ")
    for sep in ("。", "！", "!", "？", "?"):
        idx = text.find(sep)
        if 0 <= idx < len(text) - 1:
            text = text[: idx + 1]
            break
    if "?" in text or "？" in text:
        return ""
    if any(ch in text for ch in _PLACEHOLDER_CHARS):
        return ""
    if len(text) > max_chars:
        return ""
    return text


def reject_reasons(raw: str, cleaned: str, max_chars: int = 18) -> list[str]:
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


def normalize_repeat(text: str) -> str:
    return _REPEAT_STRIP_RE.sub("", text)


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


def sample_nucleus_fast(
    logits: np.ndarray,
    forbidden_ids: Sequence[int] | np.ndarray,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
    candidate_k: int = 4096,
) -> int:
    work = logits.astype(np.float32, copy=True)
    forbidden = np.asarray(forbidden_ids, dtype=np.int64)
    forbidden = forbidden[(forbidden >= 0) & (forbidden < work.shape[0])]
    work[forbidden] = -np.inf
    work *= np.float32(1.0 / float(temperature))
    if work.shape[0] > candidate_k:
        candidates = np.argpartition(work, -candidate_k)[-candidate_k:]
    else:
        candidates = np.arange(work.shape[0], dtype=np.int64)
    max_val = float(np.max(work))
    if not math.isfinite(max_val):
        return sample_next_token(
            logits,
            forbidden_ids=forbidden_ids,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
    work -= np.float32(max_val)
    np.maximum(work, np.float32(-80.0), out=work)
    probs = np.exp(work, out=work)
    total = float(np.sum(probs, dtype=np.float64))
    if total <= 0.0 or not math.isfinite(total):
        return sample_next_token(
            logits,
            forbidden_ids=forbidden_ids,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
    if not (0.0 < float(top_p) < 1.0):
        probs /= np.float32(total)
        return int(rng.choice(probs.shape[0], p=probs))

    if float(probs[candidates].sum(dtype=np.float64)) < float(top_p) * total:
        return sample_next_token(
            logits,
            forbidden_ids=forbidden_ids,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
    order = candidates[np.argsort(probs[candidates], kind="mergesort")[::-1]]
    sorted_probs = probs[order]
    cutoff = int(np.searchsorted(np.cumsum(sorted_probs), float(top_p) * total, side="left")) + 1
    kept = order[: max(1, cutoff)]
    kept_probs = probs[kept].astype(np.float64)
    kept_probs /= float(np.sum(kept_probs))
    return int(rng.choice(kept, p=kept_probs))


def generate_live_backchannel(
    sess: DuplexSession,
    spec: VariantSpec,
    previous_phrases: Sequence[str],
    rng: np.random.Generator,
) -> tuple[str, str, float, dict[str, Any]]:
    """Generate transiently from the open audio KV span, then restore that exact KV position."""
    t0 = time.perf_counter()
    engine = sess.engine
    saved_pos = engine.checkpoint()
    saved_audio_tokens = engine.audio_span_tokens
    pb = sess.prompt
    hint = build_inline_hint(spec, previous_phrases)
    tail = [
        EOA_ID,
        *pb.tokenize_plain(hint),
        TURN_END,
        *pb.nl_ids,
        TURN_START,
        *pb.model_nl_ids,
        CHANNEL_START,
        *pb.thought_nl_ids,
        CHANNEL_END,
    ]
    pieces: list[str] = []
    token_ids: list[int] = []
    try:
        engine.close_audio_span(tail, compute_last_logits=True)
        for _ in range(spec.max_tokens):
            logits = engine.get_last_logits()
            if spec.temperature <= 0.0:
                work = logits.astype(np.float32, copy=True)
                forbidden = np.asarray(sess.forbidden_ids, dtype=np.int64)
                forbidden = forbidden[(forbidden >= 0) & (forbidden < work.shape[0])]
                work[forbidden] = -np.inf
                tok = int(np.argmax(work))
            else:
                tok = int(
                    sample_nucleus_fast(
                        logits,
                        forbidden_ids=sess.forbidden_ids,
                        temperature=spec.temperature,
                        top_p=spec.top_p,
                        rng=rng,
                    )
                )
            if tok == TURN_END or engine.is_eog(tok):
                break
            piece = engine.token_to_piece(tok)
            pieces.append(piece)
            token_ids.append(tok)
            joined = "".join(pieces)
            if "\n" in piece or (len(joined.strip()) >= 3 and any(c in piece for c in ("。", "！", "!", "？", "?"))):
                break
            engine.decode_tokens([tok], compute_last_logits=True)
    finally:
        if engine.cur_pos != saved_pos:
            engine.rollback(saved_pos)
        engine.in_audio_span = True
        engine.audio_span_tokens = saved_audio_tokens
    dt_ms = (time.perf_counter() - t0) * 1000.0
    raw = "".join(pieces).strip()
    meta = {
        "n_tokens": len(token_ids),
        "token_ids": token_ids,
        "inline_hint": hint,
        "temperature": spec.temperature,
        "top_p": spec.top_p,
        "max_tokens": spec.max_tokens,
    }
    return raw, clean_bc_phrase(raw), dt_ms, meta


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
    spec: VariantSpec,
    clip_id: str,
    subtype: str,
    transcript: str,
    selection_index: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sess = make_session(eng, probe_dir, system_text, history, seed)
    records: list[dict[str, Any]] = []
    fires: list[dict[str, Any]] = []
    previous_phrases: list[str] = []
    last_span_id: int | None = None
    total_ms = float(pcm.size) / 16000.0 * 1000.0
    rng = np.random.default_rng(seed + spec.seed_offset * 1000003 + selection_index * 9176)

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
        span_id = int(getattr(sess, "_current_span_id", 0))
        if last_span_id is None:
            last_span_id = span_id
        elif span_id != last_span_id:
            previous_phrases = []
            last_span_id = span_id

        if (
            result.backchannel
            and result.decision == ACT_LISTEN
            and not result.speak_held
            and not result.muted
            and not result.dropped_idle
        ):
            raw, cleaned, dt_ms, gen_meta = generate_live_backchannel(sess, spec, previous_phrases, rng)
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
                    "raw": raw,
                    "cleaned": cleaned,
                    "latency_ms": round(dt_ms, 2),
                    "reject_reasons": reasons,
                    "question_reject": "question" in reasons,
                    "anti_repeat_context": list(previous_phrases[-4:]),
                    **gen_meta,
                }
            )
            if cleaned:
                previous_phrases.append(cleaned)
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


def system_text_for(row: dict[str, Any], system_mode: str) -> str:
    if system_mode == "tofu":
        return DEFAULT_TALK_PROMPT
    return row.get("system_text") or DEFAULT_TALK_PROMPT


def summarize_variant(clips: list[dict[str, Any]]) -> dict[str, Any]:
    fires = [f for clip in clips for f in clip["fires"]]
    latencies = [float(f["latency_ms"]) for f in fires]
    total = len(fires)
    non_empty = sum(1 for f in fires if f.get("cleaned"))
    question_rejects = sum(1 for f in fires if f.get("question_reject"))
    valid_total = 0
    repeat_total = 0
    for clip in clips:
        seen: set[str] = set()
        for fire in clip["fires"]:
            norm = normalize_repeat(fire.get("cleaned") or "")
            if not norm:
                continue
            valid_total += 1
            if norm in seen:
                repeat_total += 1
            seen.add(norm)
    return {
        "clips": len(clips),
        "total_fires": total,
        "non_empty_cleaned": non_empty,
        "non_empty_cleaned_rate": (non_empty / total) if total else None,
        "question_rejects": question_rejects,
        "question_reject_rate": (question_rejects / total) if total else None,
        "repeat_within_clip": repeat_total,
        "repeat_rate_within_clip": (repeat_total / valid_total) if valid_total else None,
        "median_latency_ms": round(float(np.median(latencies)), 2) if latencies else None,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
        "max_latency_ms": round(float(np.max(latencies)), 2) if latencies else None,
        "total_decision_mismatches": int(sum(int(c["decision_mismatches"]) for c in clips)),
        "clips_with_decision_mismatches": int(sum(1 for c in clips if int(c["decision_mismatches"]))),
        "total_ticks_checked": int(sum(int(c["ticks_compared"]) for c in clips)),
        "post_rollback_ticks_checked": int(sum(int(c["post_rollback_ticks_checked"]) for c in clips)),
        "max_abs_logit_diff": max([float(c["max_abs_logit_diff"]) for c in clips] or [0.0]),
        "max_abs_logit_diff_all_ticks": max([float(c["max_abs_logit_diff_all_ticks"]) for c in clips] or [0.0]),
    }


def evaluate_clips(args: argparse.Namespace, variant_specs: list[VariantSpec]) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = select_rows(rows)
    if args.max_clips is not None:
        selected = selected[: args.max_clips]
    indexed = list(enumerate(selected))
    sharded = [(i, row) for i, row in indexed if i % args.shard_count == args.shard_index]
    if not sharded:
        raise RuntimeError("No clips selected for this shard")

    eng = Gemma4AudioEngine(
        EngineConfig(
            model_path=args.model,
            mmproj_path=args.mmproj,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            require_patched_tokens=False,
        )
    )
    results_by_variant: dict[str, dict[str, Any]] = {
        spec.name: {"summary": {}, "clips": []} for spec in variant_specs
    }
    try:
        for local_idx, (selection_index, row) in enumerate(sharded, start=1):
            wav_path = Path(args.audio_root) / audio_path_of(row)
            pcm = dsp.read_wav_16k(wav_path)
            n_ticks = int(pcm.size // STEP)
            if n_ticks <= 0:
                continue
            transcript = transcript_of(row)
            system_text = system_text_for(row, args.system_mode)
            history = history_from_row(row)
            base = run_baseline_pass(
                eng,
                args.probe_dir,
                system_text,
                history,
                pcm,
                n_ticks,
                args.seed,
            )
            gen_ticks = len(base)
            for spec in variant_specs:
                gen, fires = run_generation_pass(
                    eng,
                    args.probe_dir,
                    system_text,
                    history,
                    pcm,
                    gen_ticks,
                    args.seed,
                    spec,
                    str(row.get("id")),
                    str(row.get("subtype")),
                    transcript,
                    selection_index,
                )
                first_fire_tick = min((int(f["tick"]) for f in fires), default=None)
                comparison = compare_records(base, gen, first_fire_tick)
                clip_out = {
                    "clip_id": row.get("id"),
                    "selection_index": selection_index,
                    "subtype": row.get("subtype"),
                    "audio_path": audio_path_of(row),
                    "transcript": transcript,
                    "duration_ms": round(float(pcm.size) / 16000.0 * 1000.0, 1),
                    "system_mode": args.system_mode,
                    **comparison,
                    "first_fire_tick": first_fire_tick,
                    "fires": fires,
                }
                results_by_variant[spec.name]["clips"].append(clip_out)
            print(
                f"[{local_idx}/{len(sharded)}] {row.get('id')} done ({gen_ticks} ticks)",
                file=sys.stderr,
                flush=True,
            )
    finally:
        eng.close()

    for spec in variant_specs:
        results_by_variant[spec.name]["summary"] = summarize_variant(results_by_variant[spec.name]["clips"])

    return {
        "benchmark": "v092_dynamic_bc",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "system_mode": args.system_mode,
        "system_prompt": DEFAULT_TALK_PROMPT if args.system_mode == "tofu" else "dataset",
        "seed": args.seed,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "selected_counts": {subtype: count for subtype, count in SELECT_COUNTS},
        "selected_clip_ids": [row.get("id") for _, row in sharded],
        "variants": [
            {
                "name": spec.name,
                "temperature": spec.temperature,
                "top_p": spec.top_p,
                "max_tokens": spec.max_tokens,
                "hint": spec.hint,
            }
            for spec in variant_specs
        ],
        "results_by_variant": results_by_variant,
    }


def write_outputs(data: dict[str, Any], out_path: Path, write_per_variant: bool) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if write_per_variant:
        for name, block in data["results_by_variant"].items():
            per = dict(data)
            per["results_by_variant"] = {name: block}
            per["variant"] = name
            per_path = out_path.with_name(f"{out_path.stem}.{name}{out_path.suffix}")
            per_path.write_text(json.dumps(per, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def merge_inputs(paths: list[str]) -> dict[str, Any]:
    if not paths:
        raise ValueError("--merge-inputs requires at least one input JSON")
    merged: dict[str, Any] | None = None
    shard_files: list[str] = []
    for raw in paths:
        path = Path(raw)
        data = json.loads(path.read_text(encoding="utf-8"))
        shard_files.append(str(path))
        if merged is None:
            merged = {k: v for k, v in data.items() if k != "results_by_variant"}
            merged["results_by_variant"] = {
                name: {"summary": {}, "clips": list(block.get("clips") or [])}
                for name, block in (data.get("results_by_variant") or {}).items()
            }
            continue
        if data.get("system_mode") != merged.get("system_mode"):
            raise ValueError("Cannot merge shards with different system_mode")
        for name, block in (data.get("results_by_variant") or {}).items():
            if name not in merged["results_by_variant"]:
                merged["results_by_variant"][name] = {"summary": {}, "clips": []}
            merged["results_by_variant"][name]["clips"].extend(block.get("clips") or [])
    assert merged is not None
    all_ids: list[str] = []
    for name, block in merged["results_by_variant"].items():
        block["clips"].sort(key=lambda c: int(c.get("selection_index", 0)))
        block["summary"] = summarize_variant(block["clips"])
        if not all_ids:
            all_ids = [str(c.get("clip_id")) for c in block["clips"]]
    merged["selected_clip_ids"] = all_ids
    merged["merged_inputs"] = shard_files
    merged["shard_index"] = 0
    merged["shard_count"] = 1
    return merged


def parse_variants(raw: str) -> list[VariantSpec]:
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("At least one variant is required")
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants {unknown}; expected one or more of {sorted(VARIANTS)}")
    return [VARIANTS[name] for name in names]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir")
    ap.add_argument("--model")
    ap.add_argument("--mmproj")
    ap.add_argument("--dataset", default="v09/data/duplex_v2/eval_v2.jsonl")
    ap.add_argument("--audio-root", default="v09")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--system-mode", choices=("tofu", "dataset"), default="tofu")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--n-ctx", type=int, default=8192)
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    ap.add_argument("--write-per-variant", action="store_true")
    ap.add_argument("--merge-inputs", nargs="+", default=None)
    args = ap.parse_args()

    if args.merge_inputs:
        data = merge_inputs(args.merge_inputs)
        write_outputs(data, Path(args.out), args.write_per_variant)
        print(json.dumps({name: block["summary"] for name, block in data["results_by_variant"].items()}, ensure_ascii=False, indent=2))
        return 0

    if not args.probe_dir or not args.model or not args.mmproj:
        ap.error("--probe-dir, --model and --mmproj are required unless --merge-inputs is used")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        ap.error("--shard-index must satisfy 0 <= shard-index < shard-count")
    variant_specs = parse_variants(args.variants)
    data = evaluate_clips(args, variant_specs)
    write_outputs(data, Path(args.out), args.write_per_variant)
    print(json.dumps({name: block["summary"] for name, block in data["results_by_variant"].items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
