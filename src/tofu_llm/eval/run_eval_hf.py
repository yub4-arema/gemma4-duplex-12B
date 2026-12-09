"""Run Audio-IN -> Text-OUT Duplex Protocol v2 evaluation directly with HuggingFace Transformers + PEFT."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import difflib
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any

from tofu_llm.eval.audio_cases import (
    AsrRegressionCase,
    AudioEvalCase,
    build_asr_regression_cases,
    build_audio_eval_cases,
    score_asr_case,
    score_audio_eval_case,
    summarize_asr_results,
    summarize_audio_results,
)
from tofu_llm.eval.cases import EvalCase, build_eval_cases
from tofu_llm.protocol import (
    AUDIO_PLACEHOLDER,
    BOS_TOKEN,
    CHANNEL_END,
    CHANNEL_START,
    NO_SPEECH_ACTIONS,
    TURN_END,
    TURN_START,
    parse_model_output,
    prettify_tokens,
    render_prompt_for_inference,
)
from tofu_llm.schema import ModelAction, ReplaySession, StreamEvent, StreamSession
from tofu_llm.train.train_lora import (
    load_sessions,
    load_training_records,
    load_wav_16k_float32,
    register_protocol_tokens,
    resolve_gemma4_model_class,
)


@dataclass
class CaseResult:
    case_id: str
    category: str
    expected_actions: list[str]
    predicted_action: str | None
    decision_ok: bool
    thought_ok: bool
    tool_ok: bool
    protocol_ok: bool
    tags_ok: bool
    thought_chars: int
    predicted_tools: list[str]
    latency_ms: float
    raw_output: str
    errors: list[str]


def _collect_eos_ids(tokenizer: Any, turn_end_id: int) -> list[int]:
    eos_ids = [int(turn_end_id)]
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int) and tok_eos not in eos_ids:
        eos_ids.append(int(tok_eos))
    elif isinstance(tok_eos, (list, tuple)):
        for tid in tok_eos:
            if int(tid) not in eos_ids:
                eos_ids.append(int(tid))
    return eos_ids


def _strip_trailing_stop_tokens(raw: str, tokenizer: Any) -> str:
    if TURN_END in raw:
        raw = raw.split(TURN_END, 1)[0]
    eos_tok = getattr(tokenizer, "eos_token", None)
    if eos_tok and raw.endswith(eos_tok):
        raw = raw[: -len(eos_tok)]
    return raw


def _generate_one(
    model: Any,
    processor: Any,
    tokenizer: Any,
    prompt: str,
    audio_arrays: list[Any] | None,
    max_tokens: int,
    eos_ids: list[int],
) -> tuple[str, float]:
    import torch

    device = next(model.parameters()).device
    if audio_arrays:
        sig_params = inspect.signature(processor.__call__).parameters
        proc_kwargs: dict[str, Any] = {"text": prompt, "return_tensors": "pt"}
        if "audio" in sig_params:
            proc_kwargs["audio"] = audio_arrays
        elif "audios" in sig_params:
            proc_kwargs["audios"] = audio_arrays
        if "sampling_rate" in sig_params:
            proc_kwargs["sampling_rate"] = 16000
        encoded = processor(**proc_kwargs)
        inputs: dict[str, Any] = {}
        for k, v in encoded.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(device)
            else:
                inputs[k] = v
    else:
        input_ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }

    prompt_len = int(inputs["input_ids"].shape[1])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    gen_ids = outputs[0, prompt_len:].tolist()
    raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
    return _strip_trailing_stop_tokens(raw, tokenizer), latency_ms


def evaluate_case_hf(
    model: Any,
    processor: Any,
    tokenizer: Any,
    case: EvalCase,
    max_tokens: int,
    eos_ids: list[int],
) -> CaseResult:
    prompt = render_prompt_for_inference(
        persona_prompt=case.persona.prompt,
        available_tags=case.persona.tags,
        history=case.history,
        next_event=case.event,
        available_tools=case.available_tools,
        include_bos=True,
        use_audio=False,
    )
    raw, latency_ms = _generate_one(
        model=model,
        processor=processor,
        tokenizer=tokenizer,
        prompt=prompt,
        audio_arrays=None,
        max_tokens=max_tokens,
        eos_ids=eos_ids,
    )
    action, errs = parse_model_output(raw + TURN_END)

    predicted_action = action.action if action else None
    decision_ok = predicted_action in case.expected_actions
    protocol_ok = action is not None and not errs

    thought_text = action.thought.strip() if action else ""
    thought_ok = True
    if case.expect_empty_thought is True and thought_text:
        thought_ok = False
        errs.append(f"Expected empty thought, got {thought_text[:40]!r}")
    elif case.expect_empty_thought is False and not thought_text:
        thought_ok = False
        errs.append("Expected Think-While-Listening thought note, got empty thought")

    predicted_tools = [tc.name for tc in action.tool_calls] if action else []
    tool_ok = True
    if case.forbid_tool_calls and predicted_tools:
        tool_ok = False
        errs.append(f"Unexpected tool calls: {predicted_tools}")
    if case.expect_tool_calls is not None and not (set(predicted_tools) & case.expect_tool_calls):
        tool_ok = False
        errs.append(f"Expected tool call in {sorted(case.expect_tool_calls)}, got {predicted_tools}")

    allowed_tags = {t.name for t in case.persona.tags}
    tags_ok = True
    if action is not None:
        if any(t not in allowed_tags for t in action.tags):
            tags_ok = False
            errs.append(f"Unknown tags used: {[t for t in action.tags if t not in allowed_tags]}")
        if action.action not in NO_SPEECH_ACTIONS and not action.plain_text.strip():
            protocol_ok = False
            errs.append("Empty speech text for speaking action")

    return CaseResult(
        case_id=case.case_id,
        category=case.category,
        expected_actions=sorted(case.expected_actions),
        predicted_action=predicted_action,
        decision_ok=decision_ok,
        thought_ok=thought_ok,
        tool_ok=tool_ok,
        protocol_ok=protocol_ok,
        tags_ok=tags_ok,
        thought_chars=len(thought_text),
        predicted_tools=predicted_tools,
        latency_ms=round(latency_ms, 1),
        raw_output=raw,
        errors=errs,
    )


def evaluate_audio_val_turns(
    model: Any,
    processor: Any,
    tokenizer: Any,
    sessions: list[StreamSession],
    audio_root: Path,
    limit: int,
    max_tokens: int,
    eos_ids: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for session in sessions:
        history: list[tuple[StreamEvent, ModelAction]] = []
        allowed_tags = {t.name for t in session.available_tags}
        for turn_idx, turn in enumerate(session.turns):
            v = turn.event.voice
            wav_ok = v is not None and bool(v.audio_path) and (audio_root / v.audio_path).exists()
            if wav_ok and len(rows) < limit:
                prompt = render_prompt_for_inference(
                    persona_prompt=session.persona_prompt,
                    available_tags=session.available_tags,
                    history=history,
                    next_event=turn.event,
                    available_tools=session.available_tools,
                    include_bos=True,
                    use_audio=True,
                    compact_history_audio=True,
                )
                audio_arr = load_wav_16k_float32(audio_root / v.audio_path)
                raw, latency_ms = _generate_one(
                    model=model,
                    processor=processor,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    audio_arrays=[audio_arr],
                    max_tokens=max_tokens,
                    eos_ids=eos_ids,
                )
                action, errs = parse_model_output(raw + TURN_END)
                pred_action = action.action if action else None
                protocol_ok = action is not None and not errs
                tags_ok = True
                if action is not None:
                    if any(t not in allowed_tags for t in action.tags):
                        tags_ok = False
                        errs.append(f"Unknown tags: {[t for t in action.tags if t not in allowed_tags]}")
                    if action.action not in NO_SPEECH_ACTIONS and not action.plain_text.strip():
                        protocol_ok = False
                        errs.append("Empty speech text for speaking action")
                rows.append(
                    {
                        "session_id": session.session_id,
                        "turn_idx": turn_idx,
                        "voice_status": v.status if v else None,
                        "expected_action": turn.response.action,
                        "predicted_action": pred_action,
                        "decision_ok": pred_action == turn.response.action,
                        "protocol_ok": protocol_ok,
                        "tags_ok": tags_ok,
                        "thought_chars": len(action.thought.strip()) if action else 0,
                        "latency_ms": round(latency_ms, 1),
                        "raw_output": raw,
                        "errors": errs,
                    }
                )
            history.append((turn.event, turn.response))
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break

    n = len(rows)
    if n == 0:
        return {"turns": 0}, rows
    summary = {
        "turns": n,
        "decision_acc": round(sum(r["decision_ok"] for r in rows) / n, 4),
        "protocol_valid": round(sum(r["protocol_ok"] for r in rows) / n, 4),
        "tags_valid": round(sum(r["tags_ok"] for r in rows) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
    }
    return summary, rows


def evaluate_asr_cases_hf(
    model: Any,
    processor: Any,
    tokenizer: Any,
    cases: list[AsrRegressionCase],
    audio_root: Path,
    eos_ids: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        audio_arr = load_wav_16k_float32(audio_root / case.audio_rel_path)
        raw, latency_ms = _generate_one(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            prompt=case.render_prompt(include_bos=True),
            audio_arrays=[audio_arr],
            max_tokens=96,
            eos_ids=eos_ids,
        )
        rows.append(score_asr_case(case, raw, latency_ms))
    return summarize_asr_results(rows), rows


def evaluate_audio_cases_hf(
    model: Any,
    processor: Any,
    tokenizer: Any,
    cases: list[AudioEvalCase],
    audio_root: Path,
    max_tokens: int,
    eos_ids: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        audio_arr = load_wav_16k_float32(audio_root / case.audio_rel_path)
        raw, latency_ms = _generate_one(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            prompt=case.render_prompt(include_bos=True),
            audio_arrays=[audio_arr],
            max_tokens=max_tokens,
            eos_ids=eos_ids,
        )
        action, errs = parse_model_output(raw + TURN_END)
        rows.append(score_audio_eval_case(case, action, errs, raw, latency_ms))
    return summarize_audio_results(rows), rows


_ASR_NORM_RE = re.compile(r"[\s。、．，,.！？!?・「」『』（）()]+")


def _normalize_ja_asr(text: str) -> str:
    return _ASR_NORM_RE.sub("", text.strip())


def evaluate_reazon_asr_hf(
    model: Any,
    processor: Any,
    tokenizer: Any,
    reazon_path: Path,
    audio_root: Path,
    eos_ids: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate held-out ReazonSpeech ASR replay items using the plain AsrRegressionCase prompt."""
    records = load_training_records(reazon_path)
    rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, ReplaySession):
            continue
        for turn_idx, turn in enumerate(rec.turns):
            if not turn.audio_path:
                continue
            prompt = (
                f"{BOS_TOKEN}{TURN_START}user\n{AUDIO_PLACEHOLDER}\n"
                f"この音声を一字一句そのまま文字起こししてください。{TURN_END}\n"
                f"{TURN_START}model\n{CHANNEL_START}thought\n{CHANNEL_END}"
            )
            audio_arr = load_wav_16k_float32(audio_root / turn.audio_path)
            raw, latency_ms = _generate_one(
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                prompt=prompt,
                audio_arrays=[audio_arr],
                max_tokens=128,
                eos_ids=eos_ids,
            )
            no_leak = "<unused" not in raw
            norm_ref = _normalize_ja_asr(turn.assistant_text)
            norm_pred = _normalize_ja_asr(raw)
            sim = (
                round(difflib.SequenceMatcher(None, norm_ref, norm_pred).ratio(), 4)
                if norm_ref and norm_pred
                else 0.0
            )
            errs: list[str] = []
            if not no_leak:
                errs.append("Forbidden token leakage '<unused'")
            if not norm_pred:
                errs.append("Empty ASR transcription")
            elif sim < 0.75:
                errs.append(f"Low ASR similarity ({sim:.2f} < 0.75)")
            passed = no_leak and bool(norm_pred) and sim >= 0.75
            rows.append(
                {
                    "case_id": f"{rec.session_id}#t{turn_idx}",
                    "audio_path": turn.audio_path,
                    "reference_text": turn.assistant_text,
                    "raw_output": raw,
                    "no_leak": no_leak,
                    "char_similarity": sim,
                    "passed": passed,
                    "latency_ms": round(latency_ms, 1),
                    "errors": errs,
                }
            )
    n = len(rows)
    if n == 0:
        return {"cases": 0}, rows
    summary = {
        "cases": n,
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 4),
        "no_leak_rate": round(sum(r["no_leak"] for r in rows) / n, 4),
        "avg_char_similarity": round(sum(r["char_similarity"] for r in rows) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
    }
    return summary, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Gemma 4 Duplex v2 via HF Transformers + PEFT.")
    parser.add_argument("--base-model", default="google/gemma-4-12B-it")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--merged-model-dir", type=Path, default=None)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--val-audio-jsonl", type=Path, default=None)
    parser.add_argument("--reazon-asr-jsonl", type=Path, default=None)
    parser.add_argument("--audio-root", type=Path, default=Path("."))
    parser.add_argument("--val-audio-limit", type=int, default=16)
    parser.add_argument("--run-audio-cases", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig

    base_source = str(args.merged_model_dir) if args.merged_model_dir is not None else args.base_model
    adapter_dir = None if args.merged_model_dir is not None else args.adapter_dir

    proc_source = (
        str(adapter_dir)
        if adapter_dir and (adapter_dir / "processor_config.json").exists()
        else base_source
    )
    processor = AutoProcessor.from_pretrained(proc_source)
    tokenizer = getattr(processor, "tokenizer", processor)
    register_protocol_tokens(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ModelClass = resolve_gemma4_model_class()
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
    }
    if args.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = ModelClass.from_pretrained(base_source, **load_kwargs)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    turn_end_id = int(tokenizer.convert_tokens_to_ids(TURN_END))
    eos_ids = _collect_eos_ids(tokenizer, turn_end_id)

    cases = build_eval_cases()
    results: list[CaseResult] = []
    for case in cases:
        res = evaluate_case_hf(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            case=case,
            max_tokens=args.max_tokens,
            eos_ids=eos_ids,
        )
        results.append(res)
        passed = res.decision_ok and res.thought_ok and res.tool_ok and res.protocol_ok and res.tags_ok
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {res.case_id:38s} pred={str(res.predicted_action):11s} "
            f"exp={res.expected_actions} th={res.thought_chars:2d}c tools={res.predicted_tools} {res.latency_ms:6.1f}ms"
        )
        if status == "FAIL":
            print(f"       raw: {prettify_tokens(res.raw_output)[:180]}")
            if res.errors:
                print(f"       err: {res.errors}")

    n = len(results)
    model_label = f"{base_source}+{adapter_dir}" if adapter_dir else base_source
    summary = {
        "model": model_label,
        "cases": n,
        "decision_acc": round(sum(r.decision_ok for r in results) / n, 4),
        "thought_discipline_acc": round(sum(r.thought_ok for r in results) / n, 4),
        "tool_acc": round(sum(r.tool_ok for r in results) / n, 4),
        "protocol_valid": round(sum(r.protocol_ok for r in results) / n, 4),
        "tags_valid": round(sum(r.tags_ok for r in results) / n, 4),
        "full_pass": round(
            sum(r.decision_ok and r.thought_ok and r.tool_ok and r.protocol_ok and r.tags_ok for r in results) / n,
            4,
        ),
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / n, 1),
    }
    print("\n=== TEXT EVAL SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    payload: dict[str, Any] = {
        "summary": summary,
        "results": [r.__dict__ for r in results],
    }

    run_audio_cases = (
        args.run_audio_cases
        if args.run_audio_cases is not None
        else (args.audio_root / "data/eval/audio").exists()
    )
    if run_audio_cases:
        asr_cases = build_asr_regression_cases(args.audio_root)
        asr_summary, asr_rows = evaluate_asr_cases_hf(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            cases=asr_cases,
            audio_root=args.audio_root,
            eos_ids=eos_ids,
        )
        print("\n=== ASR REGRESSION SUMMARY ===")
        print(json.dumps(asr_summary, ensure_ascii=False, indent=2))
        for r in asr_rows:
            mark = "PASS" if r["passed"] else "FAIL"
            print(f"[{mark}] {r['case_id']:24s} {r['latency_ms']:6.1f}ms -> {r['raw_output']!r}")
            if r["errors"]:
                print(f"       err: {r['errors']}")
        payload["asr_regression_summary"] = asr_summary
        payload["asr_regression_results"] = asr_rows

        audio_cases = build_audio_eval_cases(args.audio_root)
        audio_comp_summary, audio_comp_rows = evaluate_audio_cases_hf(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            cases=audio_cases,
            audio_root=args.audio_root,
            max_tokens=args.max_tokens,
            eos_ids=eos_ids,
        )
        print("\n=== AUDIO-IN COMPREHENSION SUMMARY ===")
        print(json.dumps(audio_comp_summary, ensure_ascii=False, indent=2))
        for r in audio_comp_rows:
            mark = "PASS" if r["passed"] else "FAIL"
            print(
                f"[{mark}] {r['case_id']:38s} pred={str(r['predicted_action']):11s} "
                f"exp={r['expected_actions']} th={r['thought_chars']:2d}c "
                f"comp={r['comprehension_ok']} tools={r['predicted_tools']} {r['latency_ms']:6.1f}ms"
            )
            if not r["passed"]:
                print(f"       raw: {prettify_tokens(r['raw_output'])[:200]}")
                if r["errors"]:
                    print(f"       err: {r['errors']}")
        payload["audio_comprehension_summary"] = audio_comp_summary
        payload["audio_comprehension_results"] = audio_comp_rows

    if args.reazon_asr_jsonl is not None:
        reazon_summary, reazon_rows = evaluate_reazon_asr_hf(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            reazon_path=args.reazon_asr_jsonl,
            audio_root=args.audio_root,
            eos_ids=eos_ids,
        )
        print("\n=== REAZON HELD-OUT ASR SUMMARY ===")
        print(json.dumps(reazon_summary, ensure_ascii=False, indent=2))
        for r in reazon_rows:
            mark = "PASS" if r["passed"] else "FAIL"
            print(
                f"[{mark}] {r['case_id']:24s} sim={r['char_similarity']:.3f} "
                f"leak={not r['no_leak']} {r['latency_ms']:6.1f}ms -> {r['raw_output']!r} (ref: {r['reference_text']!r})"
            )
            if r["errors"]:
                print(f"       err: {r['errors']}")
        payload["reazon_asr_summary"] = reazon_summary
        payload["reazon_asr_results"] = reazon_rows

    if args.val_audio_jsonl is not None:
        val_sessions = load_sessions(args.val_audio_jsonl)
        audio_summary, audio_rows = evaluate_audio_val_turns(
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            sessions=val_sessions,
            audio_root=args.audio_root,
            limit=args.val_audio_limit,
            max_tokens=args.max_tokens,
            eos_ids=eos_ids,
        )
        print("\n=== AUDIO-IN VAL SUMMARY ===")
        print(json.dumps(audio_summary, ensure_ascii=False, indent=2))
        for r in audio_rows:
            mark = "OK" if r["decision_ok"] and r["protocol_ok"] else "MISS"
            print(
                f"[{mark}] {r['session_id']}#t{r['turn_idx']} ({r['voice_status']}) "
                f"pred={r['predicted_action']} exp={r['expected_action']} th={r['thought_chars']}c proto={r['protocol_ok']}"
            )
        payload["audio_val_summary"] = audio_summary
        payload["audio_val_results"] = audio_rows

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
