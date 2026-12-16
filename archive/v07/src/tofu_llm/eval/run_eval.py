"""Run Audio-IN -> Text-OUT Duplex Protocol v2 evaluation against a local llama-server."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import httpx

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
    NO_SPEECH_ACTIONS,
    TURN_END,
    parse_model_output,
    prettify_tokens,
    render_prompt_for_inference,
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


def evaluate_case(
    client: httpx.Client,
    base_url: str,
    model: str,
    case: EvalCase,
    max_tokens: int,
    temperature: float,
) -> CaseResult:
    prompt = render_prompt_for_inference(
        persona_prompt=case.persona.prompt,
        available_tags=case.persona.tags,
        history=case.history,
        next_event=case.event,
        available_tools=case.available_tools,
        include_bos=False,  # llama-server adds BOS automatically
        use_audio=False,
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "stop": [TURN_END],
        "cache_prompt": True,
    }

    t0 = time.perf_counter()
    resp = client.post(f"{base_url.rstrip('/')}/completion", json=payload, timeout=60.0)
    resp.raise_for_status()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw = resp.json().get("content", "")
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
    if case.expect_tool_calls is not None:
        if not (set(predicted_tools) & case.expect_tool_calls):
            tool_ok = False
            errs.append(
                f"Expected tool call in {sorted(case.expect_tool_calls)}, got {predicted_tools}"
            )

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


def _fetch_media_marker(client: httpx.Client, base_url: str) -> str:
    try:
        resp = client.get(f"{base_url.rstrip('/')}/props", timeout=5.0)
        resp.raise_for_status()
        marker = resp.json().get("media_marker")
        if isinstance(marker, str) and marker:
            return marker
    except Exception:
        pass
    return "<__media__>"


def _complete_llama_audio(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
    wav_path: Path,
    media_marker: str,
    max_tokens: int,
    temperature: float,
) -> tuple[str, float]:
    wav_b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    prompt_with_marker = prompt.replace(AUDIO_PLACEHOLDER, media_marker)
    payload = {
        "model": model,
        "prompt": {
            "prompt_string": prompt_with_marker,
            "multimodal_data": [wav_b64],
        },
        "n_predict": max_tokens,
        "temperature": temperature,
        "stop": [TURN_END],
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    resp = client.post(f"{base_url.rstrip('/')}/completion", json=payload, timeout=120.0)
    resp.raise_for_status()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    raw = resp.json().get("content", "")
    return raw, latency_ms


def evaluate_asr_case_llama(
    client: httpx.Client,
    base_url: str,
    model: str,
    case: AsrRegressionCase,
    audio_root: Path,
    media_marker: str,
    temperature: float,
) -> dict[str, Any]:
    raw, latency_ms = _complete_llama_audio(
        client=client,
        base_url=base_url,
        model=model,
        prompt=case.render_prompt(include_bos=False),
        wav_path=audio_root / case.audio_rel_path,
        media_marker=media_marker,
        max_tokens=96,
        temperature=temperature,
    )
    return score_asr_case(case, raw, latency_ms)


def evaluate_audio_case_llama(
    client: httpx.Client,
    base_url: str,
    model: str,
    case: AudioEvalCase,
    audio_root: Path,
    media_marker: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    raw, latency_ms = _complete_llama_audio(
        client=client,
        base_url=base_url,
        model=model,
        prompt=case.render_prompt(include_bos=False),
        wav_path=audio_root / case.audio_rel_path,
        media_marker=media_marker,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    action, errs = parse_model_output(raw + TURN_END)
    return score_audio_eval_case(case, action, errs, raw, latency_ms)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a model on Duplex Protocol v2 cases.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8082")
    parser.add_argument("--model", default="gemma4-12b")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--audio-root", type=Path, default=Path("."))
    parser.add_argument("--run-audio-cases", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    cases = build_eval_cases()
    results: list[CaseResult] = []
    payload: dict[str, Any] = {}

    with httpx.Client() as client:
        for case in cases:
            res = evaluate_case(
                client=client,
                base_url=args.base_url,
                model=args.model,
                case=case,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            results.append(res)
            passed = (
                res.decision_ok
                and res.thought_ok
                and res.tool_ok
                and res.protocol_ok
                and res.tags_ok
            )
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
        summary = {
            "model": args.model,
            "cases": n,
            "decision_acc": round(sum(r.decision_ok for r in results) / n, 4),
            "thought_discipline_acc": round(sum(r.thought_ok for r in results) / n, 4),
            "tool_acc": round(sum(r.tool_ok for r in results) / n, 4),
            "protocol_valid": round(sum(r.protocol_ok for r in results) / n, 4),
            "tags_valid": round(sum(r.tags_ok for r in results) / n, 4),
            "full_pass": round(
                sum(
                    r.decision_ok and r.thought_ok and r.tool_ok and r.protocol_ok and r.tags_ok
                    for r in results
                )
                / n,
                4,
            ),
            "avg_latency_ms": round(sum(r.latency_ms for r in results) / n, 1),
        }
        print("\n=== SUMMARY ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        payload = {"summary": summary, "results": [r.__dict__ for r in results]}

        if args.run_audio_cases:
            media_marker = _fetch_media_marker(client, args.base_url)
            asr_rows = [
                evaluate_asr_case_llama(
                    client=client,
                    base_url=args.base_url,
                    model=args.model,
                    case=c,
                    audio_root=args.audio_root,
                    media_marker=media_marker,
                    temperature=args.temperature,
                )
                for c in build_asr_regression_cases(args.audio_root)
            ]
            asr_summary = summarize_asr_results(asr_rows)
            print("\n=== ASR REGRESSION SUMMARY ===")
            print(json.dumps(asr_summary, ensure_ascii=False, indent=2))
            for r in asr_rows:
                mark = "PASS" if r["passed"] else "FAIL"
                print(f"[{mark}] {r['case_id']:24s} {r['latency_ms']:6.1f}ms -> {r['raw_output']!r}")
                if r["errors"]:
                    print(f"       err: {r['errors']}")
            payload["asr_regression_summary"] = asr_summary
            payload["asr_regression_results"] = asr_rows

            audio_rows = [
                evaluate_audio_case_llama(
                    client=client,
                    base_url=args.base_url,
                    model=args.model,
                    case=c,
                    audio_root=args.audio_root,
                    media_marker=media_marker,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                for c in build_audio_eval_cases(args.audio_root)
            ]
            audio_summary = summarize_audio_results(audio_rows)
            print("\n=== AUDIO-IN COMPREHENSION SUMMARY ===")
            print(json.dumps(audio_summary, ensure_ascii=False, indent=2))
            for r in audio_rows:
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
            payload["audio_comprehension_summary"] = audio_summary
            payload["audio_comprehension_results"] = audio_rows

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved report to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
