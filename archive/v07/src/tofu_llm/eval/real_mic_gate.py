"""Gate 1: Real-human-mic ASR & anti-hallucination evaluation harness.

Verifies that a fine-tuned / quantized Gemma 4 12B checkpoint preserves Base Gemma 4's
real-microphone Japanese speech comprehension before deployment.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time
import urllib.request
from typing import Any

_PUNCT_RE = re.compile(r"[\s\u3000、。,.!?！？「」『』（）()・…\-ー～~\"'`]+")


@dataclass(frozen=True)
class RealMicCase:
    case_id: str
    wav_path: str
    reference: str
    required_any: tuple[str, ...] = ()


DEFAULT_CANARY_CASES: tuple[RealMicCase, ...] = (
    RealMicCase(
        case_id="live_mic_064",
        wav_path="outputs/demo_logs/20261209-200206-022647_064.wav",
        reference="私の会話で聞こえますか",
        required_any=("聞こえ", "聞い", "会話"),
    ),
    RealMicCase(
        case_id="live_mic_068",
        wav_path="outputs/demo_logs/20261209-200206-022647_068.wav",
        reference="大丈夫ですかどうされましたか",
        required_any=("大丈夫", "どうされ"),
    ),
    RealMicCase(
        case_id="live_mic_070",
        wav_path="outputs/demo_logs/20261209-200206-022647_070.wav",
        reference="大丈夫ですかどうしましたか聞こえていますか",
        required_any=("大丈夫", "聞こえ"),
    ),
)


def normalize_ja(text: str) -> str:
    """Strip punctuation and whitespace for stable Japanese CER calculation."""
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<unused\d+>", "", cleaned)
    return _PUNCT_RE.sub("", cleaned).strip().lower()


def char_error_rate(reference: str, hypothesis: str) -> float:
    """Compute character error rate (Levenshtein distance / len(ref)) on normalized Japanese."""
    ref = normalize_ja(reference)
    hyp = normalize_ja(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        rc = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n] / m


def _fetch_media_marker(base_url: str) -> str:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/props", timeout=5.0) as resp:
            marker = json.loads(resp.read().decode("utf-8")).get("media_marker")
            if isinstance(marker, str) and marker:
                return marker
    except Exception:
        pass
    return "<__media__>"


def _query_asr(base_url: str, wav_path: Path, model: str, timeout_s: float = 30.0) -> tuple[str, float]:
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    marker = _fetch_media_marker(base_url)
    # Gemma 4 12B rule: place text BEFORE audio in user turn.
    prompt_str = (
        "<|turn>user\n"
        "以下の音声を日本語でそのまま正確に書き起こしてください。書き起こしのみ出力してください。\n"
        f"{marker}<turn|>\n"
        "<|turn>model\n"
        "<|channel>thought\n<channel|>"
    )
    payload = {
        "model": model,
        "prompt": {
            "prompt_string": prompt_str,
            "multimodal_data": [b64],
        },
        "n_predict": 96,
        "temperature": 0.0,
        "stop": ["<turn|>"],
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = str(data.get("content") or "").strip()
    return content, elapsed_ms


def evaluate_case(case: RealMicCase, hypothesis: str, latency_ms: float) -> dict[str, Any]:
    cer = char_error_rate(case.reference, hypothesis)
    norm_hyp = normalize_ja(hypothesis)
    keyword_hit = True if not case.required_any else any(k in norm_hyp for k in case.required_any)
    hallucinated = (not keyword_hit) and cer >= 0.75
    return {
        "case_id": case.case_id,
        "wav_path": case.wav_path,
        "reference": case.reference,
        "hypothesis": hypothesis,
        "cer": round(cer, 4),
        "keyword_hit": keyword_hit,
        "hallucinated": hallucinated,
        "latency_ms": round(latency_ms, 1),
    }


def run_gate(
    base_url: str,
    model: str = "gemma4-12b",
    cases: tuple[RealMicCase, ...] = DEFAULT_CANARY_CASES,
    max_avg_cer: float = 0.35,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in cases:
        p = Path(case.wav_path)
        if not p.exists():
            results.append({"case_id": case.case_id, "wav_path": case.wav_path, "skipped": True})
            continue
        hyp, ms = _query_asr(base_url, p, model=model)
        results.append(evaluate_case(case, hyp, ms))

    scored = [r for r in results if not r.get("skipped")]
    avg_cer = sum(r["cer"] for r in scored) / len(scored) if scored else 1.0
    hallucinations = sum(1 for r in scored if r["hallucinated"])
    passed = bool(scored) and avg_cer <= max_avg_cer and hallucinations == 0
    return {
        "passed": passed,
        "avg_cer": round(avg_cer, 4),
        "max_avg_cer": max_avg_cer,
        "hallucinations": hallucinations,
        "evaluated": len(scored),
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate 1 Real-Mic ASR evaluation.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18082")
    parser.add_argument("--model", default="gemma4-12b")
    parser.add_argument("--max-avg-cer", type=float, default=0.35)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = run_gate(args.base_url, model=args.model, max_avg_cer=args.max_avg_cer)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
