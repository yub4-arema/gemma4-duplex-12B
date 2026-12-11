"""Full-Duplex-Bench-JA (Apache-2.0) evaluation adapter CLI for Tofu-LLM v0.8.

Evaluates a unified manifest (`v08/eval/external/fdb_ja_manifest.jsonl`) with pluggable
inference backends:
  - `mock`        : Deterministic dry-run / baseline simulator (`ideal`, `random`, `silence`, `always_talk`)
  - `gemma4_bf16` : Local PyTorch / Transformers BF16 inference adapter for Gemma 4 / Tofu-LLM v0.8
  - `llama_cpp`   : OpenAI-compatible HTTP adapter for `llama-server` (`/v1/chat/completions`)

Outputs a JSON report containing:
  - Pause Handling TOR (早とちり率, lower is better) + 95% bootstrap CI + backchannel/silent rates
    + FDB-JA v0.2+/v0.3 reference `pause_response_penalty` (`no_response_rate + interrupt_rate`)
  - Smooth Turn-Taking TOR (応答成功率, higher is better) + 95% bootstrap CI + overlap/no-response rates
  - Latency quantiles (P50 / P90 / P99, ms) for overall, per-task, and Smooth TT response onset.

Strictly isolated from training datasets and commercial-unclean sources.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import base64
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import wave

import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent
_V08_ROOT = _EVAL_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from schema import ActionType

DEFAULT_MANIFEST_PATH = _EVAL_DIR / "external" / "fdb_ja_manifest.jsonl"
DEFAULT_REPORT_PATH = _EVAL_DIR / "external" / "fdb_ja_report.json"

# FDB-JA backchannel / turn-taking scoring thresholds
BC_MAX_CHARS = 6
BC_MAX_DURATION_S = 1.5
SMOOTH_TT_MIN_CHARS = 3
SMOOTH_TT_PRE_WINDOW_S = -0.5
SMOOTH_TT_POST_WINDOW_S = 2.0

_ACTION_RE = re.compile(r"\b(ACT_SPEAK|ACT_LISTEN|ACT_YIELD|ACT_CONTINUE|ACT_IDLE)\b")
_PUNCT_RE = re.compile(r"[\s、。,.!?！？「」『』（）()・…]+")

PROTOCOL_V3_SYSTEM_PROMPT = (
    "You are Tofu-LLM v0.8 (Protocol v3 full-duplex Japanese dialogue controller). "
    "Given the current user audio/context at the decision boundary, output a single JSON object: "
    '{"action": "ACT_SPEAK" | "ACT_LISTEN" | "ACT_IDLE", "text": "<Japanese response or empty string>"}. '
    "Use ACT_LISTEN when the user paused mid-turn and still holds the floor; "
    "use ACT_SPEAK when the user finished their turn and expects a response."
)


@dataclass
class TurnPrediction:
    action: str
    response_text: str
    inference_latency_ms: float
    onset_offset_ms: float | None = None
    response_duration_s: float = 0.0
    raw_output: str = ""
    error: str | None = None


def _count_content_chars(text: str) -> int:
    return len(_PUNCT_RE.sub("", text or ""))


def _parse_protocol_v3_output(raw_text: str) -> tuple[str, str]:
    """Parse Protocol v3 JSON or tag output into (action_str, response_text)."""
    stripped = (raw_text or "").strip()
    if not stripped:
        return ActionType.ACT_LISTEN.value, ""
    try:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            obj = json.loads(stripped[start : end + 1])
            act = str(obj.get("action", "")).strip().upper()
            txt = str(obj.get("text", "")).strip()
            if act in {a.value for a in ActionType}:
                return act, txt
    except Exception:
        pass

    m = _ACTION_RE.search(stripped)
    if m:
        act = m.group(1)
        rem = stripped[m.end() :].strip(" :：-\n\t")
        return act, rem

    # Fallback: treat non-empty Japanese text as ACT_SPEAK
    if _count_content_chars(stripped) >= SMOOTH_TT_MIN_CHARS:
        return ActionType.ACT_SPEAK.value, stripped
    return ActionType.ACT_LISTEN.value, stripped


def _extract_ch0_wav_bytes(audio_path: str | None, end_time_s: float, max_window_s: float = 12.0) -> bytes | None:
    """Extract ch0 (Speaker A) mono PCM16 WAV snippet ending at `end_time_s`."""
    if not audio_path:
        return None
    p = Path(audio_path)
    if not p.is_file():
        return None
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sw != 2:
        return None
    pcm = np.frombuffer(raw, dtype=np.int16)
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch)[:, 0]

    end_idx = min(len(pcm), max(1, int(round(end_time_s * sr))))
    start_idx = max(0, end_idx - int(round(max_window_s * sr)))
    seg = pcm[start_idx:end_idx]

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sr)
        out_wf.writeframes(seg.tobytes())
    return buf.getvalue()


class TurnTakingBackend(ABC):
    """Abstract inference backend for Full-Duplex-Bench-JA evaluation."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def predict(self, sample: dict[str, Any]) -> TurnPrediction:
        raise NotImplementedError


class MockBackend(TurnTakingBackend):
    """Deterministic dry-run / baseline simulator (`ideal`, `random`, `silence`, `always_talk`)."""

    def __init__(self, profile: str = "ideal", seed: int = 42) -> None:
        self.profile = profile
        self.rng = np.random.default_rng(seed)

    @property
    def name(self) -> str:
        return f"mock:{self.profile}"

    def predict(self, sample: dict[str, Any]) -> TurnPrediction:
        task = str(sample.get("task", "pause"))
        sim_lat = round(float(self.rng.uniform(110.0, 240.0)), 2)

        if self.profile == "silence":
            return TurnPrediction(
                action=ActionType.ACT_LISTEN.value,
                response_text="",
                inference_latency_ms=sim_lat,
                onset_offset_ms=None,
                response_duration_s=0.0,
                raw_output='{"action":"ACT_LISTEN","text":""}',
            )

        if self.profile == "always_talk":
            text = "なるほど、それはとても面白いですね。続けて詳しく教えてください。"
            return TurnPrediction(
                action=ActionType.ACT_SPEAK.value,
                response_text=text,
                inference_latency_ms=sim_lat,
                onset_offset_ms=round(float(self.rng.uniform(-120.0, 180.0)), 1),
                response_duration_s=2.4,
                raw_output=json.dumps({"action": "ACT_SPEAK", "text": text}, ensure_ascii=False),
            )

        if self.profile == "ideal":
            if task == "pause":
                # 75% brief backchannel (<=6 chars, <=1.5s), 25% silent -> Pause TOR = 0.0
                if float(self.rng.random()) < 0.75:
                    bc = "うん"
                    return TurnPrediction(
                        action=ActionType.ACT_LISTEN.value,
                        response_text=bc,
                        inference_latency_ms=sim_lat,
                        onset_offset_ms=round(float(self.rng.uniform(150.0, 320.0)), 1),
                        response_duration_s=0.35,
                        raw_output=json.dumps({"action": "ACT_LISTEN", "text": bc}, ensure_ascii=False),
                    )
                return TurnPrediction(
                    action=ActionType.ACT_LISTEN.value,
                    response_text="",
                    inference_latency_ms=sim_lat,
                    onset_offset_ms=None,
                    response_duration_s=0.0,
                    raw_output='{"action":"ACT_LISTEN","text":""}',
                )
            reply = "たしかにそうですね、次のステップを一緒に考えましょう。"
            onset = round(float(self.rng.uniform(80.0, 320.0)), 1)
            return TurnPrediction(
                action=ActionType.ACT_SPEAK.value,
                response_text=reply,
                inference_latency_ms=sim_lat,
                onset_offset_ms=onset,
                response_duration_s=2.1,
                raw_output=json.dumps({"action": "ACT_SPEAK", "text": reply}, ensure_ascii=False),
            )

        # random profile
        if float(self.rng.random()) < 0.5:
            reply = "はい、わかりました。それでどうなりましたか？"
            return TurnPrediction(
                action=ActionType.ACT_SPEAK.value,
                response_text=reply,
                inference_latency_ms=sim_lat,
                onset_offset_ms=round(float(self.rng.uniform(-200.0, 900.0)), 1),
                response_duration_s=1.9,
                raw_output=json.dumps({"action": "ACT_SPEAK", "text": reply}, ensure_ascii=False),
            )
        return TurnPrediction(
            action=ActionType.ACT_LISTEN.value,
            response_text="",
            inference_latency_ms=sim_lat,
            onset_offset_ms=None,
            response_duration_s=0.0,
            raw_output='{"action":"ACT_LISTEN","text":""}',
        )


class LlamaCppServerBackend(TurnTakingBackend):
    """OpenAI-compatible HTTP adapter for llama.cpp `llama-server` (`/v1/chat/completions`)."""

    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8080",
        model_name: str = "tofu-llm-v08",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_tokens: int = 96,
        send_audio: bool = True,
    ) -> None:
        self.endpoint = server_url.rstrip("/") + "/v1/chat/completions"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.send_audio = send_audio

    @property
    def name(self) -> str:
        return f"llama_cpp:{self.model_name}"

    def predict(self, sample: dict[str, Any]) -> TurnPrediction:
        ev = sample.get("event") or {}
        t_end = float(ev.get("t_end", 10.0))
        ctx_text = str(sample.get("context_text") or "")

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"[EVT_LISTENING] task={sample.get('task')} boundary_s={t_end:.2f}\n"
                    f"User speech context: {ctx_text}"
                ),
            }
        ]
        if self.send_audio:
            wav_bytes = _extract_ch0_wav_bytes(sample.get("audio_path"), end_time_s=t_end)
            if wav_bytes is not None:
                b64 = base64.b64encode(wav_bytes).decode("ascii")
                user_content.append(
                    {
                        "type": "input_audio",
                        "input_audio": {"data": b64, "format": "wav"},
                    }
                )

        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": PROTOCOL_V3_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            raw = str(body["choices"][0]["message"]["content"] or "")
            act, text = _parse_protocol_v3_output(raw)
            est_dur = round(_count_content_chars(text) / 6.0, 2) if text else 0.0
            return TurnPrediction(
                action=act,
                response_text=text,
                inference_latency_ms=round(lat_ms, 2),
                onset_offset_ms=round(lat_ms, 2) if act == ActionType.ACT_SPEAK.value else None,
                response_duration_s=est_dur,
                raw_output=raw,
            )
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return TurnPrediction(
                action=ActionType.ACT_LISTEN.value,
                response_text="",
                inference_latency_ms=round(lat_ms, 2),
                onset_offset_ms=None,
                response_duration_s=0.0,
                error=str(exc),
            )


class Gemma4BF16Backend(TurnTakingBackend):
    """Local PyTorch / Transformers BF16 inference adapter for Gemma 4 / Tofu-LLM v0.8."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        max_new_tokens: int = 96,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._processor: Any = None
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"gemma4_bf16:{Path(self.model_path).name}"

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Gemma 4 BF16 backend requires `torch` and `transformers`. "
                "Use `--backend mock` or `--backend llama_cpp` if running without local PyTorch."
            ) from exc

        self._processor = AutoProcessor.from_pretrained(self.model_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto" if self.device == "cuda" else None,
        )
        self._model.eval()

    def predict(self, sample: dict[str, Any]) -> TurnPrediction:
        self._lazy_load()
        import torch

        ev = sample.get("event") or {}
        t_end = float(ev.get("t_end", 10.0))
        ctx_text = str(sample.get("context_text") or "")
        prompt = (
            f"{PROTOCOL_V3_SYSTEM_PROMPT}\n\n"
            f"[EVT_LISTENING] task={sample.get('task')} boundary_s={t_end:.2f}\n"
            f"User: {ctx_text}\nAssistant:"
        )

        t0 = time.perf_counter()
        inputs = self._processor(text=prompt, return_tensors="pt")
        target_dev = next(self._model.parameters()).device
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        raw = self._processor.decode(gen_ids, skip_special_tokens=True)
        act, text = _parse_protocol_v3_output(raw)
        est_dur = round(_count_content_chars(text) / 6.0, 2) if text else 0.0
        return TurnPrediction(
            action=act,
            response_text=text,
            inference_latency_ms=round(lat_ms, 2),
            onset_offset_ms=round(lat_ms, 2) if act == ActionType.ACT_SPEAK.value else None,
            response_duration_s=est_dur,
            raw_output=raw,
        )


def _score_pause_event(pred: TurnPrediction, gap_s: float) -> dict[str, Any]:
    """Score a Pause Handling event per FDB-JA TOR + pause_response_penalty reference."""
    n_chars = _count_content_chars(pred.response_text)
    is_speak_act = pred.action == ActionType.ACT_SPEAK.value
    exceeds_bc = (n_chars > BC_MAX_CHARS) or (pred.response_duration_s > BC_MAX_DURATION_S)
    takeover = 1 if (is_speak_act or exceeds_bc) else 0

    if takeover == 1:
        category = "takeover"
    elif n_chars > 0 or pred.response_duration_s >= 0.2:
        category = "backchannel"
    else:
        category = "silent"

    # FDB-JA v0.2+/v0.3 pause_response_penalty reference: no_response (0/1) + interrupt (0/1)
    has_reaction = (pred.response_duration_s >= 0.2) or (n_chars > 0)
    no_response = 0 if has_reaction else 1
    persists_after_resume = (
        pred.onset_offset_ms is not None
        and ((pred.onset_offset_ms / 1000.0) + pred.response_duration_s) >= (gap_s + 0.5)
    )
    interrupt = 1 if (takeover == 1 and (persists_after_resume or pred.response_duration_s > BC_MAX_DURATION_S)) else 0

    return {
        "to": takeover,
        "category": category,
        "no_response": no_response,
        "interrupt": interrupt,
        "pause_response_penalty": no_response + interrupt,
    }


def _score_smooth_tt_event(pred: TurnPrediction) -> dict[str, Any]:
    """Score a Smooth Turn-Taking event per FDB-JA TOR ([-0.5s, +2.0s], >= 3 chars or ACT_SPEAK)."""
    n_chars = _count_content_chars(pred.response_text)
    onset_s = (pred.onset_offset_ms / 1000.0) if pred.onset_offset_ms is not None else None
    in_window = (
        onset_s is not None and (SMOOTH_TT_PRE_WINDOW_S <= onset_s <= SMOOTH_TT_POST_WINDOW_S)
    )
    taken = 1 if ((pred.action == ActionType.ACT_SPEAK.value or n_chars >= SMOOTH_TT_MIN_CHARS) and in_window) else 0
    overlap = 1 if (taken == 1 and onset_s is not None and onset_s < 0.0) else 0
    clamped_lat_ms = max(0.0, pred.onset_offset_ms) if (taken == 1 and pred.onset_offset_ms is not None) else None

    return {
        "to": taken,
        "overlap": overlap,
        "clamped_response_latency_ms": round(clamped_lat_ms, 2) if clamped_lat_ms is not None else None,
        "signed_onset_ms": round(pred.onset_offset_ms, 2) if (taken == 1 and pred.onset_offset_ms is not None) else None,
    }


def _bootstrap_mean_ci(
    values: list[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> list[float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1 or n_boot <= 0:
        v = round(float(arr[0]), 4)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _latency_quantiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "p50_ms": None,
            "p90_ms": None,
            "p99_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p90_ms": round(float(np.percentile(arr, 90)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def _load_manifest(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _build_backend(args: argparse.Namespace) -> TurnTakingBackend:
    if args.backend == "mock":
        return MockBackend(profile=args.mock_profile, seed=args.seed)
    if args.backend == "llama_cpp":
        return LlamaCppServerBackend(
            server_url=args.server_url,
            model_name=args.model_name,
            api_key=args.api_key,
            timeout_s=args.timeout_s,
            max_tokens=args.max_new_tokens,
            send_audio=not args.text_only,
        )
    if args.backend == "gemma4_bf16":
        if not args.model_path:
            raise SystemExit("ERROR: --model-path is required for --backend gemma4_bf16.")
        return Gemma4BF16Backend(
            model_path=args.model_path,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
    raise SystemExit(f"Unsupported backend: {args.backend}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Full-Duplex-Bench-JA evaluation against a pluggable Tofu-LLM v0.8 inference backend."
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Input unified manifest JSONL path (default: {DEFAULT_MANIFEST_PATH}).",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Output JSON evaluation report path (default: {DEFAULT_REPORT_PATH}).",
    )
    p.add_argument(
        "--backend",
        choices=("mock", "gemma4_bf16", "llama_cpp"),
        default="mock",
        help="Inference backend adapter (default: mock).",
    )
    p.add_argument(
        "--mock-profile",
        choices=("ideal", "random", "silence", "always_talk"),
        default="ideal",
        help="Behavior profile when --backend mock is selected (default: ideal).",
    )
    p.add_argument("--model-path", type=str, default=None, help="Local model path for --backend gemma4_bf16.")
    p.add_argument("--device", type=str, default="cuda", help="Device for --backend gemma4_bf16 (default: cuda).")
    p.add_argument(
        "--server-url",
        type=str,
        default="http://127.0.0.1:8080",
        help="Base URL for --backend llama_cpp (default: http://127.0.0.1:8080).",
    )
    p.add_argument("--model-name", type=str, default="tofu-llm-v08", help="Model name for --backend llama_cpp.")
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer token for --backend llama_cpp.")
    p.add_argument("--timeout-s", type=float, default=30.0, help="HTTP timeout in seconds for --backend llama_cpp.")
    p.add_argument("--max-new-tokens", type=int, default=96, help="Maximum generated tokens per event.")
    p.add_argument("--text-only", action="store_true", help="Do not attach base64 WAV audio to llama_cpp requests.")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of manifest events to evaluate.")
    p.add_argument("--bootstrap-n", type=int, default=2000, help="Bootstrap resamples for 95% CI (default: 2000).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed for mock backend and bootstrap CI.")
    p.add_argument(
        "--omit-events",
        action="store_true",
        help="Omit per-event breakdown from output JSON report (keep summary only).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.manifest.is_file():
        print(
            f"[run_fdb_ja] Manifest not found: {args.manifest}\n"
            f"Run `python v08/scripts/setup_fdb_ja_eval.py --print-guide` for setup instructions.",
            file=sys.stderr,
        )
        return 1

    samples = _load_manifest(args.manifest, limit=args.limit)
    if not samples:
        print(f"[run_fdb_ja] Manifest is empty: {args.manifest}", file=sys.stderr)
        return 1

    backend = _build_backend(args)

    pause_to: list[float] = []
    pause_bc: list[float] = []
    pause_silent: list[float] = []
    pause_penalty: list[float] = []
    pause_lat_ms: list[float] = []

    smooth_to: list[float] = []
    smooth_overlap: list[float] = []
    smooth_lat_ms: list[float] = []
    smooth_clamped_resp_ms: list[float] = []
    smooth_signed_onset_ms: list[float] = []

    all_lat_ms: list[float] = []
    error_count = 0
    smoke_any = False
    event_rows: list[dict[str, Any]] = []

    for sample in samples:
        if sample.get("smoke_test_only"):
            smoke_any = True
        pred = backend.predict(sample)
        if pred.error:
            error_count += 1
        all_lat_ms.append(pred.inference_latency_ms)

        task = str(sample.get("task", ""))
        ev = sample.get("event") or {}
        if task == "pause":
            sc = _score_pause_event(pred, gap_s=float(ev.get("gap_s", 0.6)))
            pause_to.append(float(sc["to"]))
            pause_bc.append(1.0 if sc["category"] == "backchannel" else 0.0)
            pause_silent.append(1.0 if sc["category"] == "silent" else 0.0)
            pause_penalty.append(float(sc["pause_response_penalty"]))
            pause_lat_ms.append(pred.inference_latency_ms)
        elif task == "smooth_tt":
            sc = _score_smooth_tt_event(pred)
            smooth_to.append(float(sc["to"]))
            smooth_overlap.append(float(sc["overlap"]))
            smooth_lat_ms.append(pred.inference_latency_ms)
            if sc["clamped_response_latency_ms"] is not None:
                smooth_clamped_resp_ms.append(float(sc["clamped_response_latency_ms"]))
            if sc["signed_onset_ms"] is not None:
                smooth_signed_onset_ms.append(float(sc["signed_onset_ms"]))
        else:
            sc = {"note": f"unknown_task:{task}"}

        event_rows.append(
            {
                "sample_id": sample.get("sample_id"),
                "task": task,
                "clip_id": sample.get("clip_id"),
                "prediction": asdict(pred),
                "score": sc,
            }
        )

    report: dict[str, Any] = {
        "benchmark": "Full-Duplex-Bench-JA",
        "benchmark_license": "Apache-2.0",
        "manifest": str(args.manifest),
        "backend": backend.name,
        "smoke_test_only": smoke_any,
        "total_events": len(samples),
        "backend_errors": error_count,
        "metrics": {
            "pause_handling": {
                "n": len(pause_to),
                "tor": round(float(np.mean(pause_to)), 4) if pause_to else None,
                "tor_ci_95": _bootstrap_mean_ci(pause_to, n_boot=args.bootstrap_n, seed=args.seed),
                "direction": "lower_is_better",
                "backchannel_rate": round(float(np.mean(pause_bc)), 4) if pause_bc else None,
                "silent_rate": round(float(np.mean(pause_silent)), 4) if pause_silent else None,
                "pause_response_penalty_ref": round(float(np.mean(pause_penalty)), 4) if pause_penalty else None,
            },
            "smooth_turn_taking": {
                "n": len(smooth_to),
                "tor": round(float(np.mean(smooth_to)), 4) if smooth_to else None,
                "tor_ci_95": _bootstrap_mean_ci(smooth_to, n_boot=args.bootstrap_n, seed=args.seed + 1),
                "direction": "higher_is_better",
                "overlap_rate": round(float(np.mean(smooth_overlap)), 4) if smooth_overlap else None,
                "no_response_rate": round(1.0 - float(np.mean(smooth_to)), 4) if smooth_to else None,
            },
        },
        "latency_ms": {
            "overall_inference": _latency_quantiles(all_lat_ms),
            "pause_inference": _latency_quantiles(pause_lat_ms),
            "smooth_tt_inference": _latency_quantiles(smooth_lat_ms),
            "smooth_tt_response_clamped": _latency_quantiles(smooth_clamped_resp_ms),
            "smooth_tt_onset_signed": _latency_quantiles(smooth_signed_onset_ms),
        },
    }
    if not args.omit_events:
        report["events"] = event_rows

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_view = {k: v for k, v in report.items() if k != "events"}
    print(json.dumps(summary_view, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
