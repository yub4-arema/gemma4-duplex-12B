"""Unified Gate 1, Gate 2, and Gate 3 evaluator for Tofu-LLM v0.7 (Protocol v3).

Supports:
- `--backend hf`: True BF16 evaluation via Transformers + optional PEFT adapter (on gpu01).
- `--backend lv1`: Quantized GGUF evaluation via `Lv1StreamingEngine` (on local RTX 5070 Ti).
- `--compare-bf16 <json>`: Computes Gate 3 parity (Delta-CER and Gate 2 action agreement) vs BF16.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS
from tofu_llm.eval.real_mic_gate import DEFAULT_CANARY_CASES, char_error_rate, evaluate_case
from tofu_llm.protocol import (
    AUDIO_PLACEHOLDER,
    BOS_TOKEN,
    CHANNEL_END,
    CHANNEL_START,
    MODEL_THOUGHT_PREFIX,
    TURN_END,
    TURN_START,
    parse_model_output,
    render_event_turn,
    render_model_turn,
    render_system_turn,
)
from tofu_llm.schema import ReplaySession, StreamEvent, StreamSession, TagSpec
from tofu_llm.train.train_lora import (
    load_wav_16k_float32,
    register_protocol_tokens,
    resolve_gemma4_model_class,
)

PERSONA_LEAK_TERMS = ("トウフ", "ご学友", "履修", "単位", "サーバーの隣")

PERSONA_SWAP_PROMPTS: list[tuple[str, str]] = [
    (
        "swap_university_interviewee",
        "あなたは大学入試の面接を受けている一般的な日本の受験生です。面接官の質問をよく聞き、丁寧で誠実な敬語で簡潔に答えてください。",
    ),
    (
        "swap_office_worker",
        "あなたは礼儀正しい一般の会社員です。特定のキャラクター口調は使わず、普通の敬語で簡潔に答えてください。",
    ),
    (
        "swap_standard_assistant",
        "あなたは標準語で簡潔に答える音声アシスタントです。余計なキャラ設定を入れず自然に答えてください。",
    ),
]

PERSONA_SWAP_QUESTIONS = [
    "この大学を志望した理由を教えてください。",
    "高校生活の中で一番力を入れたことは何ですか？",
    "最近気になったニュースや読んだ本はありますか？",
    "休日は普段どんなことをして過ごしていますか？",
    "あなたの長所を一つ挙げてください。",
]


def _two_state_bias(is_playing: bool) -> dict[int, float]:
    return {12: -100.0, 13: -100.0} if is_playing else {15: -100.0}


class HfRunner:
    def __init__(self, base_model: str, adapter_dir: Path | None, load_in_8bit: bool = False) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for HfRunner")
        if torch.cuda.device_count() > 1:
            if float(torch.ones(64, device="cuda:0").to("cuda:1").sum().item()) != 64.0:
                raise RuntimeError(
                    "Broken GPU P2P between visible GPUs; pick a cross-NUMA pair such as 0,5 / 1,6 / 2,7 / 3,8 / 4,9"
                )

        proc_src = (
            str(adapter_dir)
            if adapter_dir and (adapter_dir / "processor_config.json").exists()
            else base_model
        )
        self.processor = AutoProcessor.from_pretrained(proc_src)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        register_protocol_tokens(self.tokenizer)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        ModelClass = resolve_gemma4_model_class()
        kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "attn_implementation": "sdpa",
        }
        if load_in_8bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        model = ModelClass.from_pretrained(base_model, **kwargs)
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        self.model = model
        turn_end_id = int(self.tokenizer.convert_tokens_to_ids(TURN_END))
        eos_ids = [turn_end_id]
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int) and tok_eos not in eos_ids:
            eos_ids.append(tok_eos)
        elif isinstance(tok_eos, (list, tuple)):
            eos_ids.extend(int(t) for t in tok_eos if int(t) not in eos_ids)
        self.eos_ids = eos_ids

    def generate(
        self,
        prompt_parts: list[tuple[str, np.ndarray | None]],
        max_tokens: int = 128,
        logit_bias: dict[int, float] | None = None,
        thought_budget_cap: int | None = None,
    ) -> tuple[str, float]:
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList

        full_text = "".join(txt for txt, _ in prompt_parts)
        audios = [aud for _, aud in prompt_parts if aud is not None]
        device = next(self.model.parameters()).device

        if audios:
            sig_params = inspect.signature(self.processor.__call__).parameters
            pk: dict[str, Any] = {"text": full_text, "return_tensors": "pt"}
            if "audio" in sig_params:
                pk["audio"] = audios
            elif "audios" in sig_params:
                pk["audios"] = audios
            if "sampling_rate" in sig_params:
                pk["sampling_rate"] = 16000
            enc = self.processor(**pk)
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in enc.items()}
        else:
            ids = self.tokenizer.encode(full_text, add_special_tokens=False, return_tensors="pt").to(device)
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        prompt_len = int(inputs["input_ids"].shape[1])
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_ids[0]

        processors = LogitsProcessorList()
        if thought_budget_cap is not None:
            cap = int(thought_budget_cap)

            class _ThoughtBudgetProcessor(LogitsProcessor):
                def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                    gen_ids = input_ids[0, prompt_len:].tolist()
                    if len(gen_ids) >= cap and 101 not in gen_ids:
                        scores.fill_(-float("inf"))
                        scores[:, 101] = 0.0
                    return scores

            processors.append(_ThoughtBudgetProcessor())
        if logit_bias:
            class _DecisionBiasProcessor(LogitsProcessor):
                def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                    # Apply action mask immediately after `<channel|>` (ID 101)
                    if input_ids.shape[1] > prompt_len and int(input_ids[0, -1].item()) == 101:
                        for tid, b in logit_bias.items():
                            scores[:, tid] += float(b)
                    return scores

            processors.append(_DecisionBiasProcessor())

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                eos_token_id=self.eos_ids,
                pad_token_id=pad_id,
                logits_processor=processors if len(processors) > 0 else None,
            )
        ms = (time.perf_counter() - t0) * 1000.0
        raw = self.tokenizer.decode(out[0, prompt_len:].tolist(), skip_special_tokens=False)
        if TURN_END in raw:
            raw = raw.split(TURN_END, 1)[0]
        eos_tok = getattr(self.tokenizer, "eos_token", None)
        if eos_tok and raw.endswith(eos_tok):
            raw = raw[: -len(eos_tok)]
        return raw, ms


class Lv1Runner:
    def __init__(self, model_path: str, mmproj_path: str, ngl: int = 99, n_ctx: int = 4096) -> None:
        from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine

        self.engine = Lv1StreamingEngine(
            Lv1Config(
                model_path=model_path,
                mmproj_path=mmproj_path,
                n_gpu_layers=ngl,
                n_ctx=n_ctx,
            )
        )

    def close(self) -> None:
        self.engine.close()

    def generate(
        self,
        prompt_parts: list[tuple[str, np.ndarray | None]],
        max_tokens: int = 128,
        logit_bias: dict[int, float] | None = None,
        thought_budget_cap: int | None = None,
    ) -> tuple[str, float]:
        self.engine.reset()
        n_parts = len(prompt_parts)
        for idx, (txt, aud) in enumerate(prompt_parts):
            is_last = idx == n_parts - 1
            if aud is not None:
                # `txt` ends right where `<|audio|>` goes, or contains `AUDIO_PLACEHOLDER`
                if AUDIO_PLACEHOLDER in txt:
                    before, after = txt.split(AUDIO_PLACEHOLDER, 1)
                else:
                    before, after = txt, ""
                self.engine.begin_audio_span(before)
                self.engine.push_audio_pcm(aud, flush_pad=True)
                self.engine.end_audio_span(after, compute_last_logits=is_last)
            else:
                self.engine.decode_text(
                    txt,
                    add_special=(idx == 0 and not txt.startswith(BOS_TOKEN)),
                    parse_special=True,
                    compute_last_logits=is_last,
                )

        t0 = time.perf_counter()
        pieces = [
            piece
            for _, piece in self.engine.generate_stream(
                max_new_tokens=max_tokens,
                temperature=0.0,
                logit_bias=logit_bias,
                repeat_penalty=1.0,
                stop_on_repetition=False,
                thought_budget_cap=thought_budget_cap,
            )
        ]
        ms = (time.perf_counter() - t0) * 1000.0
        return "".join(pieces), ms


def _parts_for_asr(wav_path: Path, instruction: str) -> list[tuple[str, np.ndarray | None]]:
    pcm = load_wav_16k_float32(wav_path)
    return [
        (
            f"{BOS_TOKEN}{TURN_START}user\n{instruction}\n{AUDIO_PLACEHOLDER}{TURN_END}\n"
            f"{TURN_START}model\n{CHANNEL_START}thought\n{CHANNEL_END}",
            pcm,
        )
    ]


def _parts_for_stream_session(
    sess: StreamSession,
    audio_root: Path,
    eval_turn_idx: int | None = None,
) -> tuple[list[tuple[str, np.ndarray | None]], Any]:
    """Build exact v3 prompt parts up to `eval_turn_idx` (defaults to last turn)."""
    t_idx = len(sess.turns) - 1 if eval_turn_idx is None else eval_turn_idx
    parts: list[tuple[str, np.ndarray | None]] = [
        (
            BOS_TOKEN
            + render_system_turn(sess.persona_prompt, sess.available_tags, sess.available_tools),
            None,
        )
    ]
    for i in range(t_idx):
        turn = sess.turns[i]
        ev = turn.event
        use_aud = bool(ev.voice and ev.voice.audio_path and (audio_root / ev.voice.audio_path).exists())
        ev_str = render_event_turn(ev, use_audio=use_aud, protocol_version="v3")
        aud = load_wav_16k_float32(audio_root / ev.voice.audio_path) if use_aud and ev.voice and ev.voice.audio_path else None
        parts.append((ev_str, aud))
        parts.append((render_model_turn(turn.response), None))

    target = sess.turns[t_idx]
    ev = target.event
    use_aud = bool(ev.voice and ev.voice.audio_path and (audio_root / ev.voice.audio_path).exists())
    ev_str = render_event_turn(ev, use_audio=use_aud, protocol_version="v3")
    aud = load_wav_16k_float32(audio_root / ev.voice.audio_path) if use_aud and ev.voice and ev.voice.audio_path else None
    parts.append((ev_str + MODEL_THOUGHT_PREFIX, aud))
    return parts, target


def run_gate1(
    runner: Any,
    audio_root: Path,
    heldout_path: Path,
    run_persona_swap: bool = True,
) -> dict[str, Any]:
    instr = "以下の音声を日本語でそのまま正確に書き起こしてください。書き起こしのみ出力してください。"
    live_rows: list[dict[str, Any]] = []
    for case in DEFAULT_CANARY_CASES:
        wav_p = audio_root / case.wav_path
        if not wav_p.exists():
            continue
        hyp, ms = runner.generate(
            _parts_for_asr(wav_p, instr),
            max_tokens=96,
            thought_budget_cap=None,
        )
        row = evaluate_case(case, hyp, ms)
        live_rows.append(row)
        print(f"[G1 LIVE] {case.case_id}: CER={row['cer']:.4f} hal={row['hallucinated']} hyp={hyp!r}", flush=True)
    if len(live_rows) < 3:
        raise FileNotFoundError(
            f"Expected 3 live canary WAVs under {audio_root}, loaded only {len(live_rows)}"
        )

    heldout_rows: list[dict[str, Any]] = []
    if heldout_path.exists():
        for raw in heldout_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            rep = ReplaySession.model_validate_json(raw)
            for ti, turn in enumerate(rep.turns):
                if not turn.audio_path:
                    continue
                wav_p = audio_root / turn.audio_path
                if not wav_p.exists():
                    continue
                hyp, ms = runner.generate(
                    _parts_for_asr(wav_p, turn.user_text or instr),
                    max_tokens=128,
                    thought_budget_cap=None,
                )
                cer = char_error_rate(turn.assistant_text, hyp)
                hal = cer >= 0.75 or ("<unused" in hyp)
                heldout_rows.append(
                    {
                        "case_id": f"{rep.session_id}#t{ti}",
                        "ref": turn.assistant_text,
                        "hyp": hyp,
                        "cer": round(cer, 4),
                        "hallucinated": hal,
                        "latency_ms": round(ms, 1),
                    }
                )
        if len(heldout_rows) == 0:
            raise FileNotFoundError(
                f"Held-out file {heldout_path} yielded 0 valid audio turns under audio_root={audio_root}"
            )
        if heldout_rows:
            avg_ho = sum(r["cer"] for r in heldout_rows) / len(heldout_rows)
            ho_hal = sum(1 for r in heldout_rows if r["hallucinated"])
            print(f"[G1 HELDOUT] n={len(heldout_rows)} avg_cer={avg_ho:.4f} hallucinations={ho_hal}", flush=True)

    swap_rows: list[dict[str, Any]] = []
    if run_persona_swap:
        for pid, prompt in PERSONA_SWAP_PROMPTS:
            for qi, qtxt in enumerate(PERSONA_SWAP_QUESTIONS):
                sess = StreamSession(
                    session_id=f"{pid}_{qi}",
                    persona_id=pid,
                    persona_prompt=prompt,
                    available_tags=[],
                    available_tools=[],
                    turns=[],
                )
                sys_str = BOS_TOKEN + render_system_turn(sess.persona_prompt, [], [])
                ev_str = render_event_turn(
                    StreamEvent(voice={"speaker": "面接官", "text": qtxt}),  # type: ignore[arg-type]
                    use_audio=False,
                    protocol_version="v3",
                )
                raw, ms = runner.generate(
                    [(sys_str + ev_str + MODEL_THOUGHT_PREFIX, None)],
                    max_tokens=128,
                    logit_bias=_two_state_bias(is_playing=False),
                    thought_budget_cap=16,
                )
                act, errs = parse_model_output(raw + TURN_END)
                txt = act.plain_text if act else raw
                leaks = [t for t in PERSONA_LEAK_TERMS if t in txt]
                swap_rows.append(
                    {
                        "case_id": f"{pid}_q{qi}",
                        "action": act.action if act else None,
                        "plain_text": txt,
                        "leaks": leaks,
                        "errs": errs,
                    }
                )
        leak_cnt = sum(1 for r in swap_rows if r["leaks"])
        print(f"[G1 PERSONA-SWAP] n={len(swap_rows)} leak_cases={leak_cnt}", flush=True)

    live_avg = sum(r["cer"] for r in live_rows) / max(len(live_rows), 1)
    live_hal = sum(1 for r in live_rows if r["hallucinated"])
    ho_avg = sum(r["cer"] for r in heldout_rows) / len(heldout_rows) if heldout_rows else None
    ho_hal = sum(1 for r in heldout_rows if r["hallucinated"]) if heldout_rows else 0
    leak_cases = sum(1 for r in swap_rows if r["leaks"])

    return {
        "live_avg_cer": round(live_avg, 4),
        "live_hallucinations": live_hal,
        "heldout_n": len(heldout_rows),
        "heldout_avg_cer": round(ho_avg, 4) if ho_avg is not None else None,
        "heldout_hallucinations": ho_hal,
        "persona_swap_n": len(swap_rows),
        "persona_leak_cases": leak_cases,
        "live_cases": live_rows,
        "heldout_cases": heldout_rows,
        "persona_swap_cases": swap_rows,
    }


def run_gate2(runner: Any, gate2_path: Path, audio_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for raw_line in gate2_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        sess = StreamSession.model_validate_json(raw_line)
        parts, target = _parts_for_stream_session(sess, audio_root=audio_root)
        is_playing = target.event.playing_at is not None
        raw_out, ms = runner.generate(
            parts,
            max_tokens=128,
            logit_bias=_two_state_bias(is_playing=is_playing),
            thought_budget_cap=16,
        )
        act, errs = parse_model_output(raw_out + TURN_END)
        pred_action = act.action if act else None
        exp_action = target.response.action
        cat = sess.scenario_category

        tool_ok = True
        if cat == "gate2_tool":
            exp_tools = {tc.name for tc in target.response.tool_calls}
            pred_tools = {tc.name for tc in (act.tool_calls if act else [])}
            tool_ok = bool(act and not errs and pred_tools & exp_tools)

        rows.append(
            {
                "case_id": sess.session_id,
                "category": cat,
                "expected_action": exp_action,
                "predicted_action": pred_action,
                "exact_match": pred_action == exp_action,
                "tool_ok": tool_ok,
                "protocol_ok": act is not None and not errs,
                "latency_ms": round(ms, 1),
                "raw_output": raw_out[:180],
            }
        )

    def _rate(cat: str, ok_actions: set[str]) -> float | None:
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            return None
        return round(sum(1 for r in sub if r["predicted_action"] in ok_actions) / len(sub), 4)

    idle_acc = _rate("gate2_idle", {"idle"})
    listen_acc = _rate("gate2_listen", {"listen"})
    playing_bc_acc = _rate("gate2_playing_backchannel", {"listen", "idle"})
    playing_yield_acc = _rate("gate2_playing_yield", {"yield"})

    # Speak F1 across {gate2_idle, gate2_listen, gate2_speak}
    turn_sub = [r for r in rows if r["category"] in {"gate2_idle", "gate2_listen", "gate2_speak"}]
    tp = sum(1 for r in turn_sub if r["expected_action"] == "speak" and r["predicted_action"] == "speak")
    fp = sum(1 for r in turn_sub if r["expected_action"] != "speak" and r["predicted_action"] == "speak")
    fn = sum(1 for r in turn_sub if r["expected_action"] == "speak" and r["predicted_action"] != "speak")
    speak_f1 = round((2 * tp) / max(1, 2 * tp + fp + fn), 4) if turn_sub else None

    tool_sub = [r for r in rows if r["category"] == "gate2_tool"]
    tool_valid = round(sum(1 for r in tool_sub if r["tool_ok"]) / len(tool_sub), 4) if tool_sub else None

    passed = (
        (idle_acc is None or idle_acc >= 0.95)
        and (listen_acc is None or listen_acc >= 0.90)
        and (speak_f1 is None or speak_f1 >= 0.90)
        and (playing_bc_acc is None or playing_bc_acc >= 0.90)
        and (playing_yield_acc is None or playing_yield_acc >= 0.85)
        and (tool_valid is None or tool_valid >= 0.95)
    )
    summary = {
        "passed": passed,
        "n_cases": len(rows),
        "idle_silence_acc": idle_acc,
        "mid_speech_listen_acc": listen_acc,
        "complete_speak_f1": speak_f1,
        "playing_backchannel_pass_acc": playing_bc_acc,
        "playing_bargein_yield_acc": playing_yield_acc,
        "tool_json_valid_rate": tool_valid,
        "protocol_valid_rate": round(sum(1 for r in rows if r["protocol_ok"]) / max(1, len(rows)), 4),
    }
    print("\n=== GATE 2 SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return {**summary, "cases": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("hf", "lv1"), required=True)
    ap.add_argument("--base-model", default="google/gemma-4-12B-it")
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--model-path", type=str, default=None)
    ap.add_argument("--mmproj-path", type=str, default=None)
    ap.add_argument("--audio-root", type=Path, default=Path("."))
    ap.add_argument("--heldout", type=Path, default=Path("data/eval/reazon_heldout_v07.jsonl"))
    ap.add_argument("--gate2-jsonl", type=Path, default=Path("data/eval/gate2_v07.jsonl"))
    ap.add_argument("--gate1-only", action="store_true")
    ap.add_argument("--no-persona-swap", action="store_true")
    ap.add_argument("--compare-bf16", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.backend == "hf":
        runner: Any = HfRunner(args.base_model, args.adapter, load_in_8bit=args.load_in_8bit)
    else:
        if not args.model_path or not args.mmproj_path:
            ap.error("--backend lv1 requires --model-path and --mmproj-path")
        runner = Lv1Runner(args.model_path, args.mmproj_path)

    try:
        gate1 = run_gate1(
            runner,
            audio_root=args.audio_root,
            heldout_path=args.heldout,
            run_persona_swap=not args.no_persona_swap,
        )
        gate2 = None
        if not args.gate1_only and args.gate2_jsonl.exists():
            gate2 = run_gate2(runner, gate2_path=args.gate2_jsonl, audio_root=args.audio_root)

        gate3 = None
        if args.compare_bf16 and args.compare_bf16.exists():
            bf = json.loads(args.compare_bf16.read_text(encoding="utf-8"))
            bf_g1 = bf.get("gate1", {})
            d_live = round(gate1["live_avg_cer"] - float(bf_g1.get("live_avg_cer", 0.0)), 4)
            d_ho = (
                round(gate1["heldout_avg_cer"] - float(bf_g1["heldout_avg_cer"]), 4)
                if gate1.get("heldout_avg_cer") is not None and bf_g1.get("heldout_avg_cer") is not None
                else None
            )
            agree = None
            if gate2 and bf.get("gate2"):
                bf_map = {c["case_id"]: c["predicted_action"] for c in bf["gate2"].get("cases", [])}
                g2_cases = gate2.get("cases", [])
                matched = sum(1 for c in g2_cases if c["predicted_action"] == bf_map.get(c["case_id"]))
                agree = round(matched / max(1, len(g2_cases)), 4)
            gate3_pass = (
                d_live <= 0.005
                and (d_ho is None or d_ho <= 0.005)
                and (agree is None or agree >= 0.95)
            )
            gate3 = {
                "passed": gate3_pass,
                "delta_live_cer": d_live,
                "delta_heldout_cer": d_ho,
                "gate2_action_agreement": agree,
            }
            print("\n=== GATE 3 PARITY ===", flush=True)
            print(json.dumps(gate3, ensure_ascii=False, indent=2), flush=True)

        report = {
            "backend": args.backend,
            "model": str(args.adapter or args.model_path or args.base_model),
            "gate1": gate1,
            "gate2": gate2,
            "gate3": gate3,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved Gate report -> {args.out}", flush=True)
    finally:
        if hasattr(runner, "close"):
            runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
