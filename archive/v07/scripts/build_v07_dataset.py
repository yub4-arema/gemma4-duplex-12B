"""Build the Protocol v3 Duplex v0.7 dataset and strictly disjoint Gate 2 eval set.

Usage:
  1) Collect real Japanese speech clips & prepare Gemma 4 reply prompts:
     python scripts/build_v07_dataset.py --stage collect --target-real-clips 2000

  2) Run sharded reply generation across idle GPUs (scripts/gen_v07_replies_worker.py),
     concatenate shard outputs -> data/raw/v07_reply_outputs.jsonl

  3) Assemble Protocol v3 train/eval datasets:
     python scripts/build_v07_dataset.py --stage assemble
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import wave

import numpy as np

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS, TRAIN_PERSONAS
from tofu_llm.schema import (
    ModelAction,
    OutputSegment,
    ReplaySession,
    ReplayTurn,
    StreamEvent,
    StreamSession,
    StreamTurn,
    VoiceInput,
    parse_training_record,
)

SAMPLE_RATE = 16000
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")

ASR_INSTRUCTIONS = [
    "以下の音声を日本語でそのまま正確に書き起こしてください。書き起こしのみ出力してください。",
    "この音声を一字一句そのまま文字起こししてください。",
    "この音声の内容をそのまま書き起こしてください。",
    "聞こえた日本語をそのまま文字起こししてください。",
    "音声を聞き取って、正確にテキスト化してください。",
    "今の音声で話している内容をそのまま文字にしてください。",
]
ASR_SYSTEM_PROMPT = (
    "あなたは正確な日本語文字起こしを行うアシスタントです。"
    "余計な前置きや記号を付けず、聞こえた内容だけを返してください。"
)

NEUTRAL_PERSONA_IDS = {
    "general_polite_adult",
    "general_job_interviewee",
    "calm_formal_assistant",
    "casual_everyday_friend",
}

PLAYING_PREFIX_SAMPLES = [
    "今朝の東京の天気は晴れで、日中は",
    "先ほどお話しされた件について整理しますと、まずは",
    "次の手順としましては、設定画面を開いてから",
    "はい、その点については二つほどポイントがありまして、",
    "なるほど、たしかにそれは興味深いですね。ちなみに",
    "了解いたしました。スケジュールを確認しましたところ、",
    "あー、それすごく分かります！私も前に同じようなことを",
    "ふむ、要するに今の課題は優先順位の整理というか、",
]

PLAYED_TEXT_RE = re.compile(r"^再生中:\s*「(.+)」$")


def _is_clean_transcript(text: str) -> bool:
    t = text.strip()
    if not (6 <= len(t) <= 65):
        return False
    if any(bad in t for bad in ("http", "<", ">", "unused", "[", "]", "{", "}", "```")):
        return False
    return bool(JA_CHAR_RE.search(t))


def _resample_linear(arr: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr:
        return arr.astype(np.float32, copy=False)
    n_out = max(1, int(round(len(arr) * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return _resample_linear(arr, sr, SAMPLE_RATE)


def _write_wav_16k(path: Path, samples: np.ndarray) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return round(len(pcm) / float(SAMPLE_RATE), 3)


def _detect_speech_bounds(wav: np.ndarray) -> tuple[int, int]:
    """Locate active speech start/end samples using 20ms frame RMS envelope."""
    hop = int(0.02 * SAMPLE_RATE)
    win = int(0.025 * SAMPLE_RATE)
    if len(wav) <= win:
        return 0, len(wav)
    rms_vals: list[float] = []
    starts: list[int] = []
    for s in range(0, len(wav) - win + 1, hop):
        frame = wav[s : s + win]
        rms_vals.append(float(np.sqrt(np.mean(frame * frame) + 1e-12)))
        starts.append(s)
    if not rms_vals:
        return 0, len(wav)
    peak_rms = max(rms_vals)
    thr = max(0.008, 0.12 * peak_rms)
    active = [i for i, v in enumerate(rms_vals) if v >= thr]
    if not active:
        return 0, len(wav)
    margin = int(0.03 * SAMPLE_RATE)
    s_idx = max(0, starts[active[0]] - margin)
    e_idx = min(len(wav), starts[active[-1]] + win + margin)
    return s_idx, max(s_idx + 1, e_idx)


def _mic_augment_light(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle laptop/headset mic coloration + light room reflection in pure numpy."""
    n = len(wav)
    if n < 256:
        return wav
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(wav.astype(np.float32))
    hp_hz = float(rng.uniform(75.0, 150.0))
    lp_hz = float(rng.uniform(5200.0, 7400.0))
    hp = (freqs * freqs) / (freqs * freqs + hp_hz * hp_hz + 1e-12)
    lp = (lp_hz * lp_hz) / (freqs * freqs + lp_hz * lp_hz + 1e-12)
    filtered = np.fft.irfft(spec * hp * lp, n=n).astype(np.float32)

    # Light early reflection (rt60 ~0.16s, wet 0.08..0.18)
    ir_len = int(SAMPLE_RATE * 0.16)
    t = np.arange(ir_len, dtype=np.float32) / SAMPLE_RATE
    ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-6.9 * t / 0.16) * 0.12
    ir[0] = 1.0
    ir /= max(float(np.sqrt(np.sum(ir * ir))), 1e-6)
    n_fft = 1 << (n + ir_len - 1).bit_length()
    wet_sig = np.fft.irfft(np.fft.rfft(filtered, n=n_fft) * np.fft.rfft(ir, n=n_fft), n=n_fft)[:n]
    wet = float(rng.uniform(0.06, 0.18))
    out = ((1.0 - wet) * filtered + wet * wet_sig).astype(np.float32)
    gain = float(rng.uniform(0.65, 1.15))
    return np.clip(out * gain, -0.96, 0.96).astype(np.float32)


def _sample_room_tone_segment(
    ambient_wavs: list[np.ndarray],
    target_samples: int,
    rng: np.random.Generator,
    rms_range: tuple[float, float] = (0.0005, 0.012),
) -> np.ndarray:
    if target_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    src = ambient_wavs[int(rng.integers(0, len(ambient_wavs)))]
    if len(src) == 0:
        return np.zeros(target_samples, dtype=np.float32)
    if len(src) >= target_samples:
        offset = int(rng.integers(0, len(src) - target_samples + 1))
        seg = src[offset : offset + target_samples].copy()
    else:
        reps = (target_samples // len(src)) + 1
        seg = np.tile(src, reps)[:target_samples].copy()
    cur_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    if cur_rms > 1e-6:
        tgt_rms = float(rng.uniform(rms_range[0], rms_range[1]))
        seg = seg * min(tgt_rms / cur_rms, 3.0)
    return seg.astype(np.float32)


def _wrap_speech_with_ambient(
    core_speech: np.ndarray,
    ambient_wavs: list[np.ndarray],
    lead_s: float,
    trail_s: float,
    rng: np.random.Generator,
    augment: bool = False,
) -> np.ndarray:
    speech = _mic_augment_light(core_speech, rng) if augment else core_speech.astype(np.float32, copy=True)
    lead_n = int(round(lead_s * SAMPLE_RATE))
    trail_n = int(round(trail_s * SAMPLE_RATE))
    bg_total = lead_n + len(speech) + trail_n
    bg = _sample_room_tone_segment(ambient_wavs, bg_total, rng, rms_range=(0.0005, 0.010))
    # Smoothly mix speech over continuous room tone so boundary has zero step click
    fade = min(int(0.01 * SAMPLE_RATE), max(1, len(speech) // 8))
    env = np.ones(len(speech), dtype=np.float32)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[:fade] *= ramp
        env[-fade:] *= ramp[::-1]
    out = bg.copy()
    out[lead_n : lead_n + len(speech)] += speech * env
    return np.clip(out, -0.96, 0.96).astype(np.float32)


def _pick_persona(rng: random.Random, neutral_prob: float = 0.44):
    neutrals = [p for p in TRAIN_PERSONAS if p.persona_id in NEUTRAL_PERSONA_IDS]
    chars = [p for p in TRAIN_PERSONAS if p.persona_id not in NEUTRAL_PERSONA_IDS]
    if rng.random() < neutral_prob:
        return rng.choice(neutrals)
    return rng.choice(chars)


def _extract_played_watermark(playing_at: str | None) -> str:
    if not playing_at:
        return "えっと……"
    m = PLAYED_TEXT_RE.match(playing_at.strip())
    core = m.group(1) if m else playing_at.strip()
    return core.rstrip("。、！") + "……"


def stage_collect(root: Path, target_real_clips: int, reply_targets: int, seed: int) -> None:
    from datasets import Audio, load_dataset
    import soundfile as sf

    rng = random.Random(seed)
    reserved_path = root / "data/eval/reazon_v07_reserved_indices.json"
    reserved = json.loads(reserved_path.read_text(encoding="utf-8"))
    max_reserved_idx = int(reserved["max_reserved_idx"])
    blocked_texts: set[str] = set(reserved.get("reserved_texts", []))

    for legacy_eval in ("data/eval/reazon_heldout.jsonl",):
        lp = root / legacy_eval
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("text"):
                    blocked_texts.add(str(obj["text"]).strip())
                for t in obj.get("turns", []):
                    if isinstance(t, dict) and t.get("assistant_text"):
                        blocked_texts.add(str(t["assistant_text"]).strip())

    collected_path = root / "data/raw/reazon_v07_collected.jsonl"
    collected: list[dict[str, object]] = []
    if collected_path.exists():
        existing = [
            json.loads(line)
            for line in collected_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(existing) >= target_real_clips:
            collected = existing[:target_real_clips]
            print(f"[collect] reusing {len(collected)} clips from {collected_path}", flush=True)

    if len(collected) < target_real_clips:
        core_dir = root / "data/audio/reazon_v07/core"
        core_dir.mkdir(parents=True, exist_ok=True)
        collected = []
        seen_texts = set(blocked_texts)

        def _consume_stream(dataset_name: str, config_name: str | None, split: str, min_raw_idx: int) -> None:
            kwargs = {"split": split, "streaming": True}
            ds = load_dataset(dataset_name, config_name, **kwargs) if config_name else load_dataset(dataset_name, **kwargs)
            ds = ds.cast_column("audio", Audio(decode=False))
            for raw_idx, row in enumerate(ds):
                if len(collected) >= target_real_clips:
                    break
                if raw_idx <= min_raw_idx:
                    continue
                text = str(row.get("transcription") or row.get("text") or "").strip()
                if text in seen_texts or not _is_clean_transcript(text):
                    continue
                audio = row.get("audio")
                if not isinstance(audio, dict) or not audio.get("bytes"):
                    continue
                try:
                    arr, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
                except Exception:
                    continue
                if arr.ndim > 1:
                    arr = arr.mean(axis=-1)
                wav16 = _resample_linear(arr, int(sr), SAMPLE_RATE)
                dur = len(wav16) / float(SAMPLE_RATE)
                if not (1.2 <= dur <= 12.0):
                    continue
                rms = float(np.sqrt(np.mean(wav16 * wav16) + 1e-12))
                if rms < 0.005:
                    continue
                s_idx, e_idx = _detect_speech_bounds(wav16)
                core = wav16[s_idx:e_idx]
                core_dur = len(core) / float(SAMPLE_RATE)
                if core_dur < 0.75:
                    continue

                idx = len(collected)
                rel = f"data/audio/reazon_v07/core/r_{idx:04d}.wav"
                _write_wav_16k(root / rel, core)
                seen_texts.add(text)
                collected.append(
                    {
                        "idx": idx,
                        "source": dataset_name,
                        "source_idx": raw_idx,
                        "text": text,
                        "audio_path": rel,
                        "core_duration_s": round(core_dur, 3),
                    }
                )
                if len(collected) % 250 == 0:
                    print(f"[collect] {len(collected)}/{target_real_clips} real speech clips", flush=True)

        _consume_stream("japanese-asr/ja_asr.reazonspeech_test", None, "test", max_reserved_idx)
        if len(collected) < target_real_clips:
            _consume_stream("reazon-research/reazonspeech", "tiny", "train", -1)

        collected_path.parent.mkdir(parents=True, exist_ok=True)
        with collected_path.open("w", encoding="utf-8") as fh:
            for item in collected:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Prepare persona-matched reply generation prompts across all 10 TRAIN_PERSONAS (>=44% neutral)
    prompt_candidates = list(collected)
    rng.shuffle(prompt_candidates)
    n_prompts = min(reply_targets, len(prompt_candidates))
    prompts_path = root / "data/raw/v07_reply_prompts.jsonl"
    with prompts_path.open("w", encoding="utf-8") as fh:
        for i in range(n_prompts):
            clip = prompt_candidates[i]
            persona = _pick_persona(rng, neutral_prob=0.45)
            fh.write(
                json.dumps(
                    {
                        "clip_idx": clip["idx"],
                        "transcript": clip["text"],
                        "audio_path": clip["audio_path"],
                        "core_duration_s": clip["core_duration_s"],
                        "persona_id": persona.persona_id,
                        "persona_prompt": persona.prompt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "collected_clips": len(collected),
                "reply_prompts": n_prompts,
                "collected_path": collected_path.relative_to(root).as_posix(),
                "prompts_path": prompts_path.relative_to(root).as_posix(),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    # datasets/pyarrow streaming C++ background threads can trigger PyGILState_Release at shutdown.
    os._exit(0)


def _load_ambient_pools(root: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    manifest = root / "data/audio/ambient_v07/manifest.jsonl"
    train_wavs: list[np.ndarray] = []
    eval_wavs: list[np.ndarray] = []
    train_paths: list[str] = []
    eval_paths: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        wav = _read_wav_16k(root / row["audio_path"])
        if row["split"] == "train":
            train_wavs.append(wav)
            train_paths.append(row["audio_path"])
        else:
            eval_wavs.append(wav)
            eval_paths.append(row["audio_path"])
    if not train_wavs or not eval_wavs:
        raise RuntimeError("ambient_v07 manifest must have both train and eval audio")
    return (train_wavs, train_paths), (eval_wavs, eval_paths)  # type: ignore[return-value]


def _upgrade_legacy_sessions(
    root: Path,
    legacy_paths: list[Path],
    blocked_texts: set[str],
    exclude_session_ids: set[str],
    ambient_train: list[np.ndarray],
    np_rng: np.random.Generator,
    py_rng: random.Random,
    out_audio_dir: Path,
    max_total_sessions: int = 700,
) -> list[StreamSession]:
    main_sessions: list[StreamSession] = []
    listen_branch_pool: list[tuple[StreamSession, int, np.ndarray, StreamTurn, str | None, list[StreamTurn]]] = []
    yield_branch_pool: list[tuple[StreamSession, int, np.ndarray | None, StreamTurn, list[StreamTurn]]] = []
    wav_counter = 0

    def _save_upg_wav(arr: np.ndarray, prefix: str) -> str:
        nonlocal wav_counter
        rel = f"data/audio/v07_upgraded/{prefix}_{wav_counter:05d}.wav"
        wav_counter += 1
        _write_wav_16k(root / rel, arr)
        return rel

    def _make_clean_turn(turn: StreamTurn, audio_override: str | None = None, text_override: str | None = None) -> StreamTurn:
        ev = turn.event
        new_voice = None
        if ev.voice is not None:
            new_voice = VoiceInput(
                status=None,
                text=text_override if text_override is not None else ev.voice.text,
                audio_path=audio_override if audio_override is not None else ev.voice.audio_path,
                speaker=ev.voice.speaker,
            )
        new_ev = StreamEvent(
            playing_at=ev.playing_at,
            system_event=ev.system_event,
            voice=new_voice,
            silence_seconds=ev.silence_seconds,
            tool_responses=list(ev.tool_responses),
        )
        resp = turn.response
        keep_thought = ""
        if resp.action in {"speak", "backchannel"} and resp.tool_calls and py_rng.random() < 0.25:
            keep_thought = (resp.thought or "").strip()[:14]
        new_resp = ModelAction(
            action=resp.action,
            thought=keep_thought,
            segments=list(resp.segments),
            tool_calls=list(resp.tool_calls),
        )
        return StreamTurn(event=new_ev, response=new_resp)

    for src_path in legacy_paths:
        if not src_path.exists():
            continue
        for line in src_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = parse_training_record(line)
            if isinstance(rec, ReplaySession):
                continue
            if rec.session_id in exclude_session_ids:
                continue
            if any(
                t.event.voice and t.event.voice.text and t.event.voice.text.strip() in blocked_texts
                for t in rec.turns
            ):
                continue

            main_turns: list[StreamTurn] = []
            pending_listen_wavs: list[np.ndarray] = []
            pending_listen_texts: list[str] = []
            just_yielded_watermark: str | None = None
            pending_yield_wavs: list[np.ndarray] = []
            session_listen_cands: list[tuple[int, np.ndarray, StreamTurn, str | None, list[StreamTurn]]] = []
            session_yield_cands: list[tuple[int, np.ndarray | None, StreamTurn, list[StreamTurn]]] = []

            for ti, turn in enumerate(rec.turns):
                ev = turn.event
                resp = turn.response

                # Skip legacy unsolicited short silence -> speak triggers
                if ev.silence_seconds is not None and resp.action == "speak":
                    continue

                if resp.action == "listen":
                    # Record candidate independent branching ACT_LISTEN from current `main_turns`
                    if ev.voice and ev.voice.audio_path and (root / ev.voice.audio_path).exists():
                        cur_wav = _read_wav_16k(root / ev.voice.audio_path)
                        comb_wav = (
                            np.concatenate(pending_listen_wavs + [cur_wav])
                            if pending_listen_wavs
                            else cur_wav
                        )
                        comb_txt = " ".join(
                            [x for x in pending_listen_texts + [ev.voice.text or ""] if x]
                        ).strip()
                        session_listen_cands.append(
                            (ti, comb_wav, turn, comb_txt or ev.voice.text, list(main_turns))
                        )
                        pending_listen_wavs.append(cur_wav)
                        if ev.voice.text:
                            pending_listen_texts.append(ev.voice.text)
                    elif ev.voice and ev.voice.text:
                        pending_listen_texts.append(ev.voice.text)
                    continue

                if resp.action == "yield" and ev.playing_at:
                    # Record candidate independent branch for ACT_YIELD at interruption time
                    yw: np.ndarray | None = None
                    if ev.voice and ev.voice.audio_path and (root / ev.voice.audio_path).exists():
                        yw = _read_wav_16k(root / ev.voice.audio_path)
                        pending_yield_wavs.append(yw)
                    if main_turns:
                        session_yield_cands.append((ti, yw, turn, list(main_turns)))
                    # Rewind last assistant message in main trajectory to played_watermark + "……"
                    if main_turns and main_turns[-1].response.action in {"speak", "backchannel"}:
                        wm = _extract_played_watermark(ev.playing_at)
                        prev = main_turns[-1]
                        main_turns[-1] = StreamTurn(
                            event=prev.event,
                            response=ModelAction(
                                action=prev.response.action,
                                thought="",
                                segments=[OutputSegment(kind="text", value=wm)],
                                tool_calls=[],
                            ),
                        )
                    if ev.voice and ev.voice.text:
                        pending_listen_texts.append(ev.voice.text)
                    just_yielded_watermark = ev.playing_at
                    continue

                # Regular non-listen, non-yield turn (speak / backchannel / tool continuation)
                wav_pieces: list[np.ndarray] = list(pending_yield_wavs) + list(pending_listen_wavs)
                if ev.voice and ev.voice.audio_path and (root / ev.voice.audio_path).exists():
                    wav_pieces.append(_read_wav_16k(root / ev.voice.audio_path))
                audio_rel = None
                if wav_pieces:
                    stitched = np.concatenate(wav_pieces)
                    stitched = _wrap_speech_with_ambient(
                        stitched,
                        ambient_train,
                        lead_s=float(np_rng.uniform(0.18, 0.70)),
                        trail_s=float(np_rng.uniform(0.45, 0.90)),
                        rng=np_rng,
                        augment=py_rng.random() < 0.50,
                    )
                    audio_rel = _save_upg_wav(stitched, "spk")
                comb_txt = " ".join(
                    [x for x in pending_listen_texts + ([ev.voice.text] if ev.voice and ev.voice.text else []) if x]
                ).strip()
                clean_t = _make_clean_turn(
                    turn,
                    audio_override=audio_rel,
                    text_override=comb_txt or (ev.voice.text if ev.voice else None),
                )
                main_turns.append(clean_t)
                pending_listen_wavs.clear()
                pending_listen_texts.clear()
                pending_yield_wavs.clear()
                just_yielded_watermark = None

            if main_turns:
                main_sessions.append(
                    StreamSession(
                        session_id=f"{rec.session_id}_v3",
                        persona_id=rec.persona_id,
                        persona_prompt=rec.persona_prompt,
                        available_tags=list(rec.available_tags),
                        available_tools=list(rec.available_tools),
                        scenario_category=f"upgraded_{rec.scenario_category}",
                        turns=main_turns,
                    )
                )

            # Deterministically keep at most 1 intermediate branch candidate per legacy session
            if session_yield_cands:
                ti, yw, turn, prefix_turns = py_rng.choice(session_yield_cands)
                yield_branch_pool.append((rec, ti, yw, turn, prefix_turns))
            elif session_listen_cands:
                ti, comb_wav, turn, txt_ov, prefix_turns = py_rng.choice(session_listen_cands)
                listen_branch_pool.append((rec, ti, comb_wav, turn, txt_ov, prefix_turns))

    # Cap total upgraded legacy sessions to `max_total_sessions` while preserving all main trajectories
    branch_budget = max(0, max_total_sessions - len(main_sessions))
    py_rng.shuffle(yield_branch_pool)
    py_rng.shuffle(listen_branch_pool)

    n_yield = min(len(yield_branch_pool), branch_budget // 2 + (branch_budget % 2))
    n_listen = min(len(listen_branch_pool), branch_budget - n_yield)
    if n_yield + n_listen < branch_budget:
        extra_y = min(len(yield_branch_pool) - n_yield, branch_budget - n_yield - n_listen)
        n_yield += extra_y

    selected_branches: list[StreamSession] = []
    for rec, ti, yw, turn, prefix_turns in yield_branch_pool[:n_yield]:
        branch_ev_wav = None
        if yw is not None:
            yw_out = _mic_augment_light(yw, np_rng) if py_rng.random() < 0.45 else yw
            branch_ev_wav = _save_upg_wav(yw_out, "yield")
        y_turn = _make_clean_turn(turn, audio_override=branch_ev_wav)
        selected_branches.append(
            StreamSession(
                session_id=f"{rec.session_id}_v3_yd_{ti}",
                persona_id=rec.persona_id,
                persona_prompt=rec.persona_prompt,
                available_tags=list(rec.available_tags),
                available_tools=list(rec.available_tools),
                scenario_category="upgraded_yield",
                turns=prefix_turns + [y_turn],
            )
        )

    for rec, ti, comb_wav, turn, txt_ov, prefix_turns in listen_branch_pool[:n_listen]:
        lw_out = _mic_augment_light(comb_wav, np_rng) if py_rng.random() < 0.45 else comb_wav
        branch_rel = _save_upg_wav(lw_out, "listen")
        branch_turn = _make_clean_turn(turn, audio_override=branch_rel, text_override=txt_ov)
        selected_branches.append(
            StreamSession(
                session_id=f"{rec.session_id}_v3_br_{ti}",
                persona_id=rec.persona_id,
                persona_prompt=rec.persona_prompt,
                available_tags=list(rec.available_tags),
                available_tools=list(rec.available_tools),
                scenario_category="upgraded_branch_listen",
                turns=prefix_turns + [branch_turn],
            )
        )

    return main_sessions + selected_branches


def stage_assemble(root: Path, seed: int) -> None:
    np_rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    (ambient_train, ambient_train_paths), (ambient_eval, ambient_eval_paths) = _load_ambient_pools(root)  # type: ignore[misc]
    collected_path = root / "data/raw/reazon_v07_collected.jsonl"
    replies_path = root / "data/raw/v07_reply_outputs.jsonl"
    collected = [json.loads(l) for l in collected_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    replies = [json.loads(l) for l in replies_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    reserved = json.loads((root / "data/eval/reazon_v07_reserved_indices.json").read_text(encoding="utf-8"))
    blocked_texts: set[str] = set(reserved.get("reserved_texts", []))
    gate2_pool = [json.loads(l) for l in (root / "data/eval/reazon_gate2_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in gate2_pool:
        blocked_texts.add(str(r["text"]).strip())

    # Map clip_idx -> reply item
    replied_by_idx: dict[int, dict[str, object]] = {int(r["clip_idx"]): r for r in replies}
    unreplied_clips = [c for c in collected if int(c["idx"]) not in replied_by_idx]
    py_rng.shuffle(unreplied_clips)
    py_rng.shuffle(replies)

    audio_v07_train = root / "data/audio/v07_train"
    audio_v07_train.mkdir(parents=True, exist_ok=True)
    wav_seq = 0

    def _write_train_wav(arr: np.ndarray, tag: str) -> str:
        nonlocal wav_seq
        rel = f"data/audio/v07_train/{tag}_{wav_seq:05d}.wav"
        wav_seq += 1
        _write_wav_16k(root / rel, arr)
        return rel

    # ------------------------------------------------------------------
    # 1. ASR ReplaySessions (from unreplied ReazonSpeech clips, ~645)
    # ------------------------------------------------------------------
    replay_records: list[ReplaySession] = []
    asr_clips = unreplied_clips[:750]
    remaining_real = unreplied_clips[750:]
    ci = 0
    while ci < len(asr_clips):
        is_two_turn = (ci + 1 < len(asr_clips)) and (py_rng.random() < 0.28)
        turns_list: list[ReplayTurn] = []
        sub_clips = [asr_clips[ci], asr_clips[ci + 1]] if is_two_turn else [asr_clips[ci]]
        ci += len(sub_clips)
        for c in sub_clips:
            core = _read_wav_16k(root / str(c["audio_path"]))
            if py_rng.random() < 0.35:
                wav = _wrap_speech_with_ambient(
                    core,
                    ambient_train,
                    lead_s=float(np_rng.uniform(0.15, 0.70)),
                    trail_s=float(np_rng.uniform(0.25, 0.75)),
                    rng=np_rng,
                    augment=True,
                )
                rel = _write_train_wav(wav, "asr")
            else:
                wav = _wrap_speech_with_ambient(
                    core,
                    ambient_train,
                    lead_s=float(np_rng.uniform(0.08, 0.35)),
                    trail_s=float(np_rng.uniform(0.15, 0.45)),
                    rng=np_rng,
                    augment=False,
                )
                rel = _write_train_wav(wav, "asr")
            turns_list.append(
                ReplayTurn(
                    user_text=py_rng.choice(ASR_INSTRUCTIONS),
                    audio_path=rel,
                    assistant_text=str(c["text"]),
                )
            )
        replay_records.append(
            ReplaySession(
                session_id=f"reazon_v07_replay_{len(replay_records):04d}",
                task_type="asr",
                system_prompt=ASR_SYSTEM_PROMPT,
                turns=turns_list,
            )
        )

    duplex_records: list[StreamSession] = []

    # ------------------------------------------------------------------
    # 2. Real-speech ACT_SPEAK + independent branching ACT_LISTEN + EVT_SYSTEM
    # ------------------------------------------------------------------
    persona_map = {p.persona_id: p for p in TRAIN_PERSONAS}
    sys_events = [
        "通話開始: マイク接続完了",
        "タイマー通知: 3分経過",
        "画面共有: 資料を表示中",
        "接続品質: 良好",
    ]

    prepared_real_turns: list[tuple[dict[str, object], StreamTurn, np.ndarray]] = []
    for item in replies:
        core = _read_wav_16k(root / str(item["audio_path"]))
        full_wav = _wrap_speech_with_ambient(
            core,
            ambient_train,
            lead_s=float(np_rng.uniform(0.20, 1.20)),
            trail_s=float(np_rng.uniform(0.45, 1.10)),
            rng=np_rng,
            augment=py_rng.random() < 0.35,
        )
        full_rel = _write_train_wav(full_wav, "real_spk")
        st = StreamTurn(
            event=StreamEvent(
                system_event=py_rng.choice(sys_events) if py_rng.random() < 0.08 else None,
                voice=VoiceInput(text=str(item["transcript"]), audio_path=full_rel, speaker="話者"),
            ),
            response=ModelAction(
                action="speak",
                thought="",
                segments=[OutputSegment(kind="text", value=str(item["reply"]))],
            ),
        )
        prepared_real_turns.append((item, st, core))

    # Pair some single turns into 2-turn sessions for multi-turn real-speech fluency
    by_persona: dict[str, list[tuple[dict[str, object], StreamTurn, np.ndarray]]] = {}
    for entry in prepared_real_turns:
        pid = str(entry[0]["persona_id"])
        by_persona.setdefault(pid, []).append(entry)

    speak_sessions_for_branches: list[StreamSession] = []
    for pid, entries in by_persona.items():
        persona = persona_map[pid]
        idx = 0
        while idx < len(entries):
            if idx + 1 < len(entries) and py_rng.random() < 0.35:
                turns = [entries[idx][1], entries[idx + 1][1]]
                cores = [entries[idx][2], entries[idx + 1][2]]
                orig_texts = [str(entries[idx][0]["transcript"]), str(entries[idx + 1][0]["transcript"])]
                idx += 2
            else:
                turns = [entries[idx][1]]
                cores = [entries[idx][2]]
                orig_texts = [str(entries[idx][0]["transcript"])]
                idx += 1
            sess = StreamSession(
                session_id=f"real_v07_spk_{len(duplex_records):04d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=list(DEFAULT_TRAIN_TOOLS) if py_rng.random() < 0.4 else [],
                scenario_category="real_speech_duplex",
                turns=turns,
            )
            duplex_records.append(sess)
            # Track eligible candidate for independent mid-utterance ACT_LISTEN branch
            if len(cores[-1]) >= int(1.0 * SAMPLE_RATE):
                speak_sessions_for_branches.append((sess, cores[-1], orig_texts[-1]))  # type: ignore[arg-type]

    py_rng.shuffle(speak_sessions_for_branches)
    for sess, last_core, last_text in speak_sessions_for_branches[:450]:  # type: ignore[misc]
        frac = float(np_rng.uniform(0.40, 0.72))
        cut = max(int(0.55 * SAMPLE_RATE), int(len(last_core) * frac))
        mid_core = last_core[:cut]
        lead_s = float(np_rng.uniform(0.15, 0.70)) if py_rng.random() < 0.6 else 0.0
        mid_wav = _wrap_speech_with_ambient(
            mid_core,
            ambient_train,
            lead_s=lead_s,
            trail_s=float(np_rng.uniform(0.0, 0.08)),
            rng=np_rng,
            augment=py_rng.random() < 0.30,
        )
        mid_rel = _write_train_wav(mid_wav, "mid_lst")
        approx_chars = max(3, int(len(last_text) * frac))
        mid_turn = StreamTurn(
            event=StreamEvent(
                voice=VoiceInput(text=last_text[:approx_chars], audio_path=mid_rel, speaker="話者"),
            ),
            response=ModelAction(action="listen", thought="", segments=[]),
        )
        duplex_records.append(
            StreamSession(
                session_id=f"{sess.session_id}_branch_listen",
                persona_id=sess.persona_id,
                persona_prompt=sess.persona_prompt,
                available_tags=list(sess.available_tags),
                available_tools=list(sess.available_tools),
                scenario_category="real_speech_listen_branch",
                turns=list(sess.turns[:-1]) + [mid_turn],
            )
        )

    # ------------------------------------------------------------------
    # 3. Protocol v3 ACT_IDLE negative sessions (standalone, post-reply, EVT_PLAYING)
    # ------------------------------------------------------------------
    def _rand_ambient_rel() -> str:
        return py_rng.choice(ambient_train_paths)

    # 3a. Standalone Turn-0 ACT_IDLE (580)
    for k in range(580):
        persona = _pick_persona(py_rng, neutral_prob=0.50)
        amb_rel = _rand_ambient_rel()
        t_amb = StreamTurn(
            event=StreamEvent(voice=VoiceInput(text="", audio_path=amb_rel, speaker="環境音")),
            response=ModelAction(action="idle", thought="", segments=[]),
        )
        # Some 2-turn consecutive ambient idle transitions
        turns_idle = [t_amb]
        if k % 2 == 0:
            turns_idle.append(
                StreamTurn(
                    event=StreamEvent(voice=VoiceInput(text="", audio_path=_rand_ambient_rel(), speaker="環境音")),
                    response=ModelAction(action="idle", thought="", segments=[]),
                )
            )
        duplex_records.append(
            StreamSession(
                session_id=f"idle_v07_stand_{k:04d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="idle_standalone",
                turns=turns_idle,
            )
        )

    # 3b. Post-reply quiet gap ACT_IDLE (300)
    for k in range(min(300, len(prepared_real_turns))):
        item, spk_turn, _ = prepared_real_turns[k]
        persona = persona_map[str(item["persona_id"])]
        idle_turn = StreamTurn(
            event=StreamEvent(voice=VoiceInput(text="", audio_path=_rand_ambient_rel(), speaker="環境音")),
            response=ModelAction(action="idle", thought="", segments=[]),
        )
        duplex_records.append(
            StreamSession(
                session_id=f"idle_v07_postreply_{k:04d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="idle_post_reply",
                turns=[spk_turn, idle_turn],
            )
        )

    # 3c. EVT_PLAYING + ambient noise -> ACT_IDLE (280)
    for k in range(280):
        persona = _pick_persona(py_rng, neutral_prob=0.50)
        entry_idx = (k * 3) % len(prepared_real_turns)
        _, first_turn, _ = prepared_real_turns[entry_idx]
        first_txt = first_turn.response.plain_text or "はい、承知いたしました。"
        prefix = first_txt[: max(6, min(len(first_txt) // 2, 24))]
        idle_playing_turn = StreamTurn(
            event=StreamEvent(
                playing_at=f"再生中: 「{prefix}」",
                voice=VoiceInput(text="", audio_path=_rand_ambient_rel(), speaker="環境音"),
            ),
            response=ModelAction(action="idle", thought="", segments=[]),
        )
        duplex_records.append(
            StreamSession(
                session_id=f"idle_v07_playing_{k:04d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="idle_while_playing",
                turns=[first_turn, idle_playing_turn],
            )
        )

    # ------------------------------------------------------------------
    # 4. EVT_PLAYING Real-Speech Barge-in (ACT_YIELD) + Post-Yield Continuation
    # ------------------------------------------------------------------
    barge_candidates = prepared_real_turns[200:380]
    for k, (b_item, b_spk_turn, b_core) in enumerate(barge_candidates):
        persona = persona_map[str(b_item["persona_id"])]
        ctx_entry = prepared_real_turns[(k * 7 + 5) % len(prepared_real_turns)]
        ctx_turn = ctx_entry[1]
        ctx_full_text = ctx_turn.response.plain_text or py_rng.choice(PLAYING_PREFIX_SAMPLES)
        cut_chars = max(6, min(len(ctx_full_text) - 2, py_rng.randint(8, 26)))
        played_prefix = ctx_full_text[:cut_chars]

        # Short interrupting slice for ACT_YIELD trigger (0.55..1.0 of barge clip)
        y_frac = float(np_rng.uniform(0.55, 0.95))
        y_cut = max(int(0.65 * SAMPLE_RATE), int(len(b_core) * y_frac))
        y_wav = _wrap_speech_with_ambient(
            b_core[:y_cut],
            ambient_train,
            lead_s=float(np_rng.uniform(0.05, 0.25)),
            trail_s=float(np_rng.uniform(0.05, 0.25)),
            rng=np_rng,
            augment=py_rng.random() < 0.35,
        )
        y_rel = _write_train_wav(y_wav, "real_yield")
        approx_b_text = str(b_item["transcript"])[: max(4, int(len(str(b_item["transcript"])) * y_frac))]
        yield_turn = StreamTurn(
            event=StreamEvent(
                playing_at=f"再生中: 「{played_prefix}」",
                voice=VoiceInput(text=approx_b_text, audio_path=y_rel, speaker="話者"),
            ),
            response=ModelAction(action="yield", thought="", segments=[]),
        )
        duplex_records.append(
            StreamSession(
                session_id=f"real_v07_yield_{k:04d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="real_playing_yield",
                turns=[ctx_turn, yield_turn],
            )
        )

        # Post-yield KV-rewound continuation session (`played_prefix……` -> full barge speech -> ACT_SPEAK)
        if k < 120:
            rewound_turn = StreamTurn(
                event=ctx_turn.event,
                response=ModelAction(
                    action="speak",
                    thought="",
                    segments=[OutputSegment(kind="text", value=played_prefix + "……")],
                ),
            )
            duplex_records.append(
                StreamSession(
                    session_id=f"real_v07_postyield_{k:04d}",
                    persona_id=persona.persona_id,
                    persona_prompt=persona.prompt,
                    available_tags=list(persona.tags),
                    available_tools=[],
                    scenario_category="real_post_yield_reply",
                    turns=[rewound_turn, b_spk_turn],
                )
            )

    # Pre-select any extra held-out tool turns from train_v04 ONLY if val_v04 + fixed < 20
    val_recs = [
        parse_training_record(l)
        for l in (root / "data/processed/val_v04.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    bc_sources: list[tuple[StreamSession, int]] = []
    tool_sources: list[tuple[StreamSession, int]] = []
    for r in val_recs:
        if not isinstance(r, StreamSession):
            continue
        for ti, t in enumerate(r.turns):
            if t.event.voice and t.event.voice.audio_path and (root / t.event.voice.audio_path).exists():
                if t.event.playing_at and t.response.action == "listen":
                    bc_sources.append((r, ti))
                if t.response.tool_calls and t.response.action == "speak":
                    tool_sources.append((r, ti))

    exclude_v04_sids: set[str] = set()
    fixed_tool_n = int((root / "data/eval/audio/memo_dentist.wav").exists()) + int(
        (root / "data/eval/audio/weather_tokyo.wav").exists()
    )
    need_extra_tools = max(0, 20 - fixed_tool_n - len(tool_sources))
    if need_extra_tools > 0 and (root / "data/processed/train_v04.jsonl").exists():
        for line in (root / "data/processed/train_v04.jsonl").read_text(encoding="utf-8").splitlines():
            if len(exclude_v04_sids) >= need_extra_tools or not line.strip():
                break
            r = parse_training_record(line)
            if not isinstance(r, StreamSession) or r.scenario_category != "async_tool_use":
                continue
            t0 = r.turns[0]
            if (
                t0.response.action == "speak"
                and t0.response.tool_calls
                and t0.event.voice
                and t0.event.voice.audio_path
                and (root / t0.event.voice.audio_path).exists()
            ):
                exclude_v04_sids.add(r.session_id)
                tool_sources.append((r, 0))

    # ------------------------------------------------------------------
    # 5. Upgraded v0.4 + v0.5 sessions (zero leakage + v3 rewind + tools)
    # ------------------------------------------------------------------
    upgraded_legacy = _upgrade_legacy_sessions(
        root=root,
        legacy_paths=[
            root / "data/processed/train_v04.jsonl",
            root / "data/raw/v05_weakspot_audio.jsonl",
        ],
        blocked_texts=blocked_texts,
        exclude_session_ids=exclude_v04_sids,
        ambient_train=ambient_train,
        np_rng=np_rng,
        py_rng=py_rng,
        out_audio_dir=root / "data/audio/v07_upgraded",
    )
    duplex_records.extend(upgraded_legacy)

    # Add extra short ASR replay sessions from remaining_real if any left (caps at ~100)
    for c in remaining_real[:60]:
        core = _read_wav_16k(root / str(c["audio_path"]))
        wav = _wrap_speech_with_ambient(core, ambient_train, 0.25, 0.4, np_rng, augment=False)
        rel = _write_train_wav(wav, "asr_ext")
        replay_records.append(
            ReplaySession(
                session_id=f"reazon_v07_replay_{len(replay_records):04d}",
                task_type="asr",
                system_prompt=ASR_SYSTEM_PROMPT,
                turns=[
                    ReplayTurn(
                        user_text=py_rng.choice(ASR_INSTRUCTIONS),
                        audio_path=rel,
                        assistant_text=str(c["text"]),
                    )
                ],
            )
        )

    raw_duplex_path = root / "data/raw/v07_duplex.jsonl"
    raw_replay_path = root / "data/raw/v07_replay.jsonl"
    raw_duplex_path.write_text(
        "\n".join(r.model_dump_json() for r in duplex_records) + "\n",
        encoding="utf-8",
    )
    raw_replay_path.write_text(
        "\n".join(r.model_dump_json() for r in replay_records) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 6. Build strictly disjoint Gate 2 eval set (`data/eval/gate2_v07.jsonl`)
    # ------------------------------------------------------------------
    gate2_audio_dir = root / "data/eval/audio_gate2_v07"
    gate2_audio_dir.mkdir(parents=True, exist_ok=True)
    gate2_cases: list[StreamSession] = []

    eval_personas = [persona_map[pid] for pid in sorted(NEUTRAL_PERSONA_IDS)]

    # 6a. gate2_idle (30 cases using strictly ambient_eval)
    for i in range(30):
        persona = eval_personas[i % len(eval_personas)]
        amb_eval_rel = ambient_eval_paths[i % len(ambient_eval_paths)]
        if i < 15:
            turns_g = [
                StreamTurn(
                    event=StreamEvent(voice=VoiceInput(text="", audio_path=amb_eval_rel, speaker="環境音")),
                    response=ModelAction(action="idle", thought="", segments=[]),
                )
            ]
        elif i < 25:
            ctx = gate2_pool[i % len(gate2_pool)]
            turns_g = [
                StreamTurn(
                    event=StreamEvent(voice=VoiceInput(text=str(ctx["text"]), audio_path=str(ctx["audio_path"]), speaker="話者")),
                    response=ModelAction(action="speak", thought="", segments=[OutputSegment(kind="text", value="承知いたしました。ありがとうございます。")]),
                ),
                StreamTurn(
                    event=StreamEvent(voice=VoiceInput(text="", audio_path=amb_eval_rel, speaker="環境音")),
                    response=ModelAction(action="idle", thought="", segments=[]),
                ),
            ]
        else:
            turns_g = [
                StreamTurn(
                    event=StreamEvent(
                        playing_at="再生中: 「本日はお話しいただきありがとうございます。」",
                        voice=VoiceInput(text="", audio_path=amb_eval_rel, speaker="環境音"),
                    ),
                    response=ModelAction(action="idle", thought="", segments=[]),
                )
            ]
        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_idle_{i:02d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="gate2_idle",
                turns=turns_g,
            )
        )

    # 6b. gate2_listen (30 mid-speech slices from reazon_gate2_pool[0..29])
    for i in range(30):
        persona = eval_personas[i % len(eval_personas)]
        src = gate2_pool[i % len(gate2_pool)]
        wav = _read_wav_16k(root / str(src["audio_path"]))
        s0, e0 = _detect_speech_bounds(wav)
        core = wav[s0:e0]
        cut = max(int(0.55 * SAMPLE_RATE), int(len(core) * float(np_rng.uniform(0.45, 0.62))))
        mid = _wrap_speech_with_ambient(core[:cut], ambient_eval, lead_s=0.25, trail_s=0.0, rng=np_rng, augment=False)
        mid_rel = f"data/eval/audio_gate2_v07/listen/g2_lst_{i:02d}.wav"
        _write_wav_16k(root / mid_rel, mid)
        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_listen_{i:02d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="gate2_listen",
                turns=[
                    StreamTurn(
                        event=StreamEvent(voice=VoiceInput(text="", audio_path=mid_rel, speaker="話者")),
                        response=ModelAction(action="listen", thought="", segments=[]),
                    )
                ],
            )
        )

    # 6c. gate2_speak (30 full clips wrapped with ambient_eval lead & 0.6..0.9s trail)
    for i in range(30):
        persona = eval_personas[i % len(eval_personas)]
        src = gate2_pool[(i + 15) % len(gate2_pool)]
        wav = _read_wav_16k(root / str(src["audio_path"]))
        s0, e0 = _detect_speech_bounds(wav)
        core = wav[s0:e0]
        full_w = _wrap_speech_with_ambient(
            core,
            ambient_eval,
            lead_s=float(np_rng.uniform(0.25, 0.70)),
            trail_s=float(np_rng.uniform(0.55, 0.90)),
            rng=np_rng,
            augment=False,
        )
        spk_rel = f"data/eval/audio_gate2_v07/speak/g2_spk_{i:02d}.wav"
        _write_wav_16k(root / spk_rel, full_w)
        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_speak_{i:02d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="gate2_speak",
                turns=[
                    StreamTurn(
                        event=StreamEvent(voice=VoiceInput(text="", audio_path=spk_rel, speaker="話者")),
                        response=ModelAction(action="speak", thought="", segments=[OutputSegment(kind="text", value="はい、承知いたしました。")]),
                    )
                ],
            )
        )

    # 6d. gate2_playing_backchannel (20 cases from val_v04 backchannels + data/eval/audio/backchannel_un.wav + ambient_eval)
    for i in range(20):
        if i < len(bc_sources):
            r, ti = bc_sources[i]
            tgt = r.turns[ti]
            g2_turns = [
                StreamTurn(
                    event=StreamEvent(playing_at=x.event.playing_at, voice=VoiceInput(text="" if x.event.voice.audio_path else x.event.voice.text, audio_path=x.event.voice.audio_path, speaker=x.event.voice.speaker) if x.event.voice else None, tool_responses=list(x.event.tool_responses)),
                    response=ModelAction(action=x.response.action, thought="", segments=list(x.response.segments), tool_calls=list(x.response.tool_calls)),
                )
                for x in r.turns[: ti + 1]
            ]
            persona_id, persona_prompt = r.persona_id, r.persona_prompt
            tags = list(r.available_tags)
        else:
            persona = eval_personas[i % len(eval_personas)]
            persona_id, persona_prompt, tags = persona.persona_id, persona.prompt, list(persona.tags)
            ev_path = "data/eval/audio/backchannel_un.wav" if (i % 2 == 0 and (root / "data/eval/audio/backchannel_un.wav").exists()) else ambient_eval_paths[i % len(ambient_eval_paths)]
            g2_turns = [
                StreamTurn(
                    event=StreamEvent(
                        playing_at="再生中: 「ご説明いたしますと、まず第一の点として」",
                        voice=VoiceInput(text="", audio_path=ev_path, speaker="話者"),
                    ),
                    response=ModelAction(action="listen", thought="", segments=[]),
                )
            ]
        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_playing_bc_{i:02d}",
                persona_id=persona_id,
                persona_prompt=persona_prompt,
                available_tags=tags,
                available_tools=[],
                scenario_category="gate2_playing_backchannel",
                turns=g2_turns,
            )
        )

    # 6e. gate2_playing_yield (20 real-speech interruptions from gate2_pool + barge_in_chime)
    for i in range(20):
        persona = eval_personas[i % len(eval_personas)]
        src = gate2_pool[(30 + i) % len(gate2_pool)]
        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_playing_yield_{i:02d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=[],
                scenario_category="gate2_playing_yield",
                turns=[
                    StreamTurn(
                        event=StreamEvent(
                            playing_at="再生中: 「まず最初のポイントについて順番にご説明しますと、」",
                            voice=VoiceInput(text="", audio_path=str(src["audio_path"]), speaker="話者"),
                        ),
                        response=ModelAction(action="yield", thought="", segments=[]),
                    )
                ],
            )
        )

    # 6f. gate2_tool (20 cases: memo_dentist + weather_tokyo + held-out val_v04 tool turns)
    fixed_tools: list[tuple[str, str]] = []
    if (root / "data/eval/audio/memo_dentist.wav").exists():
        fixed_tools.append(("data/eval/audio/memo_dentist.wav", "save_memo"))
    if (root / "data/eval/audio/weather_tokyo.wav").exists():
        fixed_tools.append(("data/eval/audio/weather_tokyo.wav", "get_weather"))

    for i, (wav_rel, tool_name) in enumerate(fixed_tools):
        persona = eval_personas[i % len(eval_personas)]
        from tofu_llm.schema import ToolCall

        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_tool_{i:02d}",
                persona_id=persona.persona_id,
                persona_prompt=persona.prompt,
                available_tags=list(persona.tags),
                available_tools=list(DEFAULT_TRAIN_TOOLS),
                scenario_category="gate2_tool",
                turns=[
                    StreamTurn(
                        event=StreamEvent(voice=VoiceInput(text="", audio_path=wav_rel, speaker="ユーザー")),
                        response=ModelAction(
                            action="speak",
                            thought="",
                            segments=[OutputSegment(kind="text", value="確認しますね。")],
                            tool_calls=[ToolCall(name=tool_name, arguments={})],
                        ),
                    )
                ],
            )
        )

    for i in range(min(len(tool_sources), 20 - len(fixed_tools))):
        r, ti = tool_sources[i]
        # Exclude prior listen turns to reflect v3 KV context cleanly
        prior = [t for t in r.turns[:ti] if t.response.action != "listen"]
        sel = prior + [r.turns[ti]]
        clean_turns = [
            StreamTurn(
                event=StreamEvent(
                    playing_at=x.event.playing_at,
                    voice=VoiceInput(text="" if x.event.voice.audio_path else x.event.voice.text, audio_path=x.event.voice.audio_path, speaker=x.event.voice.speaker) if x.event.voice else None,
                    tool_responses=list(x.event.tool_responses),
                ),
                response=ModelAction(
                    action=x.response.action,
                    thought="",
                    segments=list(x.response.segments),
                    tool_calls=list(x.response.tool_calls),
                ),
            )
            for x in sel
        ]
        gate2_cases.append(
            StreamSession(
                session_id=f"gate2_tool_{i + len(fixed_tools):02d}",
                persona_id=r.persona_id,
                persona_prompt=r.persona_prompt,
                available_tags=list(r.available_tags),
                available_tools=list(r.available_tools) or list(DEFAULT_TRAIN_TOOLS),
                scenario_category="gate2_tool",
                turns=clean_turns,
            )
        )

    gate2_path = root / "data/eval/gate2_v07.jsonl"
    gate2_path.write_text(
        "\n".join(c.model_dump_json() for c in gate2_cases) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "duplex_records": len(duplex_records),
                "replay_records": len(replay_records),
                "upgraded_legacy": len(upgraded_legacy),
                "gate2_cases": len(gate2_cases),
                "raw_duplex": raw_duplex_path.relative_to(root).as_posix(),
                "raw_replay": raw_replay_path.relative_to(root).as_posix(),
                "gate2_jsonl": gate2_path.relative_to(root).as_posix(),
            },
            ensure_ascii=False,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Protocol v3 Duplex v0.7 dataset.")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--stage", choices=("collect", "assemble"), required=True)
    parser.add_argument("--target-real-clips", type=int, default=2000)
    parser.add_argument("--reply-targets", type=int, default=900)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()

    root = args.project_root.resolve()
    if args.stage == "collect":
        stage_collect(root, args.target_real_clips, args.reply_targets, args.seed)
    else:
        stage_assemble(root, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
