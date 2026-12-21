"""Closed-loop v0.9.2 replay of real mic / long-story audio with real Tofu TTS mixed to MP3."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.proactive import (
    CONTINUATION_GEN_INSTRUCTION,
    CONTINUATION_SYSTEM,
    INITIATIVE_GEN_INSTRUCTION,
    INITIATIVE_SYSTEM,
    ProactiveConfig,
    ProactiveController,
    build_continuation_judge_prompt,
    build_initiative_judge_prompt,
)
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import (
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    CONTROL_NAMES,
    STEP_FRAMES,
)
from tofu_duplex.server import (
    DEFAULT_BACKCHANNEL_PHRASES,
    DEFAULT_TALK_PROMPT,
    SERVING_SESSION_DEFAULTS,
    GuardConfig,
    ListeningGuard,
    STEP_SAMPLES,
    speakable_text,
    synthesize_speech,
)
from tofu_duplex.session import DuplexSession, SessionConfig
from tofu_duplex.tags import prepare_speech

OUT_SR = 24000


def _decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw}")
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr.astype(np.float32, copy=False), sr


def _resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    dst_len = max(1, int(round(x.size * (dst_sr / src_sr))))
    spec = np.fft.rfft(x.astype(np.float64))
    out_spec = np.zeros(dst_len // 2 + 1, dtype=np.complex128)
    n_copy = min(spec.size, out_spec.size)
    out_spec[:n_copy] = spec[:n_copy]
    y = np.fft.irfft(out_spec, n=dst_len) * (dst_len / x.size)
    return y.astype(np.float32)


def _fade_out(pcm: np.ndarray, fade_samples: int) -> np.ndarray:
    out = pcm.copy()
    n = min(fade_samples, out.size)
    if n > 0:
        out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return out


def _test_health(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=2.0) as res:
            return res.status == 200
    except Exception:
        return False


def _start_speech_server(exe: Path, voice: Path, port: int, model: str = "irodori-tts-v5-mf:q8_0", steps: int = 4) -> tuple[subprocess.Popen[bytes] | None, str]:
    url = f"http://127.0.0.1:{port}"
    if _test_health("http://127.0.0.1:8081"):
        print("Using existing TTS server at http://127.0.0.1:8081", flush=True)
        return None, "http://127.0.0.1:8081"
    if _test_health(url):
        print(f"Using existing TTS server at {url}", flush=True)
        return None, url
    env = os.environ.copy()
    env["GGML_VK_DISABLE_COOPMAT2"] = "1"
    cmd = [
        str(exe),
        "serve",
        model,
        "--device",
        "gpu",
        "--port",
        str(port),
        "--add-voice",
        f"tofu={voice}",
        "--voice",
        "tofu",
        "--steps",
        str(steps),
    ]
    print(f"Starting speech.exe ({model}, steps={steps}) on port {port}...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"speech.exe exited early with code {proc.returncode}")
        if _test_health(url):
            print(f"TTS server ready at {url}", flush=True)
            return proc, url
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("Timed out waiting for speech.exe")


def _stop_tree(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _tts_pcm(tts_url: str, text: str, speed: float = 1.0, steps: int | None = None) -> tuple[np.ndarray, float, float]:
    clean, instructions = prepare_speech(text, keep_voice_tags=True, apply_readings=True)
    if not clean:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0
    t0 = time.perf_counter()
    try:
        wav_bytes = synthesize_speech(tts_url, clean, speed, timeout=60.0, steps=steps, instructions=instructions)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        arr, sr = _decode_wav_bytes(wav_bytes)
        arr24 = _resample(arr, sr, OUT_SR)
        return arr24, arr24.size / OUT_SR, round(dt_ms, 1)
    except Exception as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[warn] TTS failed for {clean!r}: {exc}", flush=True)
        return np.zeros(0, dtype=np.float32), max(0.6, len(clean) * 0.14), round(dt_ms, 1)


def _mix_to_mp3(
    user_pcm_16k: np.ndarray,
    ai_segments: list[dict[str, Any]],
    out_mp3: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> float:
    user24 = _resample(user_pcm_16k, 16000, OUT_SR)
    # Normalize user mic gently so speech is clear and balanced with TTS
    voiced = user24[np.abs(user24) > 0.01]
    if voiced.size > 1000:
        rms = float(np.sqrt(np.mean(voiced.astype(np.float64) ** 2)))
        target_rms = 0.11  # ~ -19 dBFS
        gain = min(4.0, max(0.5, target_rms / max(rms, 1e-5)))
        user24 = np.clip(user24 * gain, -0.95, 0.95)

    total_samples = user24.size
    for seg in ai_segments:
        pcm = seg["pcm"]
        if pcm.size == 0:
            continue
        start = int(round(seg["start_s"] * OUT_SR))
        end = start + pcm.size
        total_samples = max(total_samples, end + OUT_SR)

    left = np.zeros(total_samples, dtype=np.float32)
    right = np.zeros(total_samples, dtype=np.float32)

    # User: slight left pan (clear in both ears)
    left[: user24.size] += user24 * 0.85
    right[: user24.size] += user24 * 0.60

    # AI (Tofu): slight right pan
    for seg in ai_segments:
        pcm = seg["pcm"]
        if pcm.size == 0:
            continue
        gain = float(seg.get("gain", 1.0))
        start = max(0, int(round(seg["start_s"] * OUT_SR)))
        end = min(total_samples, start + pcm.size)
        if end <= start:
            continue
        chunk = pcm[: end - start] * gain
        left[start:end] += chunk * 0.60
        right[start:end] += chunk * 0.85

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 0.95:
        stereo *= 0.95 / peak

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    try:
        pcm_i16 = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(str(tmp_wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(OUT_SR)
            w.writeframes(pcm_i16.tobytes())
        subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(tmp_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
            check=True,
        )
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()
    return total_samples / OUT_SR


def run_closed_loop_replay(
    name: str,
    user_pcm_16k: np.ndarray,
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    tts_url: str,
    out_dir: Path,
    *,
    system_text: str = DEFAULT_TALK_PROMPT,
    trailing_silence_s: float = 3.0,
) -> dict[str, Any]:
    print(f"\n=== Running closed-loop v0.9.2 replay: {name} ({user_pcm_16k.size / 16000:.1f}s) ===", flush=True)
    if trailing_silence_s > 0:
        user_pcm_16k = np.concatenate([user_pcm_16k, np.zeros(int(trailing_silence_s * 16000), dtype=np.float32)])

    session_cfg = replace(SessionConfig(**probe.session_config_overrides()), **SERVING_SESSION_DEFAULTS)
    guard_cfg = GuardConfig(playing_silence_guard=True, in_gen_silence_skip=True, hold_speak_on_voice=True)
    proactive_cfg = ProactiveConfig(max_consecutive_initiatives=1)

    session = DuplexSession(engine, system_text=system_text, history=[], cfg=session_cfg, seed=20261221, probe=probe)
    session.start(playing=False)
    guard = ListeningGuard(guard_cfg)
    proactive = ProactiveController(proactive_cfg)

    n_ticks = user_pcm_16k.size // STEP_SAMPLES
    recent_bcs: deque[str] = deque(maxlen=4)
    bc_idx = 0
    events: list[dict[str, Any]] = []
    ai_segments: list[dict[str, Any]] = []

    active_play: dict[str, Any] | None = None
    active_bc_seg: dict[str, Any] | None = None

    def _cancel_active_bc(at_s: float) -> None:
        nonlocal active_bc_seg
        if active_bc_seg is None:
            return
        start_s = active_bc_seg["start_s"]
        pcm = active_bc_seg["pcm"]
        if at_s <= start_s:
            active_bc_seg["pcm"] = np.zeros(0, dtype=np.float32)
        else:
            keep = int(round((at_s - start_s) * OUT_SR))
            if keep < pcm.size:
                active_bc_seg["pcm"] = _fade_out(pcm[:keep], int(0.02 * OUT_SR))
        active_bc_seg = None

    for tick in range(n_ticks):
        t_now = (tick + 1) * 0.24
        chunk = user_pcm_16k[tick * STEP_SAMPLES : (tick + 1) * STEP_SAMPLES]

        # 1. Check natural playback completion
        if active_play is not None and t_now >= active_play["end_s"]:
            carried = session.transition_playing_to_listening(
                spoken_prefix=active_play["text"], triggered_by_yield=False
            )
            if session.speech_seen_in_span:
                guard.pause()
            elif carried:
                guard.pause(keep_heard=False)
            else:
                guard.reset()
            proactive.on_playback_stopped(
                triggered_by_yield=False,
                interrupted=False,
                has_history=bool(session.recent_dialogue_turns(1)),
            )
            recent_bcs.clear()
            events.append({"t_s": round(t_now, 2), "type": "playback.done", "text": active_play["text"]})
            active_play = None

        # 2. Guard + Probe tick
        force, guard_name = guard.decide(
            chunk,
            playing=bool(session.playing),
            speech_seen=session.speech_seen_in_span,
            listening_seconds=session.listening_pcm().size / 16000.0,
        )
        res = session.step_audio(
            chunk,
            force_decision=force,
            auto=True,
            veto_listen_if_unheard=guard.silent_before_speech,
            veto_speak=guard_cfg.hold_speak_on_voice and not guard.last_silent,
        )
        if res is None:
            continue
        if res.dropped_idle:
            guard.dropped_span(kept_ticks=session.cfg.idle_lookback_frames // STEP_FRAMES)

        # 3. PLAYING barge-in yield
        if session.playing and res.decision == ACT_YIELD and active_play is not None:
            dur = max(1e-3, active_play["end_s"] - active_play["start_s"])
            ratio = min(1.0, max(0.0, (t_now - active_play["start_s"]) / dur))
            spoken_prefix = active_play["text"][: int(round(len(active_play["text"]) * ratio))]
            seg = active_play["seg"]
            if t_now <= active_play["start_s"]:
                seg["pcm"] = np.zeros(0, dtype=np.float32)
            else:
                keep = int(round((t_now - active_play["start_s"]) * OUT_SR))
                if keep < seg["pcm"].size:
                    seg["pcm"] = _fade_out(seg["pcm"][:keep], int(0.02 * OUT_SR))
            carried = session.transition_playing_to_listening(
                spoken_prefix=spoken_prefix, triggered_by_yield=True
            )
            if session.speech_seen_in_span:
                guard.pause()
            elif carried:
                guard.pause(keep_heard=False)
            else:
                guard.reset()
            proactive.on_playback_stopped(
                triggered_by_yield=True,
                interrupted=True,
                has_history=bool(session.recent_dialogue_turns(1)),
            )
            recent_bcs.clear()
            ev = {
                "t_s": round(t_now, 2),
                "type": "yield",
                "spoken_prefix": spoken_prefix,
                "full_text": active_play["text"],
                "carried_tokens": carried,
            }
            events.append(ev)
            print(f"  [{t_now:6.2f}s] YIELD spoken=「{spoken_prefix}」", flush=True)
            active_play = None
            continue

        if session.playing:
            continue

        # 4. LISTENING dynamic backchannel (100% AI-generated, NO pre-canned static fallback)
        if (
            res.decision == ACT_LISTEN
            and res.backchannel
            and not res.speak_held
            and not res.muted
            and not res.dropped_idle
        ):
            bc_res = session.generate_live_backchannel(
                recent_phrases=tuple(recent_bcs), max_tokens=24, temperature=0.0
            )
            if bc_res.text:
                phrase = bc_res.text
                recent_bcs.append(phrase)
                bc_pcm, bc_dur, bc_tts_ms = _tts_pcm(tts_url, phrase, speed=1.15)
                bc_start = t_now + (bc_res.latency_ms + bc_tts_ms) / 1000.0
                seg = {"kind": "backchannel", "text": phrase, "start_s": bc_start, "pcm": bc_pcm, "gain": 0.78}
                ai_segments.append(seg)
                active_bc_seg = seg
                ev = {
                    "t_s": round(t_now, 2),
                    "type": "backchannel",
                    "text": phrase,
                    "raw_text": bc_res.raw_text,
                    "dynamic": True,
                    "prob": round(float(res.backchannel_prob), 4),
                    "latency_ms": bc_res.latency_ms,
                    "tts_ms": bc_tts_ms,
                    "tts_dur_s": round(bc_dur, 2),
                }
                events.append(ev)
                print(f"  [{t_now:6.2f}s] NOD(AI) 「{phrase}」 (p={ev['prob']}, llm={bc_res.latency_ms:.0f}ms, tts={bc_tts_ms:.0f}ms)", flush=True)
            else:
                events.append(
                    {
                        "t_s": round(t_now, 2),
                        "type": "backchannel.skipped",
                        "raw_text": bc_res.raw_text,
                        "prob": round(float(res.backchannel_prob), 4),
                        "latency_ms": bc_res.latency_ms,
                    }
                )
                print(f"  [{t_now:6.2f}s] NOD(SKIPPED) raw=「{bc_res.raw_text}」 ({bc_res.latency_ms:.0f}ms)", flush=True)

        # 5. LISTENING ACT_SPEAK -> Main AI reply
        if res.decision == ACT_SPEAK:
            _cancel_active_bc(t_now)
            proactive.on_reply_started(proactive_kind=None)
            recent_bcs.clear()
            t0 = time.perf_counter()
            gen_res = session.generate_reply()
            gen_ms = (time.perf_counter() - t0) * 1000.0
            ai_text = gen_res.text.strip()
            tts_pcm, tts_dur, tts_ms = _tts_pcm(tts_url, ai_text)
            play_start = t_now + min((gen_ms + tts_ms) / 1000.0, 1.2)
            play_end = play_start + max(0.4, tts_dur)
            seg = {"kind": "reply", "text": ai_text, "start_s": play_start, "pcm": tts_pcm, "gain": 1.0}
            ai_segments.append(seg)
            session.enter_playing(
                user_turn_text=None,
                user_audio_n_tokens=res.audio_tokens_in_turn,
                ai_text=ai_text,
            )
            guard.reset()
            active_play = {"start_s": play_start, "end_s": play_end, "text": ai_text, "seg": seg}
            ev = {
                "t_s": round(t_now, 2),
                "type": "reply",
                "text": ai_text,
                "gen_ms": round(gen_ms, 1),
                "tts_ms": tts_ms,
                "tts_dur_s": round(tts_dur, 2),
                "guard": guard_name,
                "fallback_speak": res.fallback_speak,
            }
            events.append(ev)
            print(f"  [{t_now:6.2f}s] AI 「{ai_text}」 (llm={gen_ms:.0f}ms, tts={tts_ms:.0f}ms, dur={tts_dur:.2f}s)", flush=True)
            continue

        # 6. Proactive continuation / initiative
        trigger = proactive.observe_tick(
            playing=False,
            decision=res.decision,
            speech_seen=session.speech_seen_in_span,
            has_history=bool(session.recent_dialogue_turns(1)),
        )
        if trigger is not None:
            turns = session.recent_dialogue_turns(proactive_cfg.max_history_turns)
            if trigger == "continuation":
                j_sys = CONTINUATION_SYSTEM
                j_prompt = build_continuation_judge_prompt(turns)
                thr = proactive_cfg.continuation_threshold
                gen_inst = CONTINUATION_GEN_INSTRUCTION
            else:
                j_sys = INITIATIVE_SYSTEM
                j_prompt = build_initiative_judge_prompt(turns)
                thr = proactive_cfg.initiative_threshold
                gen_inst = INITIATIVE_GEN_INSTRUCTION
            prob = session.score_binary_judge(j_sys, j_prompt) if j_prompt else 0.0
            accepted = prob >= thr
            events.append(
                {
                    "t_s": round(t_now, 2),
                    "type": "proactive.judge",
                    "kind": trigger,
                    "prob": round(prob, 4),
                    "threshold": thr,
                    "accepted": accepted,
                }
            )
            print(f"  [{t_now:6.2f}s] PROACTIVE.JUDGE({trigger}) p={prob:.4f} accepted={accepted}", flush=True)
            if accepted:
                proactive.on_proactive_fired(trigger)
                proactive.on_reply_started(proactive_kind=trigger)
                recent_bcs.clear()
                t0 = time.perf_counter()
                gen_res = session.generate_proactive_reply(gen_inst)
                gen_ms = (time.perf_counter() - t0) * 1000.0
                ai_text = gen_res.text.strip()
                if not ai_text or ai_text.startswith("[skip]"):
                    session.reopen_listening()
                else:
                    tts_pcm, tts_dur, tts_ms = _tts_pcm(tts_url, ai_text)
                    play_start = t_now + min((gen_ms + tts_ms) / 1000.0, 1.2)
                    play_end = play_start + max(0.4, tts_dur)
                    seg = {"kind": f"proactive.{trigger}", "text": ai_text, "start_s": play_start, "pcm": tts_pcm, "gain": 1.0}
                    ai_segments.append(seg)
                    session.enter_playing(
                        user_turn_text="（続き）" if trigger == "continuation" else "（沈黙）",
                        user_audio_n_tokens=None,
                        ai_text=ai_text,
                    )
                    guard.reset()
                    active_play = {"start_s": play_start, "end_s": play_end, "text": ai_text, "seg": seg}
                    events.append(
                        {
                            "t_s": round(t_now, 2),
                            "type": f"proactive.{trigger}",
                            "text": ai_text,
                            "gen_ms": round(gen_ms, 1),
                            "tts_dur_s": round(tts_dur, 2),
                        }
                    )
                    print(f"  [{t_now:6.2f}s] PROACTIVE({trigger}) 「{ai_text}」 ({gen_ms:.0f}ms)", flush=True)

    out_mp3 = out_dir / f"{name}.mp3"
    out_json = out_dir / f"{name}.json"
    out_md = out_dir / f"{name}.md"
    dur_s = _mix_to_mp3(user_pcm_16k, ai_segments, out_mp3)

    summary = {
        "name": name,
        "mp3_path": str(out_mp3),
        "mp3_bytes": out_mp3.stat().st_size,
        "duration_s": round(dur_s, 2),
        "n_replies": sum(1 for e in events if e["type"] == "reply"),
        "n_backchannels": sum(1 for e in events if e["type"] == "backchannel"),
        "n_dynamic_backchannels": sum(1 for e in events if e["type"] == "backchannel" and e["dynamic"]),
        "n_yields": sum(1 for e in events if e["type"] == "yield"),
        "n_proactive_replies": sum(1 for e in events if e["type"] in ("proactive.continuation", "proactive.initiative")),
        "events": events,
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# v0.9.2 Closed-Loop Replay: {name}",
        "",
        f"- MP3: `{out_mp3}` ({round(dur_s, 1)}s, {out_mp3.stat().st_size // 1024} KB)",
        f"- Replies: {summary['n_replies']} | Backchannels: {summary['n_backchannels']} (dynamic: {summary['n_dynamic_backchannels']}) | Yields: {summary['n_yields']} | Proactive: {summary['n_proactive_replies']}",
        "",
        "## Timeline",
        "",
    ]
    for e in events:
        t = e["t_s"]
        tp = e["type"]
        if tp == "backchannel":
            mode = "動的" if e["dynamic"] else "静的FB"
            tts_info = f", tts={e['tts_ms']}ms" if "tts_ms" in e else ""
            md_lines.append(f"- `{t:6.2f}s` **[NOD/{mode}]** 「{e['text']}」 _(p={e['prob']}, llm={e['latency_ms']}ms{tts_info})_")
        elif tp == "reply":
            tts_info = f", tts={e['tts_ms']}ms" if "tts_ms" in e else ""
            md_lines.append(f"- `{t:6.2f}s` **トウフ**: {e['text']} _(llm={e['gen_ms']}ms{tts_info}, dur={e['tts_dur_s']}s)_")
        elif tp in ("proactive.continuation", "proactive.initiative"):
            md_lines.append(f"- `{t:6.2f}s` **トウフ ({tp})**: {e['text']} _({e['gen_ms']}ms, TTS {e['tts_dur_s']}s)_")
        elif tp == "yield":
            md_lines.append(f"- `{t:6.2f}s` **[YIELD 割り込み停止]** spokenPrefix=「{e['spoken_prefix']}」")
        elif tp == "proactive.judge":
            verdict = "YES" if e["accepted"] else "NO"
            md_lines.append(f"- `{t:6.2f}s` _proactive.judge({e['kind']}) {verdict} (p={e['prob']})_")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {out_mp3} ({dur_s:.1f}s, {out_mp3.stat().st_size // 1024} KB)", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"))
    ap.add_argument("--mmproj", default=str(Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"))
    ap.add_argument("--probe-dir", default=str(ROOT / "work" / "probe_bundles" / "v092_duplex_12b"))
    ap.add_argument("--speech-exe", default=str(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "speech.cpp" / "current" / "speech.exe"))
    ap.add_argument("--tts-model", default="irodori-tts-v5-mf:q8_0")
    ap.add_argument("--voice", default=str(Path.home() / "dev" / "tofu" / "voice" / "tofu-v5-mf.voice.gguf"))
    ap.add_argument("--tts-steps", type=int, default=4)
    ap.add_argument("--tts-port", type=int, default=18081)
    ap.add_argument("--out-dir", default=str(ROOT / "work" / "v092_demo"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    speech_proc: subprocess.Popen[bytes] | None = None
    eng: Gemma4AudioEngine | None = None
    try:
        speech_proc, tts_url = _start_speech_server(Path(args.speech_exe), Path(args.voice), args.tts_port, model=args.tts_model, steps=args.tts_steps)
        print("Loading Gemma 4 12B + v092_duplex_12b probe...", flush=True)
        probe = OptionCProbe(args.probe_dir)
        eng = Gemma4AudioEngine(
            EngineConfig(
                model_path=args.model,
                mmproj_path=args.mmproj,
                n_ctx=8192,
                kv_q8_0=True,
                swa_full=True,
                require_patched_tokens=False,
                verify_control_tokens=False,
            )
        )

        # 1. Real past user conversation log (20261216_000545)
        mic1 = dsp.read_wav_16k(REPO / "v09" / "work" / "talk_logs" / "20261216_000545" / "mic_conn1.wav")
        s1 = run_closed_loop_replay("v092_replay_20261216_000545", mic1, eng, probe, tts_url, out_dir, trailing_silence_s=8.0)

        # 2. Long-story dynamic backchannel showcase (marathon + cat + bike flat tire)
        eval_rows = [
            json.loads(l)
            for l in (REPO / "v09" / "data" / "duplex_v2" / "eval_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        target_keys = ("long20s_ev_005", "long20s_ev_016", "long20s_ev_004")
        story_chunks: list[np.ndarray] = []
        gap_sil = np.zeros(int(12.0 * 16000), dtype=np.float32)
        for key in target_keys:
            match = next((r for r in eval_rows if key in r["id"]), None)
            if match is not None:
                pcm = dsp.read_wav_16k(REPO / "v09" / match["audio_path"])
                story_chunks.extend([pcm, gap_sil])
        if story_chunks:
            long_pcm = np.concatenate(story_chunks)
            s2 = run_closed_loop_replay("v092_demo_long_backchannel", long_pcm, eng, probe, tts_url, out_dir, trailing_silence_s=4.0)
        else:
            s2 = {}

        print("\n=== ALL DONE ===")
        print(json.dumps({"replay_log": {k: v for k, v in s1.items() if k != "events"}, "long_demo": {k: v for k, v in s2.items() if k != "events"}}, ensure_ascii=False, indent=2))
    finally:
        if eng is not None:
            eng.close()
        _stop_tree(speech_proc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
