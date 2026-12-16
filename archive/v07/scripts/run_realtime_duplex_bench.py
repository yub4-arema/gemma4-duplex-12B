"""True 1.0x wall-clock VAD-less real-time duplex benchmark (Protocol v3 / Lv.1 2-state).

Streams ALL 200ms 16kHz PCM frames unconditionally at 1.0x wall-clock speed into
`Lv1DuplexSessionManager.feed_continuous_pcm` (zero RMS or external VAD filtering),
runs Lv.1 LLM (ngl=99) + Tofulive streaming TTS (`speech.cpp` or `irodori`)
co-resident on RTX 5070 Ti, handles `ACT_YIELD` KV watermark rewind + barge-in
re-injection, and writes the 1.0x stereo WAV + isolated TTS WAV + structured logs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
from dataclasses import dataclass
import io
import json
from pathlib import Path
import time
import wave

import numpy as np

from tofu_llm.demo.lv1_session import Lv1DuplexSessionManager
from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine

MODEL_PATH = r"C:\Users\tsuch\models\duplex-gemma4-12b-v0.7-Q5_K_M-L0_12_Q8.gguf"
MMPROJ_PATH = r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf"
SPEECHCPP_URL = "http://127.0.0.1:18090"


@dataclass
class PlaybackClause:
    turn_id: int
    clause_idx: int
    start_s: float
    end_s: float
    text: str
    wav_48k: np.ndarray
    cut_at_s: float | None = None


def load_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16), wf.getframerate()


def decode_wav_f32(raw: bytes, target_sr: int = 48000) -> np.ndarray:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if sr != target_sr and x.size > 0:
        n = max(1, int(round(len(x) * target_sr / sr)))
        x = np.interp(
            np.linspace(0, 1, n, endpoint=False),
            np.linspace(0, 1, len(x), endpoint=False),
            x,
        ).astype(np.float32)
    return x


async def run_realtime(
    wav_16k: Path,
    wav_48k: Path,
    out_wav: Path,
    out_json: Path,
    start_s: float,
    duration_s: float,
    mode: str,
    tts_url: str,
    tts_speed: float,
    tts_seed: int,
    model_path: str,
    persona: str,
    probe_interval_s: float,
) -> None:
    pcm16, sr16 = load_wav_pcm16(wav_16k)
    pcm48, sr48 = load_wav_pcm16(wav_48k)
    total_avail_s = len(pcm16) / sr16
    if duration_s <= 0:
        duration_s = max(0.0, total_avail_s - start_s)
    seg16_i16 = pcm16[int(start_s * sr16) : int((start_s + duration_s) * sr16)]
    seg16_f32 = seg16_i16.astype(np.float32) / 32768.0
    seg48 = (pcm48[int(start_s * sr48) : int((start_s + duration_s) * sr48)].astype(np.float32)) / 32768.0

    src_level = float(np.std(seg48)) if seg48.size else 0.0
    if src_level > 1e-6:
        seg48 = seg48 * (0.12 / src_level)

    cfg = Lv1Config(model_path=model_path, mmproj_path=MMPROJ_PATH, n_gpu_layers=99, n_ctx=4096)
    playbacks: list[PlaybackClause] = []
    logs: list[dict] = []
    probe_counts: Counter[str] = Counter()
    turn_counter = 0
    cur_turn_trigger_s = 0.0
    cur_turn_id = 0

    def cut_playback_at(cut_s: float) -> int:
        """Stop currently playing clause and drop all future queued clauses."""
        dropped = 0
        kept: list[PlaybackClause] = []
        for pb in playbacks:
            if pb.start_s >= cut_s:
                dropped += 1
                continue
            if pb.end_s > cut_s:
                pb.cut_at_s = cut_s
                pb.end_s = cut_s
            kept.append(pb)
        playbacks[:] = kept
        return dropped

    def current_playing_at(now_s: float) -> str | None:
        """Return cumulative text prefix heard up to `now_s` if any clause is actively playing."""
        active_turn: int | None = None
        for pb in reversed(playbacks):
            if pb.start_s <= now_s < pb.end_s:
                active_turn = pb.turn_id
                break
        if active_turn is None:
            return None

        parts: list[str] = []
        for pb in playbacks:
            if pb.turn_id != active_turn:
                continue
            if pb.end_s <= now_s:
                parts.append(pb.text)
            elif pb.start_s <= now_s < pb.end_s:
                frac = min(1.0, max(0.08, (now_s - pb.start_s) / max(0.1, pb.end_s - pb.start_s)))
                cut_chars = max(2, int(len(pb.text) * frac))
                parts.append(pb.text[:cut_chars])
                break
        return "".join(parts) if parts else None

    with Lv1StreamingEngine(cfg) as engine:
        mgr = Lv1DuplexSessionManager(engine=engine, irodori_url=tts_url)
        if persona == "general":
            mgr.config.persona_id = "general_interviewee"
            mgr.config.persona_prompt = (
                "あなたは大学入試の面接を受けている一般的な日本の受験生です。"
                "面接官の質問をよく聞き、丁寧で誠実な敬語で簡潔に答えてください。"
            )
            mgr.config.available_tags = []
        print(
            f"[CONFIG] persona_id={mgr.config.persona_id} prompt={mgr.config.persona_prompt[:50]!r}",
            flush=True,
        )
        mgr.config.tts_backend = "speechcpp"
        mgr.config.tts_speed = tts_speed
        mgr.config.tts_seed = tts_seed
        mgr.config.stream_tts_clauses = True
        mgr.config.max_clause_chars = 38
        mgr.config.probe_interval_s = probe_interval_s
        mgr.config.temperature = 0.6
        mgr.config.max_tokens = 64 if mode == "live_chat" else 128
        mgr.config.auto_summary_reset = True
        mgr.config.summary_reset_seconds = 45.0

        t0_wall = time.perf_counter()

        async def on_emit(msg: dict) -> None:
            nonlocal turn_counter, cur_turn_id, cur_turn_trigger_s
            now_s = time.perf_counter() - t0_wall
            mtype = msg.get("type")
            if mtype == "turn_start":
                turn_counter += 1
                cur_turn_id = turn_counter
                cur_turn_trigger_s = now_s
                return
            if mtype == "barge_in_yield":
                dropped = cut_playback_at(now_s)
                print(
                    f"  [BARGE-IN YIELD @ {now_s:5.1f}s] watermark={msg.get('played_watermark')!r} (dropped={dropped})",
                    flush=True,
                )
                logs.append(
                    {
                        "event": "yield",
                        "at_s": round(now_s, 2),
                        "dropped_clauses": dropped,
                        "played_watermark": msg.get("played_watermark", ""),
                        "reinjected_samples": msg.get("reinjected_samples", 0),
                    }
                )
                return
            if mtype == "turn_end":
                act = str(msg.get("action") or "")
                txt = str(msg.get("plain_text") or "")
                logs.append(
                    {
                        "event": "turn_end",
                        "turn_id": cur_turn_id,
                        "at_s": round(now_s, 2),
                        "action": act,
                        "plain_text": txt,
                        "tags": msg.get("tags", []),
                        "ttft_ms": msg.get("ttft_ms"),
                        "first_audio_ms": msg.get("first_audio_ms"),
                        "total_ms": msg.get("total_ms"),
                        "kv_pos": msg.get("kv_pos"),
                    }
                )
                if txt:
                    print(
                        f"[{now_s:5.1f}s] Turn #{cur_turn_id} [{act}] ({msg.get('total_ms')}ms): {txt}",
                        flush=True,
                    )
                return
            if mtype != "tts_audio":
                return

            tw = decode_wav_f32(base64.b64decode(msg["wav_b64"]), target_sr=sr48)
            dur_s = len(tw) / sr48
            c_idx = int(msg.get("clause_index", 0))
            if c_idx == 0:
                cut_playback_at(now_s)
                p_start = now_s
            else:
                same_turn_end = max(
                    (pb.end_s for pb in playbacks if pb.turn_id == cur_turn_id),
                    default=now_s,
                )
                p_start = max(now_s, same_turn_end + 0.12)
            pb = PlaybackClause(
                turn_id=cur_turn_id,
                clause_idx=c_idx,
                start_s=p_start,
                end_s=p_start + dur_s,
                text=str(msg.get("text", "")),
                wav_48k=tw,
            )
            playbacks.append(pb)
            e2e_ms = (p_start - cur_turn_trigger_s) * 1000.0
            logs.append(
                {
                    "event": "tts_clause",
                    "turn_id": cur_turn_id,
                    "clause_index": c_idx,
                    "trigger_s": round(cur_turn_trigger_s, 2),
                    "play_start_s": round(p_start, 2),
                    "play_dur_s": round(dur_s, 2),
                    "tts_ms": msg.get("tts_ms"),
                    "first_audio_ms": msg.get("first_audio_ms") if c_idx == 0 else None,
                    "e2e_ms": round(e2e_ms, 1),
                    "text": pb.text,
                    "tags": msg.get("tags", []),
                }
            )
            tag_label = f"FIRST-AUDIO E2E={e2e_ms:.0f}ms" if c_idx == 0 else f"clause#{c_idx} queued@{p_start:5.1f}s"
            print(
                f"  [TTS @{now_s:5.1f}s] {tag_label} (tts={msg.get('tts_ms')}ms, dur={dur_s:.2f}s): {pb.text}",
                flush=True,
            )

        chunk_samples = int(sr16 * 0.2)
        total_chunks = len(seg16_f32) // chunk_samples
        print(
            f"=== Starting 1.0x REAL-TIME VAD-LESS Lv.1 run ({mode}, {duration_s:.1f}s, probe={probe_interval_s}s, tts_speed={tts_speed}) ===",
            flush=True,
        )

        t0_wall = time.perf_counter()
        for idx in range(total_chunks):
            target_wall = (idx + 1) * 0.2
            now_s = time.perf_counter() - t0_wall
            if target_wall > now_s:
                await asyncio.sleep(target_wall - now_s)
            now_s = time.perf_counter() - t0_wall

            ch = seg16_f32[idx * chunk_samples : (idx + 1) * chunk_samples]
            playing_at = current_playing_at(now_s)
            res = await mgr.feed_continuous_pcm(
                ch,
                emit=on_emit,
                playing_at=playing_at,
                speaker="面接官" if mode == "interview" else "配信者",
            )
            if res.get("type") == "probe_result":
                probe_counts[str(res.get("action"))] += 1

        mgr.close()

    total_len = max(len(seg48), max((int(pb.end_s * sr48) for pb in playbacks), default=0) + sr48)
    mix = np.zeros((total_len, 2), dtype=np.float32)
    mix[: len(seg48), 0] = seg48 * 0.88
    mix[: len(seg48), 1] = seg48 * 0.55
    tts_only = np.zeros(total_len, dtype=np.float32)

    fade_n = int(sr48 * 0.06)
    for pb in playbacks:
        s_idx = int(pb.start_s * sr48)
        tw = pb.wav_48k.copy()
        if pb.cut_at_s is not None:
            keep = max(fade_n, int((pb.cut_at_s - pb.start_s) * sr48))
            tw = tw[: min(len(tw), keep)]
            if len(tw) >= fade_n:
                tw[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        e_idx = min(len(mix), s_idx + len(tw))
        tw = tw[: e_idx - s_idx]
        mix[s_idx:e_idx] *= 0.72
        mix[s_idx:e_idx, 0] += tw * 0.55
        mix[s_idx:e_idx, 1] += tw * 0.92
        tts_only[s_idx:e_idx] += tw

    mix = np.clip(mix, -0.98, 0.98)
    pcm_out = np.clip(np.round(mix * 32767.0), -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr48)
        wf.writeframes(pcm_out.tobytes())

    tts_wav_path = out_wav.with_suffix(".tts.wav")
    tts_pcm = np.clip(np.round(np.clip(tts_only, -0.98, 0.98) * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(tts_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr48)
        wf.writeframes(tts_pcm.tobytes())

    payload = {
        "mode": mode,
        "persona": persona,
        "duration_s": round(duration_s, 2),
        "probe_counts": dict(probe_counts),
        "events": logs,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Probe counts: {dict(probe_counts)}", flush=True)
    print(f"Saved TRUE 1.0x VAD-LESS stereo WAV ({len(pcm_out)/sr48:.1f}s) -> {out_wav}", flush=True)
    print(f"Saved isolated TTS WAV -> {tts_wav_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("interview", "live_chat"), required=True)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--duration-s", type=float, default=0.0, help="<=0 for full length")
    ap.add_argument("--tts-url", type=str, default=SPEECHCPP_URL)
    ap.add_argument("--tts-speed", type=float, default=1.0)
    ap.add_argument("--tts-seed", type=int, default=1)
    ap.add_argument("--probe-interval-s", type=float, default=0.6)
    ap.add_argument("--model", type=str, default=MODEL_PATH)
    ap.add_argument("--persona", choices=("tofu", "general"), default="general")
    ap.add_argument("--tag", type=str, default="v07")
    args = ap.parse_args()
    if args.mode == "interview":
        base = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_interview")
        suffix = f"{args.persona}_{args.tag}"
        asyncio.run(
            run_realtime(
                base / "yt_16k.wav",
                base / "yt_48k.wav",
                base / f"realtime_1x_tofulive_interview_{suffix}.wav",
                base / f"realtime_1x_tofulive_interview_{suffix}.json",
                args.start_s,
                args.duration_s,
                "interview",
                args.tts_url,
                args.tts_speed,
                args.tts_seed,
                model_path=args.model,
                persona=args.persona,
                probe_interval_s=args.probe_interval_s,
            )
        )
    else:
        base = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_yt_chat")
        suffix = f"{args.persona}_{args.tag}"
        asyncio.run(
            run_realtime(
                base / "kou_16k.wav",
                base / "kou_48k.wav",
                base / f"realtime_1x_tofulive_kou_{suffix}.wav",
                base / f"realtime_1x_tofulive_kou_{suffix}.json",
                args.start_s,
                args.duration_s,
                "live_chat",
                args.tts_url,
                args.tts_speed,
                args.tts_seed,
                model_path=args.model,
                persona=args.persona,
                probe_interval_s=args.probe_interval_s,
            )
        )


if __name__ == "__main__":
    main()
