"""Real-GPU closed-loop benchmark for v0.9.3: True TTFA (< 1,000 ms) + 10-turn background memory.

Starts real `speech.exe` (Irodori-TTS v5 MF GPU + Qwen3-ASR CPU) and `tofu_duplex.server` v0.9.3
(Gemma 4 12B + mmproj + v093_duplex_12b probe), streams 10 Japanese voice turns over `/v1/duplex`,
and measures:
  1. Per-stage latency: voice_end -> ACT_SPEAK -> clause0 -> trimmed TTS WAV -> first audible sample
  2. Background rolling text-summary memory updates (`memory.updated`) after turns roll off the 3-turn cap
  3. Turn 9 & 10 recall of early evicted facts (猫の名前「モカ」, 北海道の味噌ラーメン, 解析学/線形代数)
"""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import wave

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[2]
V093 = ROOT / "v093"
OUT_DIR = V093 / "work" / "verify_v093"

TTS_PORT = 18081
ASR_PORT = 18085
SRV_PORT = 18083

USER_TURNS: list[str] = [
    "大学の解析学と線形代数が最近すごく難しくて困ってるんだよね。",
    "あと今度の週末に北海道へ旅行に行って、本場の味噌ラーメンを食べたいんだ。",
    "ちなみに家でモカっていう名前の茶トラの猫を飼ってるんだよ。",
    "今日は朝から雨が降ってて、ちょっと外に出るのが面倒だな。",
    "お昼ごはんはコンビニのおにぎりと唐揚げにしたよ。",
    "そういえば最近寝不足気味で、コーヒーを飲みすぎちゃうんだよね。",
    "でも明日は午後から講義があるから、今夜は早めに寝ようと思ってる。",
    "トウフは最近どんな論文とか読んでるの？",
    "ところで、さっき話した家で飼ってる猫の名前と、週末に行きたい場所、覚えてる？",
    "じゃあ今までの会話の内容を最初からざっくり要約してもらえる？",
]


def _wait_health(port: int, proc: subprocess.Popen[bytes] | None, name: str, timeout: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited early with code {proc.returncode}")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"{name} did not become ready within {timeout}s")


def _http_post_json(port: int, path: str, body: dict) -> tuple[int, bytes, float]:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60.0)
    c.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data, (time.monotonic() - t0) * 1000.0


def _wav_to_16k_norm(wav_bytes: bytes, target_dbfs: float = -24.0) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    # Trim leading/trailing silence of synthetic user utterance so voice_end is exact!
    win = int(sr * 0.01)
    rms = np.sqrt(np.mean(arr[: len(arr) - (len(arr) % win)].reshape(-1, win) ** 2, axis=1))
    act = np.flatnonzero(rms > 0.008)
    if act.size:
        s0 = max(0, int(act[0]) * win - int(sr * 0.04))
        s1 = min(len(arr), (int(act[-1]) + 1) * win + int(sr * 0.04))
        arr = arr[s0:s1]
    if sr == 48000:
        arr16 = arr[::3].copy()
    else:
        n_out = max(1, int(round(len(arr) * 16000 / sr)))
        arr16 = np.interp(np.linspace(0, 1, n_out, endpoint=False), np.linspace(0, 1, len(arr), endpoint=False), arr).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(arr16.astype(np.float64) ** 2)))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    if cur_rms > 1e-6:
        arr16 = np.clip(arr16 * (target_rms / cur_rms), -0.95, 0.95)
    return arr16.astype(np.float32)


def _wav_lead_trail_ms(wav_bytes: bytes) -> tuple[float, float, float]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    dur = len(arr) / sr * 1000.0
    win = int(sr * 0.01)
    rms = np.sqrt(np.mean(arr[: len(arr) - (len(arr) % win)].reshape(-1, win) ** 2, axis=1))
    act = np.flatnonzero(rms > 0.008)
    if not act.size:
        return dur, dur, 0.0
    lead = int(act[0]) * 10.0
    trail = (len(rms) - 1 - int(act[-1])) * 10.0
    return dur, lead, trail


async def _run_session(user_pcms: list[np.ndarray], events_offset: int = 0) -> dict:
    # Fetch default prompt
    c = http.client.HTTPConnection("127.0.0.1", SRV_PORT, timeout=10.0)
    c.request("GET", "/v1/talk/default-prompt")
    r = c.getresponse()
    system_text = r.read().decode("utf-8")
    c.close()

    # Persistent HTTP connection to server's /v1/tts (matching discord_duplex_bridge.py)
    tts_conn = http.client.HTTPConnection("127.0.0.1", SRV_PORT, timeout=30.0)

    def _call_tts(text: str, motions: list[str] | None, clause_index: int) -> tuple[bytes | None, float]:
        nonlocal tts_conn
        body: dict = {"text": text, "speed": 1.05}
        if clause_index == 0:
            body["is_first_clause"] = True
            body["clause_index"] = 0
        else:
            body["steps"] = 4
        if motions:
            body["motions"] = motions
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        t0 = time.monotonic()
        for attempt in range(2):
            try:
                tts_conn.request(
                    "POST",
                    "/v1/tts",
                    body=payload,
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                res = tts_conn.getresponse()
                data = res.read()
                ms = (time.monotonic() - t0) * 1000.0
                if res.status == 204:
                    return None, ms
                if res.status != 200:
                    raise RuntimeError(f"/v1/tts HTTP {res.status}")
                return data, ms
            except Exception:
                tts_conn.close()
                tts_conn = http.client.HTTPConnection("127.0.0.1", SRV_PORT, timeout=30.0)
                if attempt == 1:
                    raise
        return None, 0.0

    results = []
    memories = []
    saved_wavs = []

    async with websockets.connect(f"ws://127.0.0.1:{SRV_PORT}/v1/duplex", max_size=None) as ws:
        await ws.send(
            json.dumps(
                {"type": "session.start", "pcm_format": "int16", "system_text": system_text, "history": []},
                ensure_ascii=False,
            )
        )
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "session.ready":
                break

        step_samples = 1920  # 120 ms
        silent_tick = np.zeros(step_samples, dtype="<i2").tobytes()

        for turn_idx, pcm in enumerate(user_pcms, 1):
            # Send user utterance in real-time 240ms chunks (paced slightly faster than real-time
            # until the end, then exact 240ms ticks after voice end so probe timing is authentic!).
            n_full = (len(pcm) + step_samples - 1) // step_samples
            padded = np.zeros(n_full * step_samples, dtype=np.float32)
            padded[: len(pcm)] = pcm
            pcm16 = np.clip(np.rint(padded * 32767.0), -32768, 32767).astype("<i2")

            spoken_triggered = False
            speak_event_t = None
            reply_start_t = None
            clause0_t = None
            clause0_text = None
            tts0_ms = None
            tts0_lead_ms = None
            tts0_dur_ms = None
            tts0_trail_ms = None
            reply_text = ""
            playback_id = None
            asr_text = ""
            tts_clause_tasks: list[asyncio.Task] = []

            async def _drain_until(target_type: str, timeout: float = 15.0):
                nonlocal spoken_triggered, speak_event_t, reply_start_t, clause0_t, clause0_text, tts0_ms, tts0_lead_ms, tts0_dur_ms, tts0_trail_ms, reply_text, playback_id, asr_text
                t_end = time.monotonic() + timeout
                while time.monotonic() < t_end:
                    rem = max(0.001, t_end - time.monotonic())
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                    except asyncio.TimeoutError:
                        return None
                    m = json.loads(raw)
                    mt = m.get("type")
                    if mt == "memory.updated":
                        memories.append({"before_turn": turn_idx, "summary": m["summary"], "latency_ms": m["latency_ms"]})
                        print(f"  [MEMORY UPDATED] ({m['latency_ms']:.0f}ms): {m['summary'].replace(chr(10), ' / ')}")
                    elif mt == "transcript.ready":
                        asr_text = m.get("text", "")
                    elif mt == "reply.start":
                        reply_start_t = time.monotonic()
                        playback_id = m.get("playback_id")
                    elif mt == "clause":
                        if clause0_t is None:
                            clause0_t = time.monotonic()
                            clause0_text = m.get("text", "")
                            motions = m.get("motions") or []
                            wav, t_ms = await asyncio.to_thread(
                                _call_tts, clause0_text, motions, int(m.get("index") or 0)
                            )
                            if wav is not None:
                                tts0_ms = t_ms
                                dur, lead, trail = _wav_lead_trail_ms(wav)
                                tts0_dur_ms, tts0_lead_ms, tts0_trail_ms = dur, lead, trail
                                if turn_idx in (1, 3, 9, 10):
                                    wp = OUT_DIR / f"turn{turn_idx:02d}_clause0.wav"
                                    wp.write_bytes(wav)
                                    saved_wavs.append(str(wp))
                    elif mt == "reply.done":
                        reply_text = m.get("text", "")
                    elif mt == "decision" and m.get("name") == "ACT_SPEAK" and speak_event_t is None:
                        speak_event_t = time.monotonic()
                    if mt == target_type:
                        return m
                return None

            # Stream voiced chunks at real-time 120 ms intervals.
            chunk_seconds = step_samples / 16000.0
            stream_t0 = time.monotonic()
            for i in range(n_full):
                chunk_bytes = pcm16[i * step_samples : (i + 1) * step_samples].tobytes()
                await ws.send(chunk_bytes)
                deadline = stream_t0 + (i + 1) * chunk_seconds
                dec = await _drain_until("decision", timeout=max(0.001, deadline - time.monotonic()))
                if dec and dec.get("name") == "ACT_SPEAK":
                    spoken_triggered = True
                    break
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    await asyncio.sleep(remaining)

            voice_end_t = stream_t0 + len(pcm) / 16000.0
            silence_t0 = time.monotonic()
            silent_sent = 0
            while not spoken_triggered and silent_sent < 25:
                await ws.send(silent_tick)
                silent_sent += 1
                deadline = silence_t0 + silent_sent * chunk_seconds
                dec = await _drain_until("decision", timeout=max(0.001, deadline - time.monotonic()))
                if dec and dec.get("name") == "ACT_SPEAK":
                    spoken_triggered = True
                    break
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    await asyncio.sleep(remaining)

            assert spoken_triggered, f"Turn {turn_idx} never triggered ACT_SPEAK!"
            speak_t = speak_event_t or time.monotonic()
            await _drain_until("reply.done", timeout=20.0)

            # Compute exact end-to-end True TTFA
            eos_ms = (speak_t - voice_end_t) * 1000.0
            c0_ms = ((clause0_t - reply_start_t) * 1000.0) if (clause0_t and reply_start_t) else 0.0
            # True TTFA = voice_end -> ACT_SPEAK -> clause0 -> TTS done -> wav leading silence + 10ms output block
            true_ttfa_ms = eos_ms + c0_ms + (tts0_ms or 0.0) + (tts0_lead_ms or 0.0) + 10.0

            print(
                f"Turn {turn_idx:2d} | TrueTTFA={true_ttfa_ms:5.0f}ms "
                f"[eos={eos_ms:4.0f} + llm_c0={c0_ms:3.0f} + tts0={tts0_ms or 0:3.0f} + lead={tts0_lead_ms or 0:2.0f} + out=10] "
                f"| c0={clause0_text!r}"
            )
            print(f"        AI: {reply_text}")

            # Wait briefly for async ASR to finish (~0.4s), then send playback.stopped and 3 idle ticks
            # so background memory summarization has a clean quiet window just like real conversation!
            await asyncio.sleep(0.5)
            await ws.send(
                json.dumps(
                    {
                        "type": "playback.stopped",
                        "playback_id": playback_id or f"u{turn_idx}",
                        "spokenPrefix": reply_text,
                        "triggeredByYield": False,
                    },
                    ensure_ascii=False,
                )
            )
            await _drain_until("listening.resumed", timeout=10.0)
            for _ in range(4):
                await ws.send(silent_tick)
                await ws.send(silent_tick)
                await _drain_until("decision", timeout=15.0)
                await asyncio.sleep(0.05)

            results.append(
                {
                    "turn": turn_idx,
                    "user": USER_TURNS[turn_idx - 1],
                    "asr": asr_text,
                    "reply": reply_text,
                    "clause0": clause0_text,
                    "eos_ms": round(eos_ms, 1),
                    "llm_c0_ms": round(c0_ms, 1),
                    "tts0_ms": round(tts0_ms or 0.0, 1),
                    "cache_hit": None,
                    "wav_lead_ms": round(tts0_lead_ms or 0.0, 1),
                    "wav_trail_ms": round(tts0_trail_ms or 0.0, 1),
                    "true_ttfa_ms": round(true_ttfa_ms, 1),
                }
            )

    tts_conn.close()
    tts_events: list[dict] = []
    events_path = OUT_DIR / "server_log" / "events.jsonl"
    if events_path.exists():
        with events_path.open("rb") as events_file:
            events_file.seek(events_offset)
            events_text = events_file.read().decode("utf-8", errors="replace")
        for line in events_text.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "tts" and event.get("status") == 200:
                tts_events.append(event)
    for row, event in zip(results, tts_events):
        row["cache_hit"] = bool(event.get("cache_hit"))
        row["server_tts_elapsed_ms"] = event.get("elapsed_ms")
    return {"turns": results, "memories": memories, "saved_wavs": saved_wavs}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    speech = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "speech.cpp" / "current" / "speech.exe"
    voice = Path.home() / "dev" / "tofu" / "voice" / "tofu-v5-mf.voice.gguf"
    model = Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"
    mmproj = Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"
    probe_dir = V093 / "work" / "probe_bundles" / "v093_duplex_12b"
    python = ROOT / ".venv" / "Scripts" / "python.exe"

    env_gpu = os.environ.copy()
    env_gpu["GGML_VK_DISABLE_COOPMAT2"] = "1"
    env_srv = os.environ.copy()
    env_srv["PYTHONPATH"] = str(V093 / "src")

    tts_proc = asr_proc = srv_proc = None
    try:
        print("Starting speech.exe TTS (GPU) + ASR (CPU)...")
        tts_proc = subprocess.Popen(
            [
                str(speech), "serve", "irodori-tts-v5-mf:q8_0",
                "--device", "gpu", "--port", str(TTS_PORT),
                "--add-voice", f"tofu={voice}", "--voice", "tofu", "--steps", "4",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env_gpu,
        )
        asr_proc = subprocess.Popen(
            [str(speech), "serve", "qwen3-asr-1.7b:q6_k", "--device", "cpu", "--port", str(ASR_PORT)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _wait_health(TTS_PORT, tts_proc, "TTS")
        _wait_health(ASR_PORT, asr_proc, "ASR")

        print("Synthesizing 10 user utterances...")
        user_pcms: list[np.ndarray] = []
        for idx, txt in enumerate(USER_TURNS, 1):
            st, wav, _ = _http_post_json(
                TTS_PORT,
                "/v1/audio/speech",
                {"input": txt, "voice": "tofu", "speed": 1.0, "seed": 100 + idx, "steps": 4, "response_format": "wav"},
            )
            assert st == 200, f"User synth failed: {st}"
            user_pcms.append(_wav_to_16k_norm(wav, target_dbfs=-24.0))

        print("Starting tofu-duplex v0.9.3 server (GPU)...")
        events_path = OUT_DIR / "server_log" / "events.jsonl"
        events_offset = events_path.stat().st_size if events_path.exists() else 0
        srv_proc = subprocess.Popen(
            [
                str(python), "-m", "tofu_duplex.server",
                "--model", str(model), "--mmproj", str(mmproj), "--probe-dir", str(probe_dir),
                "--no-require-patched", "--backchannel-mode", "dynamic",
                "--tts-url", f"http://127.0.0.1:{TTS_PORT}",
                "--asr-url", f"http://127.0.0.1:{ASR_PORT}",
                "--port", str(SRV_PORT),
                "--log-dir", str(OUT_DIR / "server_log"),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env_srv,
        )
        _wait_health(SRV_PORT, srv_proc, "tofu-duplex v0.9.3", timeout=180.0)
        print("Server ready! Running 10-turn live benchmark...\n")

        report = asyncio.run(_run_session(user_pcms, events_offset))
        ttfas = [t["true_ttfa_ms"] for t in report["turns"]]
        print("\n=== SUMMARY ===")
        print(f"True TTFA (n={len(ttfas)}): min={min(ttfas):.0f}ms | median={statistics.median(ttfas):.0f}ms | max={max(ttfas):.0f}ms")
        print(f"Sub-second (<1000ms): {sum(x < 1000 for x in ttfas)}/{len(ttfas)}")
        print(f"Sub-500ms (<500ms): {sum(x < 500 for x in ttfas)}/{len(ttfas)}")
        print("Turn breakdown:")
        for row in report["turns"]:
            print(
                f"  {row['turn']:02d}: ttfa={row['true_ttfa_ms']:5.1f} eos={row['eos_ms']:4.1f} "
                f"llm_c0={row['llm_c0_ms']:4.1f} tts0={row['tts0_ms']:4.1f} "
                f"cache_hit={row['cache_hit']} lead={row['wav_lead_ms']:3.1f}"
            )
        print(f"Memory updates fired: {len(report['memories'])}")
        for m in report["memories"]:
            print(f"  before turn {m['before_turn']} ({m['latency_ms']:.0f}ms): {m['summary'].replace(chr(10), ' / ')}")
        (OUT_DIR / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    finally:
        for p in (srv_proc, asr_proc, tts_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
