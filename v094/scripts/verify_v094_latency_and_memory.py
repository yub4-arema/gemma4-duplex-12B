"""Real-GPU closed-loop benchmark for v0.9.4: True TTFA (< 1,000 ms) + 10-turn background memory.

Adapted from `verify_v093_latency_and_memory.py`. Starts real `speech.exe` (Irodori-TTS v5 MF GPU +
Qwen3-ASR CPU) and `tofu_duplex.server` v0.9.4 from `v094/src` (Gemma 4 12B + mmproj + probe bundle,
production defaults: tts_default_speed=1.0, tts_first_clause_steps=4, tts_steps=4, substep_peek=True,
silence_ticks=6), streams 10 Japanese voice turns over `/v1/duplex`, and measures:

  1. Per-stage latency: voice_end -> ACT_SPEAK -> clause0 -> trimmed TTS WAV -> first audible sample
  2. Background rolling text-summary memory updates (`memory.updated`) after turns roll off the 3-turn cap
  3. Turn 9 & 10 recall of early evicted facts (猫の名前「モカ」, 北海道の味噌ラーメン, 解析学/線形代数)

v0.9.4 regression proof: the client sends `client.config {"tts_speed": 1.05}` right after connecting
(≠ server default `tts_default_speed=1.0`) AND synthesizes `/v1/tts` at `speed=1.05` — the exact
condition that produced 0/46 first-clause cache hits in real v0.9.3 `/talk`. v0.9.4 must still hit.
"""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import wave

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[2]
V094 = ROOT / "v094"
V093 = ROOT / "v093"
OUT_DIR = V094 / "work" / "verify_v094"

TTS_PORT = 18081
ASR_PORT = 18085
SRV_PORT = 18083

# Client-side TTS speed, intentionally different from the server default (1.0).
CLIENT_TTS_SPEED = 1.05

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

# Characters that are simplified-Chinese-only and essentially never appear in standard Japanese
# (Japanese shinjitai such as 学/国/会/体/図/単/説 are deliberately excluded).
SIMPLIFIED_ONLY = set(
    "复说们这为车门关时过还进远边东书见长气习语话读听应现发开义乐历务动劳华卖卫厌"
    "议认让记讲许论设访词译试诗诚谁调谈谢谨谱员货质购贵资赛赞赢赵汉"
)

# Broken mid-word cut markers seen when a clause was chopped inside 「唐揚げ」 (e.g. `から` + `揚げ`).
# `(?<!こ)とから` excludes the legitimate word 「ことから」.
_MIDWORD_RE = re.compile(r"からあげ|(?<!こ)とから")


def _wait_health(port: int, proc: subprocess.Popen[bytes] | None, name: str, timeout: float = 300.0) -> None:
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


def _http_get_json(port: int, path: str, timeout: float = 10.0) -> dict:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    data = json.loads(r.read().decode("utf-8"))
    c.close()
    return data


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


def _scan_simplified(text: str) -> list[str]:
    return sorted({ch for ch in text if ch in SIMPLIFIED_ONLY})


async def _run_session(user_pcms: list[np.ndarray], events_offset: int, out: dict) -> None:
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
        body: dict = {"text": text, "speed": CLIENT_TTS_SPEED}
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

    results = out["turns"]
    memories = out["memories"]
    saved_wavs = out["saved_wavs"]

    async with websockets.connect(f"ws://127.0.0.1:{SRV_PORT}/v1/duplex", max_size=None) as ws:
        # v0.9.4 regression proof: client speed 1.05 != server default 1.0, synced via client.config
        # BEFORE session.start so every first-clause prefetch uses 1.05 like a real /talk client.
        await ws.send(json.dumps({"type": "client.config", "tts_speed": CLIENT_TTS_SPEED}, ensure_ascii=False))
        await ws.send(
            json.dumps(
                {"type": "session.start", "pcm_format": "int16", "system_text": system_text, "history": []},
                ensure_ascii=False,
            )
        )
        ready = None
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "session.ready":
                ready = msg
                break
        step_samples = int((ready or {}).get("step_samples") or 1920)  # 120 ms with substep_peek
        out["session_ready"] = ready
        print(f"session.ready: step_samples={step_samples} substep_peek={(ready or {}).get('substep_peek')}")

        silent_tick = np.zeros(step_samples, dtype="<i2").tobytes()

        for turn_idx, pcm in enumerate(user_pcms, 1):
            # Stream voiced chunks at real-time 120 ms intervals (paced until voice end, then exact
            # ticks so probe timing is authentic!).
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
            active_uid: int | None = None  # utterance_id of OUR reply (proactive replies carry "reason")

            async def _drain_until(target_type: str, timeout: float = 15.0):
                nonlocal spoken_triggered, speak_event_t, reply_start_t, clause0_t, clause0_text
                nonlocal tts0_ms, tts0_lead_ms, tts0_dur_ms, tts0_trail_ms
                nonlocal reply_text, playback_id, asr_text, active_uid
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
                        if "reason" not in m:  # proactive replies carry reason=continuation|initiative
                            reply_start_t = time.monotonic()
                            playback_id = m.get("playback_id")
                            active_uid = m.get("utterance_id")
                    elif mt == "clause":
                        if active_uid is not None and m.get("utterance_id") not in (None, active_uid):
                            continue  # belongs to a different (e.g. proactive) utterance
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
                        if "reason" not in m and (active_uid is None or m.get("utterance_id") in (None, active_uid)):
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

            if not spoken_triggered:
                results.append({"turn": turn_idx, "user": USER_TURNS[turn_idx - 1], "error": "ACT_SPEAK never fired"})
                print(f"Turn {turn_idx:2d} | ERROR: ACT_SPEAK never fired")
                break
            speak_t = speak_event_t or time.monotonic()
            await _drain_until("reply.done", timeout=30.0)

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

            # Wait briefly for async ASR to finish (~0.5s), then send playback.stopped and idle ticks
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
    events_path = OUT_DIR / "server_log" / "events.jsonl"
    if events_path.exists():
        with events_path.open("rb") as events_file:
            events_file.seek(events_offset)
            events_text = events_file.read().decode("utf-8", errors="replace")
        new_events = []
        for line in events_text.splitlines():
            try:
                new_events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        out["events"] = new_events
        tts_events = [e for e in new_events if e.get("type") == "tts" and e.get("status") == 200]
        out["client_config_events"] = [e for e in new_events if e.get("type") == "client.config"]
        out["tts_events"] = tts_events
        if len(tts_events) == len(results):
            for row, event in zip(results, tts_events):
                row["cache_hit"] = bool(event.get("cache_hit"))
                row["server_tts_elapsed_ms"] = event.get("elapsed_ms")
                row["server_tts_speed"] = event.get("speed")
        else:
            out["tts_event_count_mismatch"] = {"tts_events": len(tts_events), "turns": len(results)}
            # Fall back to per-turn text matching so a stray 204 cannot silently misalign rows.
            by_text = {}
            for e in tts_events:
                by_text.setdefault(e.get("text"), []).append(e)
            for row in results:
                cands = by_text.get(row.get("clause0")) or []
                if cands:
                    event = cands.pop(0)
                    row["cache_hit"] = bool(event.get("cache_hit"))
                    row["server_tts_elapsed_ms"] = event.get("elapsed_ms")
                    row["server_tts_speed"] = event.get("speed")


def _pick_probe_dir() -> Path:
    v094_bundle = V094 / "work" / "probe_bundles" / "v094_duplex_12b"
    if v094_bundle.is_dir():
        return v094_bundle
    v093_bundle = V093 / "work" / "probe_bundles" / "v093_duplex_12b"
    if v093_bundle.is_dir():
        return v093_bundle  # read-only fallback, same as start_talk_v094.ps1
    return v094_bundle


def _build_checks(report: dict) -> dict:
    turns = [t for t in report.get("turns", []) if "error" not in t]
    ttfas = [t["true_ttfa_ms"] for t in turns]
    checks: dict = {}

    health = report.get("health") or {}
    checks["health_version_is_0_9_4"] = health.get("version") == "0.9.4"
    checks["health"] = {
        k: health.get(k)
        for k in (
            "version", "ready", "mode", "probe_bundle", "substep_peek",
            "tts_backend", "tts_first_clause_steps", "tts_shares_gpu",
            "memory_summary_enabled", "input_agc_enabled", "backchannel_mode",
        )
    }

    cfg_events = report.get("client_config_events") or []
    checks["client_config_accepted_speed_1_05"] = any(
        e.get("accepted") is True and abs(float(e.get("tts_speed", 0)) - CLIENT_TTS_SPEED) < 1e-6
        for e in cfg_events
    )
    checks["client_config_events"] = [
        {k: e.get(k) for k in ("accepted", "tts_speed", "requested_tts_speed", "rel_s")} for e in cfg_events
    ]

    tts_speeds = {t.get("server_tts_speed") for t in turns if t.get("server_tts_speed") is not None}
    checks["all_client_tts_requests_speed_1_05"] = tts_speeds == {CLIENT_TTS_SPEED}

    first_clause_hits = [t.get("cache_hit") for t in turns]
    checks["first_clause_cache_hit"] = f"{sum(1 for h in first_clause_hits if h)}/{len(first_clause_hits)}"
    checks["first_clause_cache_hits_all"] = all(first_clause_hits) and bool(first_clause_hits)

    turn5 = next((t for t in turns if t["turn"] == 5), None)
    c0_5 = (turn5 or {}).get("clause0") or ""
    checks["turn5_clause0"] = c0_5
    checks["turn5_no_broken_midword_cut"] = _MIDWORD_RE.search(c0_5) is None

    if ttfas:
        checks["ttfa_ms"] = {
            "min": round(min(ttfas), 1),
            "median": round(statistics.median(ttfas), 1),
            "max": round(max(ttfas), 1),
            "under_1000ms": f"{sum(x < 1000 for x in ttfas)}/{len(ttfas)}",
            "under_500ms": f"{sum(x < 500 for x in ttfas)}/{len(ttfas)}",
        }
    neg_eos = [t["turn"] for t in turns if (t.get("eos_ms") or 0) < 0]
    checks["negative_eos_ms_turns"] = neg_eos  # flagged, not hidden
    checks["eos_ms_all"] = {t["turn"]: t.get("eos_ms") for t in turns}

    by_turn = {t["turn"]: t for t in turns}
    r9 = (by_turn.get(9) or {}).get("reply") or ""
    r10 = (by_turn.get(10) or {}).get("reply") or ""
    checks["memory_recall"] = {
        "turn9_reply_has_moka": "モカ" in r9,
        "turn9_reply_has_hokkaido": "北海道" in r9,
        "turn10_reply_has_bungaku": ("解析学" in r10) and ("線形代数" in r10),
        "turn10_reply_has_moka": "モカ" in r10,
        "turn10_reply_has_hokkaido": "北海道" in r10,
        "turn9_reply": r9,
        "turn10_reply": r10,
    }

    simp_hits = []
    for t in turns:
        for ch in _scan_simplified(t.get("reply") or ""):
            simp_hits.append({"where": f"turn{t['turn']}.reply", "char": ch})
        for ch in _scan_simplified(t.get("clause0") or ""):
            simp_hits.append({"where": f"turn{t['turn']}.clause0", "char": ch})
    for i, m in enumerate(report.get("memories") or []):
        for ch in _scan_simplified(m.get("summary") or ""):
            simp_hits.append({"where": f"memory[{i}]", "char": ch})
    checks["simplified_kanji_hits"] = simp_hits

    mem_lat = [m["latency_ms"] for m in report.get("memories") or [] if isinstance(m.get("latency_ms"), (int, float))]
    checks["memory_update_latency_ms"] = (
        {"count": len(mem_lat), "min": round(min(mem_lat), 1), "max": round(max(mem_lat), 1),
         "mean": round(statistics.mean(mem_lat), 1)}
        if mem_lat else {"count": 0}
    )
    return checks


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "server_log").mkdir(parents=True, exist_ok=True)
    speech = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "speech.cpp" / "current" / "speech.exe"
    voice = Path.home() / "dev" / "tofu" / "voice" / "tofu-v5-mf.voice.gguf"
    model = Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"
    mmproj = Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"
    probe_dir = _pick_probe_dir()
    python = ROOT / ".venv" / "Scripts" / "python.exe"

    env_gpu = os.environ.copy()
    env_gpu["GGML_VK_DISABLE_COOPMAT2"] = "1"
    env_srv = os.environ.copy()
    env_srv["PYTHONPATH"] = str(V094 / "src")

    report: dict = {
        "meta": {
            "version_target": "0.9.4",
            "src": str(V094 / "src"),
            "probe_dir": str(probe_dir),
            "client_tts_speed": CLIENT_TTS_SPEED,
            "server_tts_default_speed": 1.0,
            "ports": {"tts": TTS_PORT, "asr": ASR_PORT, "server": SRV_PORT},
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "health": None,
        "session_ready": None,
        "client_config_events": [],
        "tts_events": [],
        "turns": [],
        "memories": [],
        "saved_wavs": [],
        "checks": {},
        "error": None,
    }

    tts_proc = asr_proc = srv_proc = None
    srv_log = None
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

        print(f"Starting tofu-duplex v0.9.4 server (GPU), probe={probe_dir.name}...")
        events_path = OUT_DIR / "server_log" / "events.jsonl"
        events_offset = events_path.stat().st_size if events_path.exists() else 0
        srv_log = open(OUT_DIR / "server_stdout.log", "ab")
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
            stdout=srv_log, stderr=subprocess.STDOUT, env=env_srv,
        )
        _wait_health(SRV_PORT, srv_proc, "tofu-duplex v0.9.4", timeout=300.0)
        report["health"] = _http_get_json(SRV_PORT, "/health")
        print(f"Server ready! /health version={report['health'].get('version')} "
              f"probe={report['health'].get('probe_bundle')} substep_peek={report['health'].get('substep_peek')}")
        print("Running 10-turn live benchmark...\n")

        asyncio.run(_run_session(user_pcms, events_offset, report))
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        import traceback
        traceback.print_exc()
    finally:
        for p in (srv_proc, asr_proc, tts_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except Exception:
                    p.kill()
        if srv_log is not None:
            srv_log.close()

    report["checks"] = _build_checks(report)
    (OUT_DIR / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    turns = [t for t in report["turns"] if "error" not in t]
    ttfas = [t["true_ttfa_ms"] for t in turns]
    print("\n=== SUMMARY ===")
    if report.get("error"):
        print(f"ERROR: {report['error']}")
    if ttfas:
        print(f"True TTFA (n={len(ttfas)}): min={min(ttfas):.0f}ms | median={statistics.median(ttfas):.0f}ms | max={max(ttfas):.0f}ms")
        print(f"Sub-second (<1000ms): {sum(x < 1000 for x in ttfas)}/{len(ttfas)}")
        print(f"Sub-500ms (<500ms): {sum(x < 500 for x in ttfas)}/{len(ttfas)}")
    print("Turn breakdown:")
    for row in report["turns"]:
        if "error" in row:
            print(f"  {row['turn']:02d}: ERROR {row['error']}")
            continue
        print(
            f"  {row['turn']:02d}: ttfa={row['true_ttfa_ms']:5.1f} eos={row['eos_ms']:4.1f} "
            f"llm_c0={row['llm_c0_ms']:4.1f} tts0={row['tts0_ms']:4.1f} "
            f"cache_hit={row.get('cache_hit')} lead={row['wav_lead_ms']:3.1f}"
        )
    print(f"Memory updates fired: {len(report['memories'])}")
    for m in report["memories"]:
        print(f"  before turn {m['before_turn']} ({m['latency_ms']:.0f}ms): {m['summary'].replace(chr(10), ' / ')}")
    print(f"\nChecks: {json.dumps(report['checks'], ensure_ascii=False, indent=2)[:3000]}")
    print(f"\nReport written: {OUT_DIR / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
