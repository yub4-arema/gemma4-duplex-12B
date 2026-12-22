"""Real-GPU verification of continuous P0-3 in-generation barge-in cancellation for v0.9.3.

The script starts the real Irodori-TTS GPU server and `tofu_duplex.server`, streams a first
voice question, then starts a second voice utterance 100-250 ms into the generated reply.
It measures the `in_gen_barge_in` yield latency, reports a tag-safe simulated `spokenPrefix`,
and checks that the carried-over interruption audio triggers a natural follow-up reply.
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[2]
V093 = ROOT / "v093"
OUT_DIR = V093 / "work" / "verify_v093_barge_in"
sys.path.insert(0, str(V093 / "src"))
sys.path.insert(0, str(V093 / "scripts"))

import discord_duplex_bridge as bridge  # noqa: E402
from tofu_duplex.session import SessionConfig  # noqa: E402
from tofu_duplex.tags import strip_all_tags  # noqa: E402
from verify_v093_latency_and_memory import _http_post_json, _wait_health, _wav_to_16k_norm  # noqa: E402

TTS_PORT = 18181
SRV_PORT = 18183
FRAME_SAMPLES = 640  # 40 ms @ 16 kHz, matching the real browser client
FRAME_S = FRAME_SAMPLES / 16000.0
MAX_IMMEDIATE_YIELD_MS = 1000.0

FIRST_USER_TEXT = "トウフ、最初の一文は短くして、線形代数の固有値と固有ベクトルを初心者向けの具体例つきで詳しく説明して。"
BARGE_USER_TEXT = "待って、固有値はベクトルの向きが変わらないときの倍率だよね。"
INCOMPLETE_TAG_RE = re.compile(r"(?:\[[^\]\r\n]*$|<[^>\r\n]*$)")


def _ms(end: float | None, start: float | None) -> float | None:
    if end is None or start is None:
        return None
    return round((end - start) * 1000.0, 1)


class SimulatedStreamingClient:
    """Browser/Discord-like streaming client with clock-accurate virtual playback."""

    def __init__(self, http_base: str) -> None:
        self.http_base = http_base
        self.t0 = time.monotonic()
        self.reply: bridge.ActiveReply | None = None
        self.reply_starts = 0
        self.errors: list[str] = []
        self.timeline: list[dict[str, Any]] = []

        self.session_ready = asyncio.Event()
        self.first_reply_start = asyncio.Event()
        self.followup_done = asyncio.Event()

        self.act_speak_t: float | None = None
        self.first_voice_end_t: float | None = None
        self.first_reply_start_t: float | None = None
        self.first_audio_t: float | None = None
        self.barge_onset_t: float | None = None
        self.barge_end_t: float | None = None
        self.yield_t: float | None = None
        self.yield_reason = ""
        self.yield_playback_id: str | None = None
        self.delta_count_at_yield = 0
        self.spoken_prefix = ""
        self.heard_any_audio = False
        self.followup_act_speak_t: float | None = None
        self.followup_reply_start_t: float | None = None
        self.followup_reply_done_t: float | None = None
        self.followup_text = ""
        self.first_partial_text = ""

    def _mark(self, event_type: str, now: float, **fields: Any) -> None:
        item: dict[str, Any] = {"t_ms": round((now - self.t0) * 1000.0, 1), "type": event_type}
        item.update(fields)
        self.timeline.append(item)

    def _new_reply(self, msg: dict[str, Any]) -> bridge.ActiveReply:
        if self.reply is not None:
            self._cancel_virtual_reply()
        rid = str(msg.get("playback_id") or f"u{msg.get('utterance_id', 0)}")
        self.reply = bridge.ActiveReply(id=rid)
        return self.reply

    def _cancel_virtual_reply(self) -> None:
        r = self.reply
        if r is None:
            return
        r.cancelled = True
        for task in r.tasks:
            task.cancel()

    def _visible_len(self, text: str) -> int:
        return sum(1 for ch in strip_all_tags(text) if ch.isalnum())

    def _add_clause(self, r: bridge.ActiveReply, piece: str, motions: list[str], clause_index: int | None = None) -> None:
        if r.text.lstrip().startswith("[skip]"):
            return
        if clause_index is not None:
            if not r.short:
                r.short_is_first = clause_index == 0 and not r.clauses
            else:
                r.short_is_first = r.short_is_first and clause_index == 0
        r.short.append(piece)
        if motions:
            r.pending_motions.extend(motions)
        if self._visible_len("".join(r.short)) >= bridge.MIN_SPOKEN_CHARS:
            self._speak_clause(r)

    def _speak_clause(self, r: bridge.ActiveReply) -> None:
        if not r.short or r.cancelled:
            return
        parts = list(r.short)
        motions = list(r.pending_motions)
        r.short.clear()
        r.pending_motions.clear()
        text = "".join(parts)
        is_first_clause = r.short_is_first
        r.short_is_first = False
        clause = bridge.ClausePlayState(parts=parts, motions=motions)
        r.clauses.append(clause)
        prefetch = asyncio.create_task(
            asyncio.to_thread(
                bridge._http_post_tts,
                self.http_base,
                text,
                speed=1.05,
                steps=None if is_first_clause else 4,
                motions=motions,
                is_first_clause=is_first_clause,
                clause_index=0 if is_first_clause else None,
            )
        )
        prev = r.synth_chain

        async def _chain() -> None:
            if prev is not None:
                try:
                    await prev
                except asyncio.CancelledError:
                    return
                except Exception:
                    pass
            try:
                wav = await prefetch
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if not r.cancelled:
                    self.errors.append(f"tts: {exc}")
                return
            if wav is None or r.cancelled:
                return
            pcm, sr = bridge._decode_wav_mono(wav)
            if pcm.size == 0:
                return
            now = time.monotonic()
            start = max(r.next_time, now) if hasattr(r, "next_time") else now
            duration = pcm.size / float(sr)
            clause.total_samples = int(pcm.size)
            clause.started = True
            clause.start_monotonic = start  # type: ignore[attr-defined]
            clause.duration_s = duration  # type: ignore[attr-defined]
            clause.sample_rate = sr  # type: ignore[attr-defined]
            r.next_time = start + duration  # type: ignore[attr-defined]
            if self.reply_starts == 1 and self.first_audio_t is None:
                self.first_audio_t = start
                self._mark("virtual.first_audio", start)

        task = asyncio.create_task(_chain())
        r.synth_chain = task
        r.tasks.extend([prefetch, task])

    def _sync_virtual_playback(self, now: float) -> None:
        r = self.reply
        if r is None:
            return
        for clause in r.clauses:
            sr = getattr(clause, "sample_rate", None)
            start = getattr(clause, "start_monotonic", None)
            if sr is None or start is None or clause.total_samples <= 0:
                continue
            duration = clause.total_samples / float(sr)
            elapsed = min(duration, max(0.0, now - float(start)))
            clause.played_samples = int(elapsed * sr)

    async def handle(self, ws: Any, msg: dict[str, Any], now: float) -> None:
        mtype = str(msg.get("type") or "")
        if mtype == "session.ready":
            self.session_ready.set()
            self._mark(mtype, now)
            return
        if mtype == "decision" and msg.get("name") == "ACT_SPEAK":
            if self.act_speak_t is None:
                self.act_speak_t = now
                self._mark("first.act_speak", now)
            elif self.yield_t is not None and self.followup_act_speak_t is None:
                self.followup_act_speak_t = now
                self._mark("followup.act_speak", now)
            return
        if mtype == "reply.start":
            self.reply_starts += 1
            self._new_reply(msg)
            if self.reply_starts == 1:
                self.first_reply_start_t = now
                self.first_reply_start.set()
                self._mark("first.reply_start", now, playback_id=msg.get("playback_id"))
            elif self.followup_reply_start_t is None:
                self.followup_reply_start_t = now
                self._mark("followup.reply_start", now, playback_id=msg.get("playback_id"))
            return
        if mtype == "reply.delta":
            if self.reply is not None:
                self.reply.text += str(msg.get("delta") or "")
                if self.reply_starts == 1 and self.yield_t is None:
                    self.delta_count_at_yield += 1
                    self.first_partial_text = self.reply.text
            return
        if mtype == "clause":
            r = self.reply or self._new_reply(msg)
            if not msg.get("playback_id"):
                r.text += str(msg.get("text") or "")
            self._add_clause(
                r,
                str(msg.get("text") or ""),
                list(msg.get("motions") or ()),
                msg.get("index") if isinstance(msg.get("index"), int) else None,
            )
            return
        if mtype == "reply.done":
            r = self.reply or self._new_reply(msg)
            r.text = str(msg.get("text") or r.text)
            r.done = True
            self._speak_clause(r)
            if self.reply_starts >= 2 and self.yield_t is not None:
                self.followup_reply_done_t = now
                self.followup_text = r.text
                self.followup_done.set()
                self._mark("followup.reply_done", now, text=r.text)
            return
        if mtype == "yield":
            self.yield_t = now
            self.yield_reason = str(msg.get("reason") or "")
            self.yield_playback_id = str(msg.get("playback_id") or "") or None
            self._sync_virtual_playback(now)
            heard = ""
            if self.reply is not None and self.yield_playback_id and self.reply.id == self.yield_playback_id:
                heard = bridge._spoken_prefix(self.reply)
            self.spoken_prefix = heard
            self.heard_any_audio = any(clause.played_samples > 0 for clause in (self.reply.clauses if self.reply else []))
            self._mark(
                "yield",
                now,
                reason=self.yield_reason,
                playback_id=self.yield_playback_id,
                spokenPrefix=heard,
                delta_count=self.delta_count_at_yield,
            )
            if self.yield_playback_id:
                await ws.send(
                    json.dumps(
                        {
                            "type": "playback.stopped",
                            "playback_id": self.yield_playback_id,
                            "spokenPrefix": heard,
                            "triggeredByYield": True,
                        },
                        ensure_ascii=False,
                    )
                )
            self._cancel_virtual_reply()
            return
        if mtype in ("session.recovered", "asr.error"):
            self.errors.append(json.dumps(msg, ensure_ascii=False))
            self._mark(mtype, now)
            return
        if mtype in ("listening.resumed", "playback.accepted", "playback.rejected"):
            self._mark(mtype, now)

    async def run(self, ws: Any) -> None:
        async for raw in ws:
            if isinstance(raw, str):
                await self.handle(ws, json.loads(raw), time.monotonic())


async def _stream_pcm(ws: Any, pcm: np.ndarray) -> None:
    n_frames = (pcm.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    padded = np.zeros(n_frames * FRAME_SAMPLES, dtype=np.float32)
    padded[: pcm.size] = pcm
    pcm16 = np.clip(np.rint(padded * 32767.0), -32768, 32767).astype("<i2")
    for idx in range(n_frames):
        await ws.send(pcm16[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES].tobytes())
        await asyncio.sleep(FRAME_S)


async def _send_silence_frame(ws: Any) -> None:
    await ws.send(np.zeros(FRAME_SAMPLES, dtype="<i2").tobytes())
    await asyncio.sleep(FRAME_S)


async def _audio_script(ws: Any, client: SimulatedStreamingClient, first: np.ndarray, barge: np.ndarray, delay_s: float) -> None:
    await _stream_pcm(ws, first)
    first_voice_end_t = time.monotonic()
    client.first_voice_end_t = first_voice_end_t

    deadline = time.monotonic() + 8.0
    while not client.first_reply_start.is_set():
        if time.monotonic() > deadline:
            raise TimeoutError("first reply never started")
        await _send_silence_frame(ws)

    assert client.first_reply_start_t is not None
    target = client.first_reply_start_t + delay_s
    while time.monotonic() < target:
        await ws.send(np.zeros(FRAME_SAMPLES, dtype="<i2").tobytes())
        await asyncio.sleep(min(FRAME_S, max(0.004, target - time.monotonic())))

    client.barge_onset_t = time.monotonic()
    await _stream_pcm(ws, barge)
    client.barge_end_t = time.monotonic()

    deadline = time.monotonic() + 14.0
    while not client.followup_done.is_set() and time.monotonic() < deadline:
        await _send_silence_frame(ws)


def _trial_result(client: SimulatedStreamingClient, delay_ms: int) -> dict[str, Any]:
    first_voice_end_t = client.first_voice_end_t
    prefix_incomplete = bool(INCOMPLETE_TAG_RE.search(client.spoken_prefix))
    onset_after_reply = _ms(client.barge_onset_t, client.first_reply_start_t)
    onset_after_speak = _ms(client.barge_onset_t, client.act_speak_t)
    yield_after_onset = _ms(client.yield_t, client.barge_onset_t)
    followup_ok = bool(client.followup_text.strip()) and not client.errors
    result = {
        "delay_target_ms": delay_ms,
        "act_speak_after_first_voice_end_ms": _ms(client.act_speak_t, first_voice_end_t),
        "reply_start_after_act_speak_ms": _ms(client.first_reply_start_t, client.act_speak_t),
        "barge_onset_after_reply_start_ms": onset_after_reply,
        "barge_onset_after_act_speak_ms": onset_after_speak,
        "first_audio_before_yield_ms": _ms(client.yield_t, client.first_audio_t),
        "yield_after_barge_onset_ms": yield_after_onset,
        "yield_after_reply_start_ms": _ms(client.yield_t, client.first_reply_start_t),
        "followup_act_speak_after_barge_end_ms": _ms(client.followup_act_speak_t, client.barge_end_t),
        "followup_reply_start_after_barge_end_ms": _ms(client.followup_reply_start_t, client.barge_end_t),
        "delta_count_at_yield": client.delta_count_at_yield,
        "in_gen_probe_token_interval": SessionConfig().in_gen_probe_token_interval,
        "yield_on_probe_interval_boundary": (
            client.delta_count_at_yield % max(1, SessionConfig().in_gen_probe_token_interval) == 0
        ),
        "yield_reason": client.yield_reason,
        "heard_any_audio": client.heard_any_audio,
        "spoken_prefix": client.spoken_prefix,
        "spoken_prefix_has_incomplete_tag": prefix_incomplete,
        "first_partial_text": client.first_partial_text,
        "followup_text": client.followup_text,
        "errors": client.errors,
        "timeline": client.timeline,
    }
    result["success"] = bool(
        client.yield_reason == "in_gen_barge_in"
        and onset_after_reply is not None
        and 100.0 <= onset_after_reply <= 250.0
        and yield_after_onset is not None
        and yield_after_onset <= MAX_IMMEDIATE_YIELD_MS
        and bool(client.spoken_prefix)
        and not prefix_incomplete
        and followup_ok
    )
    return result


async def _run_trial(user_pcms: tuple[np.ndarray, np.ndarray], delay_ms: int) -> dict[str, Any]:
    c = http.client.HTTPConnection("127.0.0.1", SRV_PORT, timeout=10.0)
    c.request("GET", "/v1/talk/default-prompt")
    r = c.getresponse()
    system_text = r.read().decode("utf-8")
    c.close()

    client = SimulatedStreamingClient(f"http://127.0.0.1:{SRV_PORT}")
    async with websockets.connect(f"ws://127.0.0.1:{SRV_PORT}/v1/duplex", max_size=None) as ws:
        reader = asyncio.create_task(client.run(ws))
        try:
            await ws.send(
                json.dumps(
                    {"type": "session.start", "pcm_format": "int16", "system_text": system_text, "history": []},
                    ensure_ascii=False,
                )
            )
            await asyncio.wait_for(client.session_ready.wait(), timeout=5.0)
            await _audio_script(ws, client, user_pcms[0], user_pcms[1], delay_ms / 1000.0)
        finally:
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass
    return _trial_result(client, delay_ms)


def _get_health(port: int) -> dict[str, Any]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    c.request("GET", "/health")
    r = c.getresponse()
    data = json.loads(r.read().decode("utf-8"))
    c.close()
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--delay-ms", type=int, default=180)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "report.json")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    speech = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "speech.cpp" / "current" / "speech.exe"
    voice = Path.home() / "dev" / "tofu" / "voice" / "tofu-v5-mf.voice.gguf"
    model = Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"
    mmproj = Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"
    probe_dir = V093 / "work" / "probe_bundles" / "v093_duplex_12b"
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    for path in (speech, voice, model, mmproj, probe_dir, python):
        if not path.exists():
            raise FileNotFoundError(path)

    env_gpu = os.environ.copy()
    env_gpu["GGML_VK_DISABLE_COOPMAT2"] = "1"
    env_srv = os.environ.copy()
    env_srv["PYTHONPATH"] = str(V093 / "src")

    tts_log = open(OUT_DIR / "tts.log", "wb")
    srv_log = open(OUT_DIR / "server.log", "wb")
    tts_proc = srv_proc = None
    try:
        print("Starting speech.exe TTS (GPU)...")
        tts_proc = subprocess.Popen(
            [
                str(speech), "serve", "irodori-tts-v5-mf:q8_0",
                "--device", "gpu", "--port", str(TTS_PORT),
                "--add-voice", f"tofu={voice}", "--voice", "tofu", "--steps", "4",
            ],
            stdout=tts_log, stderr=subprocess.STDOUT, env=env_gpu,
        )
        _wait_health(TTS_PORT, tts_proc, "TTS", timeout=180.0)

        print("Synthesizing first and barge-in user utterances...")
        user_pcms: list[np.ndarray] = []
        for idx, txt in enumerate((FIRST_USER_TEXT, BARGE_USER_TEXT), 1):
            st, wav, _ = _http_post_json(
                TTS_PORT,
                "/v1/audio/speech",
                {"input": txt, "voice": "tofu", "speed": 1.0, "seed": 300 + idx, "steps": 4, "response_format": "wav"},
            )
            if st != 200:
                raise RuntimeError(f"user synthesis failed: HTTP {st}")
            user_pcms.append(_wav_to_16k_norm(wav, target_dbfs=-24.0))
        print(f"  first={user_pcms[0].size / 16000:.2f}s barge={user_pcms[1].size / 16000:.2f}s")

        print("Starting tofu-duplex v0.9.3 server (GPU, input AGC on)...")
        srv_proc = subprocess.Popen(
            [
                str(python), "-m", "tofu_duplex.server",
                "--model", str(model), "--mmproj", str(mmproj), "--probe-dir", str(probe_dir),
                "--no-require-patched", "--backchannel-mode", "dynamic", "--input-agc",
                "--tts-url", f"http://127.0.0.1:{TTS_PORT}",
                "--port", str(SRV_PORT),
                "--log-dir", str(OUT_DIR / "server_log"),
            ],
            stdout=srv_log, stderr=subprocess.STDOUT, env=env_srv,
        )
        _wait_health(SRV_PORT, srv_proc, "tofu-duplex v0.9.3", timeout=180.0)
        health = _get_health(SRV_PORT)
        print(f"Server ready: input_agc_enabled={health.get('input_agc_enabled')}")

        trials = []
        for trial in range(1, max(1, args.trials) + 1):
            print(f"Running barge-in trial {trial}/{max(1, args.trials)}...")
            result = asyncio.run(_run_trial((user_pcms[0], user_pcms[1]), args.delay_ms))
            result["trial"] = trial
            trials.append(result)
            print(
                "  yield={reason} onset={onset}ms yield_after_onset={yonset}ms followup={followup}".format(
                    reason=result["yield_reason"] or "<none>",
                    onset=result["barge_onset_after_reply_start_ms"],
                    yonset=result["yield_after_barge_onset_ms"],
                    followup="ok" if result["followup_text"] else "missing",
                )
            )
            print(f"  spokenPrefix={result['spoken_prefix']!r} followup={result['followup_text']!r}")

        report = {
            "first_user_text": FIRST_USER_TEXT,
            "barge_user_text": BARGE_USER_TEXT,
            "input_agc_enabled": health.get("input_agc_enabled"),
            "trials": trials,
            "successes": sum(1 for t in trials if t["success"]),
        }
        report["pass"] = bool(report["input_agc_enabled"] and trials and all(t["success"] for t in trials))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.out}; pass={report['pass']} ({report['successes']}/{len(trials)})")
        return 0 if report["pass"] else 1
    finally:
        for p in (srv_proc, tts_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        tts_log.close()
        srv_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
