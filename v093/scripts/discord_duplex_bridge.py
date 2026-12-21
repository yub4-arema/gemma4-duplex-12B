"""Full-duplex Discord voice bridge for `tofu-duplex` v0.9.3.

Captures the partner's voice directly from Discord via Tofu's WASAPI process-loopback CLI
(`audio-capture.exe --rate 16000 --pad-ms 40 --process-name Discord`) and plays Tofu's
synthesized replies and dynamic backchannels straight into a virtual cable / output device
(default: `CABLE Input (VB-Audio Virtual Cable)` -> Discord mic `CABLE Output`).
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass, field
import http.client
import io
import json
import math
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import wave

import numpy as np
import sounddevice as sd
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex.audio_dsp import StreamingAGC  # noqa: E402
from tofu_duplex.tags import strip_all_tags  # noqa: E402

DEFAULT_CAPTURE_EXE = Path.home() / "dev" / "tofu" / "Tofu" / "apps" / "aituber" / "tools" / "audio-capture" / "bin" / "audio-capture.exe"
MIN_SPOKEN_CHARS = 4
VOICE_DBFS = -45.0
CAPTURE_RATE = 16000
CAPTURE_CHUNK_SAMPLES = 640  # 40 ms @ 16 kHz (matches talk_ui.html)
CAPTURE_CHUNK_BYTES = CAPTURE_CHUNK_SAMPLES * 2


def _find_output_device(name_hint: str) -> tuple[int, dict[str, Any]]:
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    if not name_hint or name_hint.lower() == "default":
        default_out = sd.default.device[1]
        if default_out is None or default_out < 0:
            raise RuntimeError("No default output audio device found")
        return int(default_out), dict(devices[int(default_out)])

    needle = name_hint.lower()
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_output_channels", 0)) <= 0:
            continue
        dev_name = str(dev.get("name", ""))
        if needle not in dev_name.lower():
            continue
        api_name = str(hostapis[int(dev["hostapi"])]["name"])
        # Prefer WASAPI for lowest latency and exact 48 kHz match with Irodori-TTS.
        rank = 0 if "WASAPI" in api_name else (1 if "DirectSound" in api_name else 2)
        candidates.append((rank, idx, dict(dev)))
    if not candidates:
        available = [
            f"  [{i}] {d['name']} ({hostapis[int(d['hostapi'])]['name']})"
            for i, d in enumerate(devices)
            if int(d.get("max_output_channels", 0)) > 0
        ]
        raise RuntimeError(f"Output device matching {name_hint!r} not found. Available:\n" + "\n".join(available))
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, best_idx, best_dev = candidates[0]
    return best_idx, best_dev


def _decode_wav_mono(data: bytes) -> tuple[np.ndarray, int]:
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
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr.astype(np.float32, copy=False), sr


def _resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    dst_len = max(1, int(round(pcm.size * (dst_sr / src_sr))))
    x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)


@dataclass
class ClausePlayState:
    parts: list[str]
    motions: list[str] = field(default_factory=list)
    total_samples: int = 0
    played_samples: int = 0
    started: bool = False


class RealtimeAudioOutput:
    """Low-latency continuous output stream supporting instant barge-in cancellation."""

    def __init__(self, device_idx: int, sample_rate: int, channels: int = 2) -> None:
        self.device_idx = device_idx
        self.sample_rate = sample_rate
        self.channels = max(1, min(2, channels))
        self._lock = threading.Lock()
        self._reply_queue: deque[tuple[str, ClausePlayState, np.ndarray, int]] = deque()
        self._bc_pcm: np.ndarray | None = None
        self._bc_pos = 0
        self._bc_gen = 0
        self._on_first_sample: Any = None
        self._on_clause_start: Any = None
        self._stream = sd.OutputStream(
            device=device_idx,
            samplerate=sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=480,  # 10 ms @ 48 kHz
            latency="low",
            callback=self._callback,
        )

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass

    def enqueue_reply(
        self,
        reply_id: str,
        clause: ClausePlayState,
        pcm: np.ndarray,
        src_sr: int,
        *,
        on_first_sample: Any = None,
        on_clause_start: Any = None,
    ) -> None:
        mono = _resample_linear(pcm, src_sr, self.sample_rate)
        if mono.size == 0:
            return
        with self._lock:
            clause.total_samples = int(mono.size)
            self._reply_queue.append((reply_id, clause, mono, 0))
            if on_first_sample is not None:
                self._on_first_sample = on_first_sample
            if on_clause_start is not None:
                self._on_clause_start = on_clause_start

    def play_backchannel(self, pcm: np.ndarray, src_sr: int, expected_gen: int) -> None:
        mono = _resample_linear(pcm, src_sr, self.sample_rate)
        if mono.size == 0:
            return
        with self._lock:
            if expected_gen != self._bc_gen or self._reply_queue:
                return
            self._bc_pcm = mono
            self._bc_pos = 0

    def cancel_reply(self, reply_id: str | None = None) -> None:
        with self._lock:
            if reply_id is None:
                self._reply_queue.clear()
            else:
                self._reply_queue = deque(item for item in self._reply_queue if item[0] != reply_id)
            self._on_first_sample = None
            self._on_clause_start = None

    def cancel_backchannel(self) -> int:
        with self._lock:
            self._bc_gen += 1
            self._bc_pcm = None
            self._bc_pos = 0
            return self._bc_gen

    def current_bc_gen(self) -> int:
        with self._lock:
            return self._bc_gen

    def remaining_reply_ms(self, reply_id: str) -> float:
        with self._lock:
            rem_samples = sum(
                max(0, pcm.size - offset) for rid, _cl, pcm, offset in self._reply_queue if rid == reply_id
            )
            return rem_samples * 1000.0 / max(1, self.sample_rate)

    def has_pending_reply(self, reply_id: str) -> bool:
        with self._lock:
            return any(item[0] == reply_id for item in self._reply_queue)

    def _callback(self, outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
        mix = np.zeros(frames, dtype=np.float32)
        first_cb = None
        clause_cbs: list[tuple[Any, ClausePlayState]] = []

        with self._lock:
            # 1. Reply audio
            pos = 0
            while pos < frames and self._reply_queue:
                rid, clause, pcm, offset = self._reply_queue[0]
                if not clause.started:
                    clause.started = True
                    if self._on_first_sample is not None:
                        first_cb = self._on_first_sample
                        self._on_first_sample = None
                    if self._on_clause_start is not None:
                        clause_cbs.append((self._on_clause_start, clause))
                take = min(frames - pos, pcm.size - offset)
                mix[pos : pos + take] += pcm[offset : offset + take]
                offset += take
                clause.played_samples += take
                pos += take
                if offset >= pcm.size:
                    self._reply_queue.popleft()
                else:
                    self._reply_queue[0] = (rid, clause, pcm, offset)

            # 2. Backchannel audio (only when not replying)
            if self._bc_pcm is not None and not self._reply_queue:
                take = min(frames, self._bc_pcm.size - self._bc_pos)
                mix[:take] += self._bc_pcm[self._bc_pos : self._bc_pos + take] * 0.90
                self._bc_pos += take
                if self._bc_pos >= self._bc_pcm.size:
                    self._bc_pcm = None
                    self._bc_pos = 0

        np.clip(mix, -0.98, 0.98, out=mix)
        for ch in range(self.channels):
            outdata[:, ch] = mix

        if first_cb is not None:
            try:
                first_cb()
            except Exception:
                pass
        for cb, cl in clause_cbs:
            try:
                cb(cl)
            except Exception:
                pass


@dataclass
class ActiveReply:
    id: str
    text: str = ""
    short: list[str] = field(default_factory=list)
    short_is_first: bool = False
    pending_motions: list[str] = field(default_factory=list)
    clauses: list[ClausePlayState] = field(default_factory=list)
    tasks: list[asyncio.Task[None]] = field(default_factory=list)
    synth_chain: asyncio.Task[None] | None = None
    done: bool = False
    cancelled: bool = False
    heard_any: bool = False
    voice_end_at: float = 0.0


_TAG_SPAN_RE = re.compile(r"\[[^\]\r\n]*\]|<[^>\r\n]*>")


def _slice_tag_safe(segment: str, share: float) -> str:
    """Slice `segment` by spoken-character ratio without ever cutting inside a `[...]` or `<...>` tag."""
    if share >= 1.0:
        return segment
    if share <= 0.0:
        return ""
    plain = strip_all_tags(segment)
    keep_chars = int(round(len(plain) * share))
    if keep_chars <= 0:
        return ""
    out: list[str] = []
    seen = 0
    idx = 0
    n = len(segment)
    while idx < n and seen < keep_chars:
        m = _TAG_SPAN_RE.match(segment, idx)
        if m:
            out.append(m.group(0))
            idx = m.end()
            continue
        ch = segment[idx]
        out.append(ch)
        if not ch.isspace():
            seen += 1
        idx += 1
    result = "".join(out)
    return result if strip_all_tags(result).strip() else ""


def _spoken_prefix(reply: ActiveReply) -> str:
    end = 0
    parts_out: list[str] = []
    for clause in reply.clauses:
        if clause.total_samples <= 0 or clause.played_samples <= 0:
            break
        share = min(1.0, max(0.0, clause.played_samples / clause.total_samples))
        if not clause.parts:
            continue
        pos = reply.text.find(clause.parts[0], end)
        if pos < 0:
            break
        to = pos
        for part in clause.parts:
            found = reply.text.find(part, to)
            if found < 0:
                break
            to = found + len(part)
        if pos > end:
            parts_out.append(reply.text[end:pos])
        seg = reply.text[pos:to]
        if share >= 1.0:
            parts_out.append(seg)
            end = to
        else:
            sliced = _slice_tag_safe(seg, share)
            if sliced:
                parts_out.append(sliced)
            else:
                # Interrupted before any audible spoken character of this clause was heard.
                break
            end = to
            break
    joined = "".join(parts_out)
    return joined if strip_all_tags(joined).strip() else ""


def _http_get_text(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as res:
        return res.read().decode("utf-8")


_BRIDGE_HTTP_TLS = threading.local()


def _http_post_tts(
    base_url: str,
    text: str,
    *,
    speed: float,
    steps: int | None = None,
    motions: list[str] | None = None,
    timeout: float = 30.0,
    is_first_clause: bool = False,
    clause_index: int | None = None,
) -> bytes | None:
    body: dict[str, Any] = {"text": text, "speed": speed}
    if steps is not None:
        body["steps"] = steps
    if motions:
        body["motions"] = motions
    if is_first_clause:
        body["is_first_clause"] = True
        body["clause_index"] = 0 if clause_index is None else clause_index
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    parsed = urllib.parse.urlsplit(base_url)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    full_path = f"{parsed.path.rstrip('/')}/v1/tts"
    key = (scheme, host, port)
    conns: dict[tuple[str, str, int], http.client.HTTPConnection] = getattr(_BRIDGE_HTTP_TLS, "conns", None)
    if conns is None:
        conns = {}
        _BRIDGE_HTTP_TLS.conns = conns

    for attempt in range(2):
        conn = conns.get(key)
        if conn is None:
            cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            conn = cls(host, port, timeout=timeout)
            conns[key] = conn
        try:
            conn.request(
                "POST",
                full_path,
                body=payload,
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            res = conn.getresponse()
            data = res.read()
            if res.will_close:
                conn.close()
                conns.pop(key, None)
            if res.status == 204:
                return None
            if res.status >= 400:
                raise urllib.error.HTTPError(
                    f"{base_url.rstrip('/')}/v1/tts", res.status, f"HTTP {res.status}", hdrs=None, fp=io.BytesIO(data)
                )
            return data
        except (http.client.HTTPException, OSError):
            try:
                conn.close()
            except Exception:
                pass
            conns.pop(key, None)
            if attempt == 1:
                raise
    return None


class DiscordDuplexBridge:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.http_base = args.server_url.rstrip("/")
        self.ws_url = re.sub(r"^http", "ws", self.http_base) + "/v1/duplex"
        self.reply: ActiveReply | None = None
        self.last_voice_at = 0.0
        self.ws: Any = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._stop_event = asyncio.Event()
        self.agc = StreamingAGC(
            enabled=bool(args.agc),
            fixed_gain_db=float(args.input_gain_db),
            target_dbfs=float(args.target_dbfs),
            max_gain_db=float(args.max_gain_db),
        )

        out_idx, out_dev = _find_output_device(args.output_device)
        self.out_name = str(out_dev["name"])
        self.output = RealtimeAudioOutput(
            out_idx,
            int(out_dev["default_samplerate"]),
            int(out_dev["max_output_channels"]),
        )
        self.monitor: RealtimeAudioOutput | None = None
        if args.monitor_device:
            mon_idx, mon_dev = _find_output_device(args.monitor_device)
            self.monitor = RealtimeAudioOutput(
                mon_idx,
                int(mon_dev["default_samplerate"]),
                int(mon_dev["max_output_channels"]),
            )

    def _log(self, tag: str, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {tag:<8s} {msg}", flush=True)

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self.ws is not None:
            await self.ws.send(json.dumps(payload, ensure_ascii=False))

    def _cancel_reply(self) -> None:
        self.output.cancel_backchannel()
        if self.monitor:
            self.monitor.cancel_backchannel()
        if self.reply is None:
            return
        self.reply.cancelled = True
        self.output.cancel_reply(self.reply.id)
        if self.monitor:
            self.monitor.cancel_reply(self.reply.id)
        for task in self.reply.tasks:
            task.cancel()
        self.reply = None

    def _new_reply(self, msg: dict[str, Any]) -> ActiveReply:
        self._cancel_reply()
        rid = str(msg.get("playback_id") or f"u{msg.get('utterance_id', 0)}")
        self.reply = ActiveReply(id=rid, voice_end_at=self.last_voice_at)
        return self.reply

    def _add_clause(self, r: ActiveReply, piece: str, motions: list[str], clause_index: int | None = None) -> None:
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
        visible = "".join(ch for ch in strip_all_tags("".join(r.short)) if ch.isalnum())
        if len(visible) >= MIN_SPOKEN_CHARS:
            self._speak_clause(r)

    def _speak_clause(self, r: ActiveReply) -> None:
        if not r.short or r.cancelled:
            return
        parts = list(r.short)
        motions = list(r.pending_motions)
        r.short.clear()
        r.pending_motions.clear()
        text = "".join(parts)
        is_first_clause = r.short_is_first
        r.short_is_first = False
        clause = ClausePlayState(parts=parts, motions=motions)
        r.clauses.append(clause)

        # Prefetch TTS concurrently while preserving playback order via synth_chain.
        prefetch = asyncio.create_task(
            asyncio.to_thread(
                _http_post_tts,
                self.http_base,
                text,
                speed=self.args.speed,
                steps=None if is_first_clause else self.args.steps,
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
                    self._log("TTS-ERR", f"{exc}")
                return
            if wav is None or r.cancelled:
                return
            pcm, sr = _decode_wav_mono(wav)

            def _on_first() -> None:
                if r.heard_any or r.cancelled or self.loop is None:
                    return
                r.heard_any = True
                if r.voice_end_at > 0:
                    ttfa_ms = round((time.monotonic() - r.voice_end_at) * 1000)
                    self.loop.call_soon_threadsafe(
                        lambda: self._log("TTFA", f"{ttfa_ms} ms ({r.id})")
                    )
                    self.loop.call_soon_threadsafe(
                        lambda: asyncio.create_task(
                            self._send_json(
                                {"type": "client.metric", "event": "ttfa", "ttfa_ms": ttfa_ms, "playback_id": r.id}
                            )
                        )
                    )

            def _on_clause(cl: ClausePlayState) -> None:
                if cl.motions and self.loop is not None:
                    mot = cl.motions[-1]
                    self.loop.call_soon_threadsafe(lambda: self._log("MOTION", mot))

            self.output.enqueue_reply(
                r.id,
                clause,
                pcm,
                sr,
                on_first_sample=_on_first if not r.heard_any else None,
                on_clause_start=_on_clause if clause.motions else None,
            )
            if self.monitor is not None:
                self.monitor.enqueue_reply(r.id, ClausePlayState(parts=[]), pcm, sr)

        task = asyncio.create_task(_chain())
        r.synth_chain = task
        r.tasks.extend([prefetch, task])

    async def _finish_reply(self, r: ActiveReply) -> None:
        if r.synth_chain is not None:
            try:
                await r.synth_chain
            except asyncio.CancelledError:
                return
        # Return to LISTENING as the final trimmed post-roll fade-out finishes (~80 ms) so the
        # model is already listening the instant the last spoken syllable ends.
        while self.reply is r and not r.cancelled and self.output.remaining_reply_ms(r.id) > 80.0:
            await asyncio.sleep(0.015)
        if self.reply is not r or r.cancelled:
            return
        self.reply = None
        await self._send_json(
            {
                "type": "playback.stopped",
                "playback_id": r.id,
                "spokenPrefix": r.text,
                "triggeredByYield": False,
            }
        )

    async def _play_backchannel(self, text: str) -> None:
        if not text or self.reply is not None:
            return
        gen = self.output.cancel_backchannel()
        if self.monitor:
            self.monitor.cancel_backchannel()
        bc_speed = min(1.6, self.args.speed * 1.15)
        try:
            wav = await asyncio.to_thread(
                _http_post_tts,
                self.http_base,
                text,
                speed=bc_speed,
                steps=self.args.steps,
            )
        except Exception as exc:
            self._log("BC-ERR", str(exc))
            return
        if wav is None or self.reply is not None or gen != self.output.current_bc_gen():
            return
        pcm, sr = _decode_wav_mono(wav)
        self.output.play_backchannel(pcm, sr, gen)
        if self.monitor:
            self.monitor.play_backchannel(pcm, sr, gen)

    async def _handle_message(self, raw: str) -> None:
        msg = json.loads(raw)
        mtype = msg.get("type")
        if mtype == "session.ready":
            self._log("READY", f"ws connected -> output={self.out_name}")
        elif mtype == "reply.start":
            self.output.cancel_backchannel()
            if self.monitor:
                self.monitor.cancel_backchannel()
            self._new_reply(msg)
        elif mtype == "reply.delta":
            if self.reply is not None:
                self.reply.text += str(msg.get("delta") or "")
        elif mtype == "clause":
            r = self.reply or self._new_reply(msg)
            if not msg.get("playback_id"):
                r.text += str(msg.get("text") or "")
            self._add_clause(
                r,
                str(msg.get("text") or ""),
                list(msg.get("motions") or ()),
                msg.get("index") if isinstance(msg.get("index"), int) else None,
            )
        elif mtype == "reply.done":
            r = self.reply or self._new_reply(msg)
            r.text = str(msg.get("text") or r.text)
            r.done = True
            reason = f" ({msg['reason']})" if msg.get("reason") else ""
            self._log("TOFU", f"{r.text}{reason}")
            self._speak_clause(r)
            task = asyncio.create_task(self._finish_reply(r))
            r.tasks.append(task)
        elif mtype == "backchannel":
            text = str(msg.get("text") or "")
            if text and self.reply is None:
                lat = msg.get("latency_ms")
                lat_str = f" ({lat:.0f}ms)" if isinstance(lat, (int, float)) else ""
                self._log("NOD", f"{text}{lat_str}")
                if msg.get("dynamic"):
                    asyncio.create_task(self._play_backchannel(text))
        elif mtype == "yield":
            pid = msg.get("playback_id")
            if pid:
                heard = _spoken_prefix(self.reply) if (self.reply and self.reply.id == pid) else ""
                self._log("YIELD", f"stopped ({pid}) heard={strip_all_tags(heard)!r}")
                await self._send_json(
                    {
                        "type": "playback.stopped",
                        "playback_id": pid,
                        "spokenPrefix": heard,
                        "triggeredByYield": True,
                    }
                )
            else:
                self._log("YIELD", "interrupted before audio")
            self._cancel_reply()
        elif mtype == "transcript.ready":
            self._log("USER", str(msg.get("text") or ""))
        elif mtype == "session.recovered":
            self._log("RECOVER", str(msg.get("during") or ""))
            self._cancel_reply()

    def _spawn_capture(self) -> subprocess.Popen[bytes]:
        exe = Path(self.args.capture_exe)
        if not exe.is_file():
            raise FileNotFoundError(f"audio-capture.exe not found: {exe}")
        cmd = [str(exe), "--rate", str(CAPTURE_RATE), "--pad-ms", str(self.args.pad_ms)]
        if self.args.source == "discord":
            cmd += ["--process-name", self.args.process_name]
        else:
            cmd += ["--mic"]
            if self.args.mic_name:
                cmd += [self.args.mic_name]
        self._log("CAPTURE", " ".join(cmd))
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        if self.args.system_file:
            system_text = Path(self.args.system_file).read_text(encoding="utf-8")
        else:
            system_text = await asyncio.to_thread(_http_get_text, f"{self.http_base}/v1/talk/default-prompt")

        self.output.start()
        if self.monitor:
            self.monitor.start()

        cap = self._spawn_capture()
        assert cap.stdout is not None and cap.stderr is not None

        pcm_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=64)

        def _read_stderr() -> None:
            assert cap.stderr is not None
            for line in iter(cap.stderr.readline, b""):
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self._log("CAPTURE", text)

        def _read_stdout() -> None:
            assert cap.stdout is not None
            buf = bytearray()
            try:
                while True:
                    chunk = cap.stdout.read(CAPTURE_CHUNK_BYTES)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= CAPTURE_CHUNK_BYTES:
                        piece = bytes(buf[:CAPTURE_CHUNK_BYTES])
                        del buf[:CAPTURE_CHUNK_BYTES]
                        try:
                            pcm_queue.put_nowait(piece)
                        except queue.Full:
                            try:
                                pcm_queue.get_nowait()
                            except queue.Empty:
                                pass
                            pcm_queue.put_nowait(piece)
            finally:
                pcm_queue.put(None)

        threading.Thread(target=_read_stderr, daemon=True).start()
        threading.Thread(target=_read_stdout, daemon=True).start()

        try:
            async with websockets.connect(self.ws_url, max_size=None) as ws:
                self.ws = ws
                await self._send_json(
                    {
                        "type": "session.start",
                        "pcm_format": "int16",
                        "system_text": system_text,
                        "history": [],
                    }
                )

                async def _send_audio() -> None:
                    while not self._stop_event.is_set():
                        piece = await asyncio.to_thread(pcm_queue.get)
                        if piece is None:
                            self._log("CAPTURE", "stream ended")
                            self._stop_event.set()
                            return
                        samples = np.frombuffer(piece, dtype="<i2").astype(np.float32) / 32768.0
                        if self.agc.enabled or self.agc.fixed_gain_db != 0.0:
                            samples = self.agc.process(samples)
                            piece = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2").tobytes()
                        rms = float(np.sqrt(np.mean(samples * samples)))
                        dbfs = 20.0 * math.log10(max(rms, 1e-6))
                        if self.reply is None and dbfs > VOICE_DBFS:
                            self.last_voice_at = time.monotonic()
                        await ws.send(piece)

                async def _recv_events() -> None:
                    async for raw in ws:
                        if isinstance(raw, str):
                            await self._handle_message(raw)
                        if self._stop_event.is_set():
                            return

                send_task = asyncio.create_task(_send_audio())
                recv_task = asyncio.create_task(_recv_events())
                stop_task = asyncio.create_task(self._stop_event.wait())
                done, pending = await asyncio.wait(
                    {send_task, recv_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            raise exc
        finally:
            self._cancel_reply()
            self.output.close()
            if self.monitor:
                self.monitor.close()
            if cap.poll() is None:
                cap.terminate()
                try:
                    cap.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    cap.kill()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Discord full-duplex audio bridge for tofu-duplex v0.9.3")
    ap.add_argument("--server-url", default="http://127.0.0.1:8083")
    ap.add_argument("--source", choices=("discord", "mic"), default="discord")
    ap.add_argument("--process-name", default="Discord")
    ap.add_argument("--mic-name", default="")
    ap.add_argument("--capture-exe", default=str(DEFAULT_CAPTURE_EXE))
    ap.add_argument("--pad-ms", type=int, default=20)
    ap.add_argument("--output-device", default="CABLE Input", help="Output device substring, or 'default'")
    ap.add_argument("--monitor-device", default="", help="Optional second output device for local monitoring")
    ap.add_argument("--speed", type=float, default=1.05)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--system-file", default="")
    ap.add_argument(
        "--agc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Client-side noise-gated input AGC (off by default; the server applies its shared input AGC).",
    )
    ap.add_argument("--input-gain-db", type=float, default=0.0, help="Fixed input gain in dB before AGC.")
    ap.add_argument("--target-dbfs", type=float, default=-24.0, help="AGC target active speech RMS (dBFS).")
    ap.add_argument("--max-gain-db", type=float, default=26.0, help="AGC maximum boost in dB.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    bridge = DiscordDuplexBridge(args)

    def _on_signal(_signum: int, _frame: Any) -> None:
        if bridge.loop is not None:
            bridge.loop.call_soon_threadsafe(bridge._stop_event.set)

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    try:
        asyncio.run(bridge.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
