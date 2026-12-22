"""Backend-neutral TTS synthesis pipeline with prefetch caching and GPU yield control."""

from __future__ import annotations

from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from dataclasses import dataclass, replace
import http.client
import io
import json
import logging
import threading
import time
from typing import Any, Protocol
import urllib.error
import urllib.parse

from .audio_dsp import trim_wav_silence
from .tags import prepare_speech

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TtsSynthRequest:
    text: str
    spoken_text: str
    speed: float = 1.0
    instructions: str | None = None
    motions: tuple[str, ...] = ()
    steps: int | None = None
    is_first_clause: bool = False
    clause_index: int | None = None


@dataclass(frozen=True)
class TtsSynthResult:
    wav_bytes: bytes
    spoken_text: str
    instructions: str | None
    elapsed_ms: int
    cache_hit: bool = False
    backend_name: str = ""


class TtsBackend(Protocol):
    name: str
    supports_voice_tags: bool
    supports_instructions: bool

    def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes: ...


class _KeepAliveHttpClient:
    """Per-thread keep-alive HTTP(S) POST client with one reconnect retry."""

    def __init__(self, base_url: str) -> None:
        normalized = base_url if "://" in base_url else f"http://{base_url}"
        parsed = urllib.parse.urlsplit(normalized)
        self._scheme = (parsed.scheme or "http").lower()
        if self._scheme not in ("http", "https"):
            raise ValueError(f"unsupported TTS base URL scheme: {self._scheme}")
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._local = threading.local()
        self._all_lock = threading.Lock()
        self._all_connections: set[http.client.HTTPConnection] = set()

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        conns: dict[tuple[str, str, int], http.client.HTTPConnection] | None = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        key = (self._scheme, self._host, self._port)
        conn = conns.get(key)
        if conn is not None and float(getattr(conn, "timeout", timeout)) != float(timeout):
            self._close_and_forget(conn)
            conns.pop(key, None)
            conn = None
        if conn is None:
            cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
            conn = cls(self._host, self._port, timeout=timeout)
            conns[key] = conn
            with self._all_lock:
                self._all_connections.add(conn)
        return conn

    def _close_and_forget(self, conn: http.client.HTTPConnection) -> None:
        with self._all_lock:
            self._all_connections.discard(conn)
        try:
            conn.close()
        except Exception:
            pass

    def _drop_connection(self) -> None:
        conns: dict[tuple[str, str, int], http.client.HTTPConnection] | None = getattr(self._local, "conns", None)
        if not conns:
            return
        key = (self._scheme, self._host, self._port)
        conn = conns.pop(key, None)
        if conn is not None:
            self._close_and_forget(conn)

    def post(
        self,
        path: str,
        payload: bytes,
        timeout: float = 60.0,
        *,
        query: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, bytes]:
        if not path.startswith("/"):
            path = "/" + path
        if query:
            encoded = urllib.parse.urlencode(query, doseq=True)
            if encoded:
                path += ("&" if "?" in path else "?") + encoded
        full_path = f"{self._base_path}{path}" or "/"
        request_headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        if headers:
            request_headers.update(headers)

        for attempt in range(2):
            conn = self._connection(timeout)
            try:
                conn.request("POST", full_path, body=payload, headers=request_headers)
                res = conn.getresponse()
                data = res.read()
                if res.will_close:
                    self._drop_connection()
                return res.status, data
            except (http.client.HTTPException, OSError):
                self._drop_connection()
                if attempt == 1:
                    raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        with self._all_lock:
            conns = list(self._all_connections)
            self._all_connections.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


def _raise_http_error(base_url: str, path: str, status: int, data: bytes) -> None:
    url = f"{base_url.rstrip('/')}{path}"
    raise urllib.error.HTTPError(url, status, f"HTTP {status}", hdrs=None, fp=io.BytesIO(data))


class IrodoriTtsBackend:
    name = "irodori"
    supports_voice_tags = True
    supports_instructions = True

    def __init__(
        self,
        base_url: str,
        voice: str = "tofu",
        seed: int = 2,
        default_steps: int = 4,
        first_clause_steps: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.voice = voice
        self.seed = int(seed)
        self.default_steps = int(default_steps)
        self.first_clause_steps = int(first_clause_steps)
        self._http = _KeepAliveHttpClient(base_url)

    def resolve_steps(self, steps: int | None, is_first_clause: bool) -> int:
        if steps is not None:
            return int(steps)
        return self.first_clause_steps if is_first_clause else self.default_steps

    def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes:
        steps = self.resolve_steps(req.steps, req.is_first_clause)
        speeds = [float(req.speed)]
        if float(req.speed) != 1.0:
            speeds.append(1.0)
        # Irodori-TTS v5 MF occasionally under-predicts duration on unpunctuated Japanese clauses
        # (e.g. when a trailing `[motion:nod]` stripped the final period), hard-cutting the last
        # syllable. Appending a single normal `。` only when no trailing punctuation exists prevents
        # tail clipping without introducing the hallucinated syllables that `、。` caused.
        input_text = req.spoken_text
        if input_text and input_text[-1] not in "。！？!?、,.…~〜":
            input_text = input_text + "。"
        for attempt, rate in enumerate(speeds):
            body: dict[str, Any] = {
                "input": input_text,
                "voice": self.voice,
                "speed": rate,
                "seed": self.seed,
                "steps": steps,
                "response_format": "wav",
            }
            if req.instructions:
                body["instructions"] = req.instructions
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            status, data = self._http.post("/v1/audio/speech", payload, timeout)
            if status == 200:
                return data
            if status == 400 and attempt == 0 and len(speeds) > 1:
                continue
            _raise_http_error(self.base_url, "/v1/audio/speech", status, data)
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._http.close()


class OpenAICompatTtsBackend:
    name = "openai"
    supports_voice_tags = False
    supports_instructions = False

    def __init__(self, base_url: str, model: str = "tts-1", voice: str = "alloy", response_format: str = "wav") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.voice = voice
        self.response_format = response_format
        self._http = _KeepAliveHttpClient(base_url)

    def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes:
        body = {
            "model": self.model,
            "input": req.spoken_text,
            "voice": self.voice,
            "speed": float(req.speed),
            "response_format": self.response_format,
        }
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        status, data = self._http.post("/v1/audio/speech", payload, timeout)
        if status == 200:
            return data
        _raise_http_error(self.base_url, "/v1/audio/speech", status, data)
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._http.close()


class VoicevoxTtsBackend:
    name = "voicevox"
    supports_voice_tags = False
    supports_instructions = False

    def __init__(self, base_url: str, speaker: int = 1) -> None:
        self.base_url = base_url.rstrip("/")
        self.speaker = int(speaker)
        self._http = _KeepAliveHttpClient(base_url)

    def synthesize(self, req: TtsSynthRequest, timeout: float = 60.0) -> bytes:
        query = {"text": req.spoken_text, "speaker": self.speaker}
        status, data = self._http.post("/audio_query", b"", timeout, query=query)
        if status != 200:
            _raise_http_error(self.base_url, "/audio_query", status, data)
        audio_query = json.loads(data.decode("utf-8"))
        if not isinstance(audio_query, dict):
            raise ValueError("VOICEVOX /audio_query returned a non-object JSON payload")
        audio_query["speedScale"] = float(req.speed)
        payload = json.dumps(audio_query, ensure_ascii=False).encode("utf-8")
        status, wav = self._http.post("/synthesis", payload, timeout, query={"speaker": self.speaker})
        if status != 200:
            _raise_http_error(self.base_url, "/synthesis", status, wav)
        return wav

    def close(self) -> None:
        self._http.close()


def create_tts_backend(
    kind: str,
    base_url: str,
    *,
    voice: str = "tofu",
    model: str = "tts-1",
    speaker: int = 1,
    default_steps: int = 4,
    first_clause_steps: int = 4,
) -> TtsBackend:
    normalized = kind.strip().lower()
    if normalized == "irodori":
        return IrodoriTtsBackend(
            base_url,
            voice=voice,
            default_steps=default_steps,
            first_clause_steps=first_clause_steps,
        )
    if normalized == "openai":
        return OpenAICompatTtsBackend(base_url, model=model, voice=voice)
    if normalized == "voicevox":
        return VoicevoxTtsBackend(base_url, speaker=speaker)
    raise ValueError(f"unknown TTS backend kind: {kind}")


class FirstClauseGpuGate:
    """One-shot generation gate used to yield the shared GPU during first-clause TTS."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._event = threading.Event()
        self._event.set()
        self._lock = threading.Lock()
        self._generation = 0
        self._active_generation: int | None = None

    def begin_first_clause(self) -> int:
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._active_generation = gen
            self._event.clear()
            return gen

    def finish_first_clause(self, gen: int) -> None:
        with self._lock:
            if self._active_generation != gen:
                return
            self._active_generation = None
            self._event.set()

    def wait_if_active(self, timeout_ms: float = 160.0) -> float:
        if not self.enabled:
            return 0.0
        with self._lock:
            active = self._active_generation is not None
        if not active:
            return 0.0
        started = time.monotonic()
        self._event.wait(max(0.0, float(timeout_ms)) / 1000.0)
        return (time.monotonic() - started) * 1000.0

    def cancel_all(self) -> None:
        with self._lock:
            self._active_generation = None
            self._event.set()


_CacheKey = tuple[str, str, float, int | None]


def _completed_future(value: TtsSynthResult | None) -> Future[TtsSynthResult | None]:
    fut: Future[TtsSynthResult | None] = Future()
    fut.set_result(value)
    return fut


class TtsPipeline:
    def __init__(
        self,
        backend: TtsBackend,
        trim_silence: bool = True,
        pre_roll_ms: float = 20.0,
        post_roll_ms: float = 210.0,
        comma_post_roll_ms: float | None = 100.0,
        sentence_post_roll_ms: float | None = None,
        fade_in_ms: float = 3.0,
        fade_out_ms: float = 10.0,
        shares_gpu: bool = True,
        gpu_yield_max_ms: float = 160.0,
        cache_ttl_s: float = 30.0,
        max_workers: int = 2,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.backend = backend
        self.trim_silence = bool(trim_silence)
        self.pre_roll_ms = float(pre_roll_ms)
        self.post_roll_ms = float(post_roll_ms)
        self.comma_post_roll_ms = None if comma_post_roll_ms is None else float(comma_post_roll_ms)
        self.sentence_post_roll_ms = None if sentence_post_roll_ms is None else float(sentence_post_roll_ms)
        self.fade_in_ms = float(fade_in_ms)
        self.fade_out_ms = float(fade_out_ms)
        self.shares_gpu = bool(shares_gpu)
        self.gpu_yield_max_ms = float(gpu_yield_max_ms)
        self.cache_ttl_s = float(cache_ttl_s)
        self.gpu_gate = FirstClauseGpuGate(enabled=self.shares_gpu)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tofu-tts")
        self._lock = threading.Lock()
        self._inflight: dict[_CacheKey, Future[TtsSynthResult | None]] = {}
        self._cache: dict[_CacheKey, tuple[float, TtsSynthResult]] = {}
        self.cache_stats: dict[str, int] = {}
        self.last_cache_reason: str = ""
        self._closed = False

    def prepare(self, text: str, motions: tuple[str, ...] = (), instructions: str | None = None) -> tuple[str, str | None]:
        spoken, resolved_instructions = prepare_speech(
            text,
            motions=motions,
            instructions=instructions,
            keep_voice_tags=self.backend.supports_voice_tags,
        )
        if not self.backend.supports_instructions:
            resolved_instructions = None
        return spoken, resolved_instructions

    def _effective_steps(self, steps: int | None, is_first_clause: bool) -> int | None:
        if steps is not None:
            return int(steps)
        resolver = getattr(self.backend, "resolve_steps", None)
        if callable(resolver):
            return int(resolver(None, is_first_clause))
        return None

    def _cache_key(
        self,
        spoken_text: str,
        instructions: str | None,
        speed: float,
        steps: int | None,
        is_first_clause: bool,
    ) -> _CacheKey:
        return (
            spoken_text,
            instructions or "",
            round(float(speed), 2),
            self._effective_steps(steps, is_first_clause),
        )

    def _prune_expired_locked(self, now: float) -> None:
        ttl = max(0.0, self.cache_ttl_s)
        expired = [key for key, (created, _result) in self._cache.items() if now - created > ttl]
        for key in expired:
            self._cache.pop(key, None)

    def _completed_hit_locked(self, key: _CacheKey) -> TtsSynthResult | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        created, result = entry
        ttl = max(0.0, self.cache_ttl_s)
        if time.monotonic() - created <= ttl:
            return result
        self._cache.pop(key, None)
        return None

    def _record_cache_reason_locked(self, reason: str) -> None:
        self.cache_stats[reason] = self.cache_stats.get(reason, 0) + 1
        self.last_cache_reason = reason

    def _speed_mismatch_speeds_locked(self, key: _CacheKey) -> list[float]:
        """Live speeds of entries sharing text+instructions but differing in speed."""
        now = time.monotonic()
        ttl = max(0.0, self.cache_ttl_s)
        speeds: set[float] = set()
        for candidate in self._inflight:
            if candidate[0] == key[0] and candidate[1] == key[1] and candidate[2] != key[2]:
                speeds.add(candidate[2])
        for candidate, (created, _result) in self._cache.items():
            if now - created > ttl:
                continue
            if candidate[0] == key[0] and candidate[1] == key[1] and candidate[2] != key[2]:
                speeds.add(candidate[2])
        return sorted(speeds)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("TtsPipeline is closed")

    def _finish_inflight(
        self,
        key: _CacheKey,
        future: Future[TtsSynthResult | None],
        result: TtsSynthResult | None,
        error: BaseException | None,
    ) -> None:
        with self._lock:
            if self._inflight.get(key) is future:
                self._inflight.pop(key, None)
            now = time.monotonic()
            self._prune_expired_locked(now)
            if error is None and result is not None:
                self._cache[key] = (now, result)
        try:
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)
        except InvalidStateError:
            pass

    def _synthesize_prepared(
        self,
        *,
        text: str,
        spoken_text: str,
        instructions: str | None,
        speed: float,
        steps: int | None,
        motions: tuple[str, ...],
        is_first_clause: bool,
        clause_index: int | None,
        gate_gen: int | None = None,
    ) -> TtsSynthResult:
        req = TtsSynthRequest(
            text=text,
            spoken_text=spoken_text,
            speed=float(speed),
            instructions=instructions,
            motions=motions,
            steps=steps,
            is_first_clause=is_first_clause,
            clause_index=clause_index,
        )
        started = time.monotonic()
        if self.shares_gpu and is_first_clause and gate_gen is None:
            gate_gen = self.gpu_gate.begin_first_clause()
        try:
            wav = self.backend.synthesize(req)
        finally:
            if gate_gen is not None:
                self.gpu_gate.finish_first_clause(gate_gen)
        if self.trim_silence and wav:
            post_ms = self.post_roll_ms
            tail_ch = spoken_text.rstrip()[-1] if spoken_text.rstrip() else ""
            if tail_ch in "、," and self.comma_post_roll_ms is not None:
                post_ms = self.comma_post_roll_ms
            elif self.sentence_post_roll_ms is not None:
                post_ms = self.sentence_post_roll_ms
            wav = trim_wav_silence(
                wav,
                pre_roll_ms=self.pre_roll_ms,
                post_roll_ms=post_ms,
                fade_in_ms=self.fade_in_ms,
                fade_out_ms=self.fade_out_ms,
            )
        elapsed_ms = int(round((time.monotonic() - started) * 1000.0))
        return TtsSynthResult(
            wav_bytes=wav,
            spoken_text=spoken_text,
            instructions=instructions,
            elapsed_ms=elapsed_ms,
            cache_hit=False,
            backend_name=str(getattr(self.backend, "name", "")),
        )

    def synthesize(
        self,
        text: str,
        *,
        speed: float = 1.0,
        steps: int | None = None,
        motions: tuple[str, ...] = (),
        instructions: str | None = None,
        is_first_clause: bool = False,
        clause_index: int | None = None,
    ) -> TtsSynthResult | None:
        motions_tuple = tuple(motions)
        is_first_clause = bool(is_first_clause or clause_index == 0)
        spoken, resolved_instructions = self.prepare(text, motions=motions_tuple, instructions=instructions)
        if not spoken:
            return None
        key = self._cache_key(spoken, resolved_instructions, speed, steps, is_first_clause)
        owner = False
        future: Future[TtsSynthResult | None]
        with self._lock:
            self._ensure_open()
            completed = self._completed_hit_locked(key)
            if completed is not None:
                self._record_cache_reason_locked("cache_hit")
                return replace(completed, cache_hit=True)
            existing = self._inflight.get(key)
            matched_reason = "inflight_hit"
            if existing is None and (is_first_clause or steps is None):
                base = key[:3]
                for candidate in list(self._inflight):
                    if candidate[:3] == base:
                        key = candidate
                        existing = self._inflight[candidate]
                        matched_reason = "steps_fallback"
                        break
                if existing is None:
                    best_key: _CacheKey | None = None
                    best_created = -1.0
                    for candidate, (created, _result) in self._cache.items():
                        if candidate[:3] == base and created > best_created:
                            best_key = candidate
                            best_created = created
                    if best_key is not None:
                        completed = self._completed_hit_locked(best_key)
                        if completed is not None:
                            self._record_cache_reason_locked("steps_fallback")
                            return replace(completed, cache_hit=True)
            if existing is not None:
                self._record_cache_reason_locked(matched_reason)
                future = existing
            else:
                reason = "cold_miss"
                if is_first_clause:
                    other_speeds = self._speed_mismatch_speeds_locked(key)
                    if other_speeds:
                        reason = "speed_mismatch"
                        logger.info(
                            "TTS cache speed_mismatch: spoken=%r have_speeds=%s want_speed=%s",
                            spoken[:60],
                            other_speeds,
                            key[2],
                        )
                self._record_cache_reason_locked(reason)
                future = Future()
                self._inflight[key] = future
                owner = True

        if not owner:
            result = future.result()
            if result is None:
                return None
            return replace(result, cache_hit=True)

        try:
            result = self._synthesize_prepared(
                text=text,
                spoken_text=spoken,
                instructions=resolved_instructions,
                speed=speed,
                steps=steps,
                motions=motions_tuple,
                is_first_clause=is_first_clause,
                clause_index=clause_index,
            )
        except BaseException as exc:
            self._finish_inflight(key, future, None, exc)
            raise
        self._finish_inflight(key, future, result, None)
        return result

    def prefetch_first_clause(
        self,
        text: str,
        *,
        speed: float = 1.0,
        motions: tuple[str, ...] = (),
        instructions: str | None = None,
    ) -> Future[TtsSynthResult | None]:
        motions_tuple = tuple(motions)
        spoken, resolved_instructions = self.prepare(text, motions=motions_tuple, instructions=instructions)
        if not spoken:
            return _completed_future(None)
        key = self._cache_key(spoken, resolved_instructions, speed, None, True)
        gate_gen: int | None = None
        with self._lock:
            self._ensure_open()
            completed = self._completed_hit_locked(key)
            if completed is not None:
                self._record_cache_reason_locked("cache_hit")
                return _completed_future(replace(completed, cache_hit=True))
            existing = self._inflight.get(key)
            if existing is not None:
                self._record_cache_reason_locked("inflight_hit")
                return existing
            other_speeds = self._speed_mismatch_speeds_locked(key)
            if other_speeds:
                logger.info(
                    "TTS cache speed_mismatch (prefetch): spoken=%r have_speeds=%s want_speed=%s",
                    spoken[:60],
                    other_speeds,
                    key[2],
                )
                self._record_cache_reason_locked("speed_mismatch")
            else:
                self._record_cache_reason_locked("cold_miss")
            outer: Future[TtsSynthResult | None] = Future()
            self._inflight[key] = outer
            if self.shares_gpu:
                gate_gen = self.gpu_gate.begin_first_clause()

        def _run() -> None:
            if outer.cancelled():
                if gate_gen is not None:
                    self.gpu_gate.finish_first_clause(gate_gen)
                with self._lock:
                    if self._inflight.get(key) is outer:
                        self._inflight.pop(key, None)
                return
            try:
                result = self._synthesize_prepared(
                    text=text,
                    spoken_text=spoken,
                    instructions=resolved_instructions,
                    speed=speed,
                    steps=None,
                    motions=motions_tuple,
                    is_first_clause=True,
                    clause_index=None,
                    gate_gen=gate_gen,
                )
            except BaseException as exc:
                self._finish_inflight(key, outer, None, exc)
            else:
                self._finish_inflight(key, outer, result, None)

        try:
            self._executor.submit(_run)
        except BaseException as exc:
            if gate_gen is not None:
                self.gpu_gate.finish_first_clause(gate_gen)
            with self._lock:
                if self._inflight.get(key) is outer:
                    self._inflight.pop(key, None)
            try:
                outer.set_exception(exc)
            except InvalidStateError:
                pass
            raise
        return outer

    def wait_for_first_clause_gpu(self) -> float:
        if not self.shares_gpu:
            return 0.0
        return self.gpu_gate.wait_if_active(self.gpu_yield_max_ms)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.gpu_gate.cancel_all()
        self._executor.shutdown(wait=True)

    def __enter__(self) -> TtsPipeline:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
