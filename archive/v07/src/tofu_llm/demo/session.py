"""Live Audio-IN -> Text-OUT Duplex v2 session manager for llama-server + TTS."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Awaitable, Callable

import httpx

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS, EVAL_HELD_OUT_PERSONAS, PersonaSeed
from tofu_llm.demo.tools import DemoToolExecutor
from tofu_llm.protocol import (
    ACTION_TOKENS,
    AUDIO_PLACEHOLDER,
    CHANNEL_END,
    MODEL_THOUGHT_PREFIX,
    NO_SPEECH_ACTIONS,
    TURN_END,
    StreamResponseParser,
    render_event_turn,
    render_model_turn,
    render_system_turn,
)
from tofu_llm.schema import (
    ActionName,
    ModelAction,
    StreamEvent,
    TagSpec,
    ToolDeclaration,
    ToolResponse,
    VoiceInput,
)

DEFAULT_MEDIA_MARKER = "<__media__>"


@dataclass
class HistoryEntry:
    event: StreamEvent
    action: ModelAction
    audio_b64: str | None = None


@dataclass
class SessionConfig:
    persona_id: str = EVAL_HELD_OUT_PERSONAS[1].persona_id
    persona_prompt: str = EVAL_HELD_OUT_PERSONAS[1].prompt
    available_tags: list[TagSpec] = field(default_factory=lambda: list(EVAL_HELD_OUT_PERSONAS[1].tags))
    available_tools: list[ToolDeclaration] = field(default_factory=lambda: list(DEFAULT_TRAIN_TOOLS))
    max_active_audio_turns: int = 24
    summary_reset_threshold: int = 16
    summary_reset_seconds: float = 50.0
    auto_summary_reset: bool = True
    temperature: float = 0.6
    top_p: float = 0.9
    repeat_penalty: float = 1.15
    repeat_last_n: int = 64
    stop_on_repetition: bool = True
    max_tokens: int = 192
    thought_budget_cap: int = 16
    tts_backend: str = "edge_tts"  # speechcpp | irodori | edge_tts | browser | off
    tts_speed: float = 1.0
    tts_seed: int = 1
    stream_tts_clauses: bool = True
    max_clause_chars: int = 38
    probe_interval_s: float = 0.6
    idle_evict_seconds: float = 2.0
    lookback_seconds: float = 0.4
    edge_voice: str = "ja-JP-NanamiNeural"
    logit_bias: dict[ActionName, float] = field(
        default_factory=lambda: {
            "idle": 0.0,
            "speak": 0.0,
            "backchannel": 0.0,
            "listen": 0.0,
            "yield": 0.0,
        }
    )


class SentenceCutter:
    """First-clause streaming sentence cutter matching Tofulive (`lib/live/sentences.ts`).

    Cuts the very first clause early at `、` (index >= 11) or at sentence-ending punctuation
    (`[。！？!?\\n]`), and bounds all clauses to `max_clause_chars` so TTS stays stable.
    """

    _END_PUNCT = frozenset("。！？!?\n")
    _EXCLAIM_Q = frozenset("！？!?")

    def __init__(self, first_comma_min_index: int = 11, max_clause_chars: int = 38) -> None:
        self._pending: str = ""
        self._first: bool = True
        self._first_comma_min_index: int = first_comma_min_index
        self._max_clause_chars: int = max_clause_chars

    def push(self, text: str) -> list[str]:
        if not text:
            return []
        self._pending += text
        clauses: list[str] = []
        while self._pending:
            punct = -1
            for i, ch in enumerate(self._pending):
                if ch in self._END_PUNCT:
                    punct = i
                    break
            comma = self._pending.find("、", self._first_comma_min_index)
            early = (
                self._first
                and comma >= self._first_comma_min_index
                and (punct < 0 or comma < punct)
            )
            end = comma if early else punct
            if end < 0 or (self._max_clause_chars > 0 and end >= self._max_clause_chars):
                if self._max_clause_chars > 0 and len(self._pending) > self._max_clause_chars:
                    sub = self._pending[: self._max_clause_chars]
                    c_pos = sub.rfind("、")
                    end = c_pos if c_pos >= 8 else (self._max_clause_chars - 1)
                    early = True
                elif end < 0:
                    break
            if not early and self._pending[end] in self._EXCLAIM_Q:
                while end + 1 < len(self._pending) and self._pending[end + 1] in self._EXCLAIM_Q:
                    end += 1
            clause = self._pending[: end + 1].strip()
            self._pending = self._pending[end + 1 :]
            if clause:
                clauses.append(clause)
                self._first = False
        return clauses

    def flush(self) -> list[str]:
        rest = self._pending.strip()
        self._pending = ""
        return [rest] if rest else []


def _tags_to_irodori_instructions(tags: list[str]) -> str | None:
    if not tags:
        return None
    mapping = {
        "smile": "明るく微笑みながら、優しい声で",
        "happy": "嬉しそうに弾む声で",
        "excited": "ワクワクした元気な声で",
        "surprised": "驚いて少し高めの声で",
        "think": "少し考えながら落ち着いた声で",
        "angry": "ちょっとむっとした表情で",
        "gentle": "丁寧で穏やかな声で",
        "calm": "落ち着いた柔らかい声で",
        "energetic": "張りのある明るい声で",
        "curious": "興味津々で少し弾んだ声で",
        "laugh": "小さく笑いながら",
        "chuckle": "くすっと笑いながら",
        "sigh": "少し息を吐きながら",
    }
    hints: list[str] = []
    for tag in tags:
        val = tag.split(":", 1)[-1].strip().lower()
        if val in mapping:
            hints.append(mapping[val])
    return "、".join(dict.fromkeys(hints)) if hints else None


async def synthesize_tts_wav(
    text: str,
    tags: list[str],
    backend: str,
    irodori_url: str,
    edge_voice: str = "ja-JP-NanamiNeural",
    speed: float = 1.0,
    seed: int | None = 1,
) -> bytes | None:
    """Synthesize clean plain_text into WAV bytes using the selected backend."""
    clean = text.strip()
    if not clean or backend in {"off", "browser"}:
        return None

    if backend in {"irodori", "speechcpp"}:
        payload: dict[str, Any] = {"input": clean, "response_format": "wav"}
        instr = _tags_to_irodori_instructions(tags)
        if instr:
            payload["instructions"] = instr
        if abs(speed - 1.0) > 1e-3:
            payload["speed"] = float(speed)
        if seed is not None:
            payload["seed"] = int(seed)
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{irodori_url.rstrip('/')}/v1/audio/speech", json=payload)
            resp.raise_for_status()
            return resp.content

    if backend == "edge_tts":
        import edge_tts

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg not found on PATH; cannot convert edge_tts MP3 to WAV")
        tmp_mp3: Path | None = None
        tmp_wav: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fm:
                tmp_mp3 = Path(fm.name)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fw:
                tmp_wav = Path(fw.name)
            comm = edge_tts.Communicate(text=clean, voice=edge_voice)
            await comm.save(str(tmp_mp3))
            proc = await asyncio.create_subprocess_exec(
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_mp3),
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {stderr.decode('utf-8', 'replace')}")
            return tmp_wav.read_bytes()
        finally:
            if tmp_mp3 is not None:
                tmp_mp3.unlink(missing_ok=True)
            if tmp_wav is not None:
                tmp_wav.unlink(missing_ok=True)

    return None


class DuplexSessionManager:
    """Manages state, prompt compaction, streaming inference, tools, and TTS for one duplex session."""

    def __init__(
        self,
        llama_url: str = "http://127.0.0.1:18082",
        irodori_url: str = "http://127.0.0.1:8081",
        media_marker: str = DEFAULT_MEDIA_MARKER,
        model_name: str = "duplex-gemma4-12b-v0.4",
        tool_executor: DemoToolExecutor | None = None,
    ) -> None:
        self.llama_url = llama_url.rstrip("/")
        self.irodori_url = irodori_url.rstrip("/")
        self.media_marker = media_marker
        self.model_name = model_name
        self.config = SessionConfig()
        self.history: list[HistoryEntry] = []
        self.conversation_summary: str = ""
        self.pending_tool_responses: list[ToolResponse] = []
        self.tool_executor = tool_executor or DemoToolExecutor()
        self._lock = asyncio.Lock()

    def reset(self) -> None:
        self.history.clear()
        self.conversation_summary = ""
        self.pending_tool_responses.clear()
        self.tool_executor.reset()

    def apply_persona(self, persona: PersonaSeed, tools: list[ToolDeclaration] | None = None) -> None:
        self.config.persona_id = persona.persona_id
        self.config.persona_prompt = persona.prompt
        self.config.available_tags = list(persona.tags)
        if tools is not None:
            self.config.available_tools = list(tools)

    def build_completion_payload(
        self,
        next_event: StreamEvent,
        next_audio_b64: str | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Build a llama-server `/completion` JSON payload with audio window compaction."""
        entries: list[tuple[StreamEvent, ModelAction | None, str | None]] = [
            (h.event, h.action, h.audio_b64) for h in self.history
        ]
        entries.append((next_event, None, next_audio_b64))

        # Keep at most `max_active_audio_turns` most recent audio chunks; compact older turns to text.
        audio_indices = [
            idx
            for idx, (ev, _, b64) in enumerate(entries)
            if b64 and ev.voice is not None
        ]
        keep_audio = set(
            audio_indices[-self.config.max_active_audio_turns :]
            if self.config.max_active_audio_turns > 0
            else []
        )

        persona_with_summary = self.config.persona_prompt
        if self.conversation_summary.strip():
            persona_with_summary = (
                f"{persona_with_summary}\n\n"
                f"【これまでの会話メモ（参考。常に最新の相手音声を最優先すること）】\n"
                f"{self.conversation_summary.strip()}"
            )

        chunks: list[str] = [
            render_system_turn(
                persona_with_summary,
                self.config.available_tags,
                self.config.available_tools,
            )
        ]
        multimodal_data: list[str] = []

        for idx, (ev, act, b64) in enumerate(entries):
            use_audio = idx in keep_audio and b64 is not None
            ev_to_render = ev
            if not use_audio and ev.voice is not None and not (ev.voice.text and ev.voice.text.strip()):
                # Compacted past live-mic audio turn without transcript needs non-empty fallback text.
                ev_to_render = ev.model_copy(
                    update={
                        "voice": VoiceInput(
                            status=ev.voice.status,
                            speaker=ev.voice.speaker,
                            text="(発話音声)",
                            audio_path=None,
                        )
                    }
                )
            elif use_audio and ev.voice is not None and not ev.voice.audio_path:
                ev_to_render = ev.model_copy(
                    update={
                        "voice": VoiceInput(
                            status=ev.voice.status,
                            speaker=ev.voice.speaker,
                            text=ev.voice.text,
                            audio_path="__live__.wav",
                        )
                    }
                )

            turn_str = render_event_turn(ev_to_render, use_audio=use_audio)
            if use_audio and b64 is not None:
                turn_str = turn_str.replace(AUDIO_PLACEHOLDER, self.media_marker)
                multimodal_data.append(b64)
            chunks.append(turn_str)
            if act is not None:
                chunks.append(render_model_turn(act))

        chunks.append(MODEL_THOUGHT_PREFIX)
        prompt_str = "".join(chunks)

        prompt_field: str | dict[str, Any]
        if multimodal_data:
            prompt_field = {"prompt_string": prompt_str, "multimodal_data": multimodal_data}
        else:
            prompt_field = prompt_str

        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt_field,
            "n_predict": self.config.max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "stop": [TURN_END],
            "cache_prompt": True,
            "stream": True,
        }
        action_to_id: dict[str, int] = {"idle": 9, "speak": 12, "backchannel": 13, "listen": 14, "yield": 15}
        biases: list[list[Any]] = []
        yield_bias_explicit = False
        for action_name, bias_val in self.config.logit_bias.items():
            if abs(float(bias_val)) > 1e-6 and action_name in action_to_id:
                biases.append([action_to_id[action_name], float(bias_val)])
                if action_name == "yield":
                    yield_bias_explicit = True
        # ACT_YIELD is only meaningful while AI speech is actively playing; suppress spurious yield otherwise.
        if next_event.playing_at is None and not yield_bias_explicit:
            biases.append([action_to_id["yield"], -100.0])
        if biases:
            payload["logit_bias"] = biases

        return payload, len(multimodal_data)

    async def refresh_llama_props(self) -> dict[str, Any]:
        """Fetch `/props` from llama-server to discover exact `media_marker`."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.llama_url}/props")
            resp.raise_for_status()
            props = resp.json()
        if isinstance(props.get("media_marker"), str) and props["media_marker"]:
            self.media_marker = props["media_marker"]
        return props

    async def handle_event(
        self,
        next_event: StreamEvent,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        next_audio_b64: str | None = None,
        _depth: int = 0,
    ) -> ModelAction | None:
        """Process one incoming StreamEvent (and any automatic tool follow-up)."""
        async with self._lock:
            if self.pending_tool_responses:
                merged_trs = list(self.pending_tool_responses) + list(next_event.tool_responses)
                next_event = next_event.model_copy(update={"tool_responses": merged_trs})
                self.pending_tool_responses.clear()

            action, tool_resps = await self._run_single_turn(
                next_event=next_event,
                next_audio_b64=next_audio_b64,
                emit=emit,
            )

        # Follow-up Speak-While-Calling automatically outside lock or recursively via _depth guard.
        if action is not None and tool_resps:
            if action.action == "speak" and _depth < 2:
                followup = StreamEvent(tool_responses=tool_resps)
                await self.handle_event(followup, emit=emit, next_audio_b64=None, _depth=_depth + 1)
            elif action.action == "listen":
                self.pending_tool_responses.extend(tool_resps)
        return action

    async def _run_single_turn(
        self,
        next_event: StreamEvent,
        next_audio_b64: str | None,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> tuple[ModelAction | None, list[ToolResponse]]:
        payload, active_audio_cnt = self.build_completion_payload(next_event, next_audio_b64)
        parser = StreamResponseParser()

        await emit(
            {
                "type": "turn_start",
                "active_audio_count": active_audio_cnt,
                "has_audio": next_audio_b64 is not None,
                "voice_status": next_event.voice.status if next_event.voice else None,
                "playing_at": next_event.playing_at,
                "silence_seconds": next_event.silence_seconds,
            }
        )

        t0 = time.perf_counter()
        decision_ms: float | None = None
        first_token_ms: float | None = None
        thought_chunks = 0
        raw_parts: list[str] = []
        timings: dict[str, Any] = {}

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", f"{self.llama_url}/completion", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        chunk = json.loads(data_str)
                        content = chunk.get("content", "")
                        if content:
                            if first_token_ms is None:
                                first_token_ms = (time.perf_counter() - t0) * 1000.0
                            raw_parts.append(content)
                            events = parser.push(content)
                            for ev in events:
                                if ev.kind == "thought":
                                    thought_chunks += 1
                                    await emit({"type": "thought_delta", "text": ev.value})
                                elif ev.kind == "decision":
                                    decision_ms = (time.perf_counter() - t0) * 1000.0
                                    await emit(
                                        {
                                            "type": "decision",
                                            "action": ev.value,
                                            "ttft_ms": round(first_token_ms or decision_ms, 1),
                                            "decision_ms": round(decision_ms, 1),
                                        }
                                    )
                                elif ev.kind == "tag":
                                    await emit({"type": "tag", "value": ev.value})
                                elif ev.kind == "text":
                                    await emit({"type": "text_delta", "text": ev.value})
                                elif ev.kind == "tool_call":
                                    await emit(
                                        {
                                            "type": "tool_call",
                                            "name": ev.value.name,
                                            "arguments": ev.value.arguments,
                                        }
                                    )
                                elif ev.kind == "error":
                                    await emit({"type": "protocol_warning", "message": ev.value})

                            if parser._state == "thought" and thought_chunks >= self.config.thought_budget_cap:
                                await emit(
                                    {
                                        "type": "protocol_warning",
                                        "message": f"Thought budget cap ({self.config.thought_budget_cap}) reached",
                                    }
                                )
                                break

                        if chunk.get("stop"):
                            if isinstance(chunk.get("timings"), dict):
                                timings = chunk["timings"]
                            break
        except Exception as exc:
            await emit({"type": "error", "message": f"llama-server error: {exc}"})
            return None, []

        for ev in parser.flush():
            if ev.kind == "error":
                await emit({"type": "protocol_warning", "message": ev.value})

        total_ms = (time.perf_counter() - t0) * 1000.0
        action = parser.to_model_action()
        if action is None:
            await emit(
                {
                    "type": "error",
                    "message": f"No valid action parsed (raw={''.join(raw_parts)[:160]!r}, errors={parser.errors})",
                }
            )
            return None, []

        entry = HistoryEntry(event=next_event, action=action, audio_b64=next_audio_b64)
        self.history.append(entry)

        # Synthesize TTS if model spoke / backchanneled
        if action.action not in NO_SPEECH_ACTIONS and action.plain_text.strip():
            try:
                wav_bytes = await synthesize_tts_wav(
                    text=action.plain_text,
                    tags=action.tags,
                    backend=self.config.tts_backend,
                    irodori_url=self.irodori_url,
                    edge_voice=self.config.edge_voice,
                )
                if wav_bytes:
                    await emit(
                        {
                            "type": "tts_audio",
                            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                            "text": action.plain_text,
                            "action": action.action,
                            "tags": action.tags,
                        }
                    )
            except Exception as exc:
                await emit({"type": "protocol_warning", "message": f"TTS synthesis fallback/error: {exc}"})

        # Execute tool calls asynchronously if emitted
        tool_responses: list[ToolResponse] = []
        if action.tool_calls:
            for tc in action.tool_calls:
                tr = await self.tool_executor.execute(tc)
                tool_responses.append(tr)
                await emit(
                    {
                        "type": "tool_response",
                        "name": tr.name,
                        "response": tr.response,
                        "memos": list(self.tool_executor.memos),
                    }
                )

        await emit(
            {
                "type": "turn_end",
                "action": action.action,
                "thought": action.thought,
                "plain_text": action.plain_text,
                "tags": action.tags,
                "tool_calls": [tc.model_dump() for tc in action.tool_calls],
                "ttft_ms": round(first_token_ms or total_ms, 1),
                "decision_ms": round(decision_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "timings": timings,
                "history_len": len(self.history),
                "raw": "".join(raw_parts),
            }
        )

        active_audio_entries = [h for h in self.history if h.audio_b64]
        active_audio_sec = sum(
            max(0.0, (len(base64.b64decode(h.audio_b64)) - 44) / 32000.0)
            for h in active_audio_entries
            if h.audio_b64
        )
        if (
            self.config.auto_summary_reset
            and action.action == "speak"
            and not tool_responses
            and (
                len(active_audio_entries) >= self.config.summary_reset_threshold
                or active_audio_sec >= self.config.summary_reset_seconds
            )
        ):
            await self._summarize_and_reset(emit)

        return action, tool_responses

    async def _summarize_and_reset(self, emit: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        """Summarize recent turns and reset audio history to keep KV cache fast and context intact."""
        lines: list[str] = []
        if self.conversation_summary.strip():
            lines.append(f"これまでの要約: {self.conversation_summary.strip()}")
        for h in self.history:
            if h.event.voice and h.event.voice.text and h.event.voice.text.strip():
                lines.append(f"相手: {h.event.voice.text.strip()}")
            if h.action.thought.strip():
                lines.append(f"(思考メモ: {h.action.thought.strip()})")
            if h.action.plain_text.strip():
                lines.append(f"自分: {h.action.plain_text.strip()}")
        if not lines:
            self.history.clear()
            return

        transcript = "\n".join(lines[-20:])
        prompt = (
            "<|turn>user\n"
            "次の会話履歴を、次の返答に必要な事実・話題だけ2〜3行の短い日本語箇条書きに要約してください。"
            "余計な前置きや制御トークンは書かないでください。\n\n"
            f"{transcript}<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>"
        )
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    f"{self.llama_url}/completion",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "n_predict": 128,
                        "temperature": 0.2,
                        "stop": [TURN_END],
                        "cache_prompt": False,
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                summary = (resp.json().get("content") or "").strip()
        except Exception:
            summary = ""

        if summary:
            self.conversation_summary = summary
        # Keep only the latest 1 turn (text-only) so the immediate reply remains grounded while audio KV resets cleanly.
        last = self.history[-1] if self.history else None
        self.history.clear()
        if last is not None:
            self.history.append(HistoryEntry(event=last.event, action=last.action, audio_b64=None))
        await emit({"type": "summary_reset", "summary": self.conversation_summary or "(履歴リセット)"})
