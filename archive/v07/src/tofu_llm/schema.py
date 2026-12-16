"""Pydantic schemas for Audio-IN -> Text-OUT Duplex Protocol v3 (backward-compatible with v2)."""

from __future__ import annotations

import json
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

VoiceStatus = Literal["speaking", "complete", "incomplete", "backchannel"]
ActionName = Literal["speak", "backchannel", "listen", "yield", "idle"]


class TagSpec(BaseModel):
    """A single expression/TTS-style/motion tag advertised in the system prompt."""

    name: str = Field(..., description="Tag identifier, e.g. 'style:happy', 'sfx:laugh', 'motion:nod'")
    description: str = Field(default="", description="Human-readable usage hint")


class ToolDeclaration(BaseModel):
    """JSON-schema-style function declaration rendered into Gemma 4 `<|tool>` blocks."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """Async function call emitted via Gemma 4 `<|tool_call>`."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResponse(BaseModel):
    """Async function result injected into a `<|turn>user` frame via `<|tool_response>`."""

    name: str
    response: dict[str, Any] | str


class VoiceInput(BaseModel):
    """Partner audio stream span or compacted text history (status is optional/omitted in v3)."""

    status: VoiceStatus | None = None
    text: str | None = Field(
        default=None,
        description="Transcript or compacted text fallback (kept alongside audio_path for compaction)",
    )
    audio_path: str | None = Field(
        default=None,
        description="Path to 16kHz mono PCM WAV chunk for native `<|audio|>` input",
    )
    speaker: str | None = Field(default=None, description="Optional speaker label for text fallback")

    @model_validator(mode="after")
    def _require_text_or_audio(self) -> VoiceInput:
        if (self.text is None or not self.text.strip()) and not self.audio_path:
            raise ValueError("VoiceInput requires at least one of non-empty 'text' or 'audio_path'")
        return self


class StreamEvent(BaseModel):
    """One incoming event frame sent to the model in a `<|turn>user` block."""

    playing_at: str | None = Field(
        default=None,
        description="Prefix of the model's ongoing TTS utterance still playing / heard before interruption",
    )
    system_event: str | None = Field(
        default=None,
        description="Deterministic external discrete event (e.g. comment, timer) mapped to EVT_SYSTEM",
    )
    voice: VoiceInput | None = None
    silence_seconds: int | None = None
    tool_responses: list[ToolResponse] = Field(default_factory=list)


class OutputSegment(BaseModel):
    """Structured piece of a model utterance: either plain speech text or an inline TTS/avatar tag."""

    kind: Literal["text", "tag"]
    value: str


class ModelAction(BaseModel):
    """Target or parsed model response for one event frame."""

    action: ActionName
    thought: str = Field(
        default="",
        description="Optional short colloquial inner-monologue note inside `<|channel>thought`",
    )
    segments: list[OutputSegment] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @property
    def plain_text(self) -> str:
        return "".join(seg.value for seg in self.segments if seg.kind == "text")

    @property
    def tags(self) -> list[str]:
        return [seg.value for seg in self.segments if seg.kind == "tag"]


class StreamTurn(BaseModel):
    """One paired (event -> model response) step inside a duplex conversation session."""

    event: StreamEvent
    response: ModelAction


class StreamSession(BaseModel):
    """A full multi-turn Audio-IN -> Text-OUT duplex session for SFT or evaluation."""

    session_id: str
    persona_id: str
    persona_prompt: str
    available_tags: list[TagSpec] = Field(default_factory=list)
    available_tools: list[ToolDeclaration] = Field(default_factory=list)
    scenario_category: str = "general"
    turns: list[StreamTurn]


class ReplayTurn(BaseModel):
    """One turn in a non-Duplex replay session (ASR, general Audio-IN QA, or text chat)."""

    user_text: str = ""
    audio_path: str | None = None
    assistant_text: str
    thought: str = ""

    @model_validator(mode="after")
    def _validate_replay_turn(self) -> ReplayTurn:
        if not self.assistant_text.strip():
            raise ValueError("ReplayTurn requires non-empty 'assistant_text'")
        if not self.user_text.strip() and not self.audio_path:
            raise ValueError("ReplayTurn requires at least one of non-empty 'user_text' or 'audio_path'")
        return self


class ReplaySession(BaseModel):
    """A non-Duplex replay session used to preserve general ASR and instruction behavior."""

    kind: Literal["replay"] = "replay"
    session_id: str
    task_type: Literal["asr", "audio_qa", "text_chat"] = "asr"
    system_prompt: str | None = None
    turns: list[ReplayTurn]


TrainingRecord = StreamSession | ReplaySession


def parse_training_record(raw: str) -> TrainingRecord:
    """Parse one JSONL line into either ReplaySession or StreamSession."""
    data = json.loads(raw)
    if isinstance(data, dict) and data.get("kind") == "replay":
        return ReplaySession.model_validate(data)
    return StreamSession.model_validate(data)
