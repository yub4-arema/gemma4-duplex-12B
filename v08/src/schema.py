"""Clean-room Protocol v3 dataset schema for Tofu-LLM v0.8.

Standard-library dataclasses with strict Rev.2 adversarial-audit validation and JSONL I/O.
Strictly isolated from v0.7 codebases and commercial-unclean sources.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Iterable

FORBIDDEN_PROVENANCE_TOKENS: tuple[str, ...] = (
    "edge-tts",
    "edge_tts",
    "j-chat",
    "jchat",
    "reazonspeech",
    "reazon",
    "tofu_llm.data",
    "data/audio/synth-",
    "data\\audio\\synth-",
)

# Rev.2 Adversarial Audit Timing & Acoustic Bounds
ACT_SPEAK_MIN_MS = 80.0
ACT_SPEAK_MAX_MS = 250.0
ACT_LISTEN_MIN_MS = 80.0
ACT_LISTEN_MAX_MS = 800.0
ACT_LISTEN_OVERLAP_MAX_MS = 250.0
ACT_LISTEN_MIDSPEECH_MS = 0.0  # Plan 3.2 (1): LISTEN cut inside active speech (trailing silence 0ms)
ACT_YIELD_MIN_MS = 80.0
ACT_YIELD_MAX_MS = 200.0
ACT_CONTINUE_MIN_MS = 80.0
ACT_CONTINUE_MAX_MS = 250.0
ACT_IDLE_MIN_MS = 80.0
ACT_IDLE_MAX_MS = 1500.0
DEMO_YIELD_FADE_MIN_MS = 40.0
DEMO_YIELD_FADE_MAX_MS = 80.0
TRIM_THRESH_MIN_DB = -45.0
TRIM_THRESH_MAX_DB = -30.0
EDGE_MARGIN_MIN_MS = 20.0
EDGE_MARGIN_MAX_MS = 50.0
SNR_MIN_DB = 15.0
SNR_MAX_DB = 35.0
RT60_MIN_MS = 100.0
RT60_MAX_MS = 300.0


class ActionType(str, Enum):
    ACT_SPEAK = "ACT_SPEAK"
    ACT_LISTEN = "ACT_LISTEN"
    ACT_YIELD = "ACT_YIELD"
    ACT_CONTINUE = "ACT_CONTINUE"
    ACT_IDLE = "ACT_IDLE"


class EventType(str, Enum):
    EVT_IDLE = "EVT_IDLE"
    EVT_LISTENING = "EVT_LISTENING"
    EVT_PLAYING = "EVT_PLAYING"


class SplitType(str, Enum):
    TRAIN = "train"
    VAL = "val"
    EVAL_SYNTH_OOD = "eval_synth_ood"
    EVAL_MINIMAL_PAIRS = "eval_minimal_pairs"
    EVAL_REAL_MIC_GOLDEN = "eval_real_mic_golden"


@dataclass
class LicenseProvenance:
    tts_engine: str = "Irodori-TTS-v5-Small"
    license: str = "MIT"
    commercial_clean: bool = True
    source_dataset: str = "v08_synth_cleanroom"
    speaker_license: str = "MIT"

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.commercial_clean:
            errors.append("license_provenance.commercial_clean must be True")
        blob = " ".join(
            [self.tts_engine, self.license, self.source_dataset, self.speaker_license]
        ).lower()
        for tok in FORBIDDEN_PROVENANCE_TOKENS:
            if tok in blob:
                errors.append(f"forbidden provenance token detected: {tok}")
        return errors

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LicenseProvenance":
        return cls(
            tts_engine=str(data.get("tts_engine", "Irodori-TTS-v5-Small")),
            license=str(data.get("license", "MIT")),
            commercial_clean=bool(data.get("commercial_clean", True)),
            source_dataset=str(data.get("source_dataset", "v08_synth_cleanroom")),
            speaker_license=str(data.get("speaker_license", "MIT")),
        )


@dataclass
class TimingAnnotation:
    decision_offset_ms: float | None = None
    pause_ms: float | None = None
    overlap_ms: float | None = None
    trim_threshold_db: float | None = None
    edge_margin_ms: float | None = None
    snr_db: float | None = None
    rt60_ms: float | None = None
    playback_fade_ms: float = 0.0
    simulated_latency_ms: float = 0.0
    is_training_clean: bool = True

    def validate(self, action: ActionType) -> list[str]:
        errors: list[str] = []

        if self.is_training_clean and self.playback_fade_ms > 0.0:
            errors.append(
                f"training sample must NOT bake playback fade-out (playback_fade_ms={self.playback_fade_ms})"
            )

        if action == ActionType.ACT_SPEAK:
            if self.decision_offset_ms is None:
                errors.append("ACT_SPEAK requires decision_offset_ms")
            elif not (ACT_SPEAK_MIN_MS <= self.decision_offset_ms <= ACT_SPEAK_MAX_MS):
                errors.append(
                    f"ACT_SPEAK decision_offset_ms={self.decision_offset_ms} outside [{ACT_SPEAK_MIN_MS}, {ACT_SPEAK_MAX_MS}]"
                )
        elif action == ActionType.ACT_LISTEN:
            if self.pause_ms is None:
                errors.append("ACT_LISTEN requires pause_ms")
            elif not (
                self.pause_ms == ACT_LISTEN_MIDSPEECH_MS
                or ACT_LISTEN_MIN_MS <= self.pause_ms <= ACT_LISTEN_MAX_MS
            ):
                errors.append(
                    f"ACT_LISTEN pause_ms={self.pause_ms} outside [{ACT_LISTEN_MIN_MS}, {ACT_LISTEN_MAX_MS}]"
                )
        elif action == ActionType.ACT_YIELD:
            if self.decision_offset_ms is None:
                errors.append("ACT_YIELD requires decision_offset_ms")
            elif not (ACT_YIELD_MIN_MS <= self.decision_offset_ms <= ACT_YIELD_MAX_MS):
                errors.append(
                    f"ACT_YIELD decision_offset_ms={self.decision_offset_ms} outside [{ACT_YIELD_MIN_MS}, {ACT_YIELD_MAX_MS}]"
                )
        elif action == ActionType.ACT_CONTINUE:
            if self.overlap_ms is not None and not (
                ACT_CONTINUE_MIN_MS <= self.overlap_ms <= ACT_CONTINUE_MAX_MS
            ):
                errors.append(
                    f"ACT_CONTINUE overlap_ms={self.overlap_ms} outside [{ACT_CONTINUE_MIN_MS}, {ACT_CONTINUE_MAX_MS}]"
                )
        elif action == ActionType.ACT_IDLE:
            if self.pause_ms is not None and not (
                ACT_IDLE_MIN_MS <= self.pause_ms <= ACT_IDLE_MAX_MS
            ):
                errors.append(
                    f"ACT_IDLE pause_ms={self.pause_ms} outside [{ACT_IDLE_MIN_MS}, {ACT_IDLE_MAX_MS}]"
                )

        if self.trim_threshold_db is not None and not (
            TRIM_THRESH_MIN_DB <= self.trim_threshold_db <= TRIM_THRESH_MAX_DB
        ):
            errors.append(
                f"trim_threshold_db={self.trim_threshold_db} outside [{TRIM_THRESH_MIN_DB}, {TRIM_THRESH_MAX_DB}]"
            )
        if self.edge_margin_ms is not None and not (
            EDGE_MARGIN_MIN_MS <= self.edge_margin_ms <= EDGE_MARGIN_MAX_MS
        ):
            errors.append(
                f"edge_margin_ms={self.edge_margin_ms} outside [{EDGE_MARGIN_MIN_MS}, {EDGE_MARGIN_MAX_MS}]"
            )
        if self.snr_db is not None and not (SNR_MIN_DB <= self.snr_db <= SNR_MAX_DB):
            errors.append(f"snr_db={self.snr_db} outside [{SNR_MIN_DB}, {SNR_MAX_DB}]")
        if self.rt60_ms is not None and not (RT60_MIN_MS <= self.rt60_ms <= RT60_MAX_MS):
            errors.append(f"rt60_ms={self.rt60_ms} outside [{RT60_MIN_MS}, {RT60_MAX_MS}]")

        return errors

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimingAnnotation":
        return cls(
            decision_offset_ms=data.get("decision_offset_ms"),
            pause_ms=data.get("pause_ms"),
            overlap_ms=data.get("overlap_ms"),
            trim_threshold_db=data.get("trim_threshold_db"),
            edge_margin_ms=data.get("edge_margin_ms"),
            snr_db=data.get("snr_db"),
            rt60_ms=data.get("rt60_ms"),
            playback_fade_ms=float(data.get("playback_fade_ms", 0.0)),
            simulated_latency_ms=float(data.get("simulated_latency_ms", 0.0)),
            is_training_clean=bool(data.get("is_training_clean", True)),
        )


@dataclass
class DialogueTurn:
    turn_index: int
    event_type: EventType
    action: ActionType
    user_text: str
    ai_text: str = ""
    user_style_caption: str = "自然な日常会話の口調"
    ai_style_caption: str = "明るく自然な日常会話の口調"
    user_full_text_for_slice: str | None = None
    slice_ratio: float | None = None
    ai_prev_playing_text: str | None = None
    echo_enabled: bool = False
    echo_snr_db: float | None = None
    timing: TimingAnnotation = field(default_factory=TimingAnnotation)
    audio_path: str | None = None
    echo_audio_path: str | None = None
    is_minimal_pair: bool = False
    pair_id: str | None = None
    pair_variant: str | None = None
    available_tags: list[str] = field(default_factory=list)
    available_tools: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    measured_audio_stats: dict[str, float] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.turn_index < 0:
            errors.append(f"turn_index must be >= 0 (got {self.turn_index})")
        if self.event_type == EventType.EVT_PLAYING and self.turn_index == 0:
            errors.append("EVT_PLAYING is forbidden on turn_index == 0")
        if self.action in (ActionType.ACT_YIELD, ActionType.ACT_CONTINUE) and self.event_type != EventType.EVT_PLAYING:
            errors.append(f"{self.action.value} requires event_type == EVT_PLAYING")
        if self.audio_path:
            low = self.audio_path.lower()
            for tok in FORBIDDEN_PROVENANCE_TOKENS:
                if tok in low:
                    errors.append(f"forbidden legacy path token in audio_path: {tok}")
        if not self.available_tags and self.tags:
            errors.append("tags emitted while available_tags is empty")
        if not self.available_tools and self.tool_calls:
            errors.append("tool_calls emitted while available_tools is empty")
        errors.extend(self.timing.validate(self.action))
        return errors

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        d["action"] = self.action.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DialogueTurn":
        return cls(
            turn_index=int(data["turn_index"]),
            event_type=EventType(data["event_type"]),
            action=ActionType(data["action"]),
            user_text=str(data.get("user_text", "")),
            ai_text=str(data.get("ai_text", "")),
            user_style_caption=str(data.get("user_style_caption", "自然な日常会話の口調")),
            ai_style_caption=str(data.get("ai_style_caption", "明るく自然な日常会話の口調")),
            user_full_text_for_slice=data.get("user_full_text_for_slice"),
            slice_ratio=data.get("slice_ratio"),
            ai_prev_playing_text=data.get("ai_prev_playing_text"),
            echo_enabled=bool(data.get("echo_enabled", False)),
            echo_snr_db=data.get("echo_snr_db"),
            timing=TimingAnnotation.from_dict(data.get("timing", {})),
            audio_path=data.get("audio_path"),
            echo_audio_path=data.get("echo_audio_path"),
            is_minimal_pair=bool(data.get("is_minimal_pair", False)),
            pair_id=data.get("pair_id"),
            pair_variant=data.get("pair_variant"),
            available_tags=list(data.get("available_tags", [])),
            available_tools=list(data.get("available_tools", [])),
            tags=list(data.get("tags", [])),
            tool_calls=list(data.get("tool_calls", [])),
            measured_audio_stats=dict(data.get("measured_audio_stats", {})),
        )


@dataclass
class DialogueSession:
    session_id: str
    split: SplitType
    category: str
    topic_id: str
    speaker_id: str
    ai_speaker_id: str = "ai_tofu_v5"
    acoustic_profile: str = "laptop_room"
    seed: int = 0
    license_provenance: LicenseProvenance = field(default_factory=LicenseProvenance)
    turns: list[DialogueTurn] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.session_id:
            errors.append("session_id is required")
        if not self.speaker_id:
            errors.append("speaker_id is required")
        if not self.turns:
            errors.append("session must contain at least one turn")
        errors.extend(self.license_provenance.validate())
        for idx, turn in enumerate(self.turns):
            for err in turn.validate():
                errors.append(f"turn[{idx}]: {err}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "split": self.split.value,
            "category": self.category,
            "topic_id": self.topic_id,
            "speaker_id": self.speaker_id,
            "ai_speaker_id": self.ai_speaker_id,
            "acoustic_profile": self.acoustic_profile,
            "seed": self.seed,
            "license_provenance": asdict(self.license_provenance),
            "turns": [t.to_dict() for t in self.turns],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DialogueSession":
        return cls(
            session_id=str(data["session_id"]),
            split=SplitType(data["split"]),
            category=str(data["category"]),
            topic_id=str(data["topic_id"]),
            speaker_id=str(data["speaker_id"]),
            ai_speaker_id=str(data.get("ai_speaker_id", "ai_tofu_v5")),
            acoustic_profile=str(data.get("acoustic_profile", "laptop_room")),
            seed=int(data.get("seed", 0)),
            license_provenance=LicenseProvenance.from_dict(data.get("license_provenance", {})),
            turns=[DialogueTurn.from_dict(t) for t in data.get("turns", [])],
            metadata=dict(data.get("metadata", {})),
        )


def write_sessions_jsonl(path: Path, sessions: Iterable[DialogueSession], validate: bool = True) -> int:
    """Write DialogueSession objects to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for sess in sessions:
            if validate:
                errs = sess.validate()
                if errs:
                    raise ValueError(f"Invalid session {sess.session_id}: {'; '.join(errs)}")
            fh.write(json.dumps(sess.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_sessions_jsonl(path: Path, validate: bool = False) -> list[DialogueSession]:
    """Read DialogueSession objects from a UTF-8 JSONL file."""
    sessions: list[DialogueSession] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            sess = DialogueSession.from_dict(json.loads(line))
            if validate:
                errs = sess.validate()
                if errs:
                    raise ValueError(f"{path}:{line_no} ({sess.session_id}): {'; '.join(errs)}")
            sessions.append(sess)
    return sessions
