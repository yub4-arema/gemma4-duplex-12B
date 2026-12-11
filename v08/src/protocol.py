"""Clean-room Protocol v3 token definitions, text-first <|audio|> formatting, and ProtocolV3FSM.

Strictly isolated from v0.7 legacy codebases and legacy VOICE_* / <unused0..2> tokens.
Zero Shadow VAD: no RMS thresholds, no Silero VAD, no acoustic endpoint heuristics.
Conforms to v08/docs/02-v08-runtime-spec.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import re
from typing import Any, Sequence

import numpy as np

try:
    from .schema import ActionType, DialogueTurn, EventType
except ImportError:
    from schema import ActionType, DialogueTurn, EventType

logger = logging.getLogger("v08.protocol")

# =============================================================================
# Protocol v3 Reserved Token Constants (Gemma 4 12B)
# Legacy VOICE_* and <unused0..2> are completely abolished.
# =============================================================================
AUDIO_TOKEN: str = "<|audio|>"

TURN_START_TOKEN: str = "<|turn>"
TURN_START_ID: int = 105
TURN_END_TOKEN: str = "<turn|>"
TURN_END_ID: int = 106

THOUGHT_START_TOKEN: str = "<|channel>"
THOUGHT_START_ID: int = 100
THOUGHT_END_TOKEN: str = "<channel|>"
THOUGHT_END_ID: int = 101

TOOL_CALL_START_TOKEN: str = "<|call>"
TOOL_CALL_START_ID: int = 48
TOOL_CALL_END_TOKEN: str = "<call|>"
TOOL_CALL_END_ID: int = 49

# Protocol v3 duplex event & action tokens (<unused6> .. <unused17>)
EVT_IDLE_TOKEN: str = "<unused6>"
EVT_IDLE_ID: int = 6
EVT_LISTENING_TOKEN: str = "<unused7>"
EVT_LISTENING_ID: int = 7
EVT_PLAYING_TOKEN: str = "<unused8>"
EVT_PLAYING_ID: int = 8

ACT_IDLE_TOKEN: str = "<unused9>"
ACT_IDLE_ID: int = 9
RESERVED_V3_10_TOKEN: str = "<unused10>"
RESERVED_V3_10_ID: int = 10
RESERVED_V3_11_TOKEN: str = "<unused11>"
RESERVED_V3_11_ID: int = 11
ACT_SPEAK_TOKEN: str = "<unused12>"
ACT_SPEAK_ID: int = 12
ACT_BACKCHANNEL_TOKEN: str = "<unused13>"
ACT_BACKCHANNEL_ID: int = 13
ACT_LISTEN_TOKEN: str = "<unused14>"
ACT_LISTEN_ID: int = 14
ACT_YIELD_TOKEN: str = "<unused15>"
ACT_YIELD_ID: int = 15

TAG_START_TOKEN: str = "<unused16>"
TAG_START_ID: int = 16
TAG_END_TOKEN: str = "<unused17>"
TAG_END_ID: int = 17

# Trainable special token ID range for v0.8 SFT (explicitly excludes deprecated 0..2)
TRAINABLE_PROTOCOL_TOKEN_IDS: tuple[int, ...] = tuple(range(6, 18))

# Deprecated / forbidden legacy tokens (must be 0 across all v0.8 datasets and outputs)
DEPRECATED_UNUSED_TOKENS: tuple[str, ...] = ("<unused0>", "<unused1>", "<unused2>")
LEGACY_TOKEN_PATTERN: re.Pattern[str] = re.compile(
    r"(?:VOICE_[A-Z0-9_]*|<unused[0-2]>)"
)

EVENT_TO_TOKEN: dict[EventType, str] = {
    EventType.EVT_IDLE: EVT_IDLE_TOKEN,
    EventType.EVT_LISTENING: EVT_LISTENING_TOKEN,
    EventType.EVT_PLAYING: EVT_PLAYING_TOKEN,
}

EVENT_TO_ID: dict[EventType, int] = {
    EventType.EVT_IDLE: EVT_IDLE_ID,
    EventType.EVT_LISTENING: EVT_LISTENING_ID,
    EventType.EVT_PLAYING: EVT_PLAYING_ID,
}

# Note: During EVT_PLAYING, ACT_CONTINUE maps to ACT_LISTEN (<unused14>) per 01/02 specs
# ("PLAYING は {9, 14, 15} のみ許可", "B 再生中に A が短相槌を打って継続した区間を EVT_PLAYING -> ACT_LISTEN").
ACTION_TO_TOKEN: dict[ActionType, str] = {
    ActionType.ACT_IDLE: ACT_IDLE_TOKEN,
    ActionType.ACT_SPEAK: ACT_SPEAK_TOKEN,
    ActionType.ACT_LISTEN: ACT_LISTEN_TOKEN,
    ActionType.ACT_CONTINUE: ACT_LISTEN_TOKEN,
    ActionType.ACT_YIELD: ACT_YIELD_TOKEN,
}

ACTION_TO_ID: dict[ActionType, int] = {
    ActionType.ACT_IDLE: ACT_IDLE_ID,
    ActionType.ACT_SPEAK: ACT_SPEAK_ID,
    ActionType.ACT_LISTEN: ACT_LISTEN_ID,
    ActionType.ACT_CONTINUE: ACT_LISTEN_ID,
    ActionType.ACT_YIELD: ACT_YIELD_ID,
}

# Token-level FSM sets (02-v08-runtime-spec.md Section 3)
THOUGHT_FORBIDDEN_IDS: frozenset[int] = frozenset(
    list(range(6, 18)) + [TOOL_CALL_START_ID, TOOL_CALL_END_ID, THOUGHT_START_ID, TURN_START_ID, TURN_END_ID]
)
DECISION_ALLOWED_IDLE_LISTENING: frozenset[int] = frozenset(
    {ACT_IDLE_ID, ACT_SPEAK_ID, ACT_BACKCHANNEL_ID, ACT_LISTEN_ID}
)
DECISION_ALLOWED_PLAYING: frozenset[int] = frozenset(
    {ACT_IDLE_ID, ACT_LISTEN_ID, ACT_YIELD_ID}
)
BODY_BASE_FORBIDDEN_IDS: frozenset[int] = frozenset(
    list(range(6, 16)) + [TAG_END_ID, TOOL_CALL_END_ID, THOUGHT_START_ID, THOUGHT_END_ID, TURN_START_ID]
)
TAG_BODY_FORBIDDEN_IDS: frozenset[int] = frozenset(
    list(range(6, 17))
    + [TOOL_CALL_START_ID, TOOL_CALL_END_ID, THOUGHT_START_ID, THOUGHT_END_ID, TURN_START_ID, TURN_END_ID]
)
TOOL_CALL_FORBIDDEN_IDS: frozenset[int] = frozenset(
    list(range(6, 18)) + [TOOL_CALL_START_ID, THOUGHT_START_ID, THOUGHT_END_ID, TURN_START_ID, TURN_END_ID]
)


def contains_legacy_tokens(text: str) -> list[str]:
    """Return any forbidden legacy VOICE_* or <unused0..2> tokens found in text."""
    if not text:
        return []
    return LEGACY_TOKEN_PATTERN.findall(text)


# =============================================================================
# Text-First <|audio|> Formatting Helpers (Protocol v3)
# =============================================================================
def format_user_turn_text_first(
    event_type: EventType,
    context_text: str = "",
    include_audio: bool = True,
) -> str:
    """Format a Protocol v3 user turn with text/event tokens strictly BEFORE <|audio|>.

    Example:
        "<unused7> [playing: こんにちは]\n<|audio|>"
    """
    evt_tok = EVENT_TO_TOKEN[event_type]
    header_parts = [evt_tok]
    cleaned_ctx = context_text.strip()
    if cleaned_ctx:
        header_parts.append(cleaned_ctx)
    header = " ".join(header_parts)
    if include_audio:
        return f"{header}\n{AUDIO_TOKEN}"
    return header


def validate_text_first_audio_format(user_text: str) -> list[str]:
    """Verify Protocol v3 text-first <|audio|> ordering and absence of legacy tokens."""
    errors: list[str] = []
    legacy = contains_legacy_tokens(user_text)
    if legacy:
        errors.append(f"legacy tokens detected: {legacy}")
    if AUDIO_TOKEN in user_text:
        idx = user_text.index(AUDIO_TOKEN)
        prefix = user_text[:idx].strip()
        suffix = user_text[idx + len(AUDIO_TOKEN) :].strip()
        if not prefix:
            errors.append("text-first violation: event/text header must precede <|audio|>")
        if not any(tok in prefix for tok in EVENT_TO_TOKEN.values()):
            errors.append("missing Protocol v3 event token before <|audio|>")
        if suffix and suffix != TURN_END_TOKEN:
            errors.append(f"text-first violation: unexpected trailing text after <|audio|>: {suffix!r}")
    return errors


def format_model_turn(
    action: ActionType,
    ai_text: str = "",
    thought: str = "",
    tags: Sequence[str] = (),
    tool_calls: Sequence[dict[str, Any]] = (),
) -> str:
    """Format a Protocol v3 model response turn with thought channel + decision token + body."""
    act_tok = ACTION_TO_TOKEN[action]
    thought_block = f"{THOUGHT_START_TOKEN}thought\n{thought.strip()}{THOUGHT_END_TOKEN}"

    body_parts: list[str] = []
    if action == ActionType.ACT_SPEAK:
        for tag in tags:
            t = str(tag).strip()
            if t:
                body_parts.append(f"{TAG_START_TOKEN}{t}{TAG_END_TOKEN}")
        for tc in tool_calls:
            body_parts.append(
                f"{TOOL_CALL_START_TOKEN}{json.dumps(tc, ensure_ascii=False, separators=(',', ':'))}{TOOL_CALL_END_TOKEN}"
            )
        if ai_text.strip():
            body_parts.append(ai_text.strip())

    return f"{thought_block}{act_tok}{''.join(body_parts)}"


def format_turn_pair(turn: DialogueTurn, include_audio: bool = True) -> dict[str, str]:
    """Format a DialogueTurn into text-first user content and Protocol v3 assistant content."""
    ctx_parts: list[str] = []
    if turn.event_type == EventType.EVT_PLAYING and turn.ai_prev_playing_text:
        ctx_parts.append(f"[playing: {turn.ai_prev_playing_text.strip()}]")
    if turn.available_tags:
        ctx_parts.append(f"[tags: {', '.join(turn.available_tags)}]")
    if turn.available_tools:
        ctx_parts.append(f"[tools: {', '.join(turn.available_tools)}]")

    user_content = format_user_turn_text_first(
        event_type=turn.event_type,
        context_text=" ".join(ctx_parts),
        include_audio=include_audio,
    )
    assistant_content = format_model_turn(
        action=turn.action,
        ai_text=turn.ai_text,
        thought="",
        tags=turn.tags,
        tool_calls=turn.tool_calls,
    )
    return {
        "user": user_content,
        "assistant": assistant_content,
    }


# =============================================================================
# ProtocolV3FSM: Session-Level Duplex State Machine + Token-Level Logit Mask FSM
# =============================================================================
class DuplexState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    SPEAKING = "SPEAKING"
    YIELDING = "YIELDING"


class DecodePhase(str, Enum):
    THOUGHT = "THOUGHT"
    DECISION = "DECISION"
    BODY_SPEAK = "BODY_SPEAK"
    BODY_BACKCHANNEL = "BODY_BACKCHANNEL"
    TAG_BODY = "TAG_BODY"
    TOOL_CALL = "TOOL_CALL"
    DONE = "DONE"


class InvalidTransitionError(ValueError):
    """Raised when an illegal Protocol v3 state or token transition is attempted."""


@dataclass(frozen=True)
class TransitionRecord:
    step: int
    src_state: DuplexState
    dst_state: DuplexState
    trigger: str
    reason: str = ""


# Strict allowed state transitions for DuplexState
ALLOWED_DUPLEX_TRANSITIONS: dict[DuplexState, frozenset[DuplexState]] = {
    DuplexState.IDLE: frozenset({DuplexState.IDLE, DuplexState.LISTENING, DuplexState.SPEAKING}),
    DuplexState.LISTENING: frozenset({DuplexState.LISTENING, DuplexState.SPEAKING, DuplexState.IDLE}),
    DuplexState.SPEAKING: frozenset(
        {DuplexState.SPEAKING, DuplexState.YIELDING, DuplexState.LISTENING, DuplexState.IDLE}
    ),
    DuplexState.YIELDING: frozenset({DuplexState.LISTENING, DuplexState.IDLE}),
}


@dataclass
class ProtocolV3FSM:
    """Protocol v3 Finite State Machine (Session Duplex FSM + Token-Level Logit Mask FSM).

    Session states:
        IDLE <-> LISTENING -> SPEAKING -> YIELDING -> LISTENING / IDLE
    Token decode phases (02-v08-runtime-spec.md):
        THOUGHT -> DECISION -> BODY_SPEAK / BODY_BACKCHANNEL / TAG_BODY / TOOL_CALL -> DONE
    """

    state: DuplexState = DuplexState.IDLE
    decode_phase: DecodePhase = DecodePhase.THOUGHT
    event_type: EventType = EventType.EVT_IDLE
    available_tags: tuple[str, ...] = ()
    available_tools: tuple[str, ...] = ()
    max_tag_tokens: int = 8
    _tag_token_count: int = 0
    _return_body_phase: DecodePhase = DecodePhase.BODY_SPEAK
    _step_counter: int = 0
    history: list[TransitionRecord] = field(default_factory=list)

    def reset(self, initial_state: DuplexState = DuplexState.IDLE) -> None:
        self.state = initial_state
        self.decode_phase = DecodePhase.THOUGHT
        self.event_type = EventType.EVT_IDLE
        self._tag_token_count = 0
        self._return_body_phase = DecodePhase.BODY_SPEAK
        self._step_counter = 0
        self.history.clear()
        logger.info("ProtocolV3FSM reset to state=%s", initial_state.value)

    def can_transition(self, target: DuplexState) -> bool:
        return target in ALLOWED_DUPLEX_TRANSITIONS[self.state]

    def transition(
        self,
        target: DuplexState,
        trigger: str = "manual",
        reason: str = "",
    ) -> TransitionRecord:
        """Transition DuplexState with strict guard and structured logging."""
        if not self.can_transition(target):
            msg = (
                f"Illegal ProtocolV3FSM transition: {self.state.value} -> {target.value} "
                f"(trigger={trigger!r}, reason={reason!r})"
            )
            logger.warning(msg)
            raise InvalidTransitionError(msg)

        self._step_counter += 1
        rec = TransitionRecord(
            step=self._step_counter,
            src_state=self.state,
            dst_state=target,
            trigger=trigger,
            reason=reason,
        )
        self.state = target
        self.history.append(rec)
        logger.info(
            "ProtocolV3FSM step=%d %s -> %s (trigger=%s%s)",
            rec.step,
            rec.src_state.value,
            rec.dst_state.value,
            rec.trigger,
            f", reason={rec.reason}" if rec.reason else "",
        )
        return rec

    def apply_action(self, action: ActionType) -> TransitionRecord:
        """Apply a Protocol v3 model action to the session-level DuplexState."""
        if action == ActionType.ACT_IDLE:
            if self.state == DuplexState.SPEAKING:
                return self.transition(DuplexState.SPEAKING, trigger=action.value, reason="playback_noop")
            return self.transition(DuplexState.IDLE, trigger=action.value, reason="remain_or_enter_idle")

        if action == ActionType.ACT_LISTEN:
            if self.state == DuplexState.SPEAKING:
                # Non-interrupting backchannel during playback -> continue speaking
                return self.transition(DuplexState.SPEAKING, trigger=action.value, reason="continue_speaking")
            return self.transition(DuplexState.LISTENING, trigger=action.value, reason="listen_user")

        if action == ActionType.ACT_CONTINUE:
            if self.state != DuplexState.SPEAKING:
                msg = f"ACT_CONTINUE is only valid in SPEAKING state (current={self.state.value})"
                logger.warning(msg)
                raise InvalidTransitionError(msg)
            return self.transition(DuplexState.SPEAKING, trigger=action.value, reason="continue_playback")

        if action == ActionType.ACT_SPEAK:
            if self.state == DuplexState.YIELDING:
                msg = "ACT_SPEAK is forbidden while YIELDING; complete yield to LISTENING/IDLE first"
                logger.warning(msg)
                raise InvalidTransitionError(msg)
            return self.transition(DuplexState.SPEAKING, trigger=action.value, reason="start_speaking")

        if action == ActionType.ACT_YIELD:
            if self.state != DuplexState.SPEAKING:
                msg = f"ACT_YIELD is only valid in SPEAKING state (current={self.state.value})"
                logger.warning(msg)
                raise InvalidTransitionError(msg)
            return self.transition(DuplexState.YIELDING, trigger=action.value, reason="barge_in_yield")

        raise InvalidTransitionError(f"Unsupported action: {action!r}")

    def complete_yield(self, next_state: DuplexState = DuplexState.LISTENING) -> TransitionRecord:
        """Complete playback abort & KV rewind from YIELDING into LISTENING or IDLE."""
        if self.state != DuplexState.YIELDING:
            msg = f"complete_yield requires YIELDING state (current={self.state.value})"
            logger.warning(msg)
            raise InvalidTransitionError(msg)
        if next_state not in (DuplexState.LISTENING, DuplexState.IDLE):
            msg = f"complete_yield target must be LISTENING or IDLE (got {next_state.value})"
            logger.warning(msg)
            raise InvalidTransitionError(msg)
        return self.transition(next_state, trigger="complete_yield", reason="tts_aborted_and_kv_rewound")

    def complete_speaking(self, next_state: DuplexState = DuplexState.IDLE) -> TransitionRecord:
        """Finish normal AI playback from SPEAKING into IDLE or LISTENING."""
        if self.state != DuplexState.SPEAKING:
            msg = f"complete_speaking requires SPEAKING state (current={self.state.value})"
            logger.warning(msg)
            raise InvalidTransitionError(msg)
        if next_state not in (DuplexState.IDLE, DuplexState.LISTENING):
            msg = f"complete_speaking target must be IDLE or LISTENING (got {next_state.value})"
            logger.warning(msg)
            raise InvalidTransitionError(msg)
        return self.transition(next_state, trigger="complete_speaking", reason="playback_finished")

    # -------------------------------------------------------------------------
    # Token-Level Logit Mask FSM (02-v08-runtime-spec.md Section 3)
    # -------------------------------------------------------------------------
    def begin_decode(
        self,
        event_type: EventType,
        available_tags: Sequence[str] = (),
        available_tools: Sequence[str] = (),
        max_tag_tokens: int = 8,
    ) -> None:
        """Initialize per-turn token-level decoding constraints."""
        self.event_type = event_type
        self.available_tags = tuple(available_tags)
        self.available_tools = tuple(available_tools)
        self.max_tag_tokens = max(1, int(max_tag_tokens))
        self.decode_phase = DecodePhase.THOUGHT
        self._tag_token_count = 0
        self._return_body_phase = DecodePhase.BODY_SPEAK

    def allowed_decision_ids(self) -> frozenset[int]:
        if self.event_type == EventType.EVT_PLAYING:
            return DECISION_ALLOWED_PLAYING
        return DECISION_ALLOWED_IDLE_LISTENING

    def apply_logit_mask(self, logits: np.ndarray, in_place: bool = False) -> np.ndarray:
        """Apply Protocol v3 token-level logit mask (<0.05 ms/token pure NumPy)."""
        out = logits if in_place else logits.astype(np.float32, copy=True)
        vocab_size = out.shape[-1]

        def _mask_only(allowed: frozenset[int]) -> None:
            valid = [tid for tid in allowed if 0 <= tid < vocab_size]
            saved = out[..., valid].copy()
            out[...] = -np.inf
            out[..., valid] = saved

        def _mask_forbid(forbidden: frozenset[int] | set[int]) -> None:
            ids = [tid for tid in forbidden if 0 <= tid < vocab_size]
            if ids:
                out[..., ids] = -np.inf

        if self.decode_phase == DecodePhase.THOUGHT:
            _mask_forbid(THOUGHT_FORBIDDEN_IDS)
        elif self.decode_phase == DecodePhase.DECISION:
            _mask_only(self.allowed_decision_ids())
        elif self.decode_phase in (DecodePhase.BODY_SPEAK, DecodePhase.BODY_BACKCHANNEL):
            forbid = set(BODY_BASE_FORBIDDEN_IDS)
            if not self.available_tags:
                forbid.add(TAG_START_ID)
            if not self.available_tools:
                forbid.add(TOOL_CALL_START_ID)
            _mask_forbid(forbid)
        elif self.decode_phase == DecodePhase.TAG_BODY:
            if self._tag_token_count >= self.max_tag_tokens:
                _mask_only(frozenset({TAG_END_ID}))
            else:
                _mask_forbid(TAG_BODY_FORBIDDEN_IDS)
        elif self.decode_phase == DecodePhase.TOOL_CALL:
            _mask_forbid(TOOL_CALL_FORBIDDEN_IDS)
        elif self.decode_phase == DecodePhase.DONE:
            _mask_only(frozenset({TURN_END_ID}))

        return out

    def step_token(self, token_id: int) -> DecodePhase:
        """Advance token-level FSM upon sampling `token_id`, raising on illegal tokens."""
        phase = self.decode_phase

        if phase == DecodePhase.THOUGHT:
            if token_id in THOUGHT_FORBIDDEN_IDS:
                raise InvalidTransitionError(f"Forbidden token {token_id} in THOUGHT phase")
            if token_id == THOUGHT_END_ID:
                self.decode_phase = DecodePhase.DECISION
            return self.decode_phase

        if phase == DecodePhase.DECISION:
            allowed = self.allowed_decision_ids()
            if token_id not in allowed:
                raise InvalidTransitionError(
                    f"Illegal decision token {token_id} for {self.event_type.value} (allowed={sorted(allowed)})"
                )
            if token_id == ACT_SPEAK_ID:
                self.decode_phase = DecodePhase.BODY_SPEAK
                self._return_body_phase = DecodePhase.BODY_SPEAK
            elif token_id == ACT_BACKCHANNEL_ID:
                self.decode_phase = DecodePhase.BODY_BACKCHANNEL
                self._return_body_phase = DecodePhase.BODY_BACKCHANNEL
            else:
                # ACT_IDLE (9), ACT_LISTEN (14), ACT_YIELD (15) emit no body
                self.decode_phase = DecodePhase.DONE
            return self.decode_phase

        if phase in (DecodePhase.BODY_SPEAK, DecodePhase.BODY_BACKCHANNEL):
            if token_id in BODY_BASE_FORBIDDEN_IDS:
                raise InvalidTransitionError(f"Forbidden token {token_id} in {phase.value} phase")
            if token_id == TAG_START_ID:
                if not self.available_tags:
                    raise InvalidTransitionError("TAG_START (16) forbidden when available_tags is empty")
                self._tag_token_count = 0
                self.decode_phase = DecodePhase.TAG_BODY
            elif token_id == TOOL_CALL_START_ID:
                if not self.available_tools:
                    raise InvalidTransitionError("TOOL_CALL_START (48) forbidden when available_tools is empty")
                self.decode_phase = DecodePhase.TOOL_CALL
            elif token_id == TURN_END_ID:
                self.decode_phase = DecodePhase.DONE
            return self.decode_phase

        if phase == DecodePhase.TAG_BODY:
            if token_id == TAG_END_ID:
                self._tag_token_count = 0
                self.decode_phase = self._return_body_phase
                return self.decode_phase
            if self._tag_token_count >= self.max_tag_tokens:
                raise InvalidTransitionError(
                    f"TAG_BODY exceeded max_tag_tokens={self.max_tag_tokens}; only TAG_END ({TAG_END_ID}) allowed"
                )
            if token_id in TAG_BODY_FORBIDDEN_IDS:
                raise InvalidTransitionError(f"Forbidden token {token_id} in TAG_BODY phase")
            self._tag_token_count += 1
            return self.decode_phase

        if phase == DecodePhase.TOOL_CALL:
            if token_id in TOOL_CALL_FORBIDDEN_IDS:
                raise InvalidTransitionError(f"Forbidden token {token_id} in TOOL_CALL phase")
            if token_id == TOOL_CALL_END_ID:
                self.decode_phase = self._return_body_phase
            return self.decode_phase

        if phase == DecodePhase.DONE:
            if token_id != TURN_END_ID:
                raise InvalidTransitionError(f"Only TURN_END ({TURN_END_ID}) allowed in DONE phase, got {token_id}")
            return self.decode_phase

        raise InvalidTransitionError(f"Unknown decode phase: {phase!r}")
