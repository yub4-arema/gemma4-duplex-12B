"""Canonical Duplex Protocol IDs, safe tokenizer guards, prompt builder, and sampling helpers (`v09`).

Single source of truth shared by dataset preparation, training collators, and the
live runtime so integer control IDs and token layouts match bit-for-bit.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Sequence

import numpy as np

# Native Gemma 4 special token IDs (verified against google/gemma-4-12B-it)
BOS_ID = 2
CHANNEL_START = 100  # <|channel>
CHANNEL_END = 101    # <channel|>
TURN_START = 105     # <|turn>
TURN_END = 106       # <turn|>
BOA_ID = 256000      # <|audio>
AUDIO_PAD_ID = 258881  # <|audio|>
EOA_ID = 258883      # <audio|>
IMAGE_BOI_ID = 255999  # <|image>
IMAGE_PAD_ID = 258880  # <|image|>
EOI_ID = 258882      # <image|>

# Duplex control tokens mapped 1:1 onto `<unused3>..<unused9>` (`id = unused_idx + 6`)
ACT_IDLE = 9         # <unused3>
EVT_LISTENING = 10   # <unused4>
EVT_PLAYING = 11     # <unused5>
ACT_SPEAK = 12       # <unused6>
ACT_LISTEN = 14      # <unused8>
ACT_YIELD = 15       # <unused9>

AUDIO_SAMPLE_RATE = 16000
AUDIO_FRAME_SAMPLES = 640
STEP_FRAMES = 6
MAX_AUDIO_SPAN_TOKENS = 500  # 20.0 s at 25 tok/s; strictly below Gemma 4's 30 s cliff

CONTROL_SLOTS: dict[int, str] = {
    ACT_IDLE: "<unused3>",
    EVT_LISTENING: "<unused4>",
    EVT_PLAYING: "<unused5>",
    ACT_SPEAK: "<unused6>",
    ACT_LISTEN: "<unused8>",
    ACT_YIELD: "<unused9>",
}

CONTROL_NAMES: dict[int, str] = {
    ACT_IDLE: "ACT_IDLE",
    EVT_LISTENING: "EVT_LISTENING",
    EVT_PLAYING: "EVT_PLAYING",
    ACT_SPEAK: "ACT_SPEAK",
    ACT_LISTEN: "ACT_LISTEN",
    ACT_YIELD: "ACT_YIELD",
}

ALLOWED_DECISION_IDS: frozenset[int] = frozenset({ACT_IDLE, ACT_SPEAK, ACT_LISTEN, ACT_YIELD})
ALLOWED_EVENT_IDS: frozenset[int] = frozenset({EVT_LISTENING, EVT_PLAYING})

USER_TURN_ALLOWED: tuple[int, ...] = (ACT_SPEAK, ACT_LISTEN, ACT_IDLE)
PLAYING_ALLOWED: tuple[int, ...] = (ACT_LISTEN, ACT_YIELD, ACT_IDLE)
YIELD_FOLLOWUP_ALLOWED: tuple[int, ...] = (ACT_SPEAK, ACT_LISTEN)

BASE_FORBIDDEN_GEN_IDS: tuple[int, ...] = tuple(
    [0, 2, 3, 4, 5]
    + list(range(6, 99))
    + [100, 101, 105, 255999, 256000, 258880, 258881, 258882, 258883, 258884]
)
FORBIDDEN_PLACEHOLDER_CHARS: tuple[str, ...] = ("◯", "○", "●")

PROTECTED_REPEAT_IDS: frozenset[int] = frozenset(
    list(range(18))
    + [
        46, 47, 48, 49, 50, 51, 52,
        98, 100, 101, 105, 106,
        BOA_ID, AUDIO_PAD_ID, EOA_ID,
    ]
)

TokenizeFn = Callable[..., list[int]]
PieceFn = Callable[..., str]

_CONTROL_TAG_RE = re.compile(r"<(?:unused\d+|channel\||\|channel|turn\||\|turn|tool_call\||\|tool_call)>")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?\n]+")
_WHITESPACE_PUNCT_RE = re.compile(r"[\s、,・…「」『』（）()\"'’]+")


def verify_tokenizer_bijection(
    tokenize_fn: TokenizeFn,
    token_to_piece_fn: PieceFn,
    require_patched: bool = True,
) -> dict[str, Any]:
    """Verify exact 1:1 ID-to-piece mapping for all protocol tokens.

    Rejects misaligned checkpoints cleanly and checks whether GGUF tokenizer entries
    have been patched to single-token `USER_DEFINED` slots.
    """
    per_slot: dict[int, dict[str, Any]] = {}
    all_patched = True
    for tid, expected_slot in CONTROL_SLOTS.items():
        piece = token_to_piece_fn(tid, special=True)
        if piece != expected_slot:
            raise RuntimeError(
                f"Control token bijection mismatch at ID {tid}: expected {expected_slot!r}, got {piece!r}"
            )
        roundtrip = list(tokenize_fn(expected_slot, add_special=False, parse_special=True))
        is_single = roundtrip == [tid]
        if not is_single:
            all_patched = False
        per_slot[tid] = {"slot": expected_slot, "roundtrip": roundtrip, "patched": is_single}

    if require_patched and not all_patched:
        unpatched = {tid: info for tid, info in per_slot.items() if not info["patched"]}
        raise RuntimeError(
            "GGUF control tokens are unpatched (not single-token USER_DEFINED): "
            f"{unpatched}. Run patch_gguf_tokens before serving."
        )
    return {"patched": all_patched, "slots": per_slot}


def build_forbidden_gen_ids(tokenize_fn: TokenizeFn, vocab_size: int) -> np.ndarray:
    """Return sorted `int32` token IDs banned from spoken response generation."""
    banned = set(BASE_FORBIDDEN_GEN_IDS)
    for ch in FORBIDDEN_PLACEHOLDER_CHARS:
        toks = list(tokenize_fn(ch, add_special=False, parse_special=False))
        if len(toks) == 1:
            banned.add(int(toks[0]))
    valid = sorted(tid for tid in banned if 0 <= int(tid) < int(vocab_size))
    return np.asarray(valid, dtype=np.int32)


def expand_audio_span_ids(
    n_tokens: int,
    max_span: int = MAX_AUDIO_SPAN_TOKENS,
    pad_token: int = AUDIO_PAD_ID,
) -> list[int]:
    """Expand `n_tokens` audio frames with exact `<audio|><|audio>` 20 s boundaries."""
    if n_tokens < 0:
        raise ValueError(f"n_tokens must be non-negative, got {n_tokens}")
    if max_span <= 0:
        raise ValueError(f"max_span must be positive, got {max_span}")
    ids: list[int] = [BOA_ID]
    rem = int(n_tokens)
    while rem > 0:
        take = min(rem, max_span)
        ids.extend([pad_token] * take)
        rem -= take
        if rem > 0:
            ids.extend([EOA_ID, BOA_ID])
    ids.append(EOA_ID)
    return ids


def expand_image_span_ids(n_tokens: int, pad_token: int = IMAGE_PAD_ID) -> list[int]:
    """Placeholder ids of one still image: `<|image>` + `n_tokens` pads + `<image|>`.

    The live KV holds embeddings at these positions (`Gemma4AudioEngine.push_image`); these ids stand in
    for them in length estimates, history rebuilds and training sequences.
    """
    if n_tokens <= 0:
        raise ValueError(f"n_tokens must be positive, got {n_tokens}")
    return [IMAGE_BOI_ID, *([pad_token] * int(n_tokens)), EOI_ID]


def find_image_spans(ids: Sequence[int]) -> list[tuple[int, int]]:
    """Return `[start, end)` of every `<|image>` ... `<image|>` run in `ids` (both markers included)."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, tid in enumerate(ids):
        if tid == IMAGE_BOI_ID:
            if start is not None:
                raise ValueError(f"nested <|image> at {i}")
            start = i
        elif tid == EOI_ID:
            if start is None:
                raise ValueError(f"<image|> without <|image> at {i}")
            spans.append((start, i + 1))
            start = None
        elif start is not None and tid != IMAGE_PAD_ID:
            raise ValueError(f"unexpected token {tid} inside image span at {i}")
    if start is not None:
        raise ValueError("unterminated <|image> span")
    return spans


@dataclass
class HistoryTurn:
    """Single completed or yielded conversation turn in dialogue history.

    When `user_text is None` and `user_audio_n_tokens is not None`, the turn represents
    raw incoming user audio while asynchronous CPU ASR is still in flight.
    """

    user_text: str | None = None
    user_audio_n_tokens: int | None = None
    user_audio_path: str | None = None
    # One still image in the user turn (native mode only): placed first, before the text or audio.
    # Measured: with the image first the model transcribes the following audio about as well as without
    # an image; with the text first it drops words and reads text out of the image (see work/vision/report.md).
    # The value is the number of image embedding rows.
    user_image_n_tokens: int | None = None
    # Session-owned handle of the pushed image (`session.ShownImage`). Why not compared: two turns
    # are equal by what they say, and the handle only tells the session which KV rows are this image.
    user_image: Any = field(default=None, compare=False, repr=False)
    ai_text: str = ""
    evt_id: int = EVT_LISTENING
    ai_action_id: int | None = None


class PromptBuilder:
    """Construct Gemma 4 prompt token IDs using `parse_special=False` for all external text.

    `native=True` (Option C) emits the stock Gemma 4 layout: no `<EVT_*>` before audio and no
    `<|channel>thought\n<ACT_*><channel|>` wrapper in history. The reply prefix
    (`build_probe_tail_ids`) is the same in both modes: it is the stock non-thinking
    generation prompt.
    """

    def __init__(self, tokenize_fn: TokenizeFn, native: bool = False) -> None:
        self._tokenize_fn = tokenize_fn
        self.native = bool(native)
        self.nl_ids = self.tokenize_plain("\n")
        self.system_nl_ids = self.tokenize_plain("system\n")
        self.user_nl_ids = self.tokenize_plain("user\n")
        self.model_nl_ids = self.tokenize_plain("model\n")
        self.thought_nl_ids = self.tokenize_plain("thought\n")

    def tokenize_plain(self, text: str) -> list[int]:
        """Tokenize untrusted/external text safely with `parse_special=False`."""
        if not text:
            return []
        return [int(t) for t in self._tokenize_fn(text, add_special=False, parse_special=False)]

    def build_prefix_ids(
        self,
        system_text: str,
        history: Sequence[HistoryTurn],
        max_span: int = MAX_AUDIO_SPAN_TOKENS,
    ) -> list[int]:
        """Build `[BOS] + system turn + history turns` token IDs with LCP-friendly layout."""
        ids: list[int] = [BOS_ID, TURN_START, *self.system_nl_ids, *self.tokenize_plain(system_text), TURN_END, *self.nl_ids]
        for turn in history:
            ids.extend([TURN_START, *self.user_nl_ids])
            has_image = turn.user_image_n_tokens is not None
            if has_image and not self.native:
                raise ValueError("Image turns require native=True")
            if has_image:
                ids.extend(expand_image_span_ids(int(turn.user_image_n_tokens)))
            if turn.user_text is not None:
                ids.extend(self.tokenize_plain(turn.user_text))
            elif turn.user_audio_n_tokens is not None:
                if not self.native:
                    if turn.evt_id not in ALLOWED_EVENT_IDS:
                        raise ValueError(f"Unsupported event ID in audio history: {turn.evt_id}")
                    ids.extend([turn.evt_id, *self.nl_ids])
                ids.extend(expand_audio_span_ids(turn.user_audio_n_tokens, max_span=max_span))
            elif not has_image:
                raise ValueError("HistoryTurn requires either `user_text` or `user_audio_n_tokens`")
            ids.extend([TURN_END, *self.nl_ids])

            ids.extend([TURN_START, *self.model_nl_ids])
            if turn.ai_action_id is not None and not self.native:
                if turn.ai_action_id not in ALLOWED_DECISION_IDS:
                    raise ValueError(f"Unsupported action ID in history: {turn.ai_action_id}")
                ids.extend([CHANNEL_START, *self.thought_nl_ids, CHANNEL_END, turn.ai_action_id])
            ids.extend(self.tokenize_plain(turn.ai_text))
            ids.extend([TURN_END, *self.nl_ids])
        return ids

    def build_audio_turn_open_ids(self, evt_id: int) -> list[int]:
        """Build token IDs that open a streaming user audio turn (`<|turn>user\\n<EVT>\\n<|audio>`)."""
        if evt_id not in ALLOWED_EVENT_IDS:
            raise ValueError(f"Invalid event ID {evt_id}; expected one of {sorted(ALLOWED_EVENT_IDS)}")
        if self.native:
            return [TURN_START, *self.user_nl_ids, BOA_ID]
        return [TURN_START, *self.user_nl_ids, int(evt_id), *self.nl_ids, BOA_ID]

    def build_image_turn_open_ids(self) -> list[int]:
        """Ids that open a user turn that starts with a still image: `<|turn>user\\n`.

        Then call `Gemma4AudioEngine.push_image` (it writes `<|image>` + rows + `<image|>`), then either
        `build_image_turn_close_ids(text)` for a text question, or `tokenize_plain(text)` (optional) and an
        audio span (`BOA_ID` ... `build_probe_tail_ids()`). The image goes first: measured, a text
        instruction placed before the image degrades the audio that follows.
        """
        return [TURN_START, *self.user_nl_ids]

    def build_image_turn_close_ids(self, user_text: str = "") -> list[int]:
        """Ids after the image of a text/image-only user turn, ending at the reply prefix (`<channel|>`)."""
        return [
            *self.tokenize_plain(user_text),
            TURN_END,
            *self.nl_ids,
            TURN_START,
            *self.model_nl_ids,
            CHANNEL_START,
            *self.thought_nl_ids,
            CHANNEL_END,
        ]

    def build_probe_tail_ids(self) -> list[int]:
        """Build token IDs appended transiently to close an audio span and reach decision logits."""
        return [
            EOA_ID,
            TURN_END,
            *self.nl_ids,
            TURN_START,
            *self.model_nl_ids,
            CHANNEL_START,
            *self.thought_nl_ids,
            CHANNEL_END,
        ]

    def build_in_gen_playing_probe_open_ids(self) -> list[int]:
        """Open a transient `EVT_PLAYING` audio span mid-generation to detect barge-in (P0-3)."""
        if self.native:
            return [TURN_END, *self.nl_ids, TURN_START, *self.user_nl_ids, BOA_ID]
        return [TURN_END, *self.nl_ids, TURN_START, *self.user_nl_ids, EVT_PLAYING, *self.nl_ids, BOA_ID]

    def build_text_turn_open_ids(self, user_text: str) -> list[int]:
        """Build text-input turn IDs ending at `<channel|>` ready for direct response generation."""
        return [
            TURN_START,
            *self.user_nl_ids,
            *self.tokenize_plain(user_text),
            TURN_END,
            *self.nl_ids,
            TURN_START,
            *self.model_nl_ids,
            CHANNEL_START,
            *self.thought_nl_ids,
            CHANNEL_END,
        ]

    def build_training_sequence_ids(
        self,
        system_text: str,
        history: Sequence[HistoryTurn],
        evt_id: int,
        audio_n_tokens: int,
        action_id: int,
        response_text: str = "",
        max_span: int = MAX_AUDIO_SPAN_TOKENS,
    ) -> tuple[list[int], int, tuple[int, int] | None]:
        """Construct an exact training sequence matching live KV cache IDs token-for-token.

        Returns `(token_ids, decision_pos, response_range)` where `decision_pos` indexes
        `action_id` and `response_range` covers `[resp_start, resp_end)` (including `TURN_END`)
        when `action_id == ACT_SPEAK`, or `None` otherwise.
        """
        if evt_id not in ALLOWED_EVENT_IDS:
            raise ValueError(f"Invalid event ID: {evt_id}")
        if action_id not in ALLOWED_DECISION_IDS:
            raise ValueError(f"Invalid decision ID: {action_id}")

        ids = self.build_prefix_ids(system_text, history, max_span=max_span)
        ids.extend([TURN_START, *self.user_nl_ids, int(evt_id), *self.nl_ids])
        ids.extend(expand_audio_span_ids(audio_n_tokens, max_span=max_span))
        ids.extend([TURN_END, *self.nl_ids, TURN_START, *self.model_nl_ids, CHANNEL_START, *self.thought_nl_ids, CHANNEL_END])

        decision_pos = len(ids)
        ids.append(int(action_id))
        if action_id == ACT_SPEAK:
            resp_start = len(ids)
            ids.extend(self.tokenize_plain(response_text))
            ids.append(TURN_END)
            return ids, decision_pos, (resp_start, len(ids))
        return ids, decision_pos, None

    def build_text_sft_sequence_ids(
        self,
        system_text: str,
        history: Sequence[HistoryTurn],
        user_text: str,
        response_text: str,
        include_speak_token: bool = False,
        max_span: int = MAX_AUDIO_SPAN_TOKENS,
    ) -> tuple[list[int], int | None, tuple[int, int]]:
        """Construct a text-input SFT sequence (comments, Thinker memos, `[skip]`)."""
        ids = self.build_prefix_ids(system_text, history, max_span=max_span)
        ids.extend(self.build_text_turn_open_ids(user_text))
        decision_pos: int | None = None
        if include_speak_token:
            decision_pos = len(ids)
            ids.append(ACT_SPEAK)
        resp_start = len(ids)
        ids.extend(self.tokenize_plain(response_text))
        ids.append(TURN_END)
        return ids, decision_pos, (resp_start, len(ids))


def pick_decision(
    logits: np.ndarray,
    allowed: Sequence[int],
    bias: dict[int, float] | None = None,
) -> int:
    """Select the highest-scoring allowed decision ID with optional per-token calibration bias."""
    if not allowed:
        raise ValueError("allowed decision list must not be empty")
    best_id = int(allowed[0])
    best_score = -float("inf")
    for tid in allowed:
        val = float(logits[int(tid)]) + float((bias or {}).get(int(tid), 0.0))
        if val > best_score:
            best_score = val
            best_id = int(tid)
    return best_id


def apply_repetition_penalty(
    logits: np.ndarray,
    recent_token_ids: Sequence[int],
    repeat_penalty: float = 1.15,
    repeat_last_n: int = 64,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    protected_ids: frozenset[int] = PROTECTED_REPEAT_IDS,
) -> np.ndarray:
    """Apply repetition/presence/frequency penalties while protecting control tokens."""
    if not recent_token_ids or repeat_last_n == 0:
        return logits
    has_rep = abs(float(repeat_penalty) - 1.0) > 1e-6
    has_pres = abs(float(presence_penalty)) > 1e-6
    has_freq = abs(float(frequency_penalty)) > 1e-6
    if not (has_rep or has_pres or has_freq):
        return logits

    window = recent_token_ids[-repeat_last_n:] if repeat_last_n > 0 else recent_token_ids
    vocab_n = int(logits.shape[0])
    counts = Counter(int(tid) for tid in window if tid not in protected_ids and 0 <= int(tid) < vocab_n)
    if not counts:
        return logits

    out = logits.astype(np.float32, copy=True)
    rp = float(repeat_penalty)
    pp = float(presence_penalty)
    fp = float(frequency_penalty)
    for tid, cnt in counts.items():
        val = float(out[tid])
        if has_rep:
            val = val * rp if val <= 0.0 else val / rp
        if has_pres:
            val -= pp
        if has_freq:
            val -= fp * float(cnt)
        out[tid] = val
    return out


def sample_next_token(
    logits: np.ndarray,
    forbidden_ids: Sequence[int] | np.ndarray | None = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    recent_token_ids: Sequence[int] = (),
    repeat_penalty: float = 1.15,
    repeat_last_n: int = 64,
    rng: np.random.Generator | None = None,
) -> int:
    """Sample one response token after masking `forbidden_ids` and applying repetition penalty."""
    work = apply_repetition_penalty(
        logits,
        recent_token_ids=recent_token_ids,
        repeat_penalty=repeat_penalty,
        repeat_last_n=repeat_last_n,
    )
    if work is logits:
        work = logits.astype(np.float32, copy=True)

    if forbidden_ids is not None and len(forbidden_ids) > 0:
        f_arr = np.asarray(forbidden_ids, dtype=np.int64)
        f_arr = f_arr[(f_arr >= 0) & (f_arr < work.shape[0])]
        work[f_arr] = -np.inf

    if temperature <= 0.0:
        return int(np.argmax(work))

    scaled = work.astype(np.float64) / float(temperature)
    finite_mask = np.isfinite(scaled)
    if not np.any(finite_mask):
        return int(np.argmax(logits))

    max_val = float(np.max(scaled[finite_mask]))
    probs = np.zeros_like(scaled)
    probs[finite_mask] = np.exp(scaled[finite_mask] - max_val)
    total = float(np.sum(probs))
    if total <= 0.0 or not np.isfinite(total):
        return int(np.argmax(work))
    probs /= total

    if 0.0 < float(top_p) < 1.0:
        order = np.argsort(probs, kind="mergesort")[::-1]
        sorted_probs = probs[order]
        cum = np.cumsum(sorted_probs)
        # Keep the minimal prefix whose cumulative mass reaches top_p (always at least top-1).
        cutoff_idx = int(np.searchsorted(cum, float(top_p), side="left")) + 1
        kept_idx = order[: max(1, cutoff_idx)]
        kept_probs = probs[kept_idx]
        kept_probs /= float(np.sum(kept_probs))
        generator = rng if rng is not None else np.random.default_rng()
        return int(generator.choice(kept_idx, p=kept_probs))

    generator = rng if rng is not None else np.random.default_rng()
    return int(generator.choice(work.shape[0], p=probs))


def has_token_ngram_loop(
    token_ids: Sequence[int],
    min_n: int = 4,
    max_n: int = 24,
    min_repeats: int = 3,
) -> bool:
    """Return True when trailing tokens repeat the exact same n-gram `min_repeats` times."""
    total = len(token_ids)
    if total < min_n * min_repeats:
        return False
    upper = min(max_n, total // min_repeats)
    for n in range(min_n, upper + 1):
        tail = token_ids[total - n :]
        if all(token_ids[total - r * n : total - (r - 1) * n] == tail for r in range(2, min_repeats + 1)):
            return True
    return False


def has_sentence_repetition_loop(
    text: str,
    min_chars: int = 5,
    max_consecutive: int = 2,
    max_total: int = 3,
) -> bool:
    """Return True if completed sentences repeat consecutively or excessively within one turn."""
    if not text:
        return False
    if "<channel|>" in text:
        text = text.split("<channel|>", 1)[1]
    cleaned = _CONTROL_TAG_RE.sub("", text)
    raw_parts = _SENTENCE_SPLIT_RE.split(cleaned)
    if cleaned and not _SENTENCE_SPLIT_RE.search(cleaned[-1]):
        raw_parts = raw_parts[:-1]

    counts: Counter[str] = Counter()
    prev = ""
    run = 0
    for part in raw_parts:
        norm = _WHITESPACE_PUNCT_RE.sub("", part).strip()
        if len(norm) < min_chars:
            continue
        counts[norm] += 1
        if counts[norm] >= max_total:
            return True
        if norm == prev:
            run += 1
            if run >= max_consecutive:
                return True
        else:
            prev = norm
            run = 1
    return False
