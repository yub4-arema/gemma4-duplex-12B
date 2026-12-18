"""Labels of the integrated probe (G4-G8), made from the values Gemini wrote in the scripts and the synthesis timeline.

Nothing here looks at sound, silence or text: a label comes from `bc` flags, `expect`, `natural_after_s`, `onset_seg` and
the times at which the synthesizer put each part. The same script values give the same labels whatever the quiet in between.

Tick n ends at (n + 1) * 240 ms. Class indices follow probe.HEAD_CLASSES:
  listening IDLE=0 LISTEN=1 SPEAK=2 BACKCHANNEL=3 / gap WAIT=0 INITIATE=1 CONTINUE=2 USER=3 / playing IDLE=0 LISTEN=1 YIELD=2
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as M  # noqa: E402

TICK_MS = M.TICK_MS
IDLE, LISTEN, SPEAK, BACKCHANNEL = 0, 1, 2, 3
WAIT, INITIATE, CONTINUE, USER = 0, 1, 2, 3
YIELD = 2
BC_BEFORE_MS, BC_AFTER_MS = 240.0, 480.0  # a backchannel tick: its end is within [point - 240, point + 480] (G4's window)
_GAP_EXPECT = {"initiative": ("speak", INITIATE), "continuation": ("continue", CONTINUE)}


def bc_points_ms(segments: Sequence[dict], seg_end_ms: Sequence[float]) -> list[float]:
    """End times of the segments Gemini flagged `bc: true` (the last segment is the end of the talk: never a point)."""
    if len(segments) != len(seg_end_ms):
        raise ValueError(f"{len(segments)} segments but {len(seg_end_ms)} end times")
    return [float(seg_end_ms[i]) for i, seg in enumerate(segments[:-1]) if seg.get("bc")]


def listening_labels(n_ticks: int, lead_ms: float, end_ms: float | None, reply: bool, bc_ms: Sequence[float] = ()) -> list[int]:
    """The G8 labels (IDLE / LISTEN / SPEAK), with BACKCHANNEL on the listening ticks around each backchannel point."""
    y = M.labels(n_ticks, lead_ms, end_ms, reply)
    for p in bc_ms:
        for n in range(n_ticks):
            t_end = (n + 1) * TICK_MS
            if p - BC_BEFORE_MS <= t_end <= p + BC_AFTER_MS and y[n] == LISTEN:
                y[n] = BACKCHANNEL
    return y


def gap_labels(n_ticks: int, silence_from_ms: float, expect: str, natural_after_s: float | None, kind: str, user_onset_ms: float | None = None) -> list[int]:
    """WAIT everywhere, except INITIATE / CONTINUE from the first tick that ends at or after silence_from + natural_after_s.

    A row where the user starts to talk inside the gap (`user_onset_ms`, the value the synthesizer put the voice at) is USER from the
    first tick that ends at or after that time to the end. Such a row has nothing to speak up about (`expect` is stay)."""
    if kind not in _GAP_EXPECT:
        raise ValueError(f"unknown gap kind {kind!r}")
    speak_word, out = _GAP_EXPECT[kind]
    if user_onset_ms is not None:
        if expect != "stay":
            raise ValueError("a row where the user starts to talk has nothing to speak up about: expect must be 'stay'")
        if not (0.0 < user_onset_ms <= n_ticks * TICK_MS and user_onset_ms >= silence_from_ms):
            raise ValueError(f"user_onset_ms {user_onset_ms} is outside the row ({silence_from_ms}..{n_ticks * TICK_MS} ms)")
        return [USER if (n + 1) * TICK_MS >= user_onset_ms else WAIT for n in range(n_ticks)]
    if expect == "stay":
        return [WAIT] * n_ticks
    if expect != speak_word:
        raise ValueError(f"expect {expect!r} does not belong to {kind!r} (it is {speak_word!r} or 'stay')")
    if natural_after_s is None:
        raise ValueError("a scene to speak in needs natural_after_s")
    at = silence_from_ms + 1000.0 * natural_after_s
    return [out if (n + 1) * TICK_MS >= at else WAIT for n in range(n_ticks)]


def onset_ms(seg_start_ms: Sequence[float], onset_seg: int) -> float:
    """Where the user starts to talk: the start of the AI segment Gemini named. Not the first, not the last segment."""
    if not 1 <= onset_seg <= len(seg_start_ms) - 2:
        raise ValueError(f"onset_seg {onset_seg} is outside 1..{len(seg_start_ms) - 2}")
    return float(seg_start_ms[onset_seg])


def row_labels(row: dict) -> list[int]:
    """The per-tick labels of a table row, by the head the row is for."""
    head = row.get("head")
    if head == "listening":
        return listening_labels(row["n_ticks"], row["lead_ms"], row["end_ms"], row["reply"], row.get("bc_ms") or [])
    if head == "gap":
        return gap_labels(row["n_ticks"], row["silence_from_ms"], row["expect"], row.get("natural_after_s"), row["gap_kind"], row.get("user_onset_ms"))
    if head == "playing":
        return M.labels_playing(row["n_ticks"], row["lead_ms"], row["label_kind"], row.get("shift_ticks", 0))
    raise ValueError(f"unknown head {head!r}")


def gap_labels_for_row(row: dict) -> list[int]:
    """Per-tick labels of the gap head. The gap head is also read in the listening state after speech was heard, so every listening
    row (a talk, a short reply, a trailing-off clip) is all WAIT: nothing there is a time to speak up. A gap row has its own labels."""
    head = row.get("head")
    if head == "listening":
        return [WAIT] * int(row["n_ticks"])
    if head == "gap":
        return gap_labels(row["n_ticks"], row["silence_from_ms"], row["expect"], row.get("natural_after_s"), row["gap_kind"], row.get("user_onset_ms"))
    raise ValueError(f"the gap head is not trained on {head!r} rows")


def drop_eval_overlap(rows: list[dict], speakers: set[str] | None = None, hashes: set[str] | None = None) -> list[dict]:
    """Rows without a speaker, an audio file or a content 8-gram that rail/data uses (default: the audit's own index)."""
    sys.path.insert(0, str(M.V091 / "scripts"))
    import audit_dataset as audit

    ev = audit.rail_eval_index()
    speakers = ev["speakers"] if speakers is None else speakers
    hashes = ev["hashes"] if hashes is None else hashes
    grams: set[str] = set()
    for t in ev["texts"]:
        grams |= audit.extract_char_ngrams(t)
    keep = []
    for r in rows:
        if r.get("speaker") in speakers or r.get("audio_sha256") in hashes:
            continue
        shared = audit.extract_char_ngrams(r["text"]) & grams if r.get("text") else set()
        if any(not audit.is_ending_only_gram(g) for g in shared):
            continue
        keep.append(r)
    return keep
