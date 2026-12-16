"""Direct calls of the pure helpers in `protocol.py`: boundary values, zero, -1, empty and non-finite input."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

for _p in (Path(__file__).resolve().parents[1] / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tofu_duplex.protocol as protocol  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    AUDIO_PAD_ID,
    BOA_ID,
    CONTROL_SLOTS,
    EOA_ID,
    PromptBuilder,
    apply_repetition_penalty,
    build_forbidden_gen_ids,
    expand_audio_span_ids,
    has_sentence_repetition_loop,
    sample_next_token,
    verify_tokenizer_bijection,
)

_EXPAND_CHILD = r"""
import json, sys
from tofu_duplex.protocol import expand_audio_span_ids as f
out = {"n5_span3": f(5, max_span=3), "n0": f(0), "n2_span1": f(2, max_span=1), "n3_span3": f(3, max_span=3)}
for name, args in (("neg_n", (-1,)), ("span0", (0, 0)), ("span_neg", (4, -1)), ("span0_n5", (5, 0))):
    try:
        f(*args) if name != "span0" and name != "span0_n5" else f(args[0], max_span=args[1])
        out[name] = "no error"
    except ValueError as exc:
        out[name] = "ValueError"
print(json.dumps(out))
"""


@pytest.mark.hang_probe
def test_expand_audio_span_ids_ends_and_validates_in_a_bounded_child() -> None:
    """A loop that never ends (while rem >= 0, max_span 0 with frames) must fail here by the time limit."""
    pkg_parent = str(Path(protocol.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": pkg_parent, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run([sys.executable, "-c", _EXPAND_CHILD], env=env, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        pytest.fail("expand_audio_span_ids did not return within 20 s")
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    pad = AUDIO_PAD_ID
    assert got["n5_span3"] == [BOA_ID, pad, pad, pad, EOA_ID, BOA_ID, pad, pad, EOA_ID]
    assert got["n0"] == [BOA_ID, EOA_ID]
    assert got["n2_span1"] == [BOA_ID, pad, EOA_ID, BOA_ID, pad, EOA_ID]
    assert got["n3_span3"] == [BOA_ID, pad, pad, pad, EOA_ID]
    assert got["neg_n"] == "ValueError"
    assert got["span0"] == "ValueError"
    assert got["span_neg"] == "ValueError"
    assert got["span0_n5"] == "ValueError"


# ------------------------------------------------------------------ tokenizer bijection
def _piece(tid: int, special: bool = False) -> str:
    return CONTROL_SLOTS[tid] if special else "?"


def test_bijection_reads_pieces_and_tokenizes_with_special_parsing() -> None:
    calls: list[tuple[str, bool, bool]] = []
    slot_to_id = {v: k for k, v in CONTROL_SLOTS.items()}

    def tok(text: str, add_special: bool = True, parse_special: bool = False) -> list[int]:
        calls.append((text, add_special, parse_special))
        return [slot_to_id[text]] if parse_special else [1, 2, 3]

    info = verify_tokenizer_bijection(tok, _piece)
    assert info["patched"] is True
    assert all(s["roundtrip"] == [tid] for tid, s in info["slots"].items())
    assert calls and all(add is False and parse is True for _, add, parse in calls)


def test_bijection_rejects_a_piece_read_without_special() -> None:
    with pytest.raises(RuntimeError, match="bijection mismatch"):
        verify_tokenizer_bijection(lambda t, **k: [0], lambda tid, special=False: "?")


def test_bijection_reports_unpatched_slot_when_not_required() -> None:
    info = verify_tokenizer_bijection(lambda t, **k: [1, 2], _piece, require_patched=False)
    assert info["patched"] is False
    with pytest.raises(RuntimeError, match="unpatched"):
        verify_tokenizer_bijection(lambda t, **k: [1, 2], _piece)


# ------------------------------------------------------------------ forbidden ids
def test_forbidden_ids_include_zero_and_tokenize_plain_text() -> None:
    seen: list[tuple[str, bool, bool]] = []

    def tok(text: str, add_special: bool = True, parse_special: bool = False) -> list[int]:
        seen.append((text, add_special, parse_special))
        return {"◯": [777], "○": [778, 779], "●": [780]}[text]

    ids = build_forbidden_gen_ids(tok, vocab_size=300000)
    assert ids.dtype == np.int32
    assert ids[0] == 0 and 2 in ids
    assert 777 in ids and 780 in ids and 778 not in ids and 779 not in ids
    assert list(ids) == sorted(set(ids.tolist()))
    assert seen and all(add is False and parse is False for _, add, parse in seen)


def test_forbidden_ids_drop_ids_at_or_above_vocab_size() -> None:
    ids = build_forbidden_gen_ids(lambda t, **k: [50], vocab_size=50)
    assert 50 not in ids and 49 in ids and max(ids) == 49


# ------------------------------------------------------------------ prompt builder
def test_prompt_builder_tokenizes_external_text_without_special_parsing() -> None:
    seen: list[tuple[str, bool, bool]] = []

    def tok(text: str, add_special: bool = True, parse_special: bool = False) -> list[int]:
        seen.append((text, add_special, parse_special))
        return [ord(c) for c in text]

    pb = PromptBuilder(tok)
    assert pb.native is False
    seen.clear()
    assert pb.tokenize_plain("ab") == [97, 98]
    assert seen == [("ab", False, False)]
    assert pb.tokenize_plain("") == []
    assert PromptBuilder(tok, native=True).native is True


# ------------------------------------------------------------------ repetition penalty
def _logits(n: int = 30) -> np.ndarray:
    return np.linspace(-2.0, 3.0, n).astype(np.float32)


def test_presence_and_frequency_penalty_of_exactly_1e6_count_as_off() -> None:
    lg = _logits()
    assert apply_repetition_penalty(lg, [20, 21], repeat_penalty=1.0, presence_penalty=1e-6) is lg
    assert apply_repetition_penalty(lg, [20, 21], repeat_penalty=1.0, frequency_penalty=1e-6) is lg
    assert apply_repetition_penalty(lg, [20, 21], repeat_penalty=1.0, frequency_penalty=-1e-6) is lg
    out = apply_repetition_penalty(lg, [20, 21], repeat_penalty=1.0, presence_penalty=1e-3)
    assert out is not lg and out[20] < lg[20]


def test_repeat_last_n_window_one_and_minus_one() -> None:
    lg = np.full(30, 4.0, dtype=np.float32)
    last_only = apply_repetition_penalty(lg, [20, 21], repeat_penalty=2.0, repeat_last_n=1)
    assert last_only[21] == 2.0 and last_only[20] == 4.0
    whole = apply_repetition_penalty(lg, [20, 21], repeat_penalty=2.0, repeat_last_n=-1)
    assert whole[20] == 2.0 and whole[21] == 2.0
    none = apply_repetition_penalty(lg, [20, 21], repeat_penalty=2.0, repeat_last_n=0)
    assert none is lg


def test_penalty_sign_handling_and_protected_ids() -> None:
    lg = np.zeros(30, dtype=np.float32)
    lg[20], lg[21], lg[5] = 2.0, -2.0, 2.0
    out = apply_repetition_penalty(lg, [20, 21, 5, 99, -1], repeat_penalty=2.0)
    assert out[20] == 1.0 and out[21] == -4.0 and out[5] == 2.0
    assert lg[20] == 2.0
    out2 = apply_repetition_penalty(lg, [22, 22, 22], repeat_penalty=1.0, presence_penalty=0.5, frequency_penalty=0.25)
    assert out2[22] == pytest.approx(-0.5 - 0.75)


# ------------------------------------------------------------------ sampling
def test_forbidden_mask_edges() -> None:
    lg = np.array([9, 1, 2, 3, 4, 5, 6, 7.5], dtype=np.float32)
    assert sample_next_token(lg, forbidden_ids=[0], temperature=0.0) == 7
    assert sample_next_token(lg, forbidden_ids=[8], temperature=0.0) == 0
    assert sample_next_token(lg, forbidden_ids=[-1], temperature=0.0) == 0
    lg2 = np.array([1, 2, 3, 4, 5, 6, 7, 9], dtype=np.float32)
    assert sample_next_token(lg2, forbidden_ids=[-1], temperature=0.0) == 7
    assert sample_next_token(lg2, forbidden_ids=np.array([7]), temperature=0.0) == 6
    assert sample_next_token(lg2, forbidden_ids=[], temperature=0.0) == 7


def _softmax(lg: np.ndarray, temperature: float) -> np.ndarray:
    scaled = lg.astype(np.float64) / temperature
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


def test_sampling_follows_the_distribution_not_the_argmax() -> None:
    rng = np.random.default_rng(1)
    draws = {sample_next_token(np.zeros(8, dtype=np.float32), temperature=1.0, top_p=1.0, repeat_penalty=1.0, rng=rng) for _ in range(200)}
    assert len(draws) >= 5


def test_top_p_one_and_zero_sample_the_whole_vocabulary_in_index_order() -> None:
    lg = np.array([0.1, 2.0, -1.0, 0.5, 1.5, 0.0], dtype=np.float32)
    p = _softmax(lg, 1.0)
    for top_p in (1.0, 0.0):
        for seed in range(12):
            want = int(np.random.default_rng(seed).choice(6, p=p))
            got = sample_next_token(lg, temperature=1.0, top_p=top_p, repeat_penalty=1.0, rng=np.random.default_rng(seed))
            assert got == want, (top_p, seed)


def test_top_p_nucleus_keeps_only_the_head() -> None:
    lg = np.array([5.0, 4.9, -9.0, -9.0, -9.0], dtype=np.float32)
    got = {sample_next_token(lg, temperature=1.0, top_p=0.5, repeat_penalty=1.0, rng=np.random.default_rng(s)) for s in range(60)}
    assert got <= {0, 1} and 0 in got
    top1 = {sample_next_token(lg, temperature=1.0, top_p=0.01, repeat_penalty=1.0, rng=np.random.default_rng(s)) for s in range(30)}
    assert top1 == {0}


def test_non_finite_logits() -> None:
    lg = np.array([np.nan, -np.inf, 3.0, np.inf], dtype=np.float32)
    assert sample_next_token(lg, temperature=1.0, top_p=1.0, repeat_penalty=1.0, rng=np.random.default_rng(0)) == 2
    all_bad = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    assert sample_next_token(all_bad, temperature=1.0, repeat_penalty=1.0) == 0
    assert sample_next_token(np.array([1.0, 3.0, 2.0], dtype=np.float32), forbidden_ids=[0, 1, 2], temperature=0.5, repeat_penalty=1.0) == 1


# ------------------------------------------------------------------ sentence loop
def test_sentence_loop_counts_a_sentence_of_exactly_min_chars() -> None:
    assert has_sentence_repetition_loop("あいうえお。あいうえお。") is True
    assert has_sentence_repetition_loop("あいうえ。あいうえ。あいうえ。") is False
    assert has_sentence_repetition_loop("あいうえ。あいうえ。あいうえ。", min_chars=4) is True
    assert has_sentence_repetition_loop("") is False
