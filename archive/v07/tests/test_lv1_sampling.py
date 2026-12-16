"""Unit tests for Lv.1 repetition penalty, loop detection, and KV-aligned history tracking."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tofu_llm.runtime.llama_lv1 import (
    Lv1StreamingEngine,
    PROTECTED_REPEAT_TOKEN_IDS,
    apply_repetition_penalty,
    has_sentence_repetition_loop,
    has_token_ngram_loop,
)


def test_apply_repetition_penalty_positive_negative_and_protected() -> None:
    logits = np.array([2.0] * 120, dtype=np.float32)
    logits[20] = 4.0
    logits[21] = -2.0
    logits[12] = 5.0  # ACT_SPEAK (protected)
    logits[101] = 5.0  # <channel|> (protected)

    out = apply_repetition_penalty(
        logits,
        recent_token_ids=[12, 20, 21, 101],
        repeat_penalty=1.25,
        repeat_last_n=64,
    )
    assert np.isclose(out[20], 4.0 / 1.25)
    assert np.isclose(out[21], -2.0 * 1.25)
    # Protected protocol/special tokens must remain untouched
    assert np.isclose(out[12], 5.0)
    assert np.isclose(out[101], 5.0)
    # Original array not mutated
    assert np.isclose(logits[20], 4.0)


def test_apply_repetition_penalty_window_and_noop() -> None:
    logits = np.array([3.0] * 50, dtype=np.float32)
    out_noop = apply_repetition_penalty(logits, recent_token_ids=[30], repeat_penalty=1.0)
    assert out_noop is logits

    out_win = apply_repetition_penalty(
        logits,
        recent_token_ids=[30, 31, 32, 33],
        repeat_penalty=1.5,
        repeat_last_n=2,
    )
    assert np.isclose(out_win[30], 3.0)  # outside window
    assert np.isclose(out_win[31], 3.0)  # outside window
    assert np.isclose(out_win[32], 2.0)  # inside window
    assert np.isclose(out_win[33], 2.0)  # inside window


def test_has_token_ngram_loop() -> None:
    # 3x consecutive 4-gram -> True
    seq = [1000, 200, 201, 202, 203, 200, 201, 202, 203, 200, 201, 202, 203]
    assert has_token_ngram_loop(seq) is True

    # 2x consecutive 4-gram -> False (requires 3x by default)
    seq2 = [1000, 200, 201, 202, 203, 200, 201, 202, 203]
    assert has_token_ngram_loop(seq2) is False

    # Short 2-token repeat -> False (min_n=4)
    seq_short = [200, 201, 200, 201, 200, 201]
    assert has_token_ngram_loop(seq_short) is False


def test_has_sentence_repetition_loop() -> None:
    # Consecutive duplicate Japanese sentence -> True
    s1 = "<channel|><unused6>サーバーの住所を教えてください。サーバーの住所を教えてください。"
    assert has_sentence_repetition_loop(s1) is True

    # 3x non-consecutive repeat in same turn -> True
    s2 = "<channel|><unused6>はい、勉強になります。別の話です。はい、勉強になります。さらに別です。はい、勉強になります。"
    assert has_sentence_repetition_loop(s2) is True

    # Distinct normal sentences -> False
    s3 = "<channel|><unused6>志望理由は情報工学を学びたいからです。特に音声処理に関心があります。"
    assert has_sentence_repetition_loop(s3) is False

    # Short backchannel under min_chars -> False
    s4 = "<channel|><unused7>うん。うん。"
    assert has_sentence_repetition_loop(s4) is False

    # Incomplete trailing fragment must not false-trigger
    s5 = "<channel|><unused6>志望理由は情報工学です。志望理由は情報工学"
    assert has_sentence_repetition_loop(s5) is False


def test_generate_stream_stops_on_ngram_loop_and_cleans_on_rollback() -> None:
    """Verify generate_stream breaks before decoding a 3x n-gram loop and rollback trims history."""
    eng = object.__new__(Lv1StreamingEngine)
    eng.cur_pos = 10
    eng.in_audio_span = False
    eng._recent_generated_tokens = []
    eng.vocab = None

    # Stub llama bindings for eog check and rollback
    eng.lib = SimpleNamespace(
        llama=SimpleNamespace(
            llama_vocab_is_eog=lambda _v, _tid: False,
            llama_memory_seq_rm=lambda _m, _s, _p0, _p1: True,
        )
    )
    eng.mem = None

    # Sequence that tries to emit [200, 201, 202, 203] forever
    pattern = [200, 201, 202, 203]
    step = {"i": 0}

    def _get_logits() -> np.ndarray:
        arr = np.full(300, -10.0, dtype=np.float32)
        arr[pattern[step["i"] % len(pattern)]] = 10.0
        step["i"] += 1
        return arr

    eng.get_last_logits = _get_logits
    eng.token_to_piece = lambda tid, special=True: f"t{tid}"

    def _decode(toks: list[int], compute_last_logits: bool = False) -> int:
        eng.cur_pos += len(toks)
        return len(toks)

    eng.decode_tokens = _decode

    emitted = list(
        eng.generate_stream(
            max_new_tokens=40,
            temperature=0.0,
            repeat_penalty=1.0,  # disable penalty to isolate n-gram loop cutoff
            stop_on_repetition=True,
        )
    )
    # 2 full repeats (8 tokens) + 3 tokens of 3rd repeat = 11 tokens; 12th triggers cutoff before decode
    assert len(emitted) == 11
    assert eng.cur_pos == 10 + 11
    assert len(eng._recent_generated_tokens) == 11

    # Rollback to pos 15 must drop recent tokens at pos >= 15
    eng.rollback(15)
    assert eng.cur_pos == 15
    assert all(p < 15 for p, _ in eng._recent_generated_tokens)
    assert len(eng._recent_generated_tokens) == 5
    assert 12 in PROTECTED_REPEAT_TOKEN_IDS
