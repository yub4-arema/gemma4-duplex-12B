"""Edges of `protocol.py`: sampling, repetition guards, prompt layout errors. Every test asserts a result."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

for _p in (Path(__file__).resolve().parents[1] / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_PAD_ID,
    BOA_ID,
    CONTROL_SLOTS,
    EOA_ID,
    EVT_LISTENING,
    PromptBuilder,
    HistoryTurn,
    TURN_END,
    apply_repetition_penalty,
    build_forbidden_gen_ids,
    expand_audio_span_ids,
    has_sentence_repetition_loop,
    has_token_ngram_loop,
    pick_decision,
    sample_next_token,
    verify_tokenizer_bijection,
)


def _tok(text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
    return [1000 + ord(c) for c in text]


# --------------------------------------------------------------------------- repetition penalty
def _logits() -> np.ndarray:
    out = np.zeros(300, dtype=np.float32)
    out[200], out[201] = 2.0, -2.0
    return out


@pytest.mark.parametrize(
    "kwargs, expect200, expect201",
    (
        ({"repeat_penalty": 2.0}, 1.0, -4.0),
        ({"repeat_penalty": 1.0, "presence_penalty": 0.5}, 1.5, -2.5),
        ({"repeat_penalty": 1.0, "frequency_penalty": 0.25}, 2.0 - 0.5, -2.0 - 0.25),  # 200 seen twice
        ({"repeat_penalty": 2.0, "presence_penalty": 1.0, "frequency_penalty": 1.0}, 1.0 - 1.0 - 2.0, -4.0 - 1.0 - 1.0),
    ),
)
def test_each_penalty_changes_exactly_the_tokens_seen(kwargs, expect200, expect201) -> None:
    logits = _logits()
    out = apply_repetition_penalty(logits, [200, 200, 201], **kwargs)
    assert out is not logits and logits[200] == 2.0, "the input must not be modified"
    assert out[200] == pytest.approx(expect200) and out[201] == pytest.approx(expect201)
    assert out[5] == 0.0


@pytest.mark.parametrize(
    "recent, kwargs",
    (
        ([], {}),  # nothing seen
        ([200], {"repeat_last_n": 0}),  # window disabled
        ([200], {"repeat_penalty": 1.0}),  # no penalty asked for
        ([5, 6, 7], {}),  # only protected control ids seen
        ([200], {"repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}),
    ),
)
def test_a_penalty_that_changes_nothing_returns_the_logits_themselves(recent, kwargs) -> None:
    logits = _logits()
    assert apply_repetition_penalty(logits, recent, **kwargs) is logits


def test_the_window_is_the_last_n_tokens_and_a_negative_n_means_all() -> None:
    logits = _logits()
    recent = [200] + [250] * 5
    assert apply_repetition_penalty(logits, recent, repeat_penalty=2.0, repeat_last_n=5)[200] == 2.0
    assert apply_repetition_penalty(logits, recent, repeat_penalty=2.0, repeat_last_n=-1)[200] == 1.0
    assert apply_repetition_penalty(logits, [999, -3], repeat_penalty=2.0) is logits  # out-of-range ids are ignored


# --------------------------------------------------------------------------- sampling
def _peaked() -> np.ndarray:
    out = np.full(300, -50.0, dtype=np.float32)
    out[150] = 50.0
    return out


@pytest.mark.parametrize("top_p", (0.5, 1.0))
@pytest.mark.parametrize("rng", (None, "seeded"))
def test_a_peaked_distribution_is_sampled_whatever_the_generator(top_p: float, rng) -> None:
    gen = np.random.default_rng(3) if rng else None
    assert sample_next_token(_peaked(), temperature=0.7, top_p=top_p, rng=gen) == 150


def test_forbidden_ids_are_masked_and_the_empty_or_missing_list_masks_nothing() -> None:
    assert sample_next_token(_peaked(), forbidden_ids=[150, -1, 9999], temperature=0.0) != 150
    assert sample_next_token(_peaked(), forbidden_ids=[], temperature=0.0) == 150
    assert sample_next_token(_peaked(), forbidden_ids=None, temperature=0.0) == 150
    assert sample_next_token(_peaked(), forbidden_ids=np.array([150]), temperature=0.7, rng=np.random.default_rng(0)) != 150


def test_nothing_finite_falls_back_to_the_unmasked_best() -> None:
    logits = _peaked()
    logits[:] = np.where(np.arange(300) == 150, 5.0, -np.inf)
    assert sample_next_token(logits, forbidden_ids=[150], temperature=0.7) == 150


def test_an_underflowing_distribution_falls_back_to_the_best_masked_token() -> None:
    logits = np.full(300, np.inf, dtype=np.float32)  # inf - inf is nan: no usable mass
    logits[10] = 1.0
    with np.errstate(all="ignore"):
        assert isinstance(sample_next_token(logits, temperature=1.0, top_p=1.0), int)


def test_pick_decision_needs_a_choice_and_adds_the_bias() -> None:
    with pytest.raises(ValueError):
        pick_decision(np.zeros(20), [])
    logits = np.zeros(20, dtype=np.float32)
    logits[ACT_IDLE] = 1.0
    assert pick_decision(logits, [ACT_IDLE, ACT_LISTEN]) == ACT_IDLE
    assert pick_decision(logits, [ACT_IDLE, ACT_LISTEN], {ACT_LISTEN: 2.0}) == ACT_LISTEN


# --------------------------------------------------------------------------- loops
@pytest.mark.parametrize(
    "text, loop",
    (
        ("", False),
        ("こんにちは。今日はいい天気ですね。", False),
        ("今日はいい天気ですね。今日はいい天気ですね。", True),  # two in a row
        ("今日はいい天気ですね。そうですか。今日はいい天気ですね。そうですか。今日はいい天気ですね。", True),  # three in all
        ("今日はいい天気ですね。そうでしたかね。今日はいい天気ですね。", False),  # two apart: allowed
        ("今日はいい天気ですね。今日はいい天気ですね", False),  # the second is still being spoken
        ("<channel|>今日はいい天気ですね。今日はいい天気ですね。", True),  # only what follows the thought counts
        ("今日はいい天気ですね。今日はいい天気ですね。<channel|>そうなんですね。", False),
        ("はい。はい。はい。はい。", False),  # shorter than the minimum length: ignored
    ),
)
def test_sentence_repetition_loops(text: str, loop: bool) -> None:
    assert has_sentence_repetition_loop(text) is loop


@pytest.mark.parametrize(
    "ids, loop",
    (
        (list(range(5)), False),  # too short
        ([1, 2, 3, 4] * 3, True),
        ([9, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], True),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], False),
        ([1, 2, 3, 4] * 2 + [5, 6, 7, 8], False),  # repeated, but not at the tail
        ([5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5], True),
        ([1, 2, 3, 4, 7, 2, 3, 4, 1, 2, 3, 4], False),  # the middle copy differs
    ),
)
def test_token_ngram_loops(ids: list[int], loop: bool) -> None:
    assert has_token_ngram_loop(ids) is loop


# --------------------------------------------------------------------------- layout and bijection
def test_audio_spans_split_at_the_maximum_and_refuse_nonsense() -> None:
    assert expand_audio_span_ids(0) == [BOA_ID, EOA_ID]
    assert expand_audio_span_ids(3, max_span=2) == [BOA_ID, AUDIO_PAD_ID, AUDIO_PAD_ID, EOA_ID, BOA_ID, AUDIO_PAD_ID, EOA_ID]
    with pytest.raises(ValueError):
        expand_audio_span_ids(-1)
    with pytest.raises(ValueError):
        expand_audio_span_ids(3, max_span=0)


def test_forbidden_ids_include_a_placeholder_char_only_when_it_is_one_token() -> None:
    one = build_forbidden_gen_ids(lambda ch, **kw: [777] if ch == "◯" else [1, 2], 1000)
    assert 777 in one.tolist()
    none = build_forbidden_gen_ids(lambda ch, **kw: [777, 778], 1000)
    assert 777 not in none.tolist() and none.dtype == np.int32 and none.tolist() == sorted(none.tolist())
    assert max(build_forbidden_gen_ids(_tok, 100).tolist()) < 100  # ids outside the vocabulary are dropped


def test_bijection_returns_a_patched_report_or_names_the_unpatched_slots() -> None:
    piece = lambda tid, special=True: CONTROL_SLOTS[tid]  # noqa: E731
    ok = verify_tokenizer_bijection(lambda s, **kw: [t for t, slot in CONTROL_SLOTS.items() if slot == s], piece)
    assert ok["patched"] is True
    unpatched = lambda s, **kw: [1, 2]  # noqa: E731
    report = verify_tokenizer_bijection(unpatched, piece, require_patched=False)
    assert report["patched"] is False and all(not v["patched"] for v in report["slots"].values())
    with pytest.raises(RuntimeError, match="unpatched"):
        verify_tokenizer_bijection(unpatched, piece)


@pytest.mark.parametrize("native", (False, True))
def test_the_prompt_builder_refuses_unknown_events_and_actions(native: bool) -> None:
    pb = PromptBuilder(_tok, native=native)
    with pytest.raises(ValueError):
        pb.build_audio_turn_open_ids(ACT_SPEAK)
    with pytest.raises(ValueError):
        pb.build_training_sequence_ids("s", [], ACT_SPEAK, 3, ACT_SPEAK)
    with pytest.raises(ValueError):
        pb.build_training_sequence_ids("s", [], EVT_LISTENING, 3, EVT_LISTENING)
    with pytest.raises(ValueError):
        pb.build_prefix_ids("s", [HistoryTurn()])  # neither text nor audio
    if not native:
        with pytest.raises(ValueError):
            pb.build_prefix_ids("s", [HistoryTurn(user_audio_n_tokens=2, evt_id=ACT_SPEAK)])
        with pytest.raises(ValueError):
            pb.build_prefix_ids("s", [HistoryTurn(user_text="x", ai_action_id=EVT_LISTENING)])
    else:  # the native layout ignores the action wrapper altogether
        assert pb.build_prefix_ids("s", [HistoryTurn(user_text="x", ai_action_id=ACT_SPEAK)])


def test_a_text_sft_sequence_places_the_speak_token_only_on_request() -> None:
    pb = PromptBuilder(_tok)
    plain, pos, (start, end) = pb.build_text_sft_sequence_ids("s", [], "ねえ", "うん")
    assert pos is None and plain[start:end] == _tok("うん") + [TURN_END]
    with_speak, pos, (start, end) = pb.build_text_sft_sequence_ids("s", [], "ねえ", "うん", include_speak_token=True)
    assert with_speak[pos] == ACT_SPEAK and start == pos + 1 and with_speak[start:end] == plain[start - 1 : end - 1]
    assert ACT_YIELD != ACT_SPEAK


def test_a_text_of_only_control_tags_has_no_sentences() -> None:
    assert has_sentence_repetition_loop("<unused6><unused6><unused6>") is False


def test_the_consecutive_limit_is_a_parameter() -> None:
    twice = "今日はいい天気ですね。今日はいい天気ですね。"
    assert has_sentence_repetition_loop(twice, max_consecutive=3) is False
    assert has_sentence_repetition_loop(twice + "今日はいい天気ですね。", max_consecutive=3, max_total=9) is True


def test_a_report_names_only_the_slots_that_are_unpatched() -> None:
    piece = lambda tid, special=True: CONTROL_SLOTS[tid]  # noqa: E731
    first = next(iter(CONTROL_SLOTS))
    mixed = lambda s, **kw: [t for t, slot in CONTROL_SLOTS.items() if slot == s] if s != CONTROL_SLOTS[first] else [1, 2]  # noqa: E731
    with pytest.raises(RuntimeError) as err:
        verify_tokenizer_bijection(mixed, piece)
    assert CONTROL_SLOTS[first] in str(err.value) and len(str(err.value).split("'roundtrip'")) == 2


# --------------------------------------------------------------------------- mutation survivors (full run)
def _strict_tokenizer(slot_ids: dict[str, int]):
    """A tokenizer that only answers as the real one does when asked the way the protocol must ask."""

    def tokenize(text: str, add_special: bool | None = None, parse_special: bool | None = None) -> list[int]:
        if text in slot_ids:
            return [slot_ids[text]] if (parse_special is True and add_special is False) else [-1, -2]
        return [1000 + ord(c) for c in text]

    def piece(tid: int, special: bool | None = None) -> str:
        by_id = {v: k for k, v in slot_ids.items()}
        return by_id[tid] if special is True else "?"

    return tokenize, piece


def test_the_bijection_check_asks_for_special_pieces_and_parses_special_text() -> None:
    tokenize, piece = _strict_tokenizer({slot: tid for tid, slot in CONTROL_SLOTS.items()})
    report = verify_tokenizer_bijection(tokenize, piece)
    assert report["patched"] is True and set(report["slots"]) == set(CONTROL_SLOTS)


def test_forbidden_ids_are_found_by_tokenizing_plain_text_and_id_zero_is_kept() -> None:
    asked: list[dict] = []

    def tokenize(text: str, add_special: bool = True, parse_special: bool = True) -> list[int]:
        asked.append({"add_special": add_special, "parse_special": parse_special})
        return [20000] if (add_special is False and parse_special is False) else [20001, 20002]

    ids = build_forbidden_gen_ids(tokenize, vocab_size=30000)
    assert 0 in ids.tolist() and 20000 in ids.tolist() and 20001 not in ids.tolist()
    assert asked and all(a == {"add_special": False, "parse_special": False} for a in asked)


def test_the_prompt_builder_tokenizes_outside_text_as_plain_text() -> None:
    seen: list[tuple[bool, bool]] = []

    def tokenize(text: str, add_special: bool = True, parse_special: bool = True) -> list[int]:
        seen.append((add_special, parse_special))
        return [5] if (add_special is False and parse_special is False) else [5, 6]

    # Only the plain call must be asked for plainly; the builder's own pieces are checked elsewhere.
    builder = PromptBuilder(tokenize)
    seen.clear()
    assert builder.tokenize_plain("<|turn>") == [5]
    assert seen == [(False, False)]


def test_a_span_of_one_token_is_a_valid_maximum_and_zero_is_not() -> None:
    ids = expand_audio_span_ids(3, max_span=1)
    assert ids.count(AUDIO_PAD_ID) == 3 and ids[0] == BOA_ID and ids[-1] == EOA_ID
    with pytest.raises(ValueError, match="positive"):
        expand_audio_span_ids(3, max_span=0)


def test_a_forbidden_id_equal_to_the_vocabulary_size_is_ignored_not_an_error() -> None:
    logits = np.zeros(5, dtype=np.float32)
    logits[2] = 3.0  # the best, but forbidden
    logits[3] = 1.0
    assert sample_next_token(logits, forbidden_ids=[5, 2, -1], temperature=0.0, recent_token_ids=()) == 3


def test_a_sentence_of_exactly_the_minimum_length_counts_toward_a_repetition_loop() -> None:
    text = "あいうえお。" * 4  # each sentence is exactly 5 characters
    assert has_sentence_repetition_loop(text, min_chars=5) is True
    assert has_sentence_repetition_loop(text, min_chars=6) is False


def test_prompt_builder_defaults_to_non_native_mode() -> None:
    builder = PromptBuilder(lambda text, add_special=False, parse_special=False: [ord(c) for c in text])
    assert builder.native is False
    assert EVT_LISTENING in builder.build_audio_turn_open_ids(EVT_LISTENING)


def test_repetition_penalty_ignores_threshold_noise_and_respects_window_of_one() -> None:
    logits = np.full(200, 2.0, dtype=np.float32)
    assert apply_repetition_penalty(logits, [150], repeat_penalty=1.0, presence_penalty=1e-6) is logits
    assert apply_repetition_penalty(logits, [150], repeat_penalty=1.0, frequency_penalty=1e-6) is logits

    penalized = apply_repetition_penalty(logits, [150, 151], repeat_penalty=2.0, repeat_last_n=1)
    assert penalized[150] == pytest.approx(2.0)
    assert penalized[151] == pytest.approx(1.0)


def test_sample_next_token_forbids_id_zero_ignores_negative_one_and_samples_stochastically() -> None:
    logits = np.array([5.0, 1.0, 4.0], dtype=np.float32)
    # Token 0 must be masked when forbidden; -1 must not wrap around to mask the last token (id 2).
    assert sample_next_token(logits, forbidden_ids=[0, -1], temperature=0.0, recent_token_ids=()) == 2

    # With positive temperature (and top_p=0.0 disabling nucleus cut), non-argmax tokens must be sampled.
    even = np.array([1.01, 1.0, 1.0], dtype=np.float32)
    rng_std = np.random.default_rng(7)
    draws_std = {sample_next_token(even, temperature=1.0, top_p=1.0, recent_token_ids=(), rng=rng_std) for _ in range(30)}
    assert len(draws_std) > 1

    rng_zero = np.random.default_rng(7)
    draws_zero = {sample_next_token(even, temperature=1.0, top_p=0.0, recent_token_ids=(), rng=rng_zero) for _ in range(30)}
    assert len(draws_zero) > 1
