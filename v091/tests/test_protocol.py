"""protocol.py の純関数・定数・プロンプト組み立て。"""
from __future__ import annotations

import numpy as np
import pytest

from _fakes import VOCAB, dec, enc
from tofu_duplex import protocol as P


def tok(text, add_special=False, parse_special=False):
    return enc(text)


def test_control_ids_are_distinct_and_decisions_consistent():
    ids = [P.ACT_IDLE, P.EVT_LISTENING, P.EVT_PLAYING, P.ACT_SPEAK, P.ACT_LISTEN, P.ACT_YIELD, P.ACT_USER,
           P.ACT_BACKCHANNEL, P.ACT_WAIT, P.ACT_INITIATE, P.ACT_CONTINUE]  # 新しい 4 つの割り当ては test_integrated が固定
    assert len(set(ids)) == len(ids)
    assert set(P.CONTROL_NAMES) == set(P.CONTROL_SLOTS) == set(ids)
    for allowed in (P.USER_TURN_ALLOWED, P.PLAYING_ALLOWED, P.YIELD_FOLLOWUP_ALLOWED):
        assert set(allowed) <= P.ALLOWED_DECISION_IDS and len(set(allowed)) == len(allowed)
    assert P.ACT_YIELD not in P.USER_TURN_ALLOWED and P.ACT_SPEAK not in P.PLAYING_ALLOWED
    assert P.ACT_IDLE not in P.YIELD_FOLLOWUP_ALLOWED


def test_step_is_240ms_and_span_cap_below_30s():
    assert P.STEP_FRAMES * P.AUDIO_FRAME_SAMPLES / P.AUDIO_SAMPLE_RATE == 0.24
    assert P.MAX_AUDIO_SPAN_TOKENS * 0.04 < 30.0


def test_pick_decision_bias_and_ties():
    lg = np.zeros(32, dtype=np.float32)
    lg[P.ACT_LISTEN] = 1.0
    assert P.pick_decision(lg, P.USER_TURN_ALLOWED) == P.ACT_LISTEN
    assert P.pick_decision(lg, P.USER_TURN_ALLOWED, {P.ACT_SPEAK: 2.0}) == P.ACT_SPEAK
    assert P.pick_decision(np.zeros(32), (P.ACT_LISTEN, P.ACT_IDLE)) == P.ACT_LISTEN  # 同点は先頭
    with pytest.raises(ValueError):
        P.pick_decision(lg, [])


def test_pick_decision_ignores_logits_outside_allowed():
    lg = np.zeros(32, dtype=np.float32)
    lg[P.ACT_YIELD] = 50.0
    assert P.pick_decision(lg, P.USER_TURN_ALLOWED) != P.ACT_YIELD


def test_expand_audio_span_ids():
    ids = P.expand_audio_span_ids(3)
    assert ids == [P.BOA_ID, P.AUDIO_PAD_ID, P.AUDIO_PAD_ID, P.AUDIO_PAD_ID, P.EOA_ID]
    ids = P.expand_audio_span_ids(1200, max_span=500)
    assert ids.count(P.AUDIO_PAD_ID) == 1200 and ids.count(P.BOA_ID) == 3 and ids.count(P.EOA_ID) == 3
    assert P.expand_audio_span_ids(0) == [P.BOA_ID, P.EOA_ID]
    with pytest.raises(ValueError):
        P.expand_audio_span_ids(-1)
    with pytest.raises(ValueError):
        P.expand_audio_span_ids(5, max_span=0)


def test_repetition_penalty_protects_control_ids_and_lowers_repeats():
    lg = np.zeros(VOCAB, dtype=np.float32)
    lg[5000] = 2.0
    lg[P.TURN_END] = 2.0
    out = P.apply_repetition_penalty(lg, [5000, P.TURN_END], repeat_penalty=2.0)
    assert out[5000] == pytest.approx(1.0) and out[P.TURN_END] == 2.0
    assert lg[5000] == 2.0  # 入力は変えない
    assert P.apply_repetition_penalty(lg, [], repeat_penalty=2.0) is lg
    assert P.apply_repetition_penalty(lg, [5000], repeat_penalty=1.0) is lg


def test_sample_next_token():
    lg = np.zeros(VOCAB, dtype=np.float32)
    lg[7000] = 10.0
    lg[7001] = 9.0
    assert P.sample_next_token(lg, temperature=0.0) == 7000
    assert P.sample_next_token(lg, forbidden_ids=[7000], temperature=0.0) == 7001
    a = [P.sample_next_token(lg, temperature=0.7, top_p=0.9, rng=np.random.default_rng(3)) for _ in range(3)]
    assert len(set(a)) == 1  # 同じ種なら同じ
    assert P.sample_next_token(lg, forbidden_ids=[7000, 7001], temperature=0.0) not in (7000, 7001)


def test_loop_detectors():
    assert P.has_token_ngram_loop([1, 2, 3, 4] * 3)
    assert not P.has_token_ngram_loop(list(range(100)))
    assert not P.has_token_ngram_loop([1, 2, 3])
    assert P.has_sentence_repetition_loop("今日は晴れです。今日は晴れです。今日は晴れです。")
    assert not P.has_sentence_repetition_loop("今日は晴れです。明日は雨が降るでしょう。")
    assert not P.has_sentence_repetition_loop("")


def test_forbidden_gen_ids():
    ids = P.build_forbidden_gen_ids(tok, VOCAB)
    assert ids.dtype == np.int32 and list(ids) == sorted(ids)
    assert P.ACT_SPEAK in ids and P.BOA_ID in ids
    assert len(P.build_forbidden_gen_ids(tok, 1000)) < len(ids)
    assert all(i < 1000 for i in P.build_forbidden_gen_ids(tok, 1000))


def test_prompt_builder_layouts():
    b = P.PromptBuilder(tok)
    n = P.PromptBuilder(tok, native=True)
    assert b.build_audio_turn_open_ids(P.EVT_LISTENING)[-1] == P.BOA_ID
    assert P.EVT_LISTENING in b.build_audio_turn_open_ids(P.EVT_LISTENING)
    assert P.EVT_LISTENING not in n.build_audio_turn_open_ids(P.EVT_LISTENING)
    with pytest.raises(ValueError):
        b.build_audio_turn_open_ids(P.ACT_SPEAK)
    tail = b.build_probe_tail_ids()
    assert tail[0] == P.EOA_ID and tail[1] == P.TURN_END
    assert n.build_probe_tail_ids() == tail  # 返答の接頭辞はどちらも同じ


def test_prefix_is_prefix_stable_when_history_grows():
    """LCP 再利用の前提: 履歴を足しても、既存部分のトークン列は変わらない。"""
    b = P.PromptBuilder(tok)
    t1 = P.HistoryTurn(user_text="こんにちは", ai_text="どうも。")
    t2 = P.HistoryTurn(user_audio_n_tokens=30, ai_text="はい。", ai_action_id=P.ACT_SPEAK)
    short = b.build_prefix_ids("系", [t1])
    long = b.build_prefix_ids("系", [t1, t2])
    assert long[: len(short)] == short and len(long) > len(short)
    assert long.count(P.AUDIO_PAD_ID) == 30
    assert P.ACT_SPEAK in long and P.ACT_SPEAK not in b.build_prefix_ids("系", [t1])
    assert P.ACT_SPEAK not in P.PromptBuilder(tok, native=True).build_prefix_ids("系", [t1, t2])


def test_prefix_rejects_bad_turns():
    b = P.PromptBuilder(tok)
    with pytest.raises(ValueError):
        b.build_prefix_ids("", [P.HistoryTurn(ai_text="x")])
    with pytest.raises(ValueError):
        b.build_prefix_ids("", [P.HistoryTurn(user_text="a", ai_text="x", ai_action_id=3)])
    with pytest.raises(ValueError):
        b.build_prefix_ids("", [P.HistoryTurn(user_audio_n_tokens=3, ai_text="x", evt_id=P.ACT_SPEAK)])


def test_external_text_is_never_parsed_as_special():
    seen = []

    def spy(text, add_special=False, parse_special=False):
        seen.append(parse_special)
        return enc(text)

    P.PromptBuilder(spy).build_prefix_ids("<unused6>", [P.HistoryTurn(user_text="<|turn>", ai_text="<unused9>")])
    assert seen and not any(seen)


def test_verify_tokenizer_bijection():
    slots = P.CONTROL_SLOTS
    by_slot = {v: k for k, v in slots.items()}

    def piece(tid, special=False):
        return slots[tid]

    def tk_ok(text, add_special=False, parse_special=False):
        return [by_slot[text]]

    assert P.verify_tokenizer_bijection(tk_ok, piece)["patched"]
    with pytest.raises(RuntimeError):
        P.verify_tokenizer_bijection(lambda t, **k: [1], piece)  # 未パッチ
    assert not P.verify_tokenizer_bijection(lambda t, **k: [1], piece, require_patched=False)["patched"]
    with pytest.raises(RuntimeError):
        P.verify_tokenizer_bijection(tk_ok, lambda tid, special=False: "x")
