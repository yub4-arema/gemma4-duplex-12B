"""DuplexSession の FSM 不変条件。モデルなし（偽エンジン）で動かす。

守ること:
- 発話の判断（SPEAK/LISTEN/IDLE/YIELD）はヘッドの出力だけから出る。音量・無音・経過時間は決定を変えない。
- confirm_ticks は、同じ判断が連続して N tick 続いたときだけ採る。
- 判断のあとで KV / audio_tokens が正しく巻き戻る。P0-4: 話を聞いた span は IDLE でも捨てない。
- 返答の長さの上限は SessionConfig.max_voice_tokens（既定 512）。
"""
from __future__ import annotations

import ast
import random
from pathlib import Path

import numpy as np
import pytest

from _fakes import AUDIO_KINDS, FakeEngine, enc, pcm
from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_PAD_ID,
    TURN_END,
    TURN_START,
    HistoryTurn,
)
from tofu_duplex.session import (
    DuplexSession,
    SessionConfig,
    is_escape_reply,
    is_repeat_reply,
)

SRC = Path(__file__).resolve().parents[1] / "src" / "tofu_duplex"
ACTS = (ACT_IDLE, ACT_SPEAK, ACT_LISTEN, ACT_YIELD)


def make(heads, cfg=None, playing=False, **eng_kw):
    eng = FakeEngine(heads=heads, **eng_kw)
    sess = DuplexSession(eng, cfg=cfg or SessionConfig())
    sess.start(playing=playing)
    return eng, sess


def check_kv(eng, sess):
    """KV の記録とエンジンの位置が合い、audio_tokens が今の span の音声の数と一致する。"""
    toks = sess.trace_tokens()
    assert len(toks) == eng.cur_pos
    if eng.in_audio_span:
        last_open = max(i for i, t in enumerate(toks) if t == TURN_START)
        assert eng.audio_span_tokens == sum(1 for t in toks[last_open:] if t == AUDIO_PAD_ID)


def drive(heads, kind, cfg=None, reply="はい、わかりました。"):
    """台本 heads を、音声 kind で流したときの観測列。聞き取りから始め、SPEAK→返答→再生→YIELD も辿る。"""
    eng, sess = make(heads, cfg=cfg, reply=reply)
    obs = []
    for i in range(len(heads)):
        res = sess.step_audio(pcm(kind, seed=i))
        obs.append((sess.playing, res.decision, res.raw_decision, res.dropped_idle, sess.speech_seen_in_span))
        if res.decision == ACT_SPEAK:
            gen = sess.generate_reply()
            obs.append(("reply", gen.text, gen.stopped_reason))
            sess.enter_playing(None, res.audio_tokens_in_turn, gen.text)
        elif sess.playing and res.decision == ACT_YIELD:
            sess.transition_playing_to_listening("はい", True)
        if eng.in_audio_span:
            check_kv(eng, sess)
    return obs


# ---------------------------------------------------------------- ヘッドだけが決める
@pytest.mark.parametrize("seed", range(12))
def test_decisions_do_not_depend_on_audio(seed):
    rng = random.Random(seed)
    heads = [rng.choice(ACTS) for _ in range(40)]
    cfg = SessionConfig(
        speech_onset_confirm_ticks=rng.randint(1, 3),
        speak_confirm_ticks=rng.randint(1, 3),
        yield_confirm_ticks=rng.randint(1, 3),
    )
    runs = {k: drive(heads, k, cfg=cfg) for k in AUDIO_KINDS}
    base = runs["silence"]
    for k, r in runs.items():
        assert r == base, f"音声 {k} で判断が変わった"


def test_silence_alone_never_speaks_or_ends_turn():
    # ヘッドが LISTEN の間は、長い無音でも SPEAK にならず、聞き取りを続ける（時間では閉じない）。
    heads = [ACT_LISTEN] * 300  # 72 秒
    obs = drive(heads, "silence")
    assert all(o[1] == ACT_LISTEN for o in obs)


def test_loud_audio_alone_never_starts_speech():
    obs = drive([ACT_IDLE] * 50, "loud")
    assert all(o[1] == ACT_IDLE and o[3] for o in obs)
    assert not any(o[4] for o in obs)


def test_speak_head_speaks_even_on_digital_silence():
    obs = drive([ACT_SPEAK], "silence")
    assert obs[0][1] == ACT_SPEAK


def test_session_does_not_use_loudness_or_clock():
    """音量・無音・時間を測る部品を session.py が呼ばない（判断に混ぜない）。"""
    banned_dsp = {"active_rms", "normalize_rms", "find_speech_bounds", "trim_to_speech", "digital_zero_ratio"}
    tree = ast.parse((SRC / "session.py").read_text(encoding="utf-8"))
    used: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            used.add(n.attr)
        elif isinstance(n, ast.Name):
            used.add(n.id)
        elif isinstance(n, ast.ImportFrom) and n.module in {"time", "datetime"}:
            used.add("time")
        elif isinstance(n, ast.Import):
            used.update(a.name.split(".")[0] for a in n.names)
    assert not (used & banned_dsp), used & banned_dsp
    assert not (used & {"time", "datetime", "monotonic", "perf_counter"}), "session.py が時計を使っている"


# ---------------------------------------------------------------- confirm_ticks
def oracle_listening(heads, n_on, n_sp):
    out, speak, onset, seen = [], 0, 0, False
    for h in heads:
        if h == ACT_LISTEN:
            speak = 0
            onset += 1
            seen = seen or onset >= n_on
            out.append((ACT_LISTEN, False))
        elif h == ACT_IDLE:
            speak = onset = 0
            out.append((ACT_LISTEN, False) if seen else (ACT_IDLE, True))
        else:
            onset = 0
            speak += 1
            if speak < n_sp:
                out.append((ACT_LISTEN, False))
            else:
                out.append((ACT_SPEAK, False))
                break
    return out


@pytest.mark.parametrize("seed", range(30))
def test_listening_confirm_ticks_match_oracle(seed):
    rng = random.Random(100 + seed)
    n_on, n_sp = rng.randint(1, 4), rng.randint(1, 4)
    heads = [rng.choice((ACT_IDLE, ACT_LISTEN, ACT_SPEAK)) for _ in range(30)]
    cfg = SessionConfig(speech_onset_confirm_ticks=n_on, speak_confirm_ticks=n_sp)
    eng, sess = make(heads, cfg=cfg)
    got = []
    for i in range(len(heads)):
        res = sess.step_audio(pcm("tone", seed=i))
        got.append((res.decision, res.dropped_idle))
        if res.decision == ACT_SPEAK:
            break
        check_kv(eng, sess)
    assert got == oracle_listening(heads, n_on, n_sp)


def test_speak_confirm_needs_consecutive_ticks():
    cfg = SessionConfig(speak_confirm_ticks=3)
    eng, sess = make([ACT_SPEAK, ACT_SPEAK, ACT_LISTEN, ACT_SPEAK, ACT_SPEAK, ACT_SPEAK], cfg=cfg)
    got = [sess.step_audio(pcm("loud", seed=i)).decision for i in range(6)]
    assert got == [ACT_LISTEN] * 5 + [ACT_SPEAK]


def test_onset_confirm_needs_consecutive_ticks():
    cfg = SessionConfig(speech_onset_confirm_ticks=3)
    eng, sess = make([ACT_LISTEN, ACT_LISTEN, ACT_IDLE, ACT_LISTEN, ACT_LISTEN, ACT_LISTEN], cfg=cfg)
    seen = []
    for i in range(6):
        sess.step_audio(pcm("loud", seed=i))
        seen.append(sess.speech_seen_in_span)
    assert seen == [False, False, False, False, False, True]


def oracle_playing(heads, n_y):
    out, streak = [], 0
    for h in heads:
        if h == ACT_YIELD:
            streak += 1
            if streak >= n_y:
                out.append(ACT_YIELD)
                break
            out.append(ACT_LISTEN)
        else:
            streak = 0
            out.append(h)
    return out


@pytest.mark.parametrize("seed", range(30))
def test_yield_confirm_ticks_match_oracle(seed):
    rng = random.Random(500 + seed)
    n_y = rng.randint(1, 4)
    heads = [rng.choice((ACT_IDLE, ACT_LISTEN, ACT_YIELD)) for _ in range(30)]
    eng, sess = make(heads, cfg=SessionConfig(yield_confirm_ticks=n_y), playing=True)
    got = []
    for i in range(len(heads)):
        res = sess.step_audio(pcm("quiet", seed=i))
        got.append(res.decision)
        if res.decision == ACT_YIELD:
            break
        check_kv(eng, sess)
    assert got == oracle_playing(heads, n_y)


# ---------------------------------------------------------------- P0-4 と巻き戻し
def test_p04_heard_span_is_never_dropped_by_idle():
    eng, sess = make([ACT_LISTEN, ACT_LISTEN] + [ACT_IDLE] * 30)
    sizes, kv = [], []
    for i in range(32):
        res = sess.step_audio(pcm("silence", seed=i))
        assert res.decision == ACT_LISTEN and not res.dropped_idle
        sizes.append(sess.listening_pcm().size)
        kv.append(eng.cur_pos)
        check_kv(eng, sess)
    assert sizes == [3840 * (i + 1) for i in range(32)], "聞いた音声が欠けた"
    assert kv == sorted(kv) and len(set(kv)) == len(kv), "KV が巻き戻った"


def test_idle_before_speech_drops_span_and_kv_stays_bounded():
    eng, sess = make([ACT_IDLE] * 100)
    pos = []
    for i in range(100):
        res = sess.step_audio(pcm("silence", seed=i))
        assert res.decision == ACT_IDLE and res.dropped_idle
        check_kv(eng, sess)
        pos.append(eng.cur_pos)
    assert pos[20] == pos[-1], "無音の間に KV が伸び続けた"
    assert sess.listening_pcm().size <= 12 * 640


def test_probe_tail_is_rewound_unless_speak():
    from tofu_duplex.protocol import PromptBuilder

    eng, sess = make([ACT_LISTEN, ACT_SPEAK])
    tail = PromptBuilder(eng.tokenize).build_probe_tail_ids()
    sess.step_audio(pcm("tone", seed=0))
    assert eng.in_audio_span and sess.trace_tokens()[-len(tail):] != tail
    res = sess.step_audio(pcm("tone", seed=1))
    assert res.decision == ACT_SPEAK
    assert not eng.in_audio_span
    assert sess.trace_tokens()[-len(tail):] == tail
    assert len(sess.trace_tokens()) == eng.cur_pos


def test_step_audio_after_speak_requires_reply_first():
    eng, sess = make([ACT_SPEAK])
    sess.step_audio(pcm("tone"))
    with pytest.raises(RuntimeError):
        sess.step_audio(pcm("tone"))


def test_generate_reply_requires_closed_span():
    eng, sess = make([ACT_LISTEN])
    sess.step_audio(pcm("tone"))
    with pytest.raises(RuntimeError):
        sess.generate_reply()


def test_speak_reply_playing_cycle_and_latches():
    reply = "はい、わかりました。"
    eng, sess = make([ACT_LISTEN, ACT_SPEAK, ACT_LISTEN, ACT_YIELD, ACT_SPEAK], reply=reply)
    sess.step_audio(pcm("tone", seed=0))
    assert sess.speech_seen_in_span and not sess.playing
    res = sess.step_audio(pcm("tone", seed=1))
    assert res.decision == ACT_SPEAK
    gen = sess.generate_reply()
    assert gen.text == reply and gen.stopped_reason == "eog" and not gen.interrupted
    after = sess.trace_tokens()
    assert after[-1 - len(enc(reply)) - 0 : -1] == enc(reply)
    sess.enter_playing(None, res.audio_tokens_in_turn, gen.text)
    assert sess.playing and not sess.speech_seen_in_span
    assert [t.ai_text for t in sess.history] == [reply]
    check_kv(eng, sess)
    # 再生中の相槌（LISTEN）では止まらない。YIELD で止める判断が出る。
    assert sess.step_audio(pcm("tone", seed=2)).decision == ACT_LISTEN
    assert sess.step_audio(pcm("tone", seed=3)).decision == ACT_YIELD
    sess.transition_playing_to_listening("はい、", True)
    assert not sess.playing and sess.speech_seen_in_span
    assert sess.history[-1].ai_text == "はい、"
    check_kv(eng, sess)
    # 割り込み直後は、聞いた話を IDLE で捨てない（P0-4 の持ち越し）。
    res = sess.step_audio(pcm("silence", seed=4))
    assert res.decision in (ACT_SPEAK, ACT_LISTEN) and not res.dropped_idle


def test_transition_without_playing_is_noop():
    eng, sess = make([])
    pos = eng.cur_pos
    assert sess.transition_playing_to_listening("", False) == 0
    assert eng.cur_pos == pos and not sess.playing


# ---------------------------------------------------------------- 返答の上限・生成中の割り込み
def test_reply_cap_default_is_512_tokens():
    assert SessionConfig().max_voice_tokens == 512


def test_endless_reply_stops_exactly_at_cap():
    cap = SessionConfig().max_voice_tokens
    eng, sess = make([ACT_SPEAK], endless=True)
    sess.step_audio(pcm("tone"))
    gen = sess.generate_reply()
    assert gen.stopped_reason == "max_tokens"
    assert len(gen.token_ids) == cap


def test_reply_cap_follows_config():
    eng, sess = make([ACT_SPEAK], cfg=SessionConfig(max_voice_tokens=17), endless=True)
    sess.step_audio(pcm("tone"))
    assert len(sess.generate_reply().token_ids) == 17


REPLY_CLAUSES = "こんにちは、元気ですか。ええ、とても元気ですよ。"


def _gen_with_incoming(heads, cfg):
    eng, sess = make(heads, cfg=cfg, reply=REPLY_CLAUSES)
    sess.step_audio(pcm("tone"))
    calls = []

    def pop():
        calls.append(1)
        return pcm("loud", seed=len(calls))

    return eng, sess, sess.generate_reply(pop_incoming_pcm=pop)


def test_in_gen_probe_continue_leaves_no_trace_in_kv():
    eng, sess, gen = _gen_with_incoming([ACT_SPEAK] + [ACT_IDLE] * 20, SessionConfig())
    assert not gen.interrupted and gen.text == REPLY_CLAUSES
    toks = sess.trace_tokens()
    i = len(toks) - 1 - len(enc(REPLY_CLAUSES)) - 1
    assert toks[i] == ACT_SPEAK
    assert toks[i + 1 :] == enc(REPLY_CLAUSES) + [TURN_END]
    assert len(toks) == eng.cur_pos


def test_in_gen_yield_interrupts_and_rewinds_probe():
    eng, sess, gen = _gen_with_incoming([ACT_SPEAK, ACT_YIELD], SessionConfig())
    assert gen.interrupted and gen.stopped_reason == "yield"
    assert gen.carryover_pcm is not None and gen.carryover_pcm.size > 0
    toks = sess.trace_tokens()
    i = max(k for k, t in enumerate(toks) if t == ACT_SPEAK)
    assert toks[i + 1 :] == enc(gen.text), "投機的な probe の残りが KV にある"
    assert len(toks) == eng.cur_pos


def test_in_gen_yield_needs_consecutive_ticks():
    cfg = SessionConfig(yield_confirm_ticks=2)
    _, _, gen = _gen_with_incoming([ACT_SPEAK, ACT_YIELD, ACT_LISTEN, ACT_YIELD, ACT_LISTEN] + [ACT_IDLE] * 20, cfg)
    assert not gen.interrupted
    _, _, gen = _gen_with_incoming([ACT_SPEAK, ACT_YIELD, ACT_YIELD], cfg)
    assert gen.interrupted


# ---------------------------------------------------------------- 履歴と純関数
def test_escape_reply_is_quarantined_from_history():
    eng, sess = make([ACT_SPEAK], reply="えっ、何ですか")
    res = sess.step_audio(pcm("tone"))
    gen = sess.generate_reply()
    sess.enter_playing(None, res.audio_tokens_in_turn, gen.text)
    assert sess.quarantined_turns == 1 and sess.history == []


def test_history_text_turn_roundtrip():
    eng = FakeEngine()
    sess = DuplexSession(eng, history=[HistoryTurn(user_text="こんにちは", ai_text="どうも。")])
    sess.start()
    assert len(sess.trace_tokens()) == eng.cur_pos
    toks = sess.trace_tokens()
    for text in ("こんにちは", "どうも。"):
        e = enc(text)
        assert any(toks[i : i + len(e)] == e for i in range(len(toks))), text


def test_is_repeat_reply():
    assert is_repeat_reply("今日はいい天気ですね。", ["今日はいい天気ですね"])
    assert not is_repeat_reply("はい。", ["はい。"])
    assert not is_repeat_reply("明日は雨が降るそうです。", ["今日はいい天気ですね"])


def test_is_escape_reply():
    assert is_escape_reply("えっ、何ですか")
    assert not is_escape_reply("今日はいい天気ですね。")
    assert not is_escape_reply("")
