"""統合プローブ（G4〜G8）の、プロトコル・セッション・実行記録の仕様。実装より先に書いたテスト。

仕様の出どころは work/PLAN.md「統合プローブの設計」と rail/goals.toml（G3〜G8）。守ること:
- 状態は 3 つ。聞き取り中 {IDLE, LISTEN, SPEAK, BACKCHANNEL}、場の空き（誰も話していない）{WAIT, INITIATE, CONTINUE}、
  再生中 {IDLE, LISTEN, YIELD}。状態はセッションが持つ再生状態で決まり、音量・無音・経過時間では決まらない（G3）。
- どの状態でも、その状態で有効な出力だけが出る。ほかの状態の出力をヘッドが出しても、その状態の出力にならない。
- 相槌（BACKCHANNEL）の後も聞き取りを続け、本返答を始めない。相槌の文は本体が書く（固定リストなし）。
- INITIATE / CONTINUE / YIELD は、ヘッドの出力があった tick だけで出る。N 秒の沈黙で起動するタイマーがない。

決めた名前（code 担当はこれに合わせる。変えるなら先に test に連絡）:
  protocol.ACT_BACKCHANNEL / ACT_WAIT / ACT_INITIATE / ACT_CONTINUE（未使用トークン。既存の ID と重ならない）、
  protocol.GAP_ALLOWED、probe.GAP（状態名）、
  DuplexSession.state（LISTENING / GAP / PLAYING）、DuplexSession.enter_gap()、
  ProbeResult.voice_kind（None / "reply" / "backchannel" / "initiative" / "continuation"）、
  DuplexSession.generate_voice(kind)（相槌・話しかけ・続きの文を本体に書かせる。返答は generate_reply のまま）。
"""
from __future__ import annotations

import ast
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _fakes import AUDIO_KINDS, STEP, FakeEngine, pcm
from test_session import check_kv, make
from tofu_duplex import probe as PR
from tofu_duplex import protocol as P
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD
from tofu_duplex.session import ProbeResult, SessionConfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "tofu_duplex"
GAP = "gap"  # probe.GAP の値（収集時にまだ無くても並べられるよう文字列で持つ）
NEW = ("ACT_BACKCHANNEL", "ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE")


def need(mod, name):
    assert hasattr(mod, name), f"{mod.__name__}.{name} がまだない（統合プローブの仕様）"
    return getattr(mod, name)


def ids():
    return SimpleNamespace(**{n[4:]: need(P, n) for n in NEW})


# ---------------------------------------------------------------- protocol
def test_new_decision_ids_are_distinct_unused_control_tokens():
    new = [need(P, n) for n in NEW]
    old = [P.ACT_IDLE, P.EVT_LISTENING, P.EVT_PLAYING, P.ACT_SPEAK, P.ACT_LISTEN, P.ACT_YIELD]
    assert len(set(new + old)) == len(new) + len(old)
    for name, tid in zip(NEW, new):
        assert P.CONTROL_NAMES[tid] == name
        m = re.fullmatch(r"<unused(\d+)>", P.CONTROL_SLOTS[tid])
        assert m and int(m.group(1)) + 6 == tid, "ID は unused の番号 + 6（既存の割り当てと同じ規則）"
        assert tid in P.ALLOWED_DECISION_IDS


def test_allowed_outputs_per_state():
    i = ids()
    gap = need(P, "GAP_ALLOWED")
    assert set(gap) == {i.WAIT, i.INITIATE, i.CONTINUE} and len(gap) == 3
    assert gap[0] == i.WAIT  # 同点（ヘッドが別の状態の出力を出したとき）は何もしない側に倒れる
    assert set(P.USER_TURN_ALLOWED) == {ACT_IDLE, ACT_LISTEN, ACT_SPEAK, i.BACKCHANNEL}
    assert set(P.PLAYING_ALLOWED) == {ACT_IDLE, ACT_LISTEN, ACT_YIELD}  # 再生中は止める・止めない・無音だけ
    assert i.BACKCHANNEL not in P.YIELD_FOLLOWUP_ALLOWED and set(P.YIELD_FOLLOWUP_ALLOWED) == {ACT_SPEAK, ACT_LISTEN}


# ---------------------------------------------------------------- session: 状態ごとに有効な出力だけ
def _enter(sess, state):
    if state == GAP:
        sess.enter_gap()


def _allowed(state):
    return {PR.LISTENING: set(P.USER_TURN_ALLOWED), PR.PLAYING: set(P.PLAYING_ALLOWED), GAP: set(need(P, "GAP_ALLOWED"))}[state]


def _drive_state(state, heads, kind, cfg=None):
    """状態から始め、ヘッドの台本を流した観測列。終わらせる出力（SPEAK / YIELD / INITIATE / CONTINUE）で止める。"""
    eng, sess = make(heads, cfg=cfg, playing=state == PR.PLAYING)
    _enter(sess, state)
    stop = {ACT_SPEAK, ACT_YIELD, P.__dict__.get("ACT_INITIATE"), P.__dict__.get("ACT_CONTINUE")}
    obs = []
    for i in range(len(heads)):
        assert sess.state == state
        res = sess.step_audio(pcm(kind, seed=i))
        obs.append((res.decision, res.raw_decision, res.voice_kind, sess.state))
        if res.decision in stop:
            break
        check_kv(eng, sess)
    return obs


@pytest.mark.parametrize("state", [PR.LISTENING, PR.PLAYING, GAP])
@pytest.mark.parametrize("seed", range(6))
def test_only_the_states_own_outputs_come_out_whatever_the_head_says(state, seed):
    rng = random.Random(seed)
    every = [ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, *(need(P, n) for n in NEW)]
    heads = [rng.choice(every) for _ in range(40)]
    if state == PR.LISTENING:
        heads[0] = ACT_LISTEN  # 話を聞き始めてから（相槌は話が聞こえた後の出力）
    runs = {k: _drive_state(state, heads, k) for k in AUDIO_KINDS}
    base = runs["silence"]
    assert all(r == base for r in runs.values()), "音声の種類で判断・状態が変わった"
    assert all(o[0] in _allowed(state) for o in base), f"{state} で無効な出力: {[o[0] for o in base]}"
    assert all(o[3] == state for o in base)  # 状態は出力では動かない（相槌・待機・LISTEN では同じまま）


def test_a_state_is_set_by_playback_not_by_audio_or_time():
    _, sess = make([])
    assert sess.state == PR.LISTENING
    sess.enter_gap()
    assert sess.state == GAP
    _, sess = make([], playing=True)
    assert sess.state == PR.PLAYING
    with pytest.raises(RuntimeError):  # 再生中は場の空きにならない
        sess.enter_gap()


@pytest.mark.parametrize("seed", range(10))
def test_yield_only_when_the_head_says_yield_and_other_outputs_never_stop_playback(seed):
    rng = random.Random(900 + seed)
    every = [ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD, *(need(P, n) for n in NEW)]
    heads = [rng.choice(every) for _ in range(30)]
    eng, sess = make(heads, playing=True)
    for i, h in enumerate(heads):
        res = sess.step_audio(pcm("loud", seed=i))
        assert (res.decision == ACT_YIELD) == (h == ACT_YIELD), (i, h, res.decision)
        if res.decision == ACT_YIELD:
            break
        assert sess.playing  # 相槌（LISTEN）や、ほかの状態の出力では止まらない
        check_kv(eng, sess)


# ---------------------------------------------------------------- session: 相槌
def test_voice_kind_names_the_outputs_and_defaults_to_none():
    assert ProbeResult(ACT_IDLE, ACT_IDLE, {}).voice_kind is None
    i = ids()
    eng, sess = make([ACT_LISTEN, i.BACKCHANNEL, ACT_LISTEN, ACT_SPEAK])
    got = [sess.step_audio(pcm("tone", seed=k)) for k in range(4)]
    assert [r.voice_kind for r in got] == [None, "backchannel", None, "reply"]
    _, sess = make([i.WAIT, i.INITIATE])
    sess.enter_gap()
    assert [sess.step_audio(pcm("silence", seed=k)).voice_kind for k in range(2)] == [None, "initiative"]
    _, sess = make([i.CONTINUE])
    sess.enter_gap()
    assert sess.step_audio(pcm("silence")).voice_kind == "continuation"


def test_backchannel_keeps_listening_and_does_not_start_the_reply():
    i = ids()
    eng, sess = make([ACT_LISTEN, i.BACKCHANNEL, ACT_LISTEN, ACT_LISTEN], reply="へえ、そうなんですね。")
    sess.step_audio(pcm("tone", seed=0))
    res = sess.step_audio(pcm("tone", seed=1))
    assert res.decision == i.BACKCHANNEL and not res.dropped_idle
    assert sess.state == PR.LISTENING and not sess.playing and sess.speech_seen_in_span
    with pytest.raises(RuntimeError):  # 本返答は始まらない（聞き取りの span は開いたまま）
        sess.generate_reply()
    check_kv(eng, sess)
    assert sess.listening_pcm().size == 2 * STEP, "相槌の判断で聞いた音声が欠けた"
    for k in (2, 3):  # そのまま聞き続けられる
        assert sess.step_audio(pcm("tone", seed=k)).decision == ACT_LISTEN
    assert sess.history == []


def test_backchannel_text_is_written_by_the_model_and_listening_goes_on_after_it():
    i = ids()
    for text in ("うんうん、それは大変でしたね。", "ほう、面白いですね。"):
        eng, sess = make([ACT_LISTEN, i.BACKCHANNEL, ACT_LISTEN, ACT_SPEAK], reply=text)
        sess.step_audio(pcm("tone", seed=0))
        res = sess.step_audio(pcm("tone", seed=1))
        gen = sess.generate_voice(res.voice_kind)
        assert gen.text == text, "相槌の文はエンジンの出力そのもの（文を選ぶ処理がない）"
        check_kv(eng, sess)
        assert sess.state == PR.LISTENING and eng.in_audio_span, "相槌のあとも聞き取りの span が開いている"
        assert sess.listening_pcm().size == 2 * STEP
        assert sess.step_audio(pcm("tone", seed=2)).decision == ACT_LISTEN
        end = sess.step_audio(pcm("tone", seed=3))
        assert end.decision == ACT_SPEAK  # 本返答は、ヘッドが SPEAK を出したときだけ
        assert sess.generate_reply().text == text
        check_kv(eng, sess) if eng.in_audio_span else None


def test_generate_voice_rejects_reply_and_unknown_kinds():
    i = ids()
    _, sess = make([ACT_LISTEN, i.BACKCHANNEL])
    sess.step_audio(pcm("tone", seed=0))
    sess.step_audio(pcm("tone", seed=1))
    for bad in ("reply", "nod", "", None):
        with pytest.raises(ValueError):
            sess.generate_voice(bad)


# ---------------------------------------------------------------- session: 場の空き（話しかけ・続き）はヘッドの出力だけ
@pytest.mark.parametrize("n_wait", [3, 40, 400])
def test_initiative_comes_exactly_when_the_head_says_so_however_long_the_quiet(n_wait):
    i = ids()
    heads = [i.WAIT] * n_wait + [i.INITIATE]
    for kind in ("silence", "quiet"):
        eng, sess = make(heads)
        sess.enter_gap()
        got = [sess.step_audio(pcm(kind, seed=k)).decision for k in range(len(heads))]
        assert got == [i.WAIT] * n_wait + [i.INITIATE]
        check_kv(eng, sess)


def test_five_minutes_of_wait_never_starts_a_voice():
    i = ids()
    eng, sess = make([i.WAIT] * 1250)
    sess.enter_gap()
    for k in range(1250):
        res = sess.step_audio(pcm("silence", seed=k))
        assert res.decision == i.WAIT and res.voice_kind is None
    assert eng.probe_calls == 1250 and sess.state == GAP and not sess.playing
    # 先に出したヘッドの台本が尽きた（既定は IDLE）後も、時間では話しかけない。聞き取りの出力 IDLE は GAP では WAIT になる。
    for k in range(300):
        assert sess.step_audio(pcm("quiet", seed=k)).decision == i.WAIT


def test_wait_in_gap_does_not_end_a_user_turn_or_drop_heard_speech():
    """GAP の WAIT は、聞いた話を捨てる IDLE ではない。P0-4（聞いた話を捨てない）は GAP を挟んでも保たれる。"""
    i = ids()
    eng, sess = make([ACT_LISTEN, ACT_LISTEN])
    sess.step_audio(pcm("tone", seed=0))
    pos = sess.listening_pcm().size
    sess.step_audio(pcm("tone", seed=1))
    assert sess.listening_pcm().size == pos + STEP and not sess.history
    assert i.WAIT not in _allowed(PR.LISTENING)  # 聞き取り中の許可リストに WAIT は無い


# ---------------------------------------------------------------- 静的な確認（固定リスト・タイマー・乱数で選ばない）
BC_WORDS = {"うん", "うんうん", "はい", "ええ", "なるほど", "へえ", "へー", "そうですね", "そうなんだ", "そうなんですね", "そっか",
            "あー", "ああ", "ふむ", "なるほどね", "確かに", "たしかに", "そうだね", "ほう", "おお", "すごい", "えー"}


def _norm(s: str) -> str:
    return s.strip().strip("。、！!？? ").replace("、", "")


def _src_files():
    return sorted(SRC.glob("*.py"))


def test_no_fixed_list_of_backchannel_words_in_src():
    hits = []
    for path in _src_files():
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
                words = [_norm(e.value) for e in n.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            elif isinstance(n, ast.Dict):
                words = [_norm(k.value) for k in n.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            else:
                continue
            if sum(w in BC_WORDS for w in words) >= 2:
                hits.append(f"{path.name}:{n.lineno}: {words[:6]}")
    assert not hits, "相槌の文言リスト:\n" + "\n".join(hits)


def test_no_timer_or_chance_decides_a_voice():
    banned_calls = {"sleep", "call_later", "call_at", "Timer", "choice", "choices", "shuffle", "randint", "random"}
    hits = []
    for name in ("session.py", "server.py"):
        for n in ast.walk(ast.parse((SRC / name).read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call):
                f = n.func
                fn = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
                if fn in banned_calls and not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute) and f.value.attr == "_rng"):
                    hits.append(f"{name}:{n.lineno}: {fn}()")
    assert not hits, "タイマー・乱数の呼び出し:\n" + "\n".join(hits)


def test_decisions_are_not_set_from_time_or_counters_of_quiet():
    """INITIATE / CONTINUE / BACKCHANNEL を作る経路が、数えた tick 数や経過で決まっていない。
    session.py に ACT_INITIATE / ACT_CONTINUE / ACT_BACKCHANNEL が出てくる比較・代入は、ヘッドの判断（pick_decision の結果）か
    許可リスト（*_ALLOWED）の中だけ。数値との比較に混ざっていない。"""
    names = set(NEW[:1] + NEW[2:])
    tree = ast.parse((SRC / "session.py").read_text(encoding="utf-8"))
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            parts = [n.left, *n.comparators]
            has_act = any(isinstance(p, ast.Name) and p.id in names for p in parts)
            has_num = any(isinstance(p, ast.Constant) and isinstance(p.value, (int, float)) and not isinstance(p.value, bool) for p in parts)
            if has_act and has_num:
                bad.append(n.lineno)
    assert not bad, f"session.py:{bad} 出力と数値の比較"


# ---------------------------------------------------------------- rail_run: 新しい出力の記録
@pytest.fixture(scope="module")
def rr():
    sys.path.insert(0, str(ROOT / "scripts"))
    import rail_run

    return rail_run


def test_output_kind_follows_the_decision_and_never_defaults_a_voice_to_reply(rr):
    i = ids()
    ok = {ACT_SPEAK: "reply", i.BACKCHANNEL: "backchannel", i.INITIATE: "initiative", i.CONTINUE: "continuation"}
    for dec, kind in ok.items():
        assert rr.output_kind(SimpleNamespace(decision=dec, voice_kind=kind)) == kind
    assert rr.output_kind(SimpleNamespace(decision=ACT_SPEAK, voice_kind=None)) == "reply"  # 今までの返答
    for dec in (i.BACKCHANNEL, i.INITIATE, i.CONTINUE):  # 種類を持たない新出力を返答として記録しない
        with pytest.raises(ValueError):
            rr.output_kind(SimpleNamespace(decision=dec, voice_kind=None))
    for dec, kind in ((ACT_SPEAK, "backchannel"), (i.BACKCHANNEL, "reply"), (i.INITIATE, "continuation"), (ACT_IDLE, "reply")):
        with pytest.raises(ValueError):
            rr.output_kind(SimpleNamespace(decision=dec, voice_kind=kind))


def test_tick_code_keeps_new_outputs_out_of_speak_and_inside_the_recorded_values(rr):
    """run_format.md の ticks は 9/12/14/15 だけ。相槌は聞き取りのまま(14)、場の空きの出力は 9。
    SPEAK(12) にすると G8・G9 が返答として数えてしまう。"""
    i = ids()
    assert rr.tick_code(ACT_SPEAK) == ACT_SPEAK and rr.tick_code(ACT_YIELD) == ACT_YIELD
    assert rr.tick_code(ACT_LISTEN) == ACT_LISTEN and rr.tick_code(ACT_IDLE) == ACT_IDLE
    assert rr.tick_code(i.BACKCHANNEL) == ACT_LISTEN
    assert {rr.tick_code(i.WAIT), rr.tick_code(i.INITIATE), rr.tick_code(i.CONTINUE)} == {ACT_IDLE}


def test_gap_state_name_is_exported():
    assert need(PR, "GAP") == GAP


# ---------------------------------------------------------------- 決定（PLAN「統合プローブの仕様の曖昧な点の決定」）
def test_backchannel_before_any_speech_is_idle_not_a_voice():
    """話が聞こえる前（LISTEN を一度も出していない span）の BACKCHANNEL は IDLE に倒す。LISTEN 以降だけが相槌になる。"""
    i = ids()
    eng, sess = make([i.BACKCHANNEL, ACT_LISTEN, i.BACKCHANNEL])
    first = sess.step_audio(pcm("tone", seed=0))
    assert first.decision == ACT_IDLE and first.voice_kind is None and first.dropped_idle
    assert sess.step_audio(pcm("tone", seed=1)).decision == ACT_LISTEN
    third = sess.step_audio(pcm("tone", seed=2))
    assert third.decision == i.BACKCHANNEL and third.voice_kind == "backchannel"


@pytest.mark.parametrize("n", [2, 3])
def test_backchannel_confirm_ticks_need_consecutive_heads(n):
    i = ids()
    heads = [ACT_LISTEN] + [i.BACKCHANNEL, ACT_LISTEN] + [i.BACKCHANNEL] * n
    _, sess = make(heads, cfg=SessionConfig(backchannel_confirm_ticks=n))
    got = [sess.step_audio(pcm("tone", seed=k)).decision for k in range(len(heads))]
    assert got == [ACT_LISTEN] * (len(heads) - 1) + [i.BACKCHANNEL]


@pytest.mark.parametrize("field,head,kind", [("initiate_confirm_ticks", "INITIATE", "initiative"), ("continue_confirm_ticks", "CONTINUE", "continuation")])
def test_gap_confirm_ticks_need_consecutive_heads(field, head, kind):
    i = ids()
    h = getattr(i, head)
    heads = [h, i.WAIT, h, h]
    _, sess = make(heads, cfg=SessionConfig(**{field: 2}))
    sess.enter_gap()
    res = [sess.step_audio(pcm("silence", seed=k)) for k in range(4)]
    assert [r.decision for r in res] == [i.WAIT, i.WAIT, i.WAIT, h] and res[-1].voice_kind == kind


def test_gap_in_and_out_are_called_by_the_caller_and_only_in_the_right_state():
    i = ids()
    eng, sess = make([ACT_LISTEN, ACT_LISTEN])
    with pytest.raises(RuntimeError):  # 場の空きでないときに出ようとしない
        sess.leave_gap()
    sess.step_audio(pcm("tone", seed=0))  # 話が閉じてヘッドが SPEAK を出さなかった場面: 呼び出し側が入る
    sess.enter_gap()
    assert sess.state == GAP
    sess.leave_gap()
    assert sess.state == PR.LISTENING and not sess.playing
    check_kv(eng, sess) if eng.in_audio_span else None
    # 返答の再生が終わった後でも入れる
    eng, sess = make([ACT_SPEAK])
    res = sess.step_audio(pcm("tone"))
    gen = sess.generate_reply()
    sess.enter_playing(None, res.audio_tokens_in_turn, gen.text)
    with pytest.raises(RuntimeError):
        sess.enter_gap()  # 再生中は入れない
    sess.transition_playing_to_listening(gen.text, False)
    sess.enter_gap()
    assert sess.state == GAP
    sess.leave_gap()
    assert sess.state == PR.LISTENING


def test_initiative_writes_a_sentence_and_moves_to_playing():
    i = ids()
    eng, sess = make([i.INITIATE], reply="そういえば、さっきの話の続きなんですけど。")
    sess.enter_gap()
    res = sess.step_audio(pcm("silence"))
    assert res.decision == i.INITIATE and sess.state == GAP  # 判断だけでは状態は動かない
    gen = sess.generate_voice(res.voice_kind)
    assert gen.text == "そういえば、さっきの話の続きなんですけど。"
    sess.enter_playing(user_turn_text=None, user_audio_n_tokens=None, ai_text=gen.text)
    assert sess.state == PR.PLAYING and sess.playing and sess.history[-1].ai_text == gen.text
    check_kv(eng, sess)


def test_user_speech_heard_defaults_false_and_a_single_decision_probe_never_moves_the_state():
    assert ProbeResult(ACT_IDLE, ACT_IDLE, {}).user_speech_heard is False
    i = ids()
    _, sess = make([ACT_LISTEN] * 5)  # 制御トークン方式: 1 つの決定しか返さない
    sess.enter_gap()
    for k in range(5):
        r = sess.step_audio(pcm("loud", seed=k))
        assert r.user_speech_heard is False and sess.state == GAP
    assert r.decision == i.WAIT  # GAP で LISTEN は WAIT に倒れる


class _TwoHeadProbe:
    """場の空きと聞き取りの 2 つのヘッドを持つ台本のプローブ。tick 番号（埋め込みの先頭）で値が決まる。"""

    embedding_dim = 4

    def __init__(self, speech_from):
        self.speech_from = speech_from
        self.calls = []

    def step(self, state, emb):
        tick = int(emb[-1, 0])
        self.calls.append((tick, state))
        i = ids()
        if state == GAP:
            return {i.WAIT: 0.0, i.INITIATE: -9.0, i.CONTINUE: -9.0}
        hot = ACT_LISTEN if tick >= self.speech_from else ACT_IDLE
        base = {ACT_IDLE: -9.0, ACT_LISTEN: -9.0, ACT_SPEAK: -9.0, i.BACKCHANNEL: -9.0}
        base[hot] = 0.0
        return base

    def reset_state(self, state_name=None):
        pass


@pytest.mark.parametrize("confirm,first_true", [(1, 2), (2, 3)])
def test_gap_reads_the_listening_head_a_second_time_and_reports_user_speech(confirm, first_true):
    """利用者が話し始めたかは、同じ tick の隠れ状態を聞き取りヘッドで読んで決める（VAD・音量は使わない）。
    状態は自動では動かず、呼び出し側が user_speech_heard を見て leave_gap() を呼ぶ。"""
    from test_head_train import TICK_SAMPLES, TickEngine

    i = ids()
    probe = _TwoHeadProbe(speech_from=2)
    sess = __import__("tofu_duplex.session", fromlist=["DuplexSession"]).DuplexSession(
        TickEngine(), cfg=SessionConfig(speech_onset_confirm_ticks=confirm), probe=probe)
    sess.start()
    sess.enter_gap()
    import numpy as np

    got = []
    for k in range(5):
        r = sess.step_audio(np.full(TICK_SAMPLES, (k + 1) / 200.0, dtype=np.float32))
        got.append((r.decision, r.user_speech_heard, sess.state))
    assert [g[1] for g in got] == [k >= first_true for k in range(5)]
    assert all(g[0] == i.WAIT and g[2] == GAP for g in got), "ヘッドが WAIT のままなら状態は動かない"
    assert {s for _, s in probe.calls} == {GAP, PR.LISTENING}  # 2 回読んでいる
    sess.leave_gap()
    assert sess.state == PR.LISTENING
