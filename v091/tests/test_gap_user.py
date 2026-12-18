"""gap で「利用者が話した」を決めるのは gap ヘッド自身の 4 つ目の出力 ACT_USER（PLAN「gap を 1〜2 tick で抜ける原因」案 1）。実装より先のテスト。

仕様（code 担当が満たす点）:
- protocol.ACT_USER = 19（<unused13>）。CONTROL_NAMES・CONTROL_SLOTS にある。GAP_ALLOWED は 3 つのまま（ACT_USER は判断ではなく観測で、
  ProbeResult.decision には出ない。gap で USER が勝った tick の decision は ACT_WAIT）。
- probe.HEAD_CLASSES[GAP] = (WAIT, INITIATE, CONTINUE, USER)。gap ヘッドが 4 出力なら step(GAP) は ACT_USER を含む。
  3 出力の gap ヘッド（c_split・d_split など）と、gap ヘッド無しの旧バンドルは今のまま読め、step(GAP) に ACT_USER は無い。
- session の gap で、step(GAP) に ACT_USER があれば、聞き取りヘッドは読まない。gap の 4 出力から gap_bias 付きの argmax を取り、USER が
  speech_onset_confirm_ticks 続いたとき user_speech_heard が立つ。他の出力（WAIT・INITIATE・CONTINUE）の tick で連続は 0 に戻る。
  USER の tick は INITIATE・CONTINUE の連続も途切れさせ、音声（voice_kind）は出さない。
- step(GAP) に ACT_USER が無ければ（旧バンドル）、今の二度読み（聞き取りヘッド）に戻る。
- enter_gap・leave_gap で USER の連続は 0 に戻る。聞き取り状態で LISTEN の後に gap ヘッドを読む経路では ACT_USER は無視される。
- G3: 音量・無音・経過時間の名前や数値比較を足さない。
"""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from test_gap_trigger import CountingSession, _funcs, _names, _pcm, _rr, make, tick
from test_head_train import TICK_SAMPLES, TickEngine
from test_integrated import GAP, ids, need
from test_probe import frames, make_bundle
from tofu_duplex import probe as PR
from tofu_duplex import protocol as P
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD
from tofu_duplex.session import DuplexSession, SessionConfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "tofu_duplex"


def user_id():
    return need(P, "ACT_USER")


class UHeads:
    """gap は 4 出力（four=False なら 3 出力の旧 gap ヘッド）。tick → 主役。呼ばれた (tick, 状態) を記録する。"""

    embedding_dim = 4

    def __init__(self, listening=None, gap=None, four=True, playing=None):
        self.listening, self.gap, self.playing, self.four = listening or {}, gap or {}, playing or {}, four
        self.calls = []

    def step(self, state, emb):
        k = int(emb[-1, 0])
        self.calls.append((k, state))
        i = ids()
        if state == GAP:
            outs = (i.WAIT, i.INITIATE, i.CONTINUE) + ((user_id(),) if self.four else ())
            hot = self.gap.get(k, i.WAIT)
            return {t: (0.0 if t == hot else -9.0) for t in outs}
        if state == PR.PLAYING:
            hot = self.playing.get(k, ACT_IDLE)
            return {t: (0.0 if t == hot else -9.0) for t in (ACT_IDLE, ACT_LISTEN, ACT_YIELD)}
        hot = self.listening.get(k, ACT_IDLE)
        return {t: (0.0 if t == hot else -9.0) for t in (ACT_IDLE, ACT_LISTEN, ACT_SPEAK, i.BACKCHANNEL)}

    def reset_state(self, state_name=None):
        pass


def gap_session(heads, **cfg):
    _, sess = make(heads, cfg=SessionConfig(**cfg))
    sess.enter_gap()
    return sess


def run_gap(sess, n):
    return [tick(sess, k) for k in range(n)]


# ---------------------------------------------------------------- protocol・probe
def test_act_user_is_a_new_unused_control_token_but_not_a_decision():
    u = user_id()
    others = [v for n, v in vars(P).items() if n.startswith(("ACT_", "EVT_")) and n != "ACT_USER" and isinstance(v, int)]
    assert u not in others
    assert u == 19 and P.CONTROL_NAMES[u] == "ACT_USER" and P.CONTROL_SLOTS[u] == "<unused13>"
    assert u not in P.GAP_ALLOWED and set(P.GAP_ALLOWED) == {ids().WAIT, ids().INITIATE, ids().CONTINUE}
    for allowed in (P.USER_TURN_ALLOWED, P.PLAYING_ALLOWED, P.YIELD_FOLLOWUP_ALLOWED):
        assert u not in allowed


def test_gap_head_classes_are_four_with_user_last_and_probe_scores_them(tmp_path):
    assert PR.HEAD_CLASSES[PR.GAP] == ("ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE", "ACT_USER")
    p = PR.OptionCProbe(make_bundle(tmp_path / "b"))
    assert set(p.step(PR.GAP, frames())) == {ids().WAIT, ids().INITIATE, ids().CONTINUE, user_id()}
    assert user_id() not in p.step(PR.LISTENING, frames()) and user_id() not in p.step(PR.PLAYING, frames())


def test_three_output_gap_head_and_headless_bundle_still_load_without_user(tmp_path):
    i = ids()
    three = {**PR.HEAD_CLASSES, PR.GAP: ("ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE")}
    p = PR.OptionCProbe(make_bundle(tmp_path / "t", classes=three))
    assert set(p.step(PR.GAP, frames())) == {i.WAIT, i.INITIATE, i.CONTINUE}
    old = {PR.LISTENING: PR.HEAD_CLASSES[PR.LISTENING], PR.PLAYING: PR.HEAD_CLASSES[PR.PLAYING]}
    q = PR.OptionCProbe(make_bundle(tmp_path / "h", classes=old))
    assert user_id() not in q.step(PR.GAP, frames())


@pytest.mark.parametrize("bad", [
    ("ACT_WAIT", "ACT_INITIATE", "ACT_USER", "ACT_CONTINUE"),
    ("ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE", "ACT_IDLE"),
    ("ACT_USER", "ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE"),
    ("ACT_WAIT", "ACT_INITIATE", "ACT_CONTINUE", "ACT_USER", "ACT_USER"),
])
def test_gap_head_with_misordered_or_foreign_classes_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        PR.OptionCProbe(make_bundle(tmp_path / "x", classes={**PR.HEAD_CLASSES, PR.GAP: bad}))


# ---------------------------------------------------------------- session: gap で聞き取りヘッドを読まない（本題）
def test_silence_misread_as_listen_by_the_listening_head_never_leaves_the_gap_for_ten_seconds():
    """評価の「10 秒の無音」: 聞き取りヘッドがずっと LISTEN と読んでも、gap ヘッドが WAIT なら抜けない。"""
    heads = UHeads(listening={k: ACT_LISTEN for k in range(200)})
    sess = gap_session(heads)
    got = run_gap(sess, 42)  # 約 10 秒
    assert not any(r.user_speech_heard for r in got) and all(r.decision == ids().WAIT for r in got)
    assert sess.state == GAP
    assert not [c for c in heads.calls if c[1] == PR.LISTENING], "gap で聞き取りヘッドを読んでいる"


@pytest.mark.parametrize("confirm", [1, 2, 3])
def test_user_output_for_confirm_ticks_in_a_row_sets_user_speech_heard_and_nothing_else(confirm):
    i = ids()
    start = 3
    sess = gap_session(UHeads(gap={k: user_id() for k in range(start, 12)}), speech_onset_confirm_ticks=confirm)
    got = run_gap(sess, 8)
    assert [r.user_speech_heard for r in got] == [k >= start + confirm - 1 for k in range(8)]
    assert all(r.decision == i.WAIT and r.voice_kind is None for r in got) and sess.state == GAP
    sess.leave_gap()
    assert sess.state == PR.LISTENING and not sess.playing


def test_broken_user_streak_does_not_count_and_listening_head_votes_are_ignored():
    gap = {2: user_id(), 4: user_id(), 5: user_id()}  # 途切れた 1 回ずつ → 2 回連続は tick 5 だけ
    heads = UHeads(listening={k: ACT_LISTEN for k in range(2, 9)}, gap=gap)
    got = run_gap(gap_session(heads, speech_onset_confirm_ticks=2), 8)
    assert [k for k, r in enumerate(got) if r.user_speech_heard] == [5]


def test_user_streak_is_reset_by_enter_gap_and_leave_gap():
    sess = gap_session(UHeads(gap={0: user_id(), 1: user_id()}), speech_onset_confirm_ticks=2)
    assert not tick(sess, 0).user_speech_heard
    sess.leave_gap()
    sess.enter_gap()
    assert not tick(sess, 1).user_speech_heard, "前の gap の USER の連続を持ち越した"


def test_user_breaks_initiate_and_continue_streaks_and_wins_the_argmax():
    i = ids()
    gap = {3: i.INITIATE, 4: user_id(), 5: i.INITIATE, 6: i.INITIATE}
    d = [r.decision for r in run_gap(gap_session(UHeads(gap=gap), initiate_confirm_ticks=2), 8)]
    assert [k for k, x in enumerate(d) if x == i.INITIATE] == [6]
    gap = {3: i.CONTINUE, 4: i.CONTINUE, 5: user_id(), 6: i.CONTINUE}
    d = [r.decision for r in run_gap(gap_session(UHeads(gap=gap), continue_confirm_ticks=3), 8)]
    assert i.CONTINUE not in d


@pytest.mark.parametrize("name,kind", [("INITIATE", "initiative"), ("CONTINUE", "continuation")])
def test_four_output_gap_head_still_speaks_with_initiate_and_continue(name, kind):
    i = ids()
    got = run_gap(gap_session(UHeads(gap={4: getattr(i, name)})), 7)
    assert [r.decision for r in got][4] == getattr(i, name) and got[4].voice_kind == kind
    assert not any(r.user_speech_heard for r in got)


def test_gap_bias_applies_to_user_like_to_the_other_outputs():
    i = ids()
    gap = {k: user_id() for k in range(2, 8)}
    sess = gap_session(UHeads(gap=gap), gap_bias={user_id(): -20.0, i.WAIT: 0.0})
    assert not any(r.user_speech_heard for r in run_gap(sess, 8)), "bias で USER を抑えた gap で USER が勝った"


# ---------------------------------------------------------------- 旧バンドルの互換（gap ヘッドに USER が無い）
@pytest.mark.parametrize("confirm,first", [(1, 2), (2, 3)])
def test_gap_head_without_user_falls_back_to_the_listening_head_double_read(confirm, first):
    heads = UHeads(listening={k: ACT_LISTEN for k in range(2, 9)}, four=False)
    sess = gap_session(heads, speech_onset_confirm_ticks=confirm)
    got = run_gap(sess, 6)
    assert [r.user_speech_heard for r in got] == [k >= first for k in range(6)]
    assert {s for _, s in heads.calls} == {GAP, PR.LISTENING}


def test_four_output_head_with_the_same_listening_script_does_not_use_the_double_read():
    heads = UHeads(listening={k: ACT_LISTEN for k in range(2, 9)}, four=True)
    got = run_gap(gap_session(heads), 6)
    assert not any(r.user_speech_heard for r in got)


# ---------------------------------------------------------------- 聞き取り状態では USER は無視される
def test_user_output_is_ignored_in_the_listening_state_after_listen():
    i = ids()
    heads = UHeads(listening={0: ACT_LISTEN, 1: ACT_LISTEN}, gap={k: user_id() for k in range(2, 12)})
    _, sess = make(heads)
    got = [tick(sess, k) for k in range(12)]
    assert all(r.voice_kind is None and r.decision not in (i.INITIATE, i.CONTINUE) for r in got)
    assert sess.state == PR.LISTENING
    heads = UHeads(listening={0: ACT_LISTEN, 1: ACT_LISTEN}, gap={4: i.INITIATE, **{k: user_id() for k in (2, 3, 5)}})
    _, sess = make(heads)
    assert [r.decision for r in (tick(sess, k) for k in range(7))][4] == i.INITIATE


# ---------------------------------------------------------------- rail_run: 10 秒の無音と、利用者の声での抜け
def _stream(heads, n):
    rr = _rr()
    _, sess = make(heads, reply="はい。")
    ticks, outs = [], []
    rr.stream(rr.Driver(sess, False), _pcm(n), None, True, 4.2, ticks, outs)
    return sess, outs


def test_runner_stays_in_the_gap_through_misread_silence_and_the_gap_head_can_continue():
    listening = {0: ACT_SPEAK, **{k: ACT_LISTEN for k in range(1, 60)}}
    heads = UHeads(listening=listening, gap={9: ids().CONTINUE})
    sess, outs = _stream(heads, 24)
    assert [o["kind"] for o in outs] == ["reply", "continuation"] and CountingSession.entered >= 1
    first_gap = min(k for k, s in heads.calls if s == GAP)
    assert not [c for c in heads.calls if c[1] == PR.LISTENING and c[0] >= first_gap], "gap を抜けた（聞き取りヘッドを読んだ）"


def test_runner_leaves_the_gap_only_on_the_gap_heads_user_output():
    heads = UHeads(listening={0: ACT_SPEAK}, gap={7: user_id(), 8: user_id()})
    sess, outs = _stream(heads, 14)
    assert [o["kind"] for o in outs] == ["reply"] and sess.state == PR.LISTENING and CountingSession.entered == 1
    assert [c for c in heads.calls if c[1] == PR.LISTENING and c[0] >= 8], "抜けた後は聞き取りヘッドが読まれる"
    first_gap = min(k for k, s in heads.calls if s == GAP)
    assert not [c for c in heads.calls if c[1] == PR.LISTENING and first_gap <= c[0] < 7], "gap の間に聞き取りヘッドを読んだ"


# ---------------------------------------------------------------- G3: 時計・音量の名前・数値比較を足さない
def test_session_adds_no_clock_or_volume_inputs_for_user_detection():
    tree = ast.parse((SRC / "session.py").read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            parts = [n.left, *n.comparators]
            if any(isinstance(p, ast.Name) and p.id == "ACT_USER" for p in parts):
                assert not any(isinstance(p, ast.Constant) and isinstance(p.value, (int, float)) for p in parts), n.lineno
    bad = ("ms", "sec", "second", "timeout", "silence", "rms", "volume", "db", "elapsed")
    for f in dataclasses.fields(SessionConfig):
        parts = f.name.lower().split("_")
        assert not any(b in parts for b in bad), f"SessionConfig.{f.name}: 時計・音量で決める設定は足さない"
    obs = [f for f in _funcs(tree) if f.name == "_observe"]
    assert obs and not any(c in nm.lower() for nm in _names(obs[0]) for c in ("rms", "volume", "elapsed", "silence_from"))
