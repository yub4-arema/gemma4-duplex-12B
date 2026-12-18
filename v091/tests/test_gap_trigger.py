"""gap（話しかけ・続き）に入る契機は、ヘッドの出力と再生の終わりだけ（G3）。PLAN「gap に入る契機をヘッドの出力にする」。実装より先のテスト。

仕様:
- 聞き取り状態で、その span に LISTEN を 1 回聞いたあと、毎 tick、聞き取りヘッドと同じ隠れ状態を gap ヘッドでも読む。
  聞き取りヘッドが SPEAK なら SPEAK が勝つ。そうでなく gap ヘッドが INITIATE を initiate_confirm_ticks 続けたら、その tick に
  decision=ACT_INITIATE（voice_kind="initiative"）を返す。この状態の CONTINUE は無視する。LISTEN を聞く前は gap ヘッドを読まない。
- enter_gap() を呼ぶのは再生の終わりだけ。経過時間・無音の長さ（silence_from_ms）で呼ばない。rail_run の stream は gap_from_ms を持たない。
- 学習: 聞き取り状態の行すべてに gap のラベルを付ける。manifest_all.gap_labels_for_row(row): 聞き取りの行は全 tick WAIT、gap の行は gap_labels。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from _fakes import FakeEngine
from test_integrated import GAP, ids, need
from test_head_train import TICK_SAMPLES, TickEngine
from test_session import check_kv
from tofu_duplex import probe as PR
from tofu_duplex import protocol as P
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD
from tofu_duplex.session import DuplexSession, SessionConfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "tofu_duplex"
HEAD = ROOT / "train" / "head"
sys.path.insert(0, str(HEAD))


class Heads:
    """tick 番号（埋め込みの先頭）→ 状態ごとの主役の出力。呼ばれた (tick, 状態) を記録する。"""

    embedding_dim = 4

    def __init__(self, listening, gap, playing=None):
        self.listening, self.gap, self.playing = listening, gap, playing or {}
        self.calls = []

    def step(self, state, emb):
        k = int(emb[-1, 0])
        self.calls.append((k, state))
        i = ids()
        if state == GAP:
            hot = self.gap.get(k, i.WAIT)
            return {t: (0.0 if t == hot else -9.0) for t in (i.WAIT, i.INITIATE, i.CONTINUE)}
        if state == PR.PLAYING:
            hot = self.playing.get(k, ACT_IDLE)
            return {t: (0.0 if t == hot else -9.0) for t in (ACT_IDLE, ACT_LISTEN, ACT_YIELD)}
        hot = self.listening.get(k, ACT_IDLE)
        return {t: (0.0 if t == hot else -9.0) for t in (ACT_IDLE, ACT_LISTEN, ACT_SPEAK, i.BACKCHANNEL)}

    def reset_state(self, state_name=None):
        pass


class CountingSession(DuplexSession):
    """enter_gap の呼び出しを数える（呼び手が経過で呼んでいないことの確認用）。"""

    entered = 0

    def enter_gap(self):
        type(self).entered += 1
        super().enter_gap()


def make(heads, cfg=None, reply="どうしたの？"):
    CountingSession.entered = 0
    eng = TickEngine(reply=reply)
    sess = CountingSession(eng, cfg=cfg or SessionConfig(), probe=heads)
    sess.start()
    return eng, sess


def tick(sess, k):
    return sess.step_audio(np.full(TICK_SAMPLES, (k + 1) / 200.0, dtype=np.float32))


LISTEN_2 = {0: ACT_LISTEN, 1: ACT_LISTEN}  # 0〜1 tick は話している。以降は聞き取りヘッドが IDLE


def test_initiative_after_listen_comes_from_the_gap_head_without_enter_gap():
    i = ids()
    eng, sess = make(Heads(LISTEN_2, {5: i.INITIATE}))
    got = [tick(sess, k) for k in range(8)]
    d = [r.decision for r in got]
    assert d[5] == i.INITIATE and got[5].voice_kind == "initiative"
    assert all(x not in (i.INITIATE, i.CONTINUE) for k, x in enumerate(d) if k != 5)
    assert CountingSession.entered == 0 and sess.state == PR.LISTENING, "enter_gap を経ずに話しかける"
    check_kv(eng, sess)


@pytest.mark.parametrize("n", [2, 3])
def test_initiate_needs_initiate_confirm_ticks_in_a_row(n):
    i = ids()
    gap = {4: i.INITIATE, 6: i.INITIATE}  # 途切れた 1 回ずつでは出ない
    gap.update({k: i.INITIATE for k in range(8, 8 + n)})
    _, sess = make(Heads(LISTEN_2, gap), cfg=SessionConfig(initiate_confirm_ticks=n))
    d = [tick(sess, k).decision for k in range(8 + n)]
    assert [k for k, x in enumerate(d) if x == i.INITIATE] == [8 + n - 1]


def test_gap_head_is_not_read_before_the_first_listen_and_early_initiate_is_ignored():
    i = ids()
    heads = Heads({2: ACT_LISTEN, 3: ACT_LISTEN}, {k: i.INITIATE for k in range(10)})
    _, sess = make(heads)
    d = [tick(sess, k).decision for k in range(6)]
    assert d[0] != i.INITIATE and d[1] != i.INITIATE, "環境音（LISTEN の前）で話しかけた"
    assert not [c for c in heads.calls if c[1] == GAP and c[0] < 2], "LISTEN を聞く前に gap ヘッドを読んだ"
    assert i.INITIATE in d[3:]  # 聞いたあとなら出る


def test_speak_wins_over_initiate_and_continue_is_ignored_in_the_listening_state():
    i = ids()
    _, sess = make(Heads({0: ACT_LISTEN, 3: ACT_SPEAK}, {3: i.INITIATE}))
    d = [tick(sess, k).decision for k in range(4)]
    assert d[3] == ACT_SPEAK
    _, sess = make(Heads(LISTEN_2, {k: i.CONTINUE for k in range(2, 30)}))
    got = [tick(sess, k) for k in range(30)]
    assert all(r.decision not in (i.CONTINUE, i.INITIATE) and r.voice_kind is None for r in got)


def test_long_quiet_after_listen_never_starts_a_voice_or_enters_the_gap_by_itself():
    heads = Heads(LISTEN_2, {})  # gap ヘッドはずっと WAIT。聞き取りは IDLE（話は閉じたまま）
    eng, sess = make(heads)
    for k in range(1250):  # 5 分
        r = tick(sess, k % 200)
        assert r.voice_kind is None
    assert CountingSession.entered == 0 and sess.state == PR.LISTENING and not sess.playing


def test_after_initiate_the_heard_speech_is_kept_and_the_turn_is_committed_with_it():
    """P0-4・KV: 話しかけても、聞いた利用者の音声は捨てない。履歴には利用者の音声の番と model の文が 1 つにまとまる。"""
    i = ids()
    eng, sess = make(Heads(LISTEN_2, {4: i.INITIATE}), reply="それで、どうなったの？")
    pcm_sizes = []
    for k in range(5):
        r = tick(sess, k)
        pcm_sizes.append(sess.listening_pcm().size)
        check_kv(eng, sess) if eng.in_audio_span else None
    assert r.decision == i.INITIATE and pcm_sizes == sorted(pcm_sizes) and pcm_sizes[-1] >= 5 * TICK_SAMPLES
    gen = sess.generate_voice(r.voice_kind)
    assert gen.text == "それで、どうなったの？"
    sess.enter_playing(None, r.audio_tokens_in_turn, gen.text)
    assert sess.state == PR.PLAYING and sess.history[-1].ai_text == gen.text
    assert sess.history[-1].user_audio_n_tokens == r.audio_tokens_in_turn > 0
    assert len(sess.trace_tokens()) == eng.cur_pos


def test_enter_gap_is_refused_during_playback_and_the_three_gap_outputs_are_unchanged_after_it():
    i = ids()
    _, sess = make(Heads({0: ACT_SPEAK}, {2: i.CONTINUE}))
    r = tick(sess, 0)
    gen = sess.generate_reply()
    sess.enter_playing(None, r.audio_tokens_in_turn, gen.text)
    with pytest.raises(RuntimeError):
        sess.enter_gap()
    sess.transition_playing_to_listening(gen.text, False)
    sess.enter_gap()
    assert [tick(sess, k).decision for k in (1, 2, 3)] == [i.WAIT, i.CONTINUE, i.WAIT]


# ---------------------------------------------------------------- 静的な確認（経過時間・無音の長さで gap に入る経路がない）
def _funcs(tree):
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out  # 名前だけ（docstring・文字列は見ない）


CLOCKY = ("silence_from", "gap_from", "silence_ms", "elapsed", "idle_ticks", "quiet_ticks", "timeout")


def test_rail_run_enters_the_gap_only_at_playback_end_not_by_silence_or_clock():
    tree = ast.parse((ROOT / "scripts" / "rail_run.py").read_text(encoding="utf-8"))
    bad = []
    for f in _funcs(tree):
        calls = [n for n in ast.walk(f) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "enter_gap"]
        if not calls:
            continue
        if any(c in nm for nm in _names(f) for c in CLOCKY):  # enter_gap を呼ぶ関数の中（引数含む）に、無音・経過の名前がない
            bad.append(f"{f.name}: {[nm for nm in _names(f) if any(c in nm for c in CLOCKY)]}")
        for node in ast.walk(f):  # enter_gap を呼ぶ if の条件に、数値や時刻（t）との比較がない（再生の終わりは s.playing と play_until の出来事）
            if isinstance(node, ast.If) and any(c in ast.walk(node) for c in calls):
                if any(isinstance(n, ast.Compare) and any(isinstance(x, ast.Constant) and isinstance(x.value, (int, float)) for x in [n.left, *n.comparators]) for n in ast.walk(node.test)):
                    bad.append(f"{f.name}:{node.lineno}: 数値との比較で enter_gap")
    assert not bad, bad


def test_rail_run_stream_has_no_gap_from_parameter_and_runner_does_not_read_silence_from_ms_for_it():
    import inspect

    sys.path.insert(0, str(ROOT / "scripts"))
    import rail_run

    ps = inspect.signature(rail_run.stream).parameters
    assert not [p for p in ps if "gap_from" in p or "silence" in p], list(ps)
    tree = ast.parse((ROOT / "scripts" / "rail_run.py").read_text(encoding="utf-8"))
    for f in _funcs(tree):
        if f.name == "run_scenes":
            used = [nm for nm in _names(f) if "gap_from" in nm]
            assert not used, "run_scenes が場面の無音の始まりを gap への入口に使っている"


def test_session_sets_the_gap_latch_only_inside_enter_gap_and_no_clock_names_in_src():
    tree = ast.parse((SRC / "session.py").read_text(encoding="utf-8"))
    for f in _funcs(tree):
        for n in ast.walk(f):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "_gap" for t in n.targets):
                if isinstance(n.value, ast.Constant) and n.value.value is True:
                    assert f.name == "enter_gap", f"{f.name}: _gap を True にするのは enter_gap だけ"
    for name in ("session.py", "server.py", "probe.py", "protocol.py"):
        names = {x.lower() for x in _names(ast.parse((SRC / name).read_text(encoding="utf-8"))) if x.isidentifier()}
        hit = {x for x in names if any(c in x for c in ("elapsed", "silence_from", "gap_from", "idle_ticks", "quiet_ticks", "nudge"))}
        assert not hit, f"{name}: {hit}"
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "enter_gap"], "session 自身は enter_gap を呼ばない（呼び手の仕事）"


def test_session_initiates_from_listening_only_through_the_heads_scores():
    """INITIATE を返す経路は、gap ヘッドの判断（pick_decision の結果）とその連続回数だけ。ACT_INITIATE が数値や時計と比較・代入されない。"""
    tree = ast.parse((SRC / "session.py").read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            parts = [n.left, *n.comparators]
            if any(isinstance(p, ast.Name) and p.id == "ACT_INITIATE" for p in parts):
                assert not any(isinstance(p, ast.Constant) and isinstance(p.value, (int, float)) for p in parts), n.lineno


# ---------------------------------------------------------------- rail_run の動き（脚本のヘッドで、経過では入らないこと）
def _rr():
    sys.path.insert(0, str(ROOT / "scripts"))
    import rail_run

    return rail_run


def _pcm(n):
    return np.concatenate([np.full(TICK_SAMPLES, (k + 1) / 200.0, dtype=np.float32) for k in range(n)])


def test_runner_user_last_scene_speaks_up_only_when_the_head_says_initiate_without_entering_the_gap():
    rr = _rr()
    i = ids()
    for fire in (6, 11):
        _, sess = make(Heads(LISTEN_2, {fire: i.INITIATE}), reply="ねえ、さっきの続きなんだけど。")
        ticks, outs = [], []
        rr.stream(rr.Driver(sess, False), _pcm(16), None, True, 4.2, ticks, outs)
        assert [(o["kind"], o["t_ms"]) for o in outs] == [("initiative", (fire + 1) * 240.0)], outs
        assert outs[0]["text"] and CountingSession.entered == 0


def test_runner_enters_the_gap_when_playback_ends_and_not_before():
    rr = _rr()
    i = ids()
    heads = Heads({0: ACT_SPEAK}, {}, {})
    _, sess = make(heads, reply="はい。")  # 3 文字 → 見積もりの再生は 1 tick ぶん
    ticks, outs = [], []
    rr.stream(rr.Driver(sess, False), _pcm(14), None, True, 4.2, ticks, outs)
    assert [o["kind"] for o in outs] == ["reply"] and CountingSession.entered == 1
    first_gap_read = min(k for k, s in heads.calls if s == GAP)
    assert first_gap_read * 240.0 >= outs[0]["t_ms"] + outs[0]["audio_ms"] - 240.0, "再生が終わる前に gap を読んだ"


# ---------------------------------------------------------------- 学習: 聞き取り状態の行すべてに gap のラベル
def test_gap_labels_for_row_gives_every_listening_row_all_wait_and_gap_rows_their_labels():
    import manifest_all as MA

    f = need(MA, "gap_labels_for_row")
    talk = {"head": "listening", "n_ticks": 40, "lead_ms": 240.0, "end_ms": 7500.0, "reply": True, "bc_ms": [3000.0]}
    wait = {"head": "listening", "n_ticks": 12, "lead_ms": 240.0, "end_ms": 1500.0, "reply": False, "bc_ms": []}
    assert f(talk) == [0] * 40 and f(wait) == [0] * 12  # 返事すべき tick も、相槌の tick も gap では WAIT
    gap = {"head": "gap", "n_ticks": 30, "silence_from_ms": 2400.0, "expect": "speak", "natural_after_s": 3.5, "gap_kind": "initiative"}
    assert f(gap) == MA.gap_labels(30, 2400.0, "speak", 3.5, "initiative") and 1 in f(gap)
    assert f({**gap, "expect": "stay", "natural_after_s": None}) == [0] * 30
    with pytest.raises(ValueError):  # 再生中の行は gap ヘッドの学習に使わない
        f({"head": "playing", "n_ticks": 10, "lead_ms": 1200.0, "label_kind": "yield"})


def test_fit_all_trains_the_gap_head_on_listening_and_gap_rows():
    p = HEAD / "fit_all.py"
    assert p.is_file(), "train/head/fit_all.py がない"
    assert "gap_labels_for_row" in p.read_text(encoding="utf-8"), "fit_all が gap ヘッドを聞き取りの行でも学習する（gap_labels_for_row）形になっていない"
