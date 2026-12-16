"""Bounded model check of the real `DuplexSession` FSM, plus regressions for audited defects."""

from __future__ import annotations

import ast
from collections import deque
from itertools import product
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import AUDIO, Harness, Params, StrictKVEngine, pcm_tick  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    TURN_END,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

CONFIRM_GRID = list(product((1, 2, 3), repeat=3))


def _replay(params: Params, path: tuple[str, ...]) -> Harness:
    h = Harness(params)
    for action in path:
        h.apply(action, check=False)
    return h


@pytest.mark.parametrize("onset,speak,yield_", CONFIRM_GRID)
def test_model_check_all_reachable_states(onset: int, speak: int, yield_: int) -> None:
    """Breadth-first over every reachable FSM state, including reply, playback and ASR edges."""
    params = Params(onset=onset, speak=speak, yield_=yield_, frames_per_tick=2, max_span=3)
    start = Harness(params)
    start.check()
    seen = {start.ref}
    queue: deque[tuple[str, ...]] = deque([()])
    edges: set[tuple[str, str]] = set()
    while queue:
        path = queue.popleft()
        for action in _replay(params, path).actions():
            h = _replay(params, path)
            edges.add((h.ref.mode, action))
            h.apply(action)
            if h.ref not in seen:
                seen.add(h.ref)
                queue.append(path + (action,))
    assert {m for m, _ in edges} == {"listen", "spoken", "play", "yielded"}
    assert {a for _, a in edges} == {
        "L", "I", "S", "Y", "reply", "asr", "text",
        "stop", "stop_trunc", "stop_yield", "stop_yield_trunc", "dup_stop", "dup_stop_yield",
    }  # fmt: skip
    assert {("yielded", a) for a in ("L", "I", "Y", "text")} <= edges


@pytest.mark.parametrize("onset,speak,yield_", CONFIRM_GRID)
def test_every_listening_sequence_obeys_trace_properties(onset: int, speak: int, yield_: int) -> None:
    """All 3^6 tick sequences, judged only from the decision history (no reference model)."""
    params = Params(onset=onset, speak=speak, yield_=yield_)
    for seq in product((ACT_LISTEN, ACT_IDLE, ACT_SPEAK), repeat=6):
        engine = StrictKVEngine()
        session = DuplexSession(engine, cfg=params.session_config())
        session.start()
        history: list[int] = []
        latched = False
        for act in seq:
            history.append(act)
            latched = latched or history[-onset:] == [ACT_LISTEN] * onset
            engine.decisions.append(act)
            res = session.step_audio(pcm_tick(len(history)))
            assert res is not None
            assert res.dropped_idle is (act == ACT_IDLE and not latched), seq
            fired = res.decision == ACT_SPEAK
            assert fired is (history[-speak:] == [ACT_SPEAK] * speak), seq  # no timer ever answers
            if fired:
                break
        assert engine.violations == []


@pytest.mark.parametrize("yield_", (1, 2, 3))
def test_every_playing_sequence_yields_only_after_consecutive_ticks(yield_: int) -> None:
    for seq in product((ACT_LISTEN, ACT_IDLE, ACT_YIELD), repeat=6):
        engine = StrictKVEngine()
        session = DuplexSession(engine, cfg=Params(yield_=yield_).session_config())
        session.start()
        session.enter_playing(user_turn_text="や", user_audio_n_tokens=None, ai_text="よ")
        history: list[int] = []
        for act in seq:
            history.append(act)
            engine.decisions.append(act)
            res = session.step_audio(pcm_tick(len(history)))
            assert res is not None
            assert (res.decision == ACT_YIELD) is (history[-yield_:] == [ACT_YIELD] * yield_), seq
            if res.decision == ACT_YIELD:
                break
        assert engine.violations == []


@pytest.mark.parametrize("onset", (1, 2, 3))
@pytest.mark.parametrize("idles", (1, 3, 10, 60))
def test_p0_4_latched_speech_is_never_dropped_and_no_idle_run_answers(onset: int, idles: int) -> None:
    """However long the model says IDLE after speech, the session keeps listening and answers only on SPEAK."""
    h = Harness(Params(onset=onset, max_span=500))
    for _ in range(onset):
        h.apply("L")
    heard = list(h.span)
    for _ in range(3):
        for _ in range(idles):
            h.apply("I")
            assert h.session.engine.in_audio_span and not h.session.playing
        h.apply("L")
    assert h.ref.mode == "listen" and h.session.speech_seen_in_span is True
    assert h.span[: len(heard)] == heard
    h.apply("S")
    assert h.ref.mode == "spoken"


@pytest.mark.parametrize("onset", (2, 3))
def test_noise_blips_never_latch_in_listening(onset: int) -> None:
    h = Harness(Params(onset=onset, max_span=500))
    for _ in range(12):
        for _ in range(onset - 1):
            h.apply("L")
        h.apply("I")
        assert h.ref.latched is False
        assert len(h.span) <= h.p.lookback


@pytest.mark.parametrize("seed", range(8))
def test_long_deterministic_walk_accumulating_history(seed: int) -> None:
    """Many turns in one KV: audio of every earlier turn must survive every resync."""
    rng = np.random.default_rng(seed)
    h = Harness(Params(onset=1 + seed % 3, speak=1 + seed % 2, yield_=1 + seed % 3, max_span=4))
    taken: set[str] = set()
    for _ in range(250):
        choices = h.actions()
        action = choices[int(rng.integers(len(choices)))]
        taken.add(action)
        h.apply(action)
    assert len(h.turns) >= 5
    assert {"reply", "stop", "stop_trunc", "asr"} <= taken


@pytest.mark.parametrize("verdict", (ACT_LISTEN, ACT_IDLE))
def test_in_generation_probe_restores_kv_exactly(verdict: int) -> None:
    """P0-3: a speculative probe that lets generation continue leaves no trace in the KV."""
    h = Harness(Params(max_span=500))
    h.apply("S")
    engine = h.engine
    reply = [engine.tokenize(c)[0] for c in "こんにちは。元気ですか。"]
    engine.generation.extend(reply + [TURN_END])
    snapshots: list[tuple[list, int, bool, list[int]]] = []

    def pop() -> np.ndarray | None:
        if snapshots:
            return None
        snapshots.append((list(engine.slots), engine.cur_pos, engine.in_audio_span, h.session.trace_tokens()))
        engine.decisions.append(verdict)
        return pcm_tick(99, 6)

    original = engine.decode_tokens

    def recording(tokens, compute_last_logits: bool = False) -> int:
        # The first text decode after the probe is the next generated token.
        if snapshots and len(snapshots) == 1 and not engine.decisions and len(tokens) == 1:
            snapshots.append((list(engine.slots), engine.cur_pos, engine.in_audio_span, h.session.trace_tokens()))
        return original(tokens, compute_last_logits=compute_last_logits)

    engine.decode_tokens = recording  # type: ignore[method-assign]
    result = h.session.generate_reply(pop_incoming_pcm=pop)
    assert result.interrupted is False and result.text == "こんにちは。元気ですか。"
    assert len(snapshots) == 2
    assert snapshots[0] == snapshots[1]
    assert engine.violations == [] and engine.literal_pad_decodes == 0


# ---------------------------------------------------------------------------
# Regressions for audited defects (BUG-S1..S8, BUG-V1..V3)
# ---------------------------------------------------------------------------


def _turn(h: Harness, ticks: int) -> list[bytes]:
    for _ in range(ticks - 1):
        h.apply("L")
    h.apply("S")
    heard = list(h.span)
    h.apply("reply")
    return heard


def test_history_trim_never_reuses_another_turns_audio() -> None:
    h = Harness(Params(max_span=500))
    first = _turn(h, 2)
    h.apply("stop")
    _turn(h, 2)
    h.apply("stop")
    last = _turn(h, 2)
    h.apply("stop")
    # Force a trim down to the newest audio turn plus the one being committed.
    h.session.cfg.ctx_soft_limit = 0
    h.session.enter_playing(user_turn_text="ね", user_audio_n_tokens=None, ai_text="ね")
    history_audio = [b for b in h.engine.audio_blocks() if b]
    assert history_audio == [last], f"trimmed first turn's audio survived: {first in history_audio}"


def test_enter_playing_while_the_listening_span_is_open() -> None:
    h = Harness(Params(max_span=500))
    h.apply("L")
    heard = list(h.span)
    h.session.enter_playing(user_turn_text=None, user_audio_n_tokens=len(h.span), ai_text="うん")
    assert h.engine.in_audio_span and h.engine.violations == []
    assert h.engine.audio_blocks()[-2:] == [heard, []] and h.engine.literal_pad_decodes == 0


def test_audio_history_is_never_decoded_as_literal_pad_text() -> None:
    engine = StrictKVEngine()
    history = [HistoryTurn(user_text=None, user_audio_n_tokens=6, user_audio_path="a.wav", ai_text="はい")]
    DuplexSession(engine, history=history).start()
    assert engine.literal_pad_decodes == 0


def test_text_turn_does_not_break_the_live_audio_stream() -> None:
    h = Harness(Params(max_span=500))
    h.apply("L")
    before = list(h.engine.slots)
    h.session.generate_text_turn("コメント")
    assert h.engine.slots == before
    h.engine.decisions.append(ACT_LISTEN)
    assert h.session.step_audio(pcm_tick(2, 2)) is not None


@pytest.mark.parametrize("extra_by_yield", (True, False))
def test_extra_playback_stopped_keeps_the_users_speech(extra_by_yield: bool) -> None:
    """The server transitions itself on an in-generation yield; the client then sends its own stop."""
    h = Harness(Params(max_span=500))
    _turn(h, 2)
    h.apply("Y")
    h.apply("stop_yield")
    carried = list(h.span)
    assert carried
    h.session.transition_playing_to_listening(spoken_prefix="お", triggered_by_yield=extra_by_yield)
    assert h.engine.audio_blocks()[-1] == carried


@pytest.mark.parametrize("confirm", (2, 3))
def test_single_in_generation_yield_blip_does_not_interrupt(confirm: int) -> None:
    h = Harness(Params(yield_=confirm, max_span=500))
    h.apply("S")
    h.engine.generation.extend([h.engine.tokenize(c)[0] for c in "こんにちは。元気ですか。"] + [TURN_END])
    pending = [pcm_tick(99, 6)]

    def pop() -> np.ndarray | None:
        if not pending:
            return None
        h.engine.decisions.append(ACT_YIELD)
        return pending.pop()

    assert h.session.generate_reply(pop_incoming_pcm=pop).interrupted is False


@pytest.mark.parametrize("idles", (0, 1, 2, 3, 4))
@pytest.mark.parametrize("blip", ("L", "Y"))
def test_single_playback_blip_never_forces_a_reply(blip: str, idles: int) -> None:
    """With a 2-tick onset, one tick is noise whether 0 or many silent ticks follow before the stop."""
    h = Harness(Params(onset=2, yield_=2, max_span=500))
    _turn(h, 2)
    h.apply(blip)
    for _ in range(idles):
        h.apply("I")
    h.session.transition_playing_to_listening(spoken_prefix="おは", triggered_by_yield=False)
    for i in range(4):
        h.engine.decisions.append(ACT_IDLE)
        res = h.session.step_audio(pcm_tick(50 + i, 2))
        assert res.decision != ACT_SPEAK, f"blip + {idles} idle ticks forced a reply"


def test_speech_straddling_the_end_of_playback_is_confirmed_by_the_next_tick() -> None:
    h = Harness(Params(onset=2, max_span=500))
    _turn(h, 2)
    h.apply("L")
    h.apply("stop")
    h.apply("L")
    assert h.ref.latched is True
    for _ in range(12):
        h.apply("I")
    assert h.ref.mode == "listen" and h.session.speech_seen_in_span, "speech split across the boundary was dropped"


def test_in_generation_probe_restores_audio_span_tokens() -> None:
    h = Harness(Params(max_span=500))
    h.apply("S")
    before = h.engine.audio_span_tokens
    h.engine.generation.extend([h.engine.tokenize(c)[0] for c in "こんにちは。元気ですか。"] + [TURN_END])
    pending = [pcm_tick(99, 6)]

    def pop() -> np.ndarray | None:
        if not pending:
            return None
        h.engine.decisions.append(ACT_IDLE)
        return pending.pop()

    h.session.generate_reply(pop_incoming_pcm=pop)
    assert h.engine.audio_span_tokens == before


# ---------------------------------------------------------------------------
# Server call sequences (skipped where fastapi is not installed)
# ---------------------------------------------------------------------------


def _step_bytes(counter: int) -> bytes:
    return (pcm_tick(counter, 6) * 32767.0).astype("<i2").tobytes()


def _server(engine: StrictKVEngine, asr_fn=None, replace_history_with_asr: bool = False):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from tofu_duplex.server import create_app

    app = create_app(
        engine,
        asr_fn=asr_fn,
        session_cfg=SessionConfig(temperature=0.0),
        replace_history_with_asr=replace_history_with_asr,
    )
    return app, TestClient(app)


def _receive_until(ws, kind: str) -> dict:
    for _ in range(50):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"never received {kind}")


def test_server_accepts_audio_between_yield_and_playback_stopped() -> None:
    engine = StrictKVEngine()
    _app, client = _server(engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.decisions.extend([ACT_SPEAK, ACT_YIELD, ACT_LISTEN])
        ws.send_bytes(_step_bytes(1))
        _receive_until(ws, "reply.done")
        ws.send_bytes(_step_bytes(2))
        _receive_until(ws, "yield")
        ws.send_bytes(_step_bytes(3))
        _receive_until(ws, "decision")


def test_server_async_asr_updates_the_turn_it_transcribed() -> None:
    release = threading.Event()
    transcripts = iter(["ひとつめ", "ふたつめ"])

    def asr(_pcm: np.ndarray) -> str:
        assert release.wait(timeout=10.0)
        return next(transcripts)

    engine = StrictKVEngine()
    app, client = _server(engine, asr_fn=asr, replace_history_with_asr=True)
    with client, client.websocket_connect("/v1/duplex") as ws:
        for i in range(2):
            engine.decisions.append(ACT_SPEAK)
            ws.send_bytes(_step_bytes(i))
            _receive_until(ws, "reply.done")
            ws.send_json({"type": "playback.stopped", "spokenPrefix": ""})
            _receive_until(ws, "listening.resumed")
        release.set()
        _receive_until(ws, "transcript.ready")
        _receive_until(ws, "transcript.ready")
        assert [t.user_text for t in app.state.runtime.session.history] == ["ひとつめ", "ふたつめ"]


def test_strict_fake_detects_literal_pad_and_foreign_audio() -> None:
    """The oracle itself must be able to fail: inject both corruptions by hand."""
    h = Harness(Params(max_span=500))
    h.apply("L")
    h.engine.slots.append((AUDIO, b"foreign!"))
    h.engine.cur_pos += 1
    with pytest.raises(AssertionError):
        h.check()
    engine = StrictKVEngine()
    engine.decode_tokens([258881])
    assert engine.literal_pad_decodes == 1
    assert AUDIO_FRAME_SAMPLES == 640


# ---------------------------------------------------------------------------
# AST firewall: nothing outside `session.py` may steer the session through its private or FSM state
# ---------------------------------------------------------------------------
#
# Scope (AGENTS.md "AST 防火壁の全層適用"): eval scripts, tests and every module of `src/tofu_duplex/` except the
# one that defines `DuplexSession`. Reading a latch (`session.playing`) is allowed; writing it, or touching a
# private member in any way, is not. State changes go through the public methods of the session.

SRC_PACKAGE = V09_ROOT / "src" / "tofu_duplex"
SESSION_SOURCE = SRC_PACKAGE / "session.py"
# Public attributes the server legitimately sets: the prompt and the history it is handed by the client.
_PUBLIC_SETTERS = frozenset({"system_text", "history"})
_FORBIDDEN_PACKAGES = frozenset({"tofu_llm", "v08", "v08_1"})
_ATTR_ACCESS_HELPERS = frozenset({"attrgetter", "methodcaller"})
_DYNAMIC_CODE = frozenset({"exec", "eval", "compile"})
_DUNDER_BACKDOORS = frozenset({"__dict__", "__setattr__", "__delattr__", "__getattribute__"})


def _session_class() -> ast.ClassDef:
    tree = ast.parse(SESSION_SOURCE.read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DuplexSession")


def _private_session_names() -> frozenset[str]:
    """Every `_name` that `DuplexSession` defines, taken from its source so new ones are covered."""
    cls = _session_class()
    names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    names |= {
        n.attr
        for n in ast.walk(cls)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
    }
    return frozenset(n for n in names if n.startswith("_") and not n.startswith("__"))


def _fsm_state_names() -> frozenset[str]:
    """Every public attribute `DuplexSession` assigns on itself (latches, counters, config), bar the setters."""
    names = {
        n.attr
        for n in ast.walk(_session_class())
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
        and not isinstance(n.ctx, ast.Load)
    }
    return frozenset(n for n in names if not n.startswith("_")) - _PUBLIC_SETTERS


_FSM_STATE = _fsm_state_names()


def _session_bypasses(source: str) -> list[str]:
    private = _private_session_names()
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute):
            own = isinstance(node.value, ast.Name) and node.value.id == "self"
            if node.attr in _DUNDER_BACKDOORS:
                found.append(f"{line}: {node.attr} access")
            elif not own and node.attr in private:
                found.append(f"{line}: private member .{node.attr}")
            elif not own and node.attr in _FSM_STATE and not isinstance(node.ctx, ast.Load):
                found.append(f"{line}: writes FSM state .{node.attr}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in ("getattr", "setattr", "delattr", "hasattr") and len(node.args) >= 2:
                target = node.args[1]
                if not isinstance(target, ast.Constant):
                    found.append(f"{line}: {name} with a computed name")
                elif target.value in private or (name in ("setattr", "delattr") and target.value in _FSM_STATE):
                    found.append(f"{line}: {name}({target.value!r})")
            elif name in _ATTR_ACCESS_HELPERS:
                names = [a.value for a in node.args if isinstance(a, ast.Constant)]
                if len(names) != len(node.args) or any(str(n).split(".")[0] in private for n in names):
                    found.append(f"{line}: {name} reaches a private member or computes the name")
            elif name == "vars" and node.args:
                found.append(f"{line}: vars() access")
            elif isinstance(func, ast.Name) and name in _DYNAMIC_CODE:
                found.append(f"{line}: {name}() builds code at run time")
            elif name in ("import_module", "__import__") and node.args:
                module = node.args[0]
                if not isinstance(module, ast.Constant) or str(module.value).split(".")[0] in _FORBIDDEN_PACKAGES:
                    found.append(f"{line}: dynamic import")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            found += [f"{line}: imports {m}" for m in modules if m.split(".")[0] in _FORBIDDEN_PACKAGES]
    return found


def _runtime_modules() -> list[Path]:
    """Every module of the package except the session itself."""
    return sorted(p for p in SRC_PACKAGE.rglob("*.py") if p != SESSION_SOURCE and "__pycache__" not in p.parts)


def test_firewall_scope_covers_the_server_and_every_non_session_module() -> None:
    names = {p.name for p in _runtime_modules()}
    assert {"server.py", "llama_engine.py", "protocol.py", "probe.py", "audio_dsp.py"} <= names
    assert "session.py" not in names
    # Latches and counters must be in the written-state set, so renaming one cannot quietly drop it.
    assert {
        "playing", "speech_seen_in_span", "speech_seen_in_playing_span",
        "playing_speech_onset_idx", "committed_turn_id", "quarantined_turns",
    } <= _FSM_STATE  # fmt: skip
    assert not _FSM_STATE & _PUBLIC_SETTERS


def test_no_private_session_bypass_in_src_outside_the_session() -> None:
    """`server.py` and the rest of the runtime may read the latches but never write them or reach privates."""
    for module in _runtime_modules():
        assert _session_bypasses(module.read_text(encoding="utf-8")) == [], module.name


def test_no_private_session_bypass_in_eval_and_tests() -> None:
    scripts = sorted((V09_ROOT / "scripts").glob("*.py"))
    assert {p.name for p in scripts} >= {"eval_gates.py", "build_eval_review_pack.py"}
    for script in scripts:
        assert _session_bypasses(script.read_text(encoding="utf-8")) == [], script.name
    private = _private_session_names()
    assert {"_turn_start", "_open_span", "_open_new_turn", "_kv_tokens", "_audio_pos", "_sync_prefix"} <= private
    # Tests may observe the KV mirror, but may not write private members or FSM state, or call private methods.
    for test_file in sorted((V09_ROOT / "tests").glob("*.py")):
        for node in ast.walk(ast.parse(test_file.read_text(encoding="utf-8"))):
            target = node.func if isinstance(node, ast.Call) else node
            if not isinstance(target, ast.Attribute):
                continue
            if isinstance(target.value, ast.Name) and target.value.id == "self":
                continue
            if target.attr in private:
                assert not isinstance(node, ast.Call) and isinstance(target.ctx, ast.Load), (
                    f"{test_file.name}:{target.lineno} steers the session through .{target.attr}"
                )
            elif target.attr in _FSM_STATE:
                assert isinstance(target.ctx, ast.Load), (
                    f"{test_file.name}:{target.lineno} writes the FSM state .{target.attr}"
                )


@pytest.mark.parametrize(
    "snippet",
    [
        "sess._turn_start = engine.checkpoint()",
        "sess._open_span(evt_id)",
        "sess.playing = True",
        "n = len(sess._kv_tokens)",
        "setattr(sess, '_audio_pos', 0)",
        "getattr(sess, '_open' + '_span')(evt_id)",
        "sess.__dict__['_turn_start'] = 0",
        "import tofu_llm.core",
        "from v08_1.scripts import x",
        "importlib.import_module('v08.thing')",
        # The forms a server step handler could use to rewrite what the session latched.
        "session.speech_seen_in_span = False",
        "session.speech_seen_in_playing_span = False",
        "session.quarantined_turns += 1",
        "session.playing_speech_onset_idx: int = 0",
        "session.quarantined_turns = 0",
        "session.committed_turn_id = None",
        "session._drop_idle_span(evt_id)",
        "a, session.playing = 1, True",
        "for session.playing in (True,): pass",
        "del session.speech_seen_in_span",
        "setattr(session, 'speech_seen_in_span', False)",
        "delattr(session, 'playing')",
        "object.__setattr__(session, 'playing', True)",
        "session.__setattr__('playing', True)",
        "operator.attrgetter('_turn_start')(session)",
        "operator.methodcaller('_drop_idle_span', evt)(session)",
        "eval('session._turn_start')",
        "exec('session.playing = True')",
        (
            "def _step_once():\n"
            "    res = session.step_audio(chunk, force_decision=force)\n"
            "    if force == ACT_IDLE and not session.playing:\n"
            "        session.speech_seen_in_span = False\n"
            "    return res\n"
        ),
        (
            "async def handler():\n"
            "    res = session.step_audio(chunk)\n"
            "    if muted:\n"
            "        session._drop_idle_span(evt_id)\n"
            "        res = replace(res, decision=ACT_IDLE)\n"
        ),
    ],
)
def test_firewall_detects_each_bypass_form(snippet: str) -> None:
    assert _session_bypasses(snippet), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "ready = session.playing or session.speech_seen_in_span",
        "n = (session.committed_turn_id or 0) + (session.playing_speech_onset_idx or 0)",
        "if session.playing or session.speech_seen_in_span:\n    return False",
        "x = session.quarantined_turns if session is not None else 0",
        "return runtime.session.committed_turn_id",
        "session.system_text = text\nsession.history = turns",
        "res = session.step_audio(chunk, veto_listen_if_unheard=guard.silent_before_speech)",
        "session.transition_playing_to_listening(spoken_prefix='', triggered_by_yield=False)",
        "class Guard:\n    def reset(self):\n        self._levels = []\n        self.heard = False",
    ],
)
def test_firewall_allows_reads_and_public_methods(snippet: str) -> None:
    """Negative control of the negative controls: the firewall must not forbid what the server needs."""
    assert _session_bypasses(snippet) == [], snippet


def test_firewall_reports_the_line_of_a_server_style_bypass() -> None:
    source = (
        "def _step_once():\n"
        "    res = session.step_audio(chunk)\n"
        "    if muted:\n"
        "        session.speech_seen_in_span = False\n"
        "        session._drop_idle_span(evt_id)\n"
    )
    assert _session_bypasses(source) == [
        "4: writes FSM state .speech_seen_in_span",
        "5: private member ._drop_idle_span",
    ]


def test_real_server_reads_the_latches_the_firewall_guards() -> None:
    """The server does read them (`session.playing`, `speech_seen_in_span`), so the scan is not vacuous."""
    tree = ast.parse((SRC_PACKAGE / "server.py").read_text(encoding="utf-8"))
    read = {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)
    } & _FSM_STATE
    assert {"playing", "speech_seen_in_span"} <= read


@pytest.mark.parametrize("injected", ("session.speech_seen_in_span = False", "session._drop_idle_span(evt_id)"))
def test_firewall_catches_a_bypass_injected_into_the_real_server_source(injected: str) -> None:
    """Mutation check on the real file: the scan must fail on `server.py` itself once a bypass is added."""
    source = (SRC_PACKAGE / "server.py").read_text(encoding="utf-8")
    assert _session_bypasses(source) == []
    assert _session_bypasses(source + "\n" + injected + "\n") != []
