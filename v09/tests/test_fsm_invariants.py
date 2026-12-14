"""Bounded model check of the real `DuplexSession` FSM, plus strict defect reproductions.

Tests marked `xfail(strict=True)` reproduce open defects in `src/tofu_duplex`. They state the
invariant unrelaxed: once a defect is fixed the test XPASSes, fails the run, and the marker goes.
"""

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
    assert {a for _, a in edges} == {"L", "I", "S", "Y", "reply", "asr", "stop", "stop_trunc", "stop_yield", "stop_yield_trunc"}


@pytest.mark.parametrize("onset,speak,yield_", CONFIRM_GRID)
def test_every_listening_sequence_obeys_trace_properties(onset: int, speak: int, yield_: int) -> None:
    """All 3^6 tick sequences, judged only from the decision history (no reference model)."""
    params = Params(onset=onset, speak=speak, yield_=yield_, fallback=3)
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
            assert res.fallback_speak is (latched and history[-3:] == [ACT_IDLE] * 3), seq
            fired = res.decision == ACT_SPEAK
            assert fired is (res.fallback_speak or history[-speak:] == [ACT_SPEAK] * speak), seq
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
@pytest.mark.parametrize("fallback", (1, 3, 10))
def test_p0_4_latched_speech_is_never_dropped_and_always_falls_back(onset: int, fallback: int) -> None:
    h = Harness(Params(onset=onset, fallback=fallback, max_span=500))
    for _ in range(onset):
        h.apply("L")
    heard = list(h.span)
    # Interrupted idle runs restart the count; nothing heard so far may disappear.
    for _ in range(3):
        for _ in range(fallback - 1):
            h.apply("I")
        h.apply("L")
    for _ in range(fallback):
        h.apply("I")
    assert h.ref.mode == "spoken"
    assert h.span[: len(heard)] == heard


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
# Open defects in src/tofu_duplex (reproductions; invariants deliberately unrelaxed)
# ---------------------------------------------------------------------------


def _turn(h: Harness, ticks: int) -> list[bytes]:
    for _ in range(ticks - 1):
        h.apply("L")
    h.apply("S")
    heard = list(h.span)
    h.apply("reply")
    return heard


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-S1: history trim reuses the dropped turn's audio KV")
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


@pytest.mark.xfail(strict=True, raises=(AssertionError, RuntimeError), reason="BUG-S2: enter_playing with an open span raises")
def test_enter_playing_while_the_listening_span_is_open() -> None:
    h = Harness(Params(max_span=500))
    h.apply("L")
    h.session.enter_playing(user_turn_text=None, user_audio_n_tokens=len(h.span), ai_text="うん")
    assert h.engine.in_audio_span and h.engine.violations == []


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-S3: audio history without cached frames becomes literal PAD text")
def test_audio_history_is_never_decoded_as_literal_pad_text() -> None:
    engine = StrictKVEngine()
    history = [HistoryTurn(user_text=None, user_audio_n_tokens=6, user_audio_path="a.wav", ai_text="はい")]
    DuplexSession(engine, history=history).start()
    assert engine.literal_pad_decodes == 0


@pytest.mark.xfail(strict=True, raises=RuntimeError, reason="BUG-S4: a text turn (/v1/judge) closes the live audio span for good")
def test_text_turn_does_not_break_the_live_audio_stream() -> None:
    h = Harness(Params(max_span=500))
    h.apply("L")
    h.session.generate_text_turn("コメント")
    h.engine.decisions.append(ACT_LISTEN)
    assert h.session.step_audio(pcm_tick(2, 2)) is not None


@pytest.mark.parametrize("extra_by_yield", (True, False))
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-S5: playback.stopped while LISTENING erases heard speech")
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
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-S6: in-generation probe ignores yield_confirm_ticks")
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


@pytest.mark.parametrize("blip", (ACT_LISTEN, ACT_YIELD))
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-S7: one blip during playback latches speech and forces SPEAK")
def test_single_playback_blip_never_forces_a_reply(blip: int) -> None:
    h = Harness(Params(onset=2, yield_=2, fallback=3, max_span=500))
    _turn(h, 2)
    h.apply("L" if blip == ACT_LISTEN else "Y")
    for _ in range(3):
        h.apply("I")
    h.session.transition_playing_to_listening(spoken_prefix="おは", triggered_by_yield=False)
    fired = []
    for i in range(3):
        h.engine.decisions.append(ACT_IDLE)
        res = h.session.step_audio(pcm_tick(50 + i, 2))
        fired.append(res.fallback_speak)
        if res.fallback_speak:
            break
    assert not any(fired)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-S8 (benign today): probe leaves audio_span_tokens at 0")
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


def _server(engine: StrictKVEngine, asr_fn=None):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from tofu_duplex.server import create_app

    app = create_app(engine, asr_fn=asr_fn, session_cfg=SessionConfig(temperature=0.0))
    return app, TestClient(app)


def _receive_until(ws, kind: str) -> dict:
    for _ in range(50):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"never received {kind}")


@pytest.mark.xfail(strict=True, raises=RuntimeError, reason="BUG-V1: PCM after a YIELD kills the websocket")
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-V2: async ASR results land on the wrong turn")
def test_server_async_asr_updates_the_turn_it_transcribed() -> None:
    release = threading.Event()
    transcripts = iter(["ひとつめ", "ふたつめ"])

    def asr(_pcm: np.ndarray) -> str:
        assert release.wait(timeout=10.0)
        return next(transcripts)

    engine = StrictKVEngine()
    app, client = _server(engine, asr_fn=asr)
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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="BUG-V3: in_gen_pcm_queue is never filled, so P0-3 is dead")
def test_server_feeds_incoming_audio_to_the_in_generation_probe() -> None:
    tree = ast.parse((V09_ROOT / "src" / "tofu_duplex" / "server.py").read_text(encoding="utf-8"))
    fills = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("append", "extend")
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "in_gen_pcm_queue"
    ]
    assert fills, "no code path hands websocket PCM to the P0-3 probe"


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
# AST firewall: eval and tests must not steer the session through private state
# ---------------------------------------------------------------------------

_FSM_STATE = frozenset(
    {"playing", "speech_seen_in_span", "speech_seen_in_playing_span", "post_speech_idle_ticks", "playing_speech_onset_idx"}
)
_FORBIDDEN_PACKAGES = frozenset({"tofu_llm", "v08", "v08_1"})


def _private_session_names() -> frozenset[str]:
    """Every `_name` that `DuplexSession` defines, taken from its source so new ones are covered."""
    tree = ast.parse((V09_ROOT / "src" / "tofu_duplex" / "session.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DuplexSession")
    names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    names |= {
        n.attr
        for n in ast.walk(cls)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
    }
    return frozenset(n for n in names if n.startswith("_") and not n.startswith("__"))


def _session_bypasses(source: str) -> list[str]:
    private = _private_session_names()
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute):
            own = isinstance(node.value, ast.Name) and node.value.id == "self"
            if node.attr == "__dict__":
                found.append(f"{line}: __dict__ access")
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
            elif name == "vars" and node.args:
                found.append(f"{line}: vars() access")
            elif name in ("import_module", "__import__") and node.args:
                module = node.args[0]
                if not isinstance(module, ast.Constant) or str(module.value).split(".")[0] in _FORBIDDEN_PACKAGES:
                    found.append(f"{line}: dynamic import")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            found += [f"{line}: imports {m}" for m in modules if m.split(".")[0] in _FORBIDDEN_PACKAGES]
    return found


def test_no_private_session_bypass_in_eval_and_tests() -> None:
    path = V09_ROOT / "scripts" / "eval_gates.py"
    assert _session_bypasses(path.read_text(encoding="utf-8")) == []
    private = _private_session_names()
    assert {"_turn_start", "_open_span", "_open_new_turn", "_kv_tokens", "_audio_pos", "_sync_prefix"} <= private
    # Tests may observe the KV mirror, but may not write private members or call private methods.
    for test_file in sorted((V09_ROOT / "tests").glob("*.py")):
        for node in ast.walk(ast.parse(test_file.read_text(encoding="utf-8"))):
            target = node.func if isinstance(node, ast.Call) else node
            if not isinstance(target, ast.Attribute) or target.attr not in private:
                continue
            if isinstance(target.value, ast.Name) and target.value.id == "self":
                continue
            assert not isinstance(node, ast.Call) and isinstance(target.ctx, ast.Load), (
                f"{test_file.name}:{target.lineno} steers the session through .{target.attr}"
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
    ],
)
def test_firewall_detects_each_bypass_form(snippet: str) -> None:
    assert _session_bypasses(snippet)
