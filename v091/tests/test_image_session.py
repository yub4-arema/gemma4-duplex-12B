"""Still images (slides) in the session and the server, checked without a model.

A fake vision engine records every image row it is given, so the tests judge the KV from what the engine
holds, not from what the session says about itself. Three kinds of check:

* Twin worlds: every operation sequence runs once with the image operations and once without them. The
  FSM (decisions, latches, audio heard, history text) must not see a difference.
* Invariants of the KV after each operation (mirror, rebuild-equivalence, cap, order, clear).
* Server behaviour around bad input, failed encodes/pushes and replaced connections.
"""

from __future__ import annotations

import base64
import itertools
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent / "src", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import TOKEN  # noqa: E402
from option_c_fakes import DIM, OptionCEngine, level_pcm, readout_bundle  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_PAD_ID,
    BOA_ID,
    EOA_ID,
    EOI_ID,
    IMAGE_BOI_ID,
    IMAGE_PAD_ID,
    TURN_START,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402
from tofu_duplex.vision import EncodedImage, image_digest  # noqa: E402

IMG = "img"
SYSTEM = "固定"



# --------------------------------------------------------------------------- fake vision engine
class VisionEngine(OptionCEngine):
    """Option C fake that also takes still images; it refuses a rollback into image rows as llama.cpp does."""

    supports_vision = True

    def __init__(self) -> None:
        super().__init__()
        self.spans: list[tuple[int, int]] = []
        self.fail_encode = 0  # raise on the next N encodes
        self.fail_push = 0  # raise after the framing token of the next N pushes
        self.encodes = 0

    def reset(self) -> None:
        super().reset()
        self.spans = []

    def rollback(self, pos: int) -> None:
        for first, end in self.spans:
            if first <= pos < end:
                raise ValueError(f"rollback into image rows [{first}, {end})")
        super().rollback(pos)
        self.spans = [s for s in self.spans if s[1] <= pos]

    def encode_image(self, rgb: np.ndarray) -> EncodedImage:
        self.encodes += 1
        if self.fail_encode:
            self.fail_encode -= 1
            raise RuntimeError("encode failed")
        n = max(2, rgb.shape[0] * rgb.shape[1] // 32)
        embd = np.ones((n, DIM), dtype=np.float32)
        return EncodedImage(embd, (IMAGE_BOI_ID,), (EOI_ID,), rgb.shape[1], rgb.shape[0], image_digest(rgb), 0.0)

    def push_image(self, image: EncodedImage) -> int:
        if self.in_audio_span:
            raise RuntimeError("Cannot push an image inside an open audio span")
        start = self.cur_pos
        self.decode_tokens(image.before_ids)
        if self.fail_push:
            self.fail_push -= 1
            self.rollback(start)
            raise RuntimeError("push failed")
        first = self.cur_pos
        for k in range(image.n_tokens):
            self._append(IMG, (image.digest, k))
        self.spans.append((first, self.cur_pos))
        self.decode_tokens(image.after_ids)
        return self.cur_pos - start

    def expected_trace(self) -> list[int]:
        out = []
        for kind, value in self.slots:
            out.append(IMAGE_PAD_ID if kind == IMG else AUDIO_PAD_ID if kind == "aud" else int(value))  # type: ignore[arg-type]
        return out

    def image_runs(self) -> list[str]:
        """Digest of every complete image in the KV, in order; a torn or unframed image fails the test."""
        runs: list[str] = []
        i = 0
        while i < len(self.slots):
            if self.slots[i][0] == IMG:
                j = i
                while j < len(self.slots) and self.slots[j][0] == IMG:
                    j += 1
                digests = {v[0] for _, v in self.slots[i:j]}  # type: ignore[index]
                assert len(digests) == 1, "two images share one run"
                assert [v[1] for _, v in self.slots[i:j]] == list(range(j - i)), "image rows torn"  # type: ignore[index]
                assert self.slots[i - 1] == (TOKEN, IMAGE_BOI_ID) and self.slots[j] == (TOKEN, EOI_ID), "unframed image"
                runs.append(digests.pop())
                i = j
            else:
                i += 1
        return runs


def rgb_of(name: str) -> np.ndarray:
    """A: 8x12 (3 rows), B: 8x16 (4 rows); the fill differs so the digests do."""
    h, fill = (12, 40) if name == "A" else (16, 200)
    return np.full((h, 8, 3), fill, dtype=np.uint8)


DIGEST = {n: image_digest(rgb_of(n)) for n in "AB"}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return readout_bundle(tmp_path_factory.mktemp("img_bundle"))


# --------------------------------------------------------------------------- world: session + scripted operations
class World:
    """One session over the fake engine; every operation goes through public methods only."""

    def __init__(self, bundle: Path, images: bool = True, **cfg: object) -> None:
        self.engine = VisionEngine()
        probe = OptionCProbe(bundle)
        base = {
            **probe.session_config_overrides(),
            "temperature": 0.0,
            "speech_onset_confirm_ticks": 1,
            "speak_confirm_ticks": 1,
            "yield_confirm_ticks": 1,
            "max_images": 2,
            **cfg,
        }
        self.session = DuplexSession(self.engine, system_text=SYSTEM, cfg=SessionConfig(**base), probe=probe)
        self.session.start()
        self.images = images
        self.counter = 0
        self.yielded = False
        self.reply = ""
        self.shows = 0  # `ShownImage.uid` of the image on display is the number of shows so far
        self.shown: str | None = None

    # -- operations
    def _tick(self, act: int):
        """One 240 ms step; a SPEAK in listening is answered at once, as the server does."""
        self.counter += 1
        was_playing = self.session.playing
        res = self.session.step_audio(level_pcm(act, self.counter))
        if res is not None and res.decision == ACT_SPEAK and not was_playing:
            self.engine.say("はい。")
            self.reply = self.session.generate_reply().text
            self.session.enter_playing(None, res.audio_tokens_in_turn, self.reply)
            self.yielded = False
        return res

    def apply(self, op: str):
        s = self.session
        if op == "q":
            return self._tick(ACT_IDLE)
        if op == "v":
            return self._tick(ACT_LISTEN)
        if op == "s":
            res = None
            for _ in range(3):
                if s.playing:
                    break
                res = self._tick(ACT_SPEAK)
            return res
        if op == "y":
            if not s.playing or self.yielded:
                return None
            res = self._tick(ACT_YIELD)
            self.yielded = res.decision == ACT_YIELD
            return res
        if op == "p":
            if s.playing:
                s.transition_playing_to_listening(spoken_prefix=self.reply, triggered_by_yield=self.yielded)
                self.yielded = False
            return None
        if op in ("A", "B"):
            if self.images:
                self.shows += 1
                self.shown = op
                s.show_image(self.engine.encode_image(rgb_of(op)))
            return None
        if op == "C":
            if self.images:
                self.shown = None
                s.clear_image()
            return None
        if op == "t":  # a judge / comment turn: borrows the KV and puts the live stream back
            self.engine.say("へえ。")
            return s.generate_text_turn("コメ")
        raise AssertionError(op)

    # -- observation
    def fsm_state(self) -> tuple:
        s, e = self.session, self.engine
        return (
            s.playing,
            s.speech_seen_in_span,
            s.post_speech_idle_ticks,
            s.listening_pcm().tobytes(),
            [(t.user_text, t.user_audio_n_tokens, t.ai_text) for t in s.history],
            s.committed_turn_id is None,  # the id itself counts spans, and a rebuilt span is a new one
            e.in_audio_span,
            e.audio_blocks(),
            len(e.decisions),
            len(e.generation),
        )

    def history_images(self) -> list[str]:
        return [t.user_image.enc.digest for t in self.session.history if t.user_image is not None]

    def placed(self) -> bool:
        return any(t.user_image is not None and t.user_image.uid == self.shows for t in self.session.history)

    def expected_ids(self) -> list[int]:
        """KV placeholder ids rebuilt from the public state alone: history, then the open turn."""
        s, e = self.session, self.engine
        b = s.prompt
        ids = b.build_prefix_ids(SYSTEM, s.history, max_span=e.cfg.max_audio_span_tokens)
        live = self.shown is not None and not self.placed() and not s.playing
        ids += b.build_image_turn_open_ids() if live else [TURN_START, *b.user_nl_ids]
        if live:
            ids += [IMAGE_BOI_ID, *([IMAGE_PAD_ID] * (e.image_runs_rows(DIGEST[self.shown]))), EOI_ID]
        ids += [BOA_ID] + [AUDIO_PAD_ID] * len(e.audio_blocks()[-1])
        if not e.in_audio_span:
            ids += b.build_probe_tail_ids()
        return ids


VisionEngine.image_runs_rows = lambda self, digest: 3 if digest == DIGEST["A"] else 4  # type: ignore[attr-defined]


def check_world(w: World, path: str) -> None:
    s, e = w.session, w.engine
    why = f"path={path}"
    assert e.violations == [], why
    assert e.literal_pad_decodes == 0, why
    assert e.control_tokens() == [], why
    assert e.cur_pos == len(e.slots) == len(s.trace_tokens()), why
    assert s.trace_tokens() == e.expected_trace(), f"mirror diverged {why}"
    assert s.trace_tokens() == w.expected_ids(), f"incremental KV differs from the rebuild {why}"
    runs = e.image_runs()
    live = [DIGEST[w.shown]] if (w.shown and not w.placed() and not s.playing) else []
    assert runs == w.history_images() + live, f"KV images {runs} history {w.history_images()} live {live} {why}"
    assert len(runs) <= s.cfg.max_images, why
    assert s.image_digest == (DIGEST[w.shown] if w.shown else None), why
    if w.shown is None:
        assert runs == [] and w.history_images() == [], f"image left after clear {why}"
    elif not s.playing:
        assert DIGEST[w.shown] in runs, f"shown image not visible {why}"
    # image first: every image sits straight after `<|turn>user\n`
    ids = s.trace_tokens()
    n_user = len(s.prompt.user_nl_ids)
    for i, t in enumerate(ids):
        if t == IMAGE_BOI_ID:
            assert ids[i - 1 - n_user : i] == [TURN_START, *s.prompt.user_nl_ids], f"image not first in its turn {why}"
    for i, t in enumerate(ids):
        if t == AUDIO_PAD_ID:
            first_boa = max(j for j in range(i) if ids[j] == BOA_ID)
            assert not any(x == IMAGE_BOI_ID for x in ids[first_boa:i]), why


OPS = ("q", "v", "s", "p", "y", "A", "B", "C")


def _result_key(res) -> tuple | None:
    if res is None:
        return None
    return (res.decision, res.raw_decision, res.dropped_idle, res.fallback_speak, res.audio_tokens_in_turn, res.muted, res.speak_held)


def _run_sequence(bundle: Path, seq: tuple[str, ...]) -> None:
    """The same operations with and without the image ones; only the last step is judged.

    Why only the last: every shorter prefix is enumerated on its own, and judging each step again
    would cost a factor of the length.
    """
    a, b = World(bundle, True), World(bundle, False)
    for op in seq[:-1]:
        a.apply(op)
        b.apply(op)
    _judge_step(a, b, seq[-1], "".join(seq))


def _judge_step(a: World, b: World, op: str, path: str) -> None:
    before = a.fsm_state()
    was_playing = a.session.playing
    slots_before = list(a.engine.slots)
    ra, rb = a.apply(op), b.apply(op)
    assert _result_key(ra) == _result_key(rb), f"image ops changed a decision: {path}"
    assert a.fsm_state() == b.fsm_state(), f"image ops changed the FSM state: {path}"
    if op in "ABC":
        assert a.fsm_state() == before, f"image op changed the live state: {path}"
        if was_playing and op in "AB":
            assert a.engine.slots == slots_before, f"a show during playback touched the KV: {path}"
    check_world(a, path)
    check_world(b, path)


def test_every_operation_sequence_of_length_4_keeps_the_fsm_and_the_kv(bundle: Path) -> None:
    for n in range(1, 4):
        for seq in itertools.product(OPS, repeat=n):
            _run_sequence(bundle, seq)
    # B behaves as A with another size; leaving it out of the deepest level keeps the run short.
    for seq in itertools.product([o for o in OPS if o != "B"], repeat=4):
        _run_sequence(bundle, seq)


def test_every_sequence_of_length_5_over_the_core_alphabet(bundle: Path) -> None:
    for seq in itertools.product(("s", "p", "A", "C"), repeat=5):
        _run_sequence(bundle, seq)  # prefixes of length 1-4 are in the test above for the ops they share


@pytest.mark.parametrize("seed", range(12))
def test_random_walk_twins_agree_after_every_single_step(bundle: Path, seed: int) -> None:
    rng = np.random.default_rng(77 + seed)
    a, b = World(bundle, True), World(bundle, False)
    path = ""
    for _ in range(40):
        op = str(rng.choice(OPS))
        path += op
        _judge_step(a, b, op, path)


@pytest.mark.parametrize("cap", [None, 0, 1, 2])
@pytest.mark.parametrize("seed", range(4))
def test_random_walk_with_a_small_audio_window_and_context(bundle: Path, cap: int | None, seed: int) -> None:
    """Window overflow and context trims drop turns that carry images; the one on display stays visible."""
    rng = np.random.default_rng(1000 * seed + (cap if cap is not None else 9))
    w = World(bundle, True, max_audio_history_turns=cap, ctx_soft_limit=90, ctx_trim_target=60)
    path = ""
    for _ in range(45):
        op = str(rng.choice(OPS, p=[0.1, 0.12, 0.2, 0.15, 0.05, 0.14, 0.12, 0.12]))
        path += op
        w.apply(op)
        check_world(w, path)


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_the_image_on_display_survives_the_turn_that_carried_it_leaving_the_window(bundle: Path, cap: int) -> None:
    w = World(bundle, True, max_audio_history_turns=cap)
    path = "A"
    w.apply("A")
    for _ in range(5):
        for op in ("v", "s", "p"):
            path += op
            w.apply(op)
            check_world(w, path)
            assert w.session.image_digest == DIGEST["A"]
            if not w.session.playing:
                assert e_images(w) == [DIGEST["A"]], path
    w.apply("C")
    check_world(w, path + "C")
    assert w.engine.image_runs() == []


def e_images(w: World) -> list[str]:
    return w.engine.image_runs()


def test_an_image_shown_in_the_middle_of_an_utterance_keeps_the_audio_and_the_latch(bundle: Path) -> None:
    w = World(bundle, True)
    w.apply("v")
    w.apply("q")
    pcm, seen, idle = w.session.listening_pcm().copy(), w.session.speech_seen_in_span, w.session.post_speech_idle_ticks
    assert seen is True
    for op in ("A", "B", "C", "A"):
        w.apply(op)
        assert np.array_equal(w.session.listening_pcm(), pcm)
        assert (w.session.speech_seen_in_span, w.session.post_speech_idle_ticks) == (seen, idle)
        assert w.session.playing is False
    check_world(w, "vqABCA")


# --------------------------------------------------------------------------- server
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from test_server_runtime import FRAMES_PER_STEP, _bytes, _until  # noqa: E402
from tofu_duplex.server import MAX_IMAGE_BYTES, DuplexRuntime, SessionTaken, create_app  # noqa: E402


def png_b64(width: int = 8, height: int = 12, fill: int = 40) -> str:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    raw = b"".join(b"\x00" + bytes([fill, fill, fill]) * width for _ in range(height))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def _server(bundle: Path, engine: OptionCEngine, **cfg: object):
    probe = OptionCProbe(bundle)
    sc = SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0, **cfg})
    app = create_app(engine, session_cfg=sc, probe=probe, tts_url=None)
    return app, TestClient(app)


def _show(ws, image_id: str = "s1", b64: str | None = None) -> None:
    ws.send_json({"type": "image.show", "image_id": image_id, "png_base64": png_b64() if b64 is None else b64})


def _speak_and_wait(ws, engine: OptionCEngine, n: int = 0) -> dict:
    engine.say("はい。")
    for i in range(4):
        ws.send_bytes(_bytes(level_pcm(ACT_SPEAK, n + i, FRAMES_PER_STEP)))
        if _until(ws, "decision")["decision"] == ACT_SPEAK:
            return _until(ws, "reply.done")
    raise AssertionError("never answered")


def _kv_ok(app, engine: VisionEngine) -> None:
    assert engine.violations == [] and engine.literal_pad_decodes == 0
    assert app.state.runtime.session.trace_tokens() == engine.expected_trace()


def test_a_shown_image_reaches_the_kv_and_a_reply_is_still_given(bundle: Path) -> None:
    engine = VisionEngine()
    app, client = _server(bundle, engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _show(ws)
        assert _until(ws, "image.shown")["kv_tokens"] == 3 + 2
        assert engine.image_runs() == [image_digest(np.full((12, 8, 3), 40, np.uint8))]
        _speak_and_wait(ws, engine)
        _kv_ok(app, engine)
        ws.send_json({"type": "image.clear"})
        _until(ws, "image.cleared")
        assert engine.image_runs() == [] and app.state.runtime.session.image_digest is None


@pytest.mark.parametrize("where", ["encode", "push"])
def test_a_failed_encode_or_push_keeps_the_connection_and_the_next_utterance_is_answered(bundle: Path, where: str) -> None:
    engine = VisionEngine()
    app, client = _server(bundle, engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.fail_encode, engine.fail_push = int(where == "encode"), int(where == "push")
        _show(ws, "bad")
        seen: list[dict] = []
        err = _until(ws, "error", seen)
        assert err["image_id"] == "bad" and "session.recovered" in [m["type"] for m in seen]
        assert app.state.runtime.guard_counts["recovery"] == 1
        _kv_ok(app, engine)
        _speak_and_wait(ws, engine)
        _kv_ok(app, engine)
        _show(ws, "again")
        assert _until(ws, "image.shown")["image_id"] == "again"


@pytest.mark.parametrize(
    "b64",
    [
        base64.b64encode(b"not a png at all, just some bytes that are long enough to pass").decode(),
        "!!!not base64!!!",
        "",
        "A" * (MAX_IMAGE_BYTES * 4 // 3 + 64),
        png_b64(width=5000, height=2),
        png_b64()[: len(png_b64()) // 2],
    ],
    ids=["not_png", "not_base64", "empty", "too_big", "too_wide", "truncated"],
)
def test_an_unusable_image_is_refused_without_dropping_the_connection(bundle: Path, b64: str) -> None:
    engine = VisionEngine()
    app, client = _server(bundle, engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        before = list(engine.slots)
        _show(ws, "x", b64)
        assert _until(ws, "error")["image_id"] == "x"
        assert list(engine.slots) == before and engine.encodes == 0
        ws.send_json({"type": "session.start", "system_text": "固定"})
        _until(ws, "session.ready")
        _show(ws, "ok")
        _until(ws, "image.shown")


def test_an_engine_without_a_vision_tower_refuses_images_and_stays_connected(bundle: Path) -> None:
    engine = OptionCEngine()
    app, client = _server(bundle, engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _show(ws, "x")
        assert "not supported" in _until(ws, "error")["message"]
        ws.send_json({"type": "image.clear"})
        _until(ws, "image.cleared")
        _speak_and_wait(ws, engine)


def test_a_new_connection_does_not_inherit_the_previous_image(bundle: Path) -> None:
    engine = VisionEngine()
    app, client = _server(bundle, engine)
    with client:
        with client.websocket_connect("/v1/duplex") as ws:
            _show(ws)
            _until(ws, "image.shown")
            _speak_and_wait(ws, engine)
            assert engine.image_runs() != []
        with client.websocket_connect("/v1/duplex") as ws:
            session = app.state.runtime.session
            assert session.image_digest is None and engine.image_runs() == []
            assert all(t.user_image is None for t in session.history)
            _speak_and_wait(ws, engine, 10)
            assert engine.image_runs() == []


def test_session_start_clears_the_image_so_the_client_must_show_it_again(bundle: Path) -> None:
    engine = VisionEngine()
    app, client = _server(bundle, engine)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _show(ws)
        _until(ws, "image.shown")
        ws.send_json({"type": "session.start", "system_text": "固定"})
        _until(ws, "session.ready")
        assert app.state.runtime.session.image_digest is None and engine.image_runs() == []
        _show(ws)  # what the UI does after `session.ready`
        _until(ws, "image.shown")
        assert len(engine.image_runs()) == 1


def test_the_ui_shows_the_slide_again_after_session_start() -> None:
    html = (_HERE.parent / "src" / "tofu_duplex" / "talk_ui.html").read_text(encoding="utf-8")
    start = html.index('type: "session.start"')
    assert 'type: "image.show"' in html[start : start + 800], "the UI no longer re-sends the slide with session.start"


def test_an_image_from_a_replaced_connection_never_reaches_the_new_session(bundle: Path) -> None:
    engine = VisionEngine()
    app, client = _server(bundle, engine)
    with client, client.websocket_connect("/v1/duplex") as old, client.websocket_connect("/v1/duplex") as new:
        before = list(engine.slots)
        _show(old)
        with pytest.raises(WebSocketDisconnect) as closed:
            old.receive_json()
        assert closed.value.code == 4001
        assert list(engine.slots) == before and app.state.runtime.session.image_digest is None
        assert engine.encodes == 0
        _speak_and_wait(new, engine)


def test_work_already_queued_for_a_replaced_connection_cannot_show_an_image(bundle: Path) -> None:
    engine = VisionEngine()
    probe = OptionCProbe(bundle)
    runtime = DuplexRuntime(engine, session_cfg=SessionConfig(**{**probe.session_config_overrides(), "temperature": 0.0}), probe=probe)
    old = runtime.take_over()
    runtime.take_over()
    before = list(engine.slots)
    with pytest.raises(SessionTaken):
        runtime.run_recovering("image.show", lambda: runtime.session.show_image(engine.encode_image(rgb_of("A"))), old)
    assert runtime.session.image_digest is None and list(engine.slots) == before and engine.encodes == 0


# --------------------------------------------------------------------------- yield, judge and failed pushes
def _twin_run(bundle: Path, ops: str, **cfg: object) -> tuple[World, World]:
    a, b = World(bundle, True, **cfg), World(bundle, False, **cfg)
    path = ""
    for op in ops:
        path += op
        before = a.fsm_state()
        ra, rb = a.apply(op), b.apply(op)
        if op == "t":
            assert (ra.text, ra.stopped_reason) == (rb.text, rb.stopped_reason), path
        else:
            assert _result_key(ra) == _result_key(rb), f"decision differs: {path}"
        assert a.fsm_state() == b.fsm_state(), f"FSM state differs: {path}"
        if op in "ABC":
            assert a.fsm_state() == before, path
        check_world(a, path)
        check_world(b, path)
    return a, b


@pytest.mark.parametrize("ops", ["Asy" + "C" + t for t in ("y", "v", "q", "yp", "vp")] + ["AsqyCyv", "AsyABy", "AsyCAyp"])
def test_clearing_or_showing_between_a_yield_and_the_stop_does_not_yield_twice(bundle: Path, ops: str) -> None:
    _twin_run(bundle, ops)


@pytest.mark.parametrize("ops", ["Asyty", "Asytv", "Asqtyp", "Astyp", "Asytp", "AsyCty", "Asytcv".replace("c", "C"), "vAty", "vtAv"])
def test_a_judge_turn_during_playback_does_not_make_the_yield_come_twice(bundle: Path, ops: str) -> None:
    _twin_run(bundle, ops)


def test_a_judge_turn_during_playback_matches_the_same_turn_without_the_yield(bundle: Path) -> None:
    """Pinned from the image-free world: what a text turn does to a yield awaiting its stop."""
    a, b = _twin_run(bundle, "sy", )
    again = {w: w.apply("y") for w in (a, b)}
    assert _result_key(again[a]) == _result_key(again[b])


@pytest.mark.parametrize("state", ["none", "shown", "playing"])
@pytest.mark.parametrize("where", ["listening", "mid_utterance"])
def test_after_a_failed_push_the_previous_image_or_none_is_on_display(bundle: Path, state: str, where: str) -> None:
    w = World(bundle, True)
    if state == "playing":
        w.apply("A")
        w.apply("s")
        w.apply("C")
        w.apply("A")
    elif state == "shown":
        w.apply("A")
    if where == "mid_utterance":
        w.apply("v")
    if state == "playing":
        return  # a show during playback pushes nothing; there is no push to fail
    prev = w.shown
    w.engine.fail_push = 1
    with pytest.raises(RuntimeError):
        w.session.show_image(w.engine.encode_image(rgb_of("B")))
    w.shows += 1  # the failed show still took a uid, which the next show must not reuse
    assert w.session.image_digest == (DIGEST[prev] if prev else None)
    w.session.start(keep_image=True)  # what the server's recovery does next
    check_world(w, f"push-failed after {state}/{where}")
    w.apply("s")
    check_world(w, "after the reply")
