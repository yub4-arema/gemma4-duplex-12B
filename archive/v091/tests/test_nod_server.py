"""The nod on the wire (`v091/docs/04-nod.md` section 4): the server's `{"type": "nod"}`, its record, and the page."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from option_c_fakes import NodProbe, OptionCEngine, nod_pcm, readout_bundle  # noqa: E402
from tofu_duplex import server  # noqa: E402
from tofu_duplex.probe import OptionCProbe  # noqa: E402
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK  # noqa: E402

ACTS = {"I": ACT_IDLE, "L": ACT_LISTEN, "S": ACT_SPEAK}
TALK_UI = V09_ROOT / "src" / "tofu_duplex" / "talk_ui.html"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return readout_bundle(tmp_path_factory.mktemp("readout"))


def _app(bundle: Path, probe: OptionCProbe, log_dir: Path | None = None):
    engine = OptionCEngine()
    args = server.parse_args(["--model", "m", "--mmproj", "p", "--probe-dir", str(bundle)])
    cfg = replace(server.build_session_config(args, probe), temperature=0.0)
    app = server.create_app(engine, session_cfg=cfg, probe=probe, log_dir=log_dir)
    return app, TestClient(app), engine


def _step(symbol: str) -> bytes:
    return (nod_pcm(ACTS[symbol[0]], symbol[1]) * 32767.0).astype("<i2").tobytes()


def _feed(ws, symbols: str) -> list[dict]:
    """Send the ticks, then a message whose answer comes after all that the ticks caused; return what came back."""
    for s in symbols.split():
        ws.send_bytes(_step(s))
    ws.send_text("not json")  # answered with an error and changes nothing, so it closes the exchange
    seen: list[dict] = []
    for _ in range(200):
        msg = ws.receive_json()
        seen.append(msg)
        if msg["type"] == "error":
            return seen[:-1]
    raise AssertionError("no answer to the message that closes the exchange")


def _start(ws) -> None:
    ws.send_json({"type": "session.start", "system_text": "固定"})
    while ws.receive_json()["type"] != "session.ready":
        pass


def _kinds(messages: list[dict]) -> list[str]:
    return [m["type"] for m in messages]


def _wire_kinds(nods: list[bool]) -> list[str]:
    """What the wire must show for listening ticks of which `nods` says whether each one nodded."""
    return [k for nod in nods for k in (("decision", "nod") if nod else ("decision",))]


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------------------- the message
def test_a_nod_follows_the_decision_of_its_tick_once_and_starts_nothing(bundle: Path) -> None:
    app, client, engine = _app(bundle, NodProbe(bundle))
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        decoded = len(engine.decoded)
        seen = _feed(ws, "Lu Lo Lo Lu Lo Ln Lo")
        assert _kinds(seen) == _wire_kinds([False, True, False, False, True, False, True])
        assert [m for m in seen if m["type"] == "nod"] == [{"type": "nod"}] * 3
        session = app.state.runtime.session
        assert session.history == [] and session.playing is False
        assert len(engine.decoded) == decoded  # no reply was sampled, no probe tail decoded


def test_a_nod_comes_right_after_the_decision_that_it_belongs_to(bundle: Path) -> None:
    app, client, engine = _app(bundle, NodProbe(bundle))
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen = _feed(ws, "Io Lo")  # an idle tick that is dropped, then a listen tick over: one nod, on the second
        decisions = [m for m in seen if m["type"] == "decision"]
        assert [d["name"] for d in decisions] == ["ACT_IDLE", "ACT_LISTEN"] and decisions[0]["dropped_idle"] is True
        assert _kinds(seen) == ["decision", "decision"]  # the over value of the idle tick is "previous": no nod


def test_no_nod_is_sent_for_a_speak_tick_and_none_during_playback(bundle: Path) -> None:
    app, client, engine = _app(bundle, NodProbe(bundle))
    with client, client.websocket_connect("/v1/duplex") as ws:
        engine.say("こんにちは。")
        ws.send_bytes(_step("So"))
        seen: list[dict] = []
        while not any(m["type"] == "reply.done" for m in seen):
            seen.append(ws.receive_json())
        assert "nod" not in _kinds(seen) and next(m for m in seen if m["type"] == "decision")["name"] == "ACT_SPEAK"
        after = _feed(ws, "Lo Lo")  # the reply is the playback now; the head is not asked
        assert set(_kinds(after)) <= {"decision", "transcript.ready"}


def test_nothing_nods_without_a_nod_head_and_the_conversation_is_the_same(bundle: Path) -> None:
    app, client, engine = _app(bundle, OptionCProbe(bundle))
    with client, client.websocket_connect("/v1/duplex") as ws:
        assert _kinds(_feed(ws, "Lu Lo Lo Io Lo")) == ["decision"] * 5


def test_a_nod_head_that_answers_nan_never_nods_and_the_conversation_goes_on(bundle: Path) -> None:
    app, client, engine = _app(bundle, NodProbe(bundle, value_of=lambda frames: float("nan")))
    with client, client.websocket_connect("/v1/duplex") as ws:
        assert _kinds(_feed(ws, "Lo Lo Lu Lo")) == ["decision"] * 4
        engine.say("はい。")
        ws.send_bytes(_step("So"))
        seen: list[dict] = []
        while not any(m["type"] == "reply.done" for m in seen):
            seen.append(ws.receive_json())
        assert next(m for m in seen if m["type"] == "reply.done")["text"] == "はい。"


def _conversation(bundle: Path, probe: OptionCProbe) -> list[dict]:
    app, client, engine = _app(bundle, probe)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _start(ws)
        out = _feed(ws, "Io Lu Lo Lo Io Lu Lo")
        engine.say("こんにちは。元気ですか。")
        ws.send_bytes(_step("So"))
        while not any(m["type"] == "reply.done" for m in out):
            out.append(ws.receive_json())
        out += _feed(ws, "Io Lo")
    return out


def test_the_messages_other_than_the_nod_are_the_same_with_and_without_the_head(bundle: Path) -> None:
    with_head = _conversation(bundle, NodProbe(bundle))
    without = _conversation(bundle, OptionCProbe(bundle))
    assert "nod" in _kinds(with_head)
    assert [m for m in with_head if m["type"] != "nod"] == without


def test_a_nod_is_recorded_once_and_the_record_does_not_need_the_nod_to_be_sent(bundle: Path, tmp_path: Path) -> None:
    app, client, engine = _app(bundle, NodProbe(bundle), log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        seen = _feed(ws, "Lu Lo Lo Lu Lo")
        assert _kinds(seen).count("nod") == 2
    events = _events(tmp_path)
    assert [e["type"] for e in events].count("nod") == 2
    assert [e["type"] for e in events].count("decision") == 5


def test_a_run_that_is_not_recorded_still_nods(bundle: Path) -> None:
    app, client, engine = _app(bundle, NodProbe(bundle), log_dir=None)
    with client, client.websocket_connect("/v1/duplex") as ws:
        assert _kinds(_feed(ws, "Lo")) == ["decision", "nod"]


def test_a_run_without_a_nod_head_writes_no_nod_record(bundle: Path, tmp_path: Path) -> None:
    app, client, engine = _app(bundle, OptionCProbe(bundle), log_dir=tmp_path)
    with client, client.websocket_connect("/v1/duplex") as ws:
        _feed(ws, "Lo Lu Lo")
    assert "nod" not in [e["type"] for e in _events(tmp_path)]


# --------------------------------------------------------------------------- the page
def _html() -> str:
    return TALK_UI.read_text(encoding="utf-8")


def _block(text: str, start: int) -> str:
    """The braces-balanced text from the first `{` after `start`."""
    i = text.index("{", start)
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            return text[i : j + 1]
    raise AssertionError("unbalanced braces")


def _functions(html: str) -> dict[str, str]:
    return {m.group(1): _block(html, m.end()) for m in re.finditer(r"\bfunction\s+(\w+)\s*\(", html)}


def _nod_handling() -> str:
    """The text that runs when a `nod` message arrives: its `case`, and the page functions that it calls."""
    html = _html()
    handler = _functions(html)["onMessage"]
    case = re.search(r"""case\s+["']nod["']\s*:""", handler)
    assert case, "onMessage has no branch for a `nod` message"
    rest = handler[case.end() :]
    stop = re.search(r"\n\s*case\s+[\"']|\n\s*default\s*:", rest)
    body = rest[: stop.start()] if stop else rest
    funcs = _functions(html)
    text, todo, done = body, [m for m in re.findall(r"\b(\w+)\s*\(", body) if m in funcs], set()
    while todo:
        name = todo.pop()
        if name in done or name == "onMessage":
            continue
        done.add(name)
        text += "\n" + funcs[name]
        todo += [m for m in re.findall(r"\b(\w+)\s*\(", funcs[name]) if m in funcs]
    return text


def test_the_page_has_a_branch_for_the_nod_message() -> None:
    assert _nod_handling().strip()


def test_the_page_ignores_a_nod_that_arrives_during_a_reply() -> None:
    text = _nod_handling()
    # The reply in progress is the page's `reply`; a condition on it (or on the state that it sets) must guard the nod.
    assert re.search(r"\breply\b", text) or re.search(r"""dataset\.s|["']SPEAK["']""", text), text


def test_the_page_adds_no_text_or_label_for_a_nod() -> None:
    text = _nod_handling()
    for forbidden in ("addMessage", "addUserText", "showReply", "setState", "textContent", "innerText", "innerHTML", "createTextNode", "insertAdjacent"):
        assert forbidden not in text, f"a nod must show no text, but its handling uses {forbidden}"
