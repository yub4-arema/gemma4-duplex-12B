"""A WebSocket test client that waits for a message for ever turns a changed server into a hung run.

Why bound the wait: when the code under test stops sending a message a test expects, the test must fail
at once, not block until an outer time limit; a failure that arrives as a hang cannot be told from a loop.
"""

from __future__ import annotations

import pytest

pytest.importorskip("anyio")
starlette_testclient = pytest.importorskip("starlette.testclient")

import anyio  # noqa: E402

RECEIVE_TIMEOUT_S = 30.0


@pytest.fixture(autouse=True)
def _bounded_websocket_receive(monkeypatch: pytest.MonkeyPatch) -> None:
    async def bounded(rx):
        with anyio.fail_after(RECEIVE_TIMEOUT_S):
            return await rx.receive()

    def receive(self):
        try:
            return self.portal.call(bounded, self._send_rx)
        except TimeoutError:
            raise AssertionError(f"no WebSocket message within {RECEIVE_TIMEOUT_S} s") from None

    monkeypatch.setattr(starlette_testclient.WebSocketTestSession, "receive", receive)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "hang_probe: a test that detects a changed loop by timing out a child process; it runs first")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """A changed loop condition can hang any later call of the same function in this process: run the bounded probes first.

    Why: a mutant that makes `expand_audio_span_ids` endless must fail this suite, not wait for the outer time limit.
    """
    items.sort(key=lambda item: 0 if item.get_closest_marker("hang_probe") else 1)
