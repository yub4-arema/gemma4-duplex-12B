"""Engine rollback regressions (B7). The guard tests (B2 threshold, B5 SPEAK hold) went with the guard:
loudness no longer decides anything (`v091/AGENTS.md` rule 4, `test_no_vad.py`)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
for _p in (V09_ROOT / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fsm_harness import pcm_tick  # noqa: E402
from option_c_fakes import DIM  # noqa: E402
from test_option_c_runtime import _real_engine  # noqa: E402
from tofu_duplex.protocol import AUDIO_FRAME_SAMPLES, BOA_ID  # noqa: E402


# ---------------------------------------------------------------------------
# B7. A rollback drops the partial frame and the hidden states of the rewound audio
# ---------------------------------------------------------------------------


def test_b7_rollback_clears_the_partial_frame_and_the_frame_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, lib = _real_engine(monkeypatch)
    engine.open_audio_span([BOA_ID])
    mark = engine.checkpoint()
    pcm = pcm_tick(1, 4)[: 3 * AUDIO_FRAME_SAMPLES + 100]  # three whole frames and 100 loose samples
    assert engine.push_audio_pcm(pcm, compute_embeddings=True) == 3
    assert engine.get_last_n_embeddings(3).shape == (3, DIM)

    engine.rollback(mark)
    assert engine.cur_pos == mark == len(lib.kv)
    with pytest.raises(RuntimeError):  # the embeddings belonged to frames that are gone
        engine.get_last_n_embeddings(1)
    # The 100 samples belonged to the rewound audio: 540 new ones must not complete a frame with them.
    assert engine.push_audio_pcm(pcm_tick(2, 1)[:540]) == 0
    assert engine.push_audio_pcm(pcm_tick(3, 1)[:100]) == 1
    assert lib.errors == []


def test_b7_rolling_back_to_where_it_already_is_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _lib = _real_engine(monkeypatch)
    engine.open_audio_span([BOA_ID])
    engine.push_audio_pcm(pcm_tick(1, 3)[: 2 * AUDIO_FRAME_SAMPLES + 100], compute_embeddings=True)
    engine.rollback(engine.checkpoint())
    assert engine.get_last_n_embeddings(2).shape == (2, DIM)
    assert engine.push_audio_pcm(pcm_tick(2, 1)[:540]) == 1  # the loose 100 samples are still there
