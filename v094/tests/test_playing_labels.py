from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))

from train_playing_probe import IGNORE, make_playing_labels, make_playing_weight


def ticks(n: int) -> np.ndarray:
    return (np.arange(n, dtype=np.float32) + 1.0) * 240.0


def test_idle_labels_are_all_idle():
    y = make_playing_labels({"category": "idle", "spans": []}, ticks(8), 200.0, "ignore")
    assert y.tolist() == [0] * 8


def test_duplex_play_listen_labels_stop_after_tail():
    c = {"category": "play_listen", "subtype": "play_bc_short", "lead_in_ms": 480.0, "speech_dur_ms": 480.0, "spans": None}
    y = make_playing_labels(c, ticks(7), 200.0, "ignore")
    assert y.tolist() == [0, 0, 1, 1, 1, 1, 0]


def test_duplex_play_bc_long_uses_same_play_listen_rule():
    c = {"category": "play_listen", "subtype": "play_bc_long", "lead_in_ms": 240.0, "speech_dur_ms": 720.0, "spans": None}
    y = make_playing_labels(c, ticks(7), 200.0, "ignore")
    assert y.tolist() == [0, 1, 1, 1, 1, 1, 0]


def test_duplex_yield_ignore_and_listen_onset_modes():
    c = {"category": "yield", "subtype": "yield_barge", "lead_in_ms": 250.0, "speech_dur_ms": 900.0, "spans": None}
    t = ticks(4)
    assert make_playing_labels(c, t, 300.0, "ignore").tolist() == [0, IGNORE, 2, 2]
    assert make_playing_labels(c, t, 300.0, "listen").tolist() == [0, 1, 2, 2]


def test_spans_barge_labels_and_onset_modes():
    c = {"category": "yield", "subtype": "barge_long", "spans": [[850.0, 2000.0, "barge"]]}
    t = ticks(8)
    assert make_playing_labels(c, t, 200.0, "ignore").tolist() == [0, 0, 0, IGNORE, 2, 2, 2, 2]
    assert make_playing_labels(c, t, 200.0, "listen").tolist() == [0, 0, 0, 1, 2, 2, 2, 2]


def test_spans_bc_then_barge_labels():
    c = {"category": "yield", "subtype": "bc_then_barge", "spans": [[300.0, 500.0, "bc"], [1500.0, 2500.0, "barge"]]}
    y = make_playing_labels(c, ticks(9), 200.0, "ignore")
    assert y.tolist() == [0, 1, 1, 1, 0, 0, IGNORE, 2, 2]


def test_spans_bc_only_labels_without_yield():
    c = {"category": "play_listen", "subtype": "bc_only", "spans": [[300.0, 500.0, "bc"]]}
    y = make_playing_labels(c, ticks(6), 200.0, "ignore")
    assert y.tolist() == [0, 1, 1, 1, 0, 0]


def test_playing_weight_marks_early_yield_and_hard_backchannel():
    c = {"category": "yield", "subtype": "bc_then_barge", "spans": [[300.0, 500.0, "bc"], [1500.0, 2500.0, "barge"]]}
    t = ticks(9)
    y = make_playing_labels(c, t, 200.0, "ignore")
    w = make_playing_weight(c, t, y, 200.0, 3.5, 2.5)
    assert w[1] == 2.5
    assert w[7] == 3.5


def test_cross_entropy_ignore_index_is_zero_with_label_smoothing():
    logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]])
    target = torch.tensor([IGNORE, 2])
    losses = F.cross_entropy(logits, target, ignore_index=IGNORE, label_smoothing=0.05, reduction="none")
    assert losses[0].item() == 0.0
    assert losses[1].item() > 0.0
