"""Stdlib-unittest checks for non-destructive probe peeks and Japanese-first tag prompts."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from tofu_duplex.probe import (  # noqa: E402
    BACKCHANNEL,
    BACKCHANNEL_CLASSES,
    FEATURE_BLOCKS,
    HEAD_CLASSES,
    LISTENING,
    PLAYING,
    OptionCProbe,
)
from tofu_duplex.tags import (  # noqa: E402
    ScopeCarrier,
    extract_avatar_tags,
    motion_tag_instructions,
    prepare_speech,
    strip_all_tags,
    strip_voice_tags,
    voice_tag_instructions,
)

DIM = 5
HIDDEN = 4
REAL_BUNDLE = ROOT / "work" / "probe_bundles" / "v093_duplex_12b"


def _rand(rng: np.random.Generator, *shape: int, scale: float = 0.17) -> np.ndarray:
    return (scale * rng.standard_normal(shape)).astype(np.float32)


def _body_weights(rng: np.random.Generator, hidden: int, in_dim: int) -> dict[str, np.ndarray]:
    return {
        "body.0.weight": _rand(rng, hidden, in_dim),
        "body.0.bias": _rand(rng, hidden, scale=0.03),
        "body.1.weight": (1.0 + 0.03 * rng.standard_normal(hidden)).astype(np.float32),
        "body.1.bias": _rand(rng, hidden, scale=0.03),
    }


def _member(kind: str, rng: np.random.Generator, n_classes: int, in_dim: int) -> tuple[dict, dict[str, np.ndarray]]:
    weights = _body_weights(rng, HIDDEN, in_dim)
    if kind == "mlp":
        weights.update(
            {
                "head.0.weight": _rand(rng, HIDDEN, HIDDEN),
                "head.0.bias": _rand(rng, HIDDEN, scale=0.03),
                "head.2.weight": _rand(rng, n_classes, HIDDEN),
                "head.2.bias": _rand(rng, n_classes, scale=0.03),
            }
        )
        return {"arch": "mlp", "norm": "ln", "hidden": HIDDEN}, weights
    if kind == "gru":
        weights.update(
            {
                "gru.weight_ih_l0": _rand(rng, 3 * HIDDEN, HIDDEN),
                "gru.bias_ih_l0": _rand(rng, 3 * HIDDEN, scale=0.03),
                "gru.weight_hh_l0": _rand(rng, 3 * HIDDEN, HIDDEN),
                "gru.bias_hh_l0": _rand(rng, 3 * HIDDEN, scale=0.03),
                "head.weight": _rand(rng, n_classes, HIDDEN),
                "head.bias": _rand(rng, n_classes, scale=0.03),
            }
        )
        return {"arch": "gru", "norm": "ln", "hidden": HIDDEN}, weights
    if kind == "tcn":
        for i in range(2):
            weights.update(
                {
                    f"convs.{i}.weight": _rand(rng, HIDDEN, HIDDEN, 3, scale=0.08),
                    f"convs.{i}.bias": _rand(rng, HIDDEN, scale=0.03),
                    f"norms.{i}.weight": (1.0 + 0.03 * rng.standard_normal(HIDDEN)).astype(np.float32),
                    f"norms.{i}.bias": _rand(rng, HIDDEN, scale=0.03),
                }
            )
        weights.update({"head.weight": _rand(rng, n_classes, HIDDEN), "head.bias": _rand(rng, n_classes, scale=0.03)})
        return {"arch": "tcn", "norm": "ln", "hidden": HIDDEN, "dilations": [1, 2]}, weights
    raise ValueError(kind)


def write_bundle(
    path: Path,
    *,
    kind: str = "gru",
    members_per_head: int = 2,
    feature_mode: str = "last1",
    include_backchannel: bool = True,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20251221)
    in_dim = DIM * FEATURE_BLOCKS[feature_mode]
    arrays: dict[str, np.ndarray] = {}
    heads = {}
    head_classes = list(HEAD_CLASSES.items())
    if include_backchannel:
        head_classes.append((BACKCHANNEL, BACKCHANNEL_CLASSES))
    for head_name, classes in head_classes:
        specs = []
        for member_idx in range(members_per_head):
            member_kind = ("mlp", "gru", "tcn")[member_idx % 3] if kind == "mixed" else kind
            spec, weights = _member(member_kind, rng, len(classes), in_dim)
            specs.append(spec)
            arrays.update({f"{head_name}.{member_idx}.{key}": value for key, value in weights.items()})
        heads[head_name] = {"classes": list(classes), "members": specs}
    cfg = {
        "version": 1,
        "feature_mode": feature_mode,
        "embedding_dim": DIM,
        "heads": heads,
    }
    if include_backchannel:
        cfg["backchannel_calibration"] = {
            "threshold": 0.5,
            "release_threshold": 0.2,
            "ema_alpha": 1.0,
            "min_speech_ticks": 1,
            "cooldown_ticks": 1,
            "confirm_ticks": 1,
        }
    np.savez(path / "probe_weights.npz", **arrays)
    (path / "probe_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _frames(dim: int, ticks: int = 5, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.2 * rng.standard_normal((ticks, 6, dim))).astype(np.float32)


def _run_sequence(bundle_dir: Path, *, with_peeks: bool) -> tuple[dict[str, list[dict[int, float]]], np.ndarray]:
    probe = OptionCProbe(bundle_dir)
    rows: dict[str, list[dict[int, float]]] = {LISTENING: [], PLAYING: []}
    bc_rows: list[float] = []
    for frames in _frames(probe.embedding_dim):
        half = frames[:3]
        if with_peeks:
            for state in (LISTENING, PLAYING):
                probe.peek(half, state)
                probe.peek(frames, state)
                probe.peek(half, state)
            if probe.has_backchannel:
                probe.peek_with_backchannel(half, LISTENING)
                probe.peek_with_backchannel(frames, LISTENING)
        for state in (LISTENING, PLAYING):
            rows[state].append(probe.step(state, frames))
        if probe.has_backchannel:
            bc_rows.append(probe.step_backchannel(frames))
    return rows, np.asarray(bc_rows, dtype=np.float64)


def _rows_array(rows: list[dict[int, float]]) -> np.ndarray:
    keys = sorted(rows[0])
    return np.asarray([[row[key] for key in keys] for row in rows], dtype=np.float64)


def _mutate_state_tree(value) -> None:
    if isinstance(value, np.ndarray):
        value += np.float32(0.25)
    elif isinstance(value, list):
        for item in value:
            _mutate_state_tree(item)
    elif isinstance(value, dict):
        for item in value.values():
            _mutate_state_tree(item)


def _state_tree_equal(left, right) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_state_tree_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (
            isinstance(left, type(right))
            and len(left) == len(right)
            and all(_state_tree_equal(a, b) for a, b in zip(left, right))
        )
    return left == right


class TestProbePeek(unittest.TestCase):
    def assert_rows_bitwise_equal(self, want: list[dict[int, float]], got: list[dict[int, float]], label: str) -> None:
        self.assertEqual(len(want), len(got), label)
        want_arr = _rows_array(want)
        got_arr = _rows_array(got)
        self.assertTrue(np.array_equal(want_arr, got_arr), f"{label}: max diff {np.abs(want_arr - got_arr).max()}")
        self.assertEqual(float(np.abs(want_arr - got_arr).max()), 0.0, label)

    def assert_peek_is_nondestructive(self, bundle_dir: Path) -> None:
        want_rows, want_bc = _run_sequence(bundle_dir, with_peeks=False)
        got_rows, got_bc = _run_sequence(bundle_dir, with_peeks=True)
        for state in (LISTENING, PLAYING):
            self.assert_rows_bitwise_equal(want_rows[state], got_rows[state], state)
        if want_bc.size:
            self.assertTrue(np.array_equal(want_bc, got_bc), f"backchannel: max diff {np.abs(want_bc - got_bc).max()}")
            self.assertEqual(float(np.abs(want_bc - got_bc).max()), 0.0)
        else:
            self.assertEqual(got_bc.size, 0)

    def assert_peek_matches_independent_step(self, bundle_dir: Path) -> None:
        probe = OptionCProbe(bundle_dir)
        reference = OptionCProbe(bundle_dir)
        seq = _frames(probe.embedding_dim, ticks=4, seed=456)
        for frames in seq[:2]:
            for state in (LISTENING, PLAYING):
                probe.step(state, frames)
                reference.step(state, frames)
            if probe.has_backchannel:
                probe.step_backchannel(frames)
                reference.step_backchannel(frames)

        frames = seq[2][:3]
        expected: dict[str, dict[int, float]] = {}
        for state in (LISTENING, PLAYING):
            expected[state] = reference.step(state, frames)
            first = probe.peek(frames, state)
            second = probe.peek(frames, state)
            self.assertEqual(first, expected[state], state)
            self.assertEqual(second, expected[state], state)
        if probe.has_backchannel:
            expected_bc = reference.step_backchannel(frames)
            combined_scores, combined_bc = probe.peek_with_backchannel(frames, LISTENING)
            self.assertEqual(combined_scores, expected[LISTENING])
            self.assertEqual(combined_bc, expected_bc)

    def test_synthetic_gru_ensemble_three_heads_peek_is_nondestructive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_bundle(Path(tmp) / "gru-ensemble", kind="gru", members_per_head=2)
            self.assert_peek_is_nondestructive(bundle)
            self.assert_peek_matches_independent_step(bundle)

    def test_single_mlp_gru_and_tcn_peek_is_nondestructive(self) -> None:
        for kind in ("mlp", "gru", "tcn"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                bundle = write_bundle(Path(tmp) / kind, kind=kind, members_per_head=1)
                self.assert_peek_is_nondestructive(bundle)
                self.assert_peek_matches_independent_step(bundle)

    def test_heterogeneous_ensemble_peek_is_nondestructive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_bundle(Path(tmp) / "mixed", kind="mixed", members_per_head=3)
            self.assert_peek_is_nondestructive(bundle)
            self.assert_peek_matches_independent_step(bundle)

    def test_peek_with_backchannel_returns_none_without_backchannel_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_bundle(Path(tmp) / "plain", kind="gru", members_per_head=1, include_backchannel=False)
            self.assert_peek_is_nondestructive(bundle)
            probe = OptionCProbe(bundle)
            frames = _frames(probe.embedding_dim, ticks=1)[0]
            scores, bc_prob = probe.peek_with_backchannel(frames, LISTENING)
            self.assertIsNone(bc_prob)
            self.assertEqual(scores, probe.step(LISTENING, frames))
            self.assertEqual(set(probe.snapshot_state()), {LISTENING, PLAYING})
            with self.assertRaises(RuntimeError):
                probe.peek_backchannel(frames)

    def test_delta_feature_prev_frame_state_is_not_advanced_by_peek(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_bundle(
                Path(tmp) / "delta",
                kind="gru",
                members_per_head=1,
                feature_mode="pool6_mean_last_delta",
            )
            self.assert_peek_is_nondestructive(bundle)
            self.assert_peek_matches_independent_step(bundle)

    def test_snapshot_state_is_a_deep_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_bundle(Path(tmp) / "snapshot", kind="gru", members_per_head=1)
            probe = OptionCProbe(bundle)
            frames = _frames(probe.embedding_dim, ticks=1, seed=789)[0]
            probe.step(LISTENING, frames)
            before = probe.peek(frames, LISTENING)

            all_states = probe.snapshot_state()
            self.assertEqual(set(all_states), {LISTENING, PLAYING, BACKCHANNEL})
            one_state = probe.snapshot_state(LISTENING)
            self.assertTrue(_state_tree_equal(one_state, probe.clone_state(LISTENING)))
            _mutate_state_tree(one_state)
            self.assertEqual(probe.peek(frames, LISTENING), before)

    @unittest.skipUnless((REAL_BUNDLE / "probe_config.json").is_file() and (REAL_BUNDLE / "probe_weights.npz").is_file(), "real v093 probe bundle is not present")
    def test_real_v093_bundle_peek_is_bitwise_nondestructive(self) -> None:
        self.assert_peek_is_nondestructive(REAL_BUNDLE)
        self.assert_peek_matches_independent_step(REAL_BUNDLE)


class TestTagInstructionsAndProcessing(unittest.TestCase):
    def test_instructions_require_japanese_spoken_first_character(self) -> None:
        for text in (voice_tag_instructions(), motion_tag_instructions()):
            self.assertIn("最初の 1 文字目", text)
            self.assertIn("日本語の話し言葉", text)
            self.assertIn("冒頭", text)
            self.assertIn("置かない", text)
            for banned in ("ノイズ", "通信", "AI", "バグ"):
                self.assertNotIn(banned, text)
        self.assertNotIn("返事の頭に 1 語", voice_tag_instructions())

    def test_existing_tag_extraction_voice_strip_and_scope_carrier_surfaces(self) -> None:
        clean, motions = extract_avatar_tags("[motion:smile][cheerful]本文")
        self.assertEqual(clean, "[cheerful]本文")
        self.assertEqual(motions, ["smile"])
        self.assertEqual(strip_voice_tags("<quick gasp>本文<slow>ゆっくり</slow>"), "本文ゆっくり")

        carrier = ScopeCarrier()
        self.assertEqual(carrier.carry("<slow>第一段"), "<slow>第一段</slow>")
        self.assertEqual(carrier.carry("第二段</slow>"), "<slow>第二段</slow>")
        self.assertEqual(carrier.carry("本文"), "本文")

    def test_strip_all_tags_removes_square_motion_angle_and_scoped_tags(self) -> None:
        text = "[cheerful]やったね。[motion:smile]<slow>ゆっくり</slow><quick gasp><soft breathy chuckle>"
        self.assertEqual(strip_all_tags(text), "やったね。ゆっくり")

    def test_prepare_speech_normalizes_angle_tags_and_preserves_scoped_tags(self) -> None:
        text = "[cheerful]やったね。[motion:smile]<slow>ゆっくり</slow><quick gasp><soft breathy chuckle>"
        speech, instructions = prepare_speech(text, apply_readings=False)
        self.assertEqual(speech, "[cheerful]やったね。<slow>ゆっくり</slow>[quick gasp][soft breathy chuckle]")
        self.assertEqual(instructions, "親しみやすく明るい声で話す")

        stripped, stripped_instructions = prepare_speech(text, apply_readings=False, keep_voice_tags=False)
        self.assertEqual(stripped, "やったね。ゆっくり")
        self.assertEqual(stripped_instructions, "親しみやすく明るい声で話す")


if __name__ == "__main__":
    unittest.main()
