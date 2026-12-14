"""Clean-room unit tests for `v09/scripts/eval_gates.py` and `v09/train/merge_and_quantize.py`."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import wave

import numpy as np
import pytest

V09_ROOT = Path(__file__).resolve().parents[1]
V09_SRC = V09_ROOT / "src"
V09_SCRIPTS = V09_ROOT / "scripts"
V09_TRAIN = V09_ROOT / "train"
for p in (V09_SRC, V09_SCRIPTS, V09_TRAIN, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_gates  # noqa: E402
from fsm_harness import AUDIO, TOKEN, StrictKVEngine, pcm_tick  # noqa: E402
import build_eval_review_pack  # noqa: E402
import merge_and_quantize  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    BOA_ID,
    CONTROL_SLOTS,
    EOA_ID,
    EVT_LISTENING,
    EVT_PLAYING,
    TURN_END,
)


def test_clean_room_imports_eval_and_merge() -> None:
    forbidden = {"tofu_llm", "v08", "v08_1"}
    for path in (
        V09_SCRIPTS / "eval_gates.py",
        V09_SCRIPTS / "build_eval_review_pack.py",
        V09_TRAIN / "merge_and_quantize.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Forbidden import {alias.name} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden import {node.module} in {path.name}"


def test_cer_normalization_and_computation() -> None:
    assert eval_gates.normalize_ja_text("「スーパーより、八百屋のほうが安いです！」") == "スーパーより八百屋のほうが安いです"
    rep = eval_gates.compute_cer(
        refs=["スーパーより、八百屋が安い。"],
        hyps=["スーパーより八百屋が安い"],
    )
    assert rep["cer"] == 0.0
    assert rep["total_edits"] == 0

    rep2 = eval_gates.compute_cer(
        refs=["あいうえお"],
        hyps=["あいうかき"],
    )
    assert rep2["total_edits"] == 2
    assert abs(rep2["cer"] - 0.4) < 1e-6


def test_tofulive_output_validation() -> None:
    ok_res = eval_gates.check_tofulive_output(
        text="[motion:smile][playful, teasing] こんにちは、ご学友！",
        token_ids=[300, 301],
        forbidden_set={0, 9, 12},
        is_skip_target=False,
    )
    assert ok_res["leak_count"] == 0
    assert ok_res["has_motion_tag"] is True
    assert ok_res["has_voice_tag"] is True
    assert ok_res["skip_correct"] is True

    bad_res = eval_gates.check_tofulive_output(
        text="<unused6> ◯秘密です",
        token_ids=[12, 500],
        forbidden_set={0, 9, 12},
        is_skip_target=True,
    )
    assert bad_res["leak_count"] == 3  # tid=12, char=◯, <unused6>
    assert bad_res["skip_correct"] is False

    skip_res = eval_gates.check_tofulive_output(
        text="[skip]",
        token_ids=[400],
        forbidden_set={0, 9, 12},
        is_skip_target=True,
    )
    assert skip_res["leak_count"] == 0
    assert skip_res["skip_correct"] is True


def test_grid_search_decision_bias_improves_macro_f1() -> None:
    # Construct validation logits where ACT_SPEAK and ACT_YIELD are systematically under-weighted by -2.5.
    records = [
        {
            "evt_id": EVT_LISTENING,
            "action_id": ACT_SPEAK,
            "logits": {ACT_SPEAK: 1.0, ACT_LISTEN: 2.5, ACT_IDLE: -1.0, ACT_YIELD: -5.0},
        },
        {
            "evt_id": EVT_LISTENING,
            "action_id": ACT_LISTEN,
            "logits": {ACT_SPEAK: -1.0, ACT_LISTEN: 2.5, ACT_IDLE: -1.0, ACT_YIELD: -5.0},
        },
        {
            "evt_id": EVT_LISTENING,
            "action_id": ACT_IDLE,
            "logits": {ACT_SPEAK: -2.0, ACT_LISTEN: 0.0, ACT_IDLE: 1.5, ACT_YIELD: -5.0},
        },
        {
            "evt_id": EVT_PLAYING,
            "action_id": ACT_YIELD,
            "logits": {ACT_SPEAK: -5.0, ACT_LISTEN: 2.5, ACT_IDLE: -1.0, ACT_YIELD: 1.0},
        },
        {
            "evt_id": EVT_PLAYING,
            "action_id": ACT_LISTEN,
            "logits": {ACT_SPEAK: -5.0, ACT_LISTEN: 2.5, ACT_IDLE: -1.0, ACT_YIELD: -1.0},
        },
    ]
    res = eval_gates.grid_search_decision_bias(records)
    assert res["val_metrics"]["macro_f1"] == 1.0
    assert res["val_metrics"]["false_fire_rate"] == 0.0
    assert float(res["decision_bias"][str(ACT_SPEAK)]) >= 1.5
    assert float(res["decision_bias"][str(ACT_YIELD)]) >= 1.5


@dataclass
class _FakeCfg:
    max_audio_span_tokens: int = 500
    n_ctx: int = 8192


class _ReplayFakeEngine:
    """Minimal AudioEngineLike mock that emits scripted decisions per audio span length."""

    def __init__(self, script_by_call: list[list[int]]) -> None:
        self.cfg = _FakeCfg()
        self.vocab_size = 262144
        self._id_to_piece = {
            **CONTROL_SLOTS,
            2: "<bos>",
            100: "<|channel>",
            101: "<channel|>",
            105: "<|turn>",
            106: "<turn|>",
            BOA_ID: "<|audio>",
            AUDIO_PAD_ID: "<|audio|>",
            EOA_ID: "<audio|>",
        }
        self._piece_to_id = {v: k for k, v in self._id_to_piece.items()}
        self._next_id = 300
        for lit in ("\n", "system\n", "user\n", "model\n", "thought\n", "◯", "○", "●"):
            self._intern(lit)
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._script_by_call = list(script_by_call)
        self._sample_idx = -1
        self._tick_idx = 0

    def _intern(self, s: str) -> int:
        if s not in self._piece_to_id:
            tid = self._next_id
            self._next_id += 1
            self._piece_to_id[s] = tid
            self._id_to_piece[tid] = s
        return self._piece_to_id[s]

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        if not text:
            return []
        if text in ("system\n", "user\n", "model\n", "thought\n", "\n"):
            return [self._intern(text)]
        return [self._intern(f"c:{ch}") for ch in text]

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        return self._id_to_piece.get(int(token_id), "")

    def is_eog(self, token_id: int) -> bool:
        return int(token_id) == TURN_END

    def reset(self) -> None:
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._sample_idx += 1
        self._tick_idx = 0

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        self.cur_pos = int(pos)

    def decode_tokens(self, tokens, compute_last_logits: bool = False) -> int:
        self.cur_pos += len(tokens)
        return len(tokens)

    def open_audio_span(self, prefix_ids) -> int:
        self.in_audio_span = True
        self.audio_span_tokens = 0
        self.cur_pos += len(prefix_ids)
        return len(prefix_ids)

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int:
        n = int(pcm_f32.size // AUDIO_FRAME_SAMPLES)
        self.audio_span_tokens += n
        self.cur_pos += n
        return n

    def close_audio_span(self, tail_ids=(), compute_last_logits: bool = True) -> int:
        self.in_audio_span = False
        self.cur_pos += len(tail_ids)
        return len(tail_ids)

    def get_last_logits(self) -> np.ndarray:
        lg = np.full(self.vocab_size, -20.0, dtype=np.float32)
        seq = self._script_by_call[self._sample_idx]
        dec = seq[min(self._tick_idx, len(seq) - 1)]
        self._tick_idx += 1
        lg[int(dec)] = 5.0
        return lg


def _write_wav_16k(path: Path, n_samples: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.zeros(n_samples, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def test_evaluate_streaming_replay_gate25_metrics(tmp_path: Path) -> None:
    wav_dir = tmp_path / "wavs"
    _write_wav_16k(wav_dir / "spk.wav", 16000)     # 4.17 ticks -> 5 ticks
    _write_wav_16k(wav_dir / "lst.wav", 11520)     # 3 ticks
    _write_wav_16k(wav_dir / "idl.wav", 11520)     # 3 ticks
    _write_wav_16k(wav_dir / "yld.wav", 7680)      # 2 ticks
    _write_wav_16k(wav_dir / "ply.wav", 7680)      # 2 ticks

    eval_records = [
        {
            "id": "s1",
            "category": "speak",
            "subtype": "speak_tts",
            "evt_id": EVT_LISTENING,
            "action_id": ACT_SPEAK,
            "audio_path": "wavs/spk.wav",
            "meta": {"lead_in_ms": 100.0, "speech_dur_ms": 700.0},
        },
        {
            "id": "l1",
            "category": "listen",
            "subtype": "listen_mid_tts",
            "evt_id": EVT_LISTENING,
            "action_id": ACT_LISTEN,
            "audio_path": "wavs/lst.wav",
            "meta": {},
        },
        {
            "id": "i1",
            "category": "idle",
            "subtype": "idle_listening",
            "evt_id": EVT_LISTENING,
            "action_id": ACT_IDLE,
            "audio_path": "wavs/idl.wav",
            "meta": {},
        },
        {
            "id": "y1",
            "category": "yield",
            "subtype": "yield_stop",
            "evt_id": EVT_PLAYING,
            "action_id": ACT_YIELD,
            "audio_path": "wavs/yld.wav",
            "meta": {"lead_in_ms": 100.0},
        },
        {
            "id": "p1",
            "category": "play_listen",
            "subtype": "play_bc_short",
            "evt_id": EVT_PLAYING,
            "action_id": ACT_LISTEN,
            "audio_path": "wavs/ply.wav",
            "meta": {},
        },
    ]
    # Scripts for the 5 samples + 1 ambient stream call
    scripts = [
        [ACT_LISTEN, ACT_LISTEN, ACT_LISTEN, ACT_SPEAK],  # s1: fires at tick 3 (960ms -> 160ms after 800ms)
        [ACT_LISTEN, ACT_LISTEN, ACT_LISTEN],             # l1: stays LISTEN
        [ACT_IDLE, ACT_IDLE, ACT_IDLE],                   # i1: stays IDLE
        [ACT_YIELD],                                      # y1: fires at tick 0 (240ms -> 140ms after 100ms)
        [ACT_LISTEN, ACT_LISTEN],                         # p1: stays LISTEN
        [ACT_IDLE],                                       # ambient stream: always IDLE
    ]
    eng = _ReplayFakeEngine(scripts)
    report = eval_gates.evaluate_streaming_replay(
        eng,
        eval_records,
        v09_root=tmp_path,
        decision_bias={ACT_SPEAK: 0.0, ACT_LISTEN: 0.0, ACT_IDLE: 0.0, ACT_YIELD: 0.0},
        ambient_target_seconds=2.4,
    )
    assert report["classification"]["macro_f1"] == 1.0
    assert report["gate2_pass"] is True
    assert report["gate2_5"]["mid_speech_false_interrupt_rate"] == 0.0
    assert report["gate2_5"]["speak_latency_median_ms"] == 160.0
    assert report["gate2_5"]["ambient_false_fires"] == 0
    assert report["gate2_5"]["yield_recall"] == 1.0
    assert report["gate2_5"]["yield_stop_latency_median_ms"] == 140.0
    assert report["gate2_5"]["playing_listen_passthrough_rate"] == 1.0


def test_gate3_comparison_markdown() -> None:
    q4_0 = {
        "gate0": {"probe_latency_240ms": {"median_ms": 21.5}, "vram_co_resident": {"used_mib": 11800}},
        "gate1": {"common_voice_ja": {"cer": 0.045, "cer_delta_pt": 0.3}, "tofulive": {"total_leaks": 0, "skip_accuracy": 0.9}},
        "gate2": {"classification": {"macro_f1": 0.89, "per_class": {"ACT_SPEAK": {"f1": 0.9}}}, "gate2_5": {"yield_recall": 0.92}, "gate2_pass": True},
    }
    q4_km = {
        "gate0": {"probe_latency_240ms": {"median_ms": 24.0}, "vram_co_resident": {"used_mib": 13400}},
        "gate1": {"common_voice_ja": {"cer": 0.042, "cer_delta_pt": 0.0}, "tofulive": {"total_leaks": 0, "skip_accuracy": 0.95}},
        "gate2": {"classification": {"macro_f1": 0.91, "per_class": {"ACT_SPEAK": {"f1": 0.92}}}, "gate2_5": {"yield_recall": 0.94}, "gate2_pass": True},
    }
    md, summary = eval_gates.build_gate3_comparison_md(q4_0, q4_km)
    assert "| Metric | Q4_0 | Q4_K_M |" in md
    assert "11800" in md and "13400" in md
    assert len(summary["rows"]) > 10


def test_merge_build_calibration_file_and_resolve_bin(tmp_path: Path) -> None:
    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text(
        json.dumps(
            {
                "system_text": "トウフのシステムプロンプト",
                "history": [{"user_text": "こんにちは", "ai_text": "こんにちは！"}],
                "heard_text": "今日の天気は？",
                "response_text": "[motion:smile] いい天気ですね！",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    calib = tmp_path / "calib.txt"
    n_bytes = merge_and_quantize.build_calibration_file(val_jsonl, calib, min_bytes=4096)
    assert n_bytes >= 4096
    content = calib.read_text(encoding="utf-8")
    assert "[motion:smile]" in content
    assert "今日の天気は？" in content

    bin_path = merge_and_quantize._resolve_llama_bin(tmp_path, "llama-imatrix")
    assert bin_path.name == "llama-imatrix"


def test_streaming_val_calibration_selects_hysteresis_and_bias() -> None:
    def _lg(s: float, l: float, i: float, y: float) -> dict[int, float]:
        return {ACT_SPEAK: s, ACT_LISTEN: l, ACT_IDLE: i, ACT_YIELD: y}

    # Construct trajectories where single-tick ACT_SPEAK / ACT_YIELD spikes appear mid-speech / backchannel,
    # so confirm_ticks >= 2 eliminates false fires while keeping true end-of-speech / barge-in accurate.
    trajs = [
        {
            "id": "v_spk",
            "category": "speak",
            "subtype": "speak_tts",
            "evt_id": EVT_LISTENING,
            "action_id": ACT_SPEAK,
            "lead_in_ms": 0.0,
            "speech_dur_ms": 480.0,
            "total_ms": 960.0,
            "measured_pause_ms": 480.0,
            "tick_logits": [
                _lg(-1.0, 2.0, -2.0, -5.0),
                _lg(-1.0, 2.0, -2.0, -5.0),
                _lg(2.5, 0.5, -2.0, -5.0),
                _lg(3.0, 0.0, -2.0, -5.0),
            ],
        },
        {
            "id": "v_lst",
            "category": "listen",
            "subtype": "listen_mid_tts",
            "evt_id": EVT_LISTENING,
            "action_id": ACT_LISTEN,
            "lead_in_ms": 0.0,
            "speech_dur_ms": 720.0,
            "total_ms": 720.0,
            "measured_pause_ms": 0.0,
            "tick_logits": [
                _lg(-1.0, 2.0, -2.0, -5.0),
                _lg(2.1, 2.0, -2.0, -5.0),  # 1-tick transient SPEAK blip!
                _lg(-1.0, 2.0, -2.0, -5.0),
            ],
        },
        {
            "id": "v_idl",
            "category": "idle",
            "subtype": "idle_listening",
            "evt_id": EVT_LISTENING,
            "action_id": ACT_IDLE,
            "lead_in_ms": 0.0,
            "speech_dur_ms": 0.0,
            "total_ms": 720.0,
            "measured_pause_ms": 720.0,
            "tick_logits": [
                _lg(-2.0, 1.1, 1.0, -5.0),  # 1-tick transient LISTEN blip!
                _lg(-2.0, -1.0, 2.0, -5.0),
                _lg(-2.0, -1.0, 2.0, -5.0),
            ],
        },
        {
            "id": "v_yld",
            "category": "yield",
            "subtype": "yield_stop",
            "evt_id": EVT_PLAYING,
            "action_id": ACT_YIELD,
            "lead_in_ms": 0.0,
            "speech_dur_ms": 480.0,
            "total_ms": 480.0,
            "measured_pause_ms": 0.0,
            "tick_logits": [
                _lg(-5.0, 0.5, -2.0, 2.5),
                _lg(-5.0, 0.0, -2.0, 3.0),
            ],
        },
        {
            "id": "v_ply",
            "category": "play_listen",
            "subtype": "play_bc_short",
            "evt_id": EVT_PLAYING,
            "action_id": ACT_LISTEN,
            "lead_in_ms": 0.0,
            "speech_dur_ms": 480.0,
            "total_ms": 480.0,
            "measured_pause_ms": 0.0,
            "tick_logits": [
                _lg(-5.0, 2.0, -2.0, 2.1),  # 1-tick transient YIELD blip!
                _lg(-5.0, 2.0, -2.0, -1.0),
            ],
        },
    ]
    amb_logits = [_lg(-2.0, 1.1, 1.0, -5.0), _lg(-2.0, -1.0, 2.0, -5.0)] * 5
    res = eval_gates.grid_search_streaming_params(trajs, amb_logits)
    g25 = res["val_metrics"]["gate2_5"]
    assert g25["mid_speech_false_interrupt_rate"] == 0.0
    assert g25["ambient_false_fire_per_min"] == 0.0
    assert g25["yield_recall"] == 1.0
    assert g25["playing_listen_passthrough_rate"] == 1.0


def test_build_eval_review_pack_outputs_and_zip(tmp_path: Path) -> None:
    pack_dir = tmp_path / "pack"
    audio_dir = pack_dir / "audio"
    audio_dir.mkdir(parents=True)
    _write_wav_16k(audio_dir / "s1.wav", 16000)

    rows = [
        {
            "id": "s1",
            "category": "common_voice_ja",
            "subtype": "headset_clean",
            "evt": "EVT_LISTENING",
            "true_action": "ACT_SPEAK",
            "pred_action": "ACT_SPEAK",
            "pass": True,
            "ticks": ["ACT_LISTEN", "ACT_SPEAK"],
            "duration_ms": 1000.0,
            "history": [{"user_text": "こんにちは", "ai_text": "やあ！"}],
            "heard_text": "今日の天気は？",
            "full_text": "今日の天気は？",
            "reply_text": "[motion:smile] いい天気ですよ！",
            "forced_reply_preview": False,
            "hyp_raw": "今日の天気は",
            "hyp_duplex": "いい天気",
            "cer_raw": 0.0,
            "cer_duplex": 0.8,
            "audio_rel": "audio/s1.wav",
        }
    ]
    (pack_dir / "conversations.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    build_eval_review_pack.write_review_html(rows, pack_dir / "review.html")
    build_eval_review_pack.write_conversations_md(rows, None, pack_dir / "conversations.md")
    build_eval_review_pack.write_review_prompt_md(len(rows), pack_dir / "REVIEW_PROMPT.md")
    zip_path = tmp_path / "out_for_gemini.zip"
    n_files, size_mb = build_eval_review_pack.build_review_zip(pack_dir, zip_path)
    assert n_files == 5
    assert size_mb > 0.0
    assert "./audio/s1.wav" in (pack_dir / "review.html").read_text(encoding="utf-8")
    assert "[motion:smile]" in (pack_dir / "conversations.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "onset,speak,script,expected",
    [
        (1, 1, [ACT_LISTEN, ACT_IDLE, ACT_IDLE], ACT_LISTEN),
        (2, 1, [ACT_LISTEN, ACT_IDLE, ACT_IDLE], ACT_IDLE),  # one blip is never latched
        (2, 1, [ACT_LISTEN, ACT_IDLE, ACT_LISTEN], ACT_IDLE),  # nor are two separate blips
        (2, 1, [ACT_LISTEN, ACT_LISTEN, ACT_IDLE], ACT_LISTEN),
        (1, 2, [ACT_SPEAK, ACT_IDLE, ACT_IDLE], ACT_IDLE),  # unconfirmed SPEAK commits nothing
        (1, 2, [ACT_SPEAK, ACT_SPEAK, ACT_IDLE], ACT_SPEAK),
    ],
)
def test_clips_are_scored_by_confirmed_fsm_outcomes(
    tmp_path: Path, onset: int, speak: int, script: list[int], expected: int
) -> None:
    """Offline calibration and streaming replay must agree, and neither may count a lone blip."""
    _write_wav_16k(tmp_path / "wavs" / "a.wav", 11520)
    record = {"id": "a", "category": "idle", "evt_id": EVT_LISTENING, "action_id": expected, "audio_path": "wavs/a.wav"}
    report = eval_gates.evaluate_streaming_replay(
        _ReplayFakeEngine([script]),
        [record],
        v09_root=tmp_path,
        decision_bias={},
        ambient_target_seconds=0.0,
        speech_onset_confirm_ticks=onset,
        speak_confirm_ticks=speak,
    )
    assert report["samples"][0]["pred_action"] == expected

    logits = [{t: (5.0 if t == d else -5.0) for t in eval_gates.DECISION_CLASSES} for d in script]
    traj = {"evt_id": EVT_LISTENING, "action_id": expected, "tick_logits": logits}
    sim = eval_gates.simulate_streaming_fsm_on_trajectories(
        [traj], [], {}, speech_onset_confirm_ticks=onset, speak_confirm_ticks=speak
    )
    assert sim["classification"]["accuracy"] == 1.0


class _StrictReplayEngine(StrictKVEngine):
    """Strict KV bookkeeping, answering IDLE once scripted decisions run out.

    Like llama.cpp, and unlike the base fake, the last logits stay readable after a rollback.
    """

    def close_audio_span(self, tail_ids=(), compute_last_logits: bool = True) -> int:
        if compute_last_logits and not self.decisions:
            self.decisions.append(ACT_IDLE)
        n = super().close_audio_span(tail_ids, compute_last_logits=compute_last_logits)
        if compute_last_logits:
            self.kept_logits = super().get_last_logits()
        return n

    def get_last_logits(self) -> np.ndarray:
        return self.kept_logits.copy()


def _write_tone_wav(path: Path, n_frames: int, counter: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (pcm_tick(counter, n_frames) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())


def _multi_turn_record(root: Path, evt_id: int) -> dict:
    _write_tone_wav(root / "h1.wav", 7, 1)
    _write_tone_wav(root / "h2.wav", 9, 2)
    _write_tone_wav(root / "now.wav", 12, 3)
    history = [
        {"user_text": "いち", "ai_text": "はい"},
        {"user_text": None, "user_audio_path": "h1.wav", "user_audio_n_tokens": 7, "ai_text": "うん"},
        {"user_text": "に", "ai_text": "ええ"},
        {"user_text": None, "user_audio_path": "h2.wav", "user_audio_n_tokens": 9, "ai_text": "そう"},
    ]
    return {
        "id": "m1",
        "category": "speak",
        "evt_id": evt_id,
        "action_id": ACT_IDLE,
        "audio_path": "now.wav",
        "history": history,
    }


def _span_event(engine: StrictKVEngine) -> int:
    """Event ID of the newest audio turn in the KV."""
    boa = max(i for i, slot in enumerate(engine.slots) if slot == (TOKEN, BOA_ID))
    return int(engine.slots[boa - 2][1])


@pytest.mark.parametrize("speak_confirm", (1, 3))
@pytest.mark.parametrize("evt_id", (EVT_LISTENING, EVT_PLAYING))
def test_replay_keeps_every_audio_history_turn_as_embeddings(tmp_path: Path, evt_id: int, speak_confirm: int) -> None:
    engine = _StrictReplayEngine()
    report = eval_gates.evaluate_streaming_replay(
        engine,
        [_multi_turn_record(tmp_path, evt_id)],
        v09_root=tmp_path,
        decision_bias={},
        ambient_target_seconds=0.0,
        speak_confirm_ticks=speak_confirm,
    )
    assert engine.violations == [] and engine.literal_pad_decodes == 0
    blocks = engine.audio_blocks()
    # Two spoken history turns plus the live clip; the silence used to commit text turns is gone.
    assert [len(b) for b in blocks[:-1]] == [7, 9]
    assert len(blocks) == 3 and blocks[-1]
    assert _span_event(engine) == evt_id


def test_replay_of_playback_without_history_starts_the_session_playing(tmp_path: Path) -> None:
    _write_tone_wav(tmp_path / "now.wav", 12, 3)
    record = {"id": "p", "evt_id": EVT_PLAYING, "action_id": ACT_IDLE, "audio_path": "now.wav", "history": []}
    engine = _StrictReplayEngine()
    report = eval_gates.evaluate_streaming_replay(
        engine, [record], v09_root=tmp_path, decision_bias={}, ambient_target_seconds=0.0
    )
    sample = report["samples"][0]
    assert (sample["pred_action"], sample["n_ticks"]) == (ACT_IDLE, 2)
    assert engine.violations == [] and _span_event(engine) == EVT_PLAYING
    assert [len(b) for b in engine.audio_blocks()] == [12]
    assert sum(kind == AUDIO for kind, _ in engine.slots) == 12


def test_replay_refuses_audio_history_without_its_wav(tmp_path: Path) -> None:
    record = _multi_turn_record(tmp_path, EVT_LISTENING)
    record["history"][1]["user_audio_path"] = None
    with pytest.raises(ValueError, match="user_audio_path"):
        eval_gates.evaluate_streaming_replay(
            _StrictReplayEngine(), [record], v09_root=tmp_path, decision_bias={}, ambient_target_seconds=0.0
        )


@pytest.mark.parametrize("evt_id", (EVT_LISTENING, EVT_PLAYING))
def test_val_trajectories_probe_every_tick_after_audio_history(tmp_path: Path, evt_id: int) -> None:
    val = tmp_path / "val.jsonl"
    val.write_text(json.dumps(_multi_turn_record(tmp_path, evt_id), ensure_ascii=False) + "\n", encoding="utf-8")
    engine = _StrictReplayEngine()
    trajectories, ambient = eval_gates._collect_val_streaming_trajectories(engine, val, tmp_path)
    assert len(trajectories[0]["tick_logits"]) == 2 and ambient == []
    assert engine.violations == [] and engine.literal_pad_decodes == 0


def _clips() -> list[np.ndarray]:
    return [pcm_tick(i, 6 + i) for i in range(3)]


def test_multi_turn_check_passes_on_the_current_session() -> None:
    engine = _StrictReplayEngine()
    report = eval_gates.check_multi_turn_audio_history(engine, _clips())
    assert report["pass"] is True, report
    assert report["audio_positions_in_kv"] == [6, 13, 21]
    assert engine.violations == [] and engine.decode_tokens.__func__ is StrictKVEngine.decode_tokens


def test_multi_turn_check_fails_when_history_audio_is_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: a session that forgets cached frames re-decodes literal PAD text."""

    class _Forgetful(eval_gates.DuplexSession):
        def enter_playing(self, user_turn_text, user_audio_n_tokens, ai_text, initial_playing_pcm=None):
            super().enter_playing(user_turn_text, user_audio_n_tokens, ai_text, initial_playing_pcm)
            # An equal but distinct object no longer matches the cached frames (pre-6f177c8 behaviour).
            self.history[:] = [replace(turn) for turn in self.history]

    monkeypatch.setattr(eval_gates, "DuplexSession", _Forgetful)
    report = eval_gates.check_multi_turn_audio_history(_StrictReplayEngine(), _clips())
    assert report["pass"] is False and report["literal_pad_decodes"] > 0, report


def test_multi_turn_check_needs_two_clips() -> None:
    assert eval_gates.check_multi_turn_audio_history(_StrictReplayEngine(), _clips()[:1])["pass"] is False


@pytest.mark.parametrize(
    "onset,script,expected",
    [
        (1, [ACT_LISTEN, ACT_IDLE, ACT_IDLE], ACT_LISTEN),
        (2, [ACT_LISTEN, ACT_IDLE, ACT_IDLE], ACT_IDLE),
        (2, [ACT_LISTEN, ACT_IDLE, ACT_LISTEN], ACT_IDLE),
        (2, [ACT_LISTEN, ACT_LISTEN, ACT_IDLE], ACT_LISTEN),
        (2, [ACT_YIELD, ACT_IDLE, ACT_IDLE], ACT_YIELD),
    ],
)
def test_playback_clips_follow_the_runtime_onset_rule(
    tmp_path: Path, onset: int, script: list[int], expected: int
) -> None:
    _write_wav_16k(tmp_path / "wavs" / "a.wav", 11520)
    record = {"id": "a", "evt_id": EVT_PLAYING, "action_id": expected, "audio_path": "wavs/a.wav"}
    report = eval_gates.evaluate_streaming_replay(
        _ReplayFakeEngine([script]),
        [record],
        v09_root=tmp_path,
        decision_bias={},
        ambient_target_seconds=0.0,
        speech_onset_confirm_ticks=onset,
    )
    assert report["samples"][0]["pred_action"] == expected

    logits = [{t: (5.0 if t == d else -5.0) for t in eval_gates.DECISION_CLASSES} for d in script]
    traj = {"evt_id": EVT_PLAYING, "action_id": expected, "tick_logits": logits}
    sim = eval_gates.simulate_streaming_fsm_on_trajectories([traj], [], {}, speech_onset_confirm_ticks=onset)
    assert sim["classification"]["accuracy"] == 1.0

