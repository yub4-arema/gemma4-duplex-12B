"""Clean-room pytest unit test suite for Tofu-LLM v0.8 core infrastructure.

Covers:
  1. v08/src/schema.py          - Rev.2 timing, provenance, causal-reversal, JSONL I/O
  2. v08/src/protocol.py        - Protocol v3 tokens, text-first <|audio|>, ProtocolV3FSM
  3. v08/scripts/lib_acoustics.py - Zero digital-zero, post-slice reprocessing, demo-only fade
  4. v08/scripts/format_v08_dataset.py - Train/Eval isolation, legacy-zero, CC0 merge, action stats

Strictly isolated from v0.7 packages. Zero Shadow VAD.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_V08_ROOT = _TESTS_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
_SCRIPTS_DIR = _V08_ROOT / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from format_v08_dataset import format_dataset
from lib_acoustics import (
    PROFILES,
    SR,
    apply_playback_yield_fade,
    measure_wav_stats,
    mix_training_turn,
    reprocess_sliced_segment,
)
from protocol import (
    ACT_BACKCHANNEL_ID,
    ACT_IDLE_ID,
    ACT_LISTEN_ID,
    ACT_SPEAK_ID,
    ACT_YIELD_ID,
    AUDIO_TOKEN,
    DecodePhase,
    DuplexState,
    InvalidTransitionError,
    ProtocolV3FSM,
    TAG_END_ID,
    TAG_START_ID,
    THOUGHT_END_ID,
    TOOL_CALL_END_ID,
    TOOL_CALL_START_ID,
    TRAINABLE_PROTOCOL_TOKEN_IDS,
    TURN_END_ID,
    contains_legacy_tokens,
    format_user_turn_text_first,
    validate_text_first_audio_format,
)
from schema import (
    ActionType,
    DialogueSession,
    DialogueTurn,
    EventType,
    LicenseProvenance,
    SplitType,
    TimingAnnotation,
    read_sessions_jsonl,
    write_sessions_jsonl,
)


def _make_turn(
    turn_index: int = 0,
    event_type: EventType = EventType.EVT_LISTENING,
    action: ActionType = ActionType.ACT_SPEAK,
    user_text: str = "今日の天気はどうですか？",
    ai_text: str = "晴れですよ。",
    decision_offset_ms: float | None = 150.0,
    pause_ms: float | None = None,
    playback_fade_ms: float = 0.0,
    is_training_clean: bool = True,
    audio_path: str | None = "data/wav/sample.wav",
) -> DialogueTurn:
    return DialogueTurn(
        turn_index=turn_index,
        event_type=event_type,
        action=action,
        user_text=user_text,
        ai_text=ai_text,
        timing=TimingAnnotation(
            decision_offset_ms=decision_offset_ms,
            pause_ms=pause_ms,
            trim_threshold_db=-36.0,
            edge_margin_ms=30.0,
            snr_db=24.0,
            rt60_ms=180.0,
            playback_fade_ms=playback_fade_ms,
            is_training_clean=is_training_clean,
        ),
        audio_path=audio_path,
    )


def _make_session(
    session_id: str,
    split: SplitType,
    speaker_id: str,
    topic_id: str = "topic_001",
    turns: list[DialogueTurn] | None = None,
    source_dataset: str = "v08_synth_cleanroom",
) -> DialogueSession:
    if turns is None:
        turns = [_make_turn()]
    return DialogueSession(
        session_id=session_id,
        split=split,
        category="short_gap",
        topic_id=topic_id,
        speaker_id=speaker_id,
        license_provenance=LicenseProvenance(
            tts_engine="Irodori-TTS-v5-Small",
            license="MIT",
            commercial_clean=True,
            source_dataset=source_dataset,
            speaker_license="MIT",
        ),
        turns=turns,
    )


# =============================================================================
# 1. schema.py Tests
# =============================================================================
class TestSchemaValidation:
    def test_valid_session_and_jsonl_roundtrip(self, tmp_path: Path) -> None:
        sess = _make_session("sess_001", SplitType.TRAIN, "spk_tr_01")
        assert sess.validate() == []

        out_path = tmp_path / "sessions.jsonl"
        assert write_sessions_jsonl(out_path, [sess], validate=True) == 1
        loaded = read_sessions_jsonl(out_path, validate=True)
        assert len(loaded) == 1
        assert loaded[0].session_id == "sess_001"
        assert loaded[0].turns[0].action == ActionType.ACT_SPEAK

    def test_forbidden_provenance_and_legacy_path_rejected(self) -> None:
        sess = _make_session("sess_bad_prov", SplitType.TRAIN, "spk_tr_01")
        sess.license_provenance.tts_engine = "edge-tts"
        errs = sess.validate()
        assert any("edge-tts" in e for e in errs)

        sess2 = _make_session("sess_bad_path", SplitType.TRAIN, "spk_tr_01")
        sess2.turns[0].audio_path = "data/audio/synth-v07/foo.wav"
        errs2 = sess2.validate()
        assert any("data/audio/synth-" in e for e in errs2)

    def test_timing_bounds_and_causal_reversal_guard(self) -> None:
        # ACT_SPEAK outside [80, 250]ms
        t_slow = _make_turn(action=ActionType.ACT_SPEAK, decision_offset_ms=450.0)
        assert any("outside [80.0, 250.0]" in e for e in t_slow.validate())

        # ACT_LISTEN outside [80, 800]ms
        t_listen_bad = _make_turn(
            action=ActionType.ACT_LISTEN, decision_offset_ms=None, pause_ms=950.0
        )
        assert any("outside [80.0, 800.0]" in e for e in t_listen_bad.validate())

        # Training ACT_YIELD with baked playback fade-out MUST fail
        t_yield_fade = _make_turn(
            turn_index=1,
            event_type=EventType.EVT_PLAYING,
            action=ActionType.ACT_YIELD,
            decision_offset_ms=130.0,
            playback_fade_ms=60.0,
            is_training_clean=True,
        )
        assert any("must NOT bake playback fade-out" in e for e in t_yield_fade.validate())

    def test_evt_playing_turn0_and_tag_tool_guards(self) -> None:
        t_play0 = _make_turn(
            turn_index=0,
            event_type=EventType.EVT_PLAYING,
            action=ActionType.ACT_YIELD,
            decision_offset_ms=120.0,
        )
        assert any("EVT_PLAYING is forbidden on turn_index == 0" in e for e in t_play0.validate())

        t_yield_listen = _make_turn(
            turn_index=1,
            event_type=EventType.EVT_LISTENING,
            action=ActionType.ACT_YIELD,
            decision_offset_ms=120.0,
        )
        assert any("requires event_type == EVT_PLAYING" in e for e in t_yield_listen.validate())

        t_tag_leak = _make_turn()
        t_tag_leak.tags = ["laugh"]
        assert any("available_tags is empty" in e for e in t_tag_leak.validate())


# =============================================================================
# 2. protocol.py (ProtocolV3FSM & Text-First Formatting) Tests
# =============================================================================
class TestProtocolV3:
    def test_reserved_tokens_and_legacy_detection(self) -> None:
        assert TRAINABLE_PROTOCOL_TOKEN_IDS == tuple(range(6, 18))
        assert 0 not in TRAINABLE_PROTOCOL_TOKEN_IDS
        assert 1 not in TRAINABLE_PROTOCOL_TOKEN_IDS
        assert 2 not in TRAINABLE_PROTOCOL_TOKEN_IDS

        assert contains_legacy_tokens("VOICE_SPEAK hello <unused0>") == ["VOICE_SPEAK", "<unused0>"]
        assert contains_legacy_tokens("<unused7> こんにちは\n<|audio|>") == []

    def test_text_first_audio_format(self) -> None:
        formatted = format_user_turn_text_first(EventType.EVT_LISTENING, "[tags: smile]")
        assert formatted.index("<unused7>") < formatted.index(AUDIO_TOKEN)
        assert validate_text_first_audio_format(formatted) == []

        # Audio-first must fail validation
        bad_audio_first = f"{AUDIO_TOKEN}\n<unused7> hello"
        errs = validate_text_first_audio_format(bad_audio_first)
        assert len(errs) >= 1

    def test_duplex_fsm_all_valid_transitions_and_logging(self, caplog: pytest.LogCaptureFixture) -> None:
        fsm = ProtocolV3FSM()
        with caplog.at_level(logging.INFO, logger="v08.protocol"):
            assert fsm.state == DuplexState.IDLE
            fsm.apply_action(ActionType.ACT_IDLE)
            assert fsm.state == DuplexState.IDLE

            fsm.apply_action(ActionType.ACT_LISTEN)
            assert fsm.state == DuplexState.LISTENING

            fsm.apply_action(ActionType.ACT_SPEAK)
            assert fsm.state == DuplexState.SPEAKING

            # Non-interrupting backchannel keeps SPEAKING
            fsm.apply_action(ActionType.ACT_CONTINUE)
            assert fsm.state == DuplexState.SPEAKING
            fsm.apply_action(ActionType.ACT_LISTEN)
            assert fsm.state == DuplexState.SPEAKING

            # Barge-in -> YIELDING -> complete_yield -> LISTENING
            fsm.apply_action(ActionType.ACT_YIELD)
            assert fsm.state == DuplexState.YIELDING
            fsm.complete_yield(DuplexState.LISTENING)
            assert fsm.state == DuplexState.LISTENING

            # Speak -> complete_speaking -> IDLE
            fsm.apply_action(ActionType.ACT_SPEAK)
            fsm.complete_speaking(DuplexState.IDLE)
            assert fsm.state == DuplexState.IDLE

        assert len(fsm.history) == 9
        assert "SPEAKING -> YIELDING" in caplog.text

    def test_duplex_fsm_invalid_transitions_guarded(self) -> None:
        fsm = ProtocolV3FSM()

        # IDLE -> YIELDING forbidden
        with pytest.raises(InvalidTransitionError):
            fsm.transition(DuplexState.YIELDING)
        with pytest.raises(InvalidTransitionError):
            fsm.apply_action(ActionType.ACT_YIELD)
        with pytest.raises(InvalidTransitionError):
            fsm.apply_action(ActionType.ACT_CONTINUE)

        # LISTENING -> YIELDING forbidden
        fsm.apply_action(ActionType.ACT_LISTEN)
        with pytest.raises(InvalidTransitionError):
            fsm.transition(DuplexState.YIELDING)
        with pytest.raises(InvalidTransitionError):
            fsm.apply_action(ActionType.ACT_YIELD)

        # YIELDING -> SPEAKING / YIELDING forbidden
        fsm.apply_action(ActionType.ACT_SPEAK)
        fsm.apply_action(ActionType.ACT_YIELD)
        with pytest.raises(InvalidTransitionError):
            fsm.transition(DuplexState.SPEAKING)
        with pytest.raises(InvalidTransitionError):
            fsm.transition(DuplexState.YIELDING)
        with pytest.raises(InvalidTransitionError):
            fsm.apply_action(ActionType.ACT_SPEAK)

    def test_token_level_fsm_masks_and_phase_transitions(self) -> None:
        vocab_size = 256
        base_logits = np.zeros(vocab_size, dtype=np.float32)

        # Case A: EVT_LISTENING with empty tags/tools
        fsm = ProtocolV3FSM()
        fsm.begin_decode(EventType.EVT_LISTENING, available_tags=(), available_tools=())
        masked_thought = fsm.apply_logit_mask(base_logits)
        assert np.isneginf(masked_thought[ACT_SPEAK_ID])
        assert np.isfinite(masked_thought[THOUGHT_END_ID])

        assert fsm.step_token(THOUGHT_END_ID) == DecodePhase.DECISION
        masked_dec = fsm.apply_logit_mask(base_logits)
        for tid in (ACT_IDLE_ID, ACT_SPEAK_ID, ACT_BACKCHANNEL_ID, ACT_LISTEN_ID):
            assert np.isfinite(masked_dec[tid])
        assert np.isneginf(masked_dec[ACT_YIELD_ID])

        assert fsm.step_token(ACT_SPEAK_ID) == DecodePhase.BODY_SPEAK
        masked_body = fsm.apply_logit_mask(base_logits)
        assert np.isneginf(masked_body[TAG_START_ID])
        assert np.isneginf(masked_body[TOOL_CALL_START_ID])
        with pytest.raises(InvalidTransitionError):
            fsm.step_token(TAG_START_ID)

        # Case B: EVT_PLAYING allows only {9, 14, 15}
        fsm.begin_decode(EventType.EVT_PLAYING, available_tags=("smile",), available_tools=("clock",))
        fsm.step_token(THOUGHT_END_ID)
        masked_play_dec = fsm.apply_logit_mask(base_logits)
        for tid in (ACT_IDLE_ID, ACT_LISTEN_ID, ACT_YIELD_ID):
            assert np.isfinite(masked_play_dec[tid])
        assert np.isneginf(masked_play_dec[ACT_SPEAK_ID])
        assert fsm.step_token(ACT_YIELD_ID) == DecodePhase.DONE

        # Case C: TAG_BODY max_tag_tokens=8 guard & TOOL_CALL return on 49
        fsm.begin_decode(
            EventType.EVT_LISTENING,
            available_tags=("smile",),
            available_tools=("clock",),
            max_tag_tokens=3,
        )
        fsm.step_token(THOUGHT_END_ID)
        fsm.step_token(ACT_SPEAK_ID)
        assert fsm.step_token(TAG_START_ID) == DecodePhase.TAG_BODY
        for _ in range(3):
            fsm.step_token(200)
        masked_tag_limit = fsm.apply_logit_mask(base_logits)
        assert np.isfinite(masked_tag_limit[TAG_END_ID])
        assert np.isneginf(masked_tag_limit[200])
        assert fsm.step_token(TAG_END_ID) == DecodePhase.BODY_SPEAK

        assert fsm.step_token(TOOL_CALL_START_ID) == DecodePhase.TOOL_CALL
        assert fsm.step_token(TOOL_CALL_END_ID) == DecodePhase.BODY_SPEAK
        assert fsm.step_token(TURN_END_ID) == DecodePhase.DONE


# =============================================================================
# 3. lib_acoustics.py Tests
# =============================================================================
class TestLibAcoustics:
    def _sine_speech(self, duration_s: float = 0.6, freq_hz: float = 220.0) -> np.ndarray:
        t = np.arange(int(SR * duration_s), dtype=np.float32) / SR
        return (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

    def test_zero_digital_zero_frames_in_training_mix(self) -> None:
        rng = np.random.default_rng(123)
        speech = self._sine_speech(0.5)
        mixed, meta = mix_training_turn(
            speech=speech,
            lead_ms=120.0,
            trail_ms=180.0,
            profile=PROFILES["laptop_room"],
            rng=rng,
        )
        stats = measure_wav_stats(mixed)
        assert stats["digital_zero_frames"] == 0
        assert stats["digital_zero_ratio"] == 0.0
        assert 15.0 <= meta["snr_db"] <= 35.0
        assert 100.0 <= meta["rt60_ms"] <= 300.0

    def test_post_slice_reprocessing_symmetric_bounds(self) -> None:
        rng = np.random.default_rng(456)
        full_speech = self._sine_speech(1.0)
        sliced = full_speech[: int(SR * 0.45)]  # abrupt mid-utterance slice
        reproc, th_db, mg_ms = reprocess_sliced_segment(sliced, rng)
        assert reproc.size > 0
        assert np.all(np.isfinite(reproc))
        assert -45.0 <= th_db <= -30.0
        assert 20.0 <= mg_ms <= 50.0
        # Micro-fade prevents hard DC click at boundary
        assert abs(float(reproc[-1])) < 0.05

    def test_demo_only_yield_fade_separated_from_training(self) -> None:
        rng = np.random.default_rng(789)
        echo_wav = self._sine_speech(1.2, freq_hz=330.0)
        user_wav = self._sine_speech(0.2, freq_hz=200.0)

        # Training mix does NOT fade echo_src
        train_wav, _ = mix_training_turn(
            speech=user_wav,
            lead_ms=20.0,
            trail_ms=140.0,
            profile=PROFILES["headset_clean"],
            rng=rng,
            echo_src=echo_wav,
            echo_snr_db=6.0,
        )
        tail_rms_train = float(np.sqrt(np.mean(train_wav[-int(SR * 0.05) :] ** 2)))
        assert tail_rms_train > 0.005

        # Demo-only playback fade applies 40-80ms cosine ramp ending near zero
        trigger_sample = int(SR * 0.5)
        faded = apply_playback_yield_fade(
            echo_wav,
            yield_trigger_sample=trigger_sample,
            fade_ms=60.0,
            simulated_latency_ms=100.0,
        )
        expected_len = trigger_sample + int(SR * 0.10) + int(SR * 0.06)
        assert len(faded) == expected_len
        assert abs(float(faded[-1])) < 1e-4


# =============================================================================
# 4. format_v08_dataset.py Tests
# =============================================================================
class TestFormatV08Dataset:
    def test_format_merges_synth_and_cc0_and_counts_actions(self, tmp_path: Path) -> None:
        synth_sessions = [
            _make_session(
                "tr_s1",
                SplitType.TRAIN,
                "spk_tr_01",
                topic_id="t1",
                turns=[
                    _make_turn(0, EventType.EVT_LISTENING, ActionType.ACT_SPEAK, decision_offset_ms=140.0),
                    _make_turn(
                        1,
                        EventType.EVT_PLAYING,
                        ActionType.ACT_YIELD,
                        ai_text="",
                        decision_offset_ms=120.0,
                    ),
                ],
            ),
            _make_session(
                "tr_s2",
                SplitType.TRAIN,
                "spk_tr_02",
                topic_id="t2",
                turns=[
                    _make_turn(
                        0,
                        EventType.EVT_LISTENING,
                        ActionType.ACT_LISTEN,
                        ai_text="",
                        decision_offset_ms=None,
                        pause_ms=180.0,
                    ),
                    _make_turn(
                        1,
                        EventType.EVT_PLAYING,
                        ActionType.ACT_CONTINUE,
                        ai_text="",
                        decision_offset_ms=None,
                    ),
                ],
            ),
            _make_session(
                "val_s1",
                SplitType.VAL,
                "spk_tr_03",
                topic_id="t3",
                turns=[
                    _make_turn(0, EventType.EVT_IDLE, ActionType.ACT_IDLE, ai_text="", decision_offset_ms=None)
                ],
            ),
            _make_session(
                "ev_s1",
                SplitType.EVAL_SYNTH_OOD,
                "spk_ev_01",
                topic_id="t_ev1",
                turns=[_make_turn(0, EventType.EVT_LISTENING, ActionType.ACT_SPEAK, decision_offset_ms=150.0)],
            ),
        ]
        cc0_anchor_sessions = [
            _make_session(
                "cc0_tr_1",
                SplitType.TRAIN,
                "spk_cc0_01",
                topic_id="t_cc0",
                source_dataset="mozilla_common_voice_ja_cc0",
                turns=[_make_turn(0, EventType.EVT_LISTENING, ActionType.ACT_SPEAK, decision_offset_ms=160.0)],
            )
        ]

        synth_path = tmp_path / "synth.jsonl"
        cc0_path = tmp_path / "cc0.jsonl"
        out_dir = tmp_path / "formatted"
        write_sessions_jsonl(synth_path, synth_sessions, validate=True)
        write_sessions_jsonl(cc0_path, cc0_anchor_sessions, validate=True)

        report = format_dataset(
            synth_paths=[synth_path],
            real_anchor_paths=[cc0_path],
            output_dir=out_dir,
            strict=True,
        )
        assert report["passed"] is True
        assert report["legacy_token_hits"] == 0
        assert report["leaks"]["train_eval_speaker_overlap"] == []
        assert report["leaks"]["train_eval_session_overlap"] == []

        tot = report["action_distribution"]["total"]
        assert tot == {
            "ACT_SPEAK": 3,
            "ACT_LISTEN": 1,
            "ACT_YIELD": 1,
            "ACT_CONTINUE": 1,
            "ACT_IDLE": 1,
        }

        assert (out_dir / "train_v08.jsonl").exists()
        assert (out_dir / "val_v08.jsonl").exists()
        assert (out_dir / "eval_v08.jsonl").exists()

        # Verify text-first <|audio|> in written JSONL
        first_rec = json.loads((out_dir / "train_v08.jsonl").read_text(encoding="utf-8").splitlines()[0])
        user_msg = [m for m in first_rec["messages"] if m["role"] == "user"][0]
        assert validate_text_first_audio_format(user_msg["text"]) == []

    def test_format_blocks_speaker_and_session_leak(self, tmp_path: Path) -> None:
        # Speaker leak: spk_shared in both TRAIN and EVAL
        leaky = [
            _make_session("s_train", SplitType.TRAIN, "spk_shared", topic_id="t1"),
            _make_session("s_eval", SplitType.EVAL_SYNTH_OOD, "spk_shared", topic_id="t2"),
        ]
        p = tmp_path / "leaky.jsonl"
        write_sessions_jsonl(p, leaky, validate=True)

        with pytest.raises(ValueError, match="speaker_id leak"):
            format_dataset(synth_paths=[p], output_dir=tmp_path / "out_leak", strict=True)

        # Duplicate session_id across TRAIN and EVAL
        dup = [
            _make_session("same_sid", SplitType.TRAIN, "spk_a", topic_id="t1"),
            _make_session("same_sid", SplitType.EVAL_SYNTH_OOD, "spk_b", topic_id="t2"),
        ]
        p_dup = tmp_path / "dup.jsonl"
        write_sessions_jsonl(p_dup, dup, validate=True)
        with pytest.raises(ValueError, match="session_id"):
            format_dataset(synth_paths=[p_dup], output_dir=tmp_path / "out_dup", strict=True)

    def test_format_blocks_legacy_voice_tokens(self, tmp_path: Path) -> None:
        bad_turn = _make_turn(ai_text="VOICE_SPEAK こんにちは")
        sess = _make_session("s_legacy", SplitType.TRAIN, "spk_tr_01", turns=[bad_turn])
        p = tmp_path / "legacy.jsonl"
        write_sessions_jsonl(p, [sess], validate=True)

        with pytest.raises(ValueError, match="Legacy token"):
            format_dataset(synth_paths=[p], output_dir=tmp_path / "out_legacy", strict=True)
