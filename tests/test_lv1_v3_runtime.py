"""Gate 0 unit tests for Protocol v3, VAD-less 2-state Lv.1 runtime, and Shadow VAD ban."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tofu_llm.demo.lv1_session import ACTION_TO_ID, Lv1DuplexSessionManager
from tofu_llm.demo.session import SentenceCutter
from tofu_llm.runtime.llama_lv1 import (
    AUDIO_END_TOKEN_ID,
    AUDIO_START_TOKEN_ID,
    CHANNEL_END_TOKEN_ID,
    Lv1StreamingEngine,
)


class ScriptedV3Engine:
    """In-memory engine fake capturing exact KV positions, pushed PCM, and logit biases."""

    def __init__(self, script: list[str], n_ctx: int = 4096) -> None:
        self.cfg = SimpleNamespace(model_path="fake.gguf", n_ctx=n_ctx, max_audio_span_tokens=500)
        self.media_marker = "<__media__>"
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._script = list(script)
        self.decoded_texts: list[str] = []
        self.decoded_token_batches: list[list[int]] = []
        self.pushed_pcm_chunks: list[np.ndarray] = []
        self.rollbacks: list[int] = []
        self.rewinds: list[tuple[int, str]] = []
        self.resets: list[tuple[int, str, int]] = []
        self.seen_logit_biases: list[dict[int, float] | None] = []

    def reset(self) -> None:
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        self.rollbacks.append(pos)
        self.cur_pos = pos

    def decode_tokens(self, tokens: list[int], compute_last_logits: bool = False) -> int:
        self.decoded_token_batches.append(list(tokens))
        self.cur_pos += len(tokens)
        return len(tokens)

    def decode_text(
        self, text: str, add_special: bool = False, parse_special: bool = True, compute_last_logits: bool = False
    ) -> int:
        self.decoded_texts.append(text)
        n = max(1, len(text) // 6)
        self.cur_pos += n
        return n

    def begin_audio_span(self, prefix_text: str = "") -> int:
        self.in_audio_span = True
        self.audio_span_tokens = 0
        n = self.decode_text(prefix_text) if prefix_text else 0
        self.cur_pos += 1
        return n + 1

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int:
        arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        self.pushed_pcm_chunks.append(arr.copy())
        n = max(1, int(arr.size // 640))
        self.cur_pos += n
        self.audio_span_tokens += n
        return n

    def split_audio_span_if_needed(self) -> bool:
        if self.in_audio_span and self.audio_span_tokens >= self.cfg.max_audio_span_tokens:
            self.decode_tokens([AUDIO_END_TOKEN_ID, AUDIO_START_TOKEN_ID])
            self.audio_span_tokens = 0
            return True
        return False

    def end_audio_span(self, suffix_text: str = "", compute_last_logits: bool = True) -> int:
        self.in_audio_span = False
        n = 1 + (self.decode_text(suffix_text) if suffix_text else 0)
        self.cur_pos += 1
        return n

    def rollback_to_audio_span(self, pos: int) -> None:
        self.rollback(pos)
        self.in_audio_span = True

    def reset_audio_span_with_lookback(self, span_start_pos: int, prefix_text: str, lookback_pcm=None) -> int:
        lb_len = int(len(lookback_pcm)) if lookback_pcm is not None else 0
        self.resets.append((span_start_pos, prefix_text, lb_len))
        self.rollback(span_start_pos)
        self.in_audio_span = False
        n = self.begin_audio_span(prefix_text)
        if lookback_pcm is not None and len(lookback_pcm) >= 640:
            n += self.push_audio_pcm(lookback_pcm, flush_pad=False)
        return n

    def rewind_and_recommit_turn(self, turn_start_pos: int, replacement_text: str) -> int:
        self.rewinds.append((turn_start_pos, replacement_text))
        self.rollback(turn_start_pos)
        self.in_audio_span = False
        return self.decode_text(replacement_text)

    def generate_stream(self, max_new_tokens: int = 192, logit_bias=None, **kwargs):
        self.seen_logit_biases.append(logit_bias)
        raw = self._script.pop(0)
        for i, ch in enumerate(raw):
            self.cur_pos += 1
            yield i + 200, ch


def test_vadless_idle_eviction_and_lookback() -> None:
    # 5 probes at 0.6s intervals -> 3.0s exceeds idle_evict_seconds=2.0 -> full eviction with 0.4s lookback
    eng = ScriptedV3Engine(
        script=[
            "<channel|><unused3>",
            "<channel|><unused3>",
            "<channel|><unused3>",
            "<channel|><unused3>",
            "<channel|><unused3>",
        ]
    )
    mgr = Lv1DuplexSessionManager(engine=eng)
    mgr.config.tts_backend = "off"
    mgr.config.auto_summary_reset = False
    mgr.config.probe_interval_s = 0.6
    mgr.config.idle_evict_seconds = 2.0
    mgr.config.lookback_seconds = 0.4
    events: list[dict] = []

    async def emit(m: dict) -> None:
        events.append(m)

    async def run() -> None:
        # Feed 15 x 200ms digital-zero chunks (total 3.0s -> 5 probes)
        chunk = np.zeros(3200, dtype=np.float32)
        for _ in range(15):
            await mgr.feed_continuous_pcm(chunk, emit=emit, playing_at=None)

    asyncio.run(run())
    mgr.close()

    probe_events = [e for e in events if e["type"] == "probe_result"]
    assert len(probe_events) == 5
    assert all(e["action"] == "idle" for e in probe_events)
    assert any(e["evicted"] is True for e in probe_events)
    # 0.4s lookback = 6400 samples preserved across eviction
    assert any(lb_len == 6400 for _, _, lb_len in eng.resets)
    # In STATE_IDLE_LISTENING, ACT_YIELD (15) must be masked -100.0 and ACT_SPEAK (12) unmasked
    assert all(b is not None and b.get(ACTION_TO_ID["yield"]) == -100.0 for b in eng.seen_logit_biases)
    assert all(ACTION_TO_ID["speak"] not in (b or {}) for b in eng.seen_logit_biases)
    # Protocol v3: zero VOICE_* tokens emitted anywhere
    assert all("<unused0>" not in t and "<unused1>" not in t and "<unused2>" not in t for t in eng.decoded_texts)


def test_two_state_playing_masks_speak_and_bargein_yield_rewinds_and_refeeds() -> None:
    # Turn 1: speak long reply -> Turn 2: during playback, probe emits ACT_YIELD -> rewind + re-feed PCM
    eng = ScriptedV3Engine(
        script=[
            "<channel|><unused6><unused10>motion:smile<unused11>最初の文です。まだ続きの文があります。",
            "<channel|><unused9>",
        ]
    )
    mgr = Lv1DuplexSessionManager(engine=eng)
    mgr.config.tts_backend = "off"
    mgr.config.auto_summary_reset = False
    mgr.config.probe_interval_s = 0.6
    events: list[dict] = []

    async def emit(m: dict) -> None:
        events.append(m)

    async def run() -> None:
        # 0.6s speech triggers ACT_SPEAK
        for _ in range(3):
            await mgr.feed_continuous_pcm(np.full(3200, 0.05, dtype=np.float32), emit=emit, playing_at=None)

        # Now AI is playing "最初の文です。"; user interrupts with 0.6s distinct PCM (0.25 amplitude)
        bargein_chunk = np.full(3200, 0.25, dtype=np.float32)
        for _ in range(3):
            await mgr.feed_continuous_pcm(bargein_chunk, emit=emit, playing_at="最初の文です。")

    asyncio.run(run())
    mgr.close()

    # Check STATE_PLAYING logit bias masked ACT_SPEAK & ACT_BACKCHANNEL
    playing_bias = eng.seen_logit_biases[1]
    assert playing_bias is not None
    assert playing_bias[ACTION_TO_ID["speak"]] == -100.0
    assert playing_bias[ACTION_TO_ID["backchannel"]] == -100.0
    assert ACTION_TO_ID["yield"] not in playing_bias

    # Check ACT_YIELD triggered KV watermark rewind + re-feed of 3x3200=9600 interrupting samples
    assert len(eng.rewinds) == 1
    _, replacement = eng.rewinds[0]
    assert "最初の文です。……" in replacement
    assert "まだ続きの文があります" not in replacement
    assert any(e["type"] == "barge_in_yield" and e["reinjected_samples"] == 9600 for e in events)
    assert eng.in_audio_span is True
    assert any(np.allclose(arr, 0.25) and arr.size == 9600 for arr in eng.pushed_pcm_chunks)


def test_forked_slot_two_phase_tool_commit() -> None:
    eng = ScriptedV3Engine(
        script=[
            '東京検索\n<channel|><unused8><|tool_call>call:get_current_time{}<tool_call|>',
            '<channel|><unused6>',  # Triggers forked_tool_commit before streaming final reply
            '<channel|><unused6>今は午前中です！',
        ]
    )
    mgr = Lv1DuplexSessionManager(engine=eng)
    mgr.config.tts_backend = "off"
    mgr.config.auto_summary_reset = False
    mgr.config.probe_interval_s = 0.6
    events: list[dict] = []

    async def emit(m: dict) -> None:
        events.append(m)

    async def run() -> None:
        # Probe 1: ACT_LISTEN + speculative tool_call
        for _ in range(3):
            await mgr.feed_continuous_pcm(np.full(3200, 0.05, dtype=np.float32), emit=emit, playing_at=None)
        # Probe 2: ACT_SPEAK triggers 2-phase commit of tool_call + tool_response -> final answer
        for _ in range(3):
            await mgr.feed_continuous_pcm(np.full(3200, 0.05, dtype=np.float32), emit=emit, playing_at=None)

    asyncio.run(run())
    mgr.close()

    assert any("<|tool_call>call:get_current_time{}" in t and "<|tool_response>response:get_current_time" in t for t in eng.decoded_texts)
    assert any(e["type"] == "turn_end" and e["plain_text"] == "今は午前中です！" for e in events)


def test_span_autosplit_and_thought_budget_cap() -> None:
    # 1) 20s span auto-split at max_audio_span_tokens=10
    eng = ScriptedV3Engine(script=[])
    eng.cfg.max_audio_span_tokens = 10
    eng.begin_audio_span("<|turn>user\n")
    eng.push_audio_pcm(np.zeros(640 * 10, dtype=np.float32))
    assert eng.split_audio_span_if_needed() is True
    assert eng.audio_span_tokens == 0
    assert [AUDIO_END_TOKEN_ID, AUDIO_START_TOKEN_ID] in eng.decoded_token_batches

    # 2) thought_budget_cap hard-injects <channel|> (ID 101)
    real_eng = object.__new__(Lv1StreamingEngine)
    real_eng.cur_pos = 0
    real_eng.in_audio_span = False
    real_eng._recent_generated_tokens = []
    real_eng.vocab = None
    real_eng.lib = SimpleNamespace(
        llama=SimpleNamespace(
            llama_vocab_is_eog=lambda _v, tid: tid == 106,
            llama_memory_seq_rm=lambda _m, _s, _p0, _p1: True,
        )
    )
    real_eng.mem = None
    step = {"i": 0}
    # Emits thought tokens 500, 501, 502 forever until <channel|> injected, then emits ACT_IDLE (9) + <turn|> (106)
    decoded_seq: list[int] = []

    def _get_logits() -> np.ndarray:
        arr = np.full(600, -10.0, dtype=np.float32)
        if CHANNEL_END_TOKEN_ID in decoded_seq:
            arr[9 if decoded_seq[-1] == CHANNEL_END_TOKEN_ID else 106] = 10.0
        else:
            arr[500 + (step["i"] % 3)] = 10.0
            step["i"] += 1
        return arr

    real_eng.get_last_logits = _get_logits
    real_eng.token_to_piece = lambda tid, special=True: {101: "<channel|>", 9: "<unused3>"}.get(tid, f"w{tid}")
    real_eng.decode_tokens = lambda toks, compute_last_logits=False: (decoded_seq.extend(toks) or len(toks))

    out = list(
        real_eng.generate_stream(
            max_new_tokens=12,
            temperature=0.0,
            repeat_penalty=1.0,
            stop_on_repetition=False,
            thought_budget_cap=3,
        )
    )
    assert [tid for tid, _ in out] == [500, 501, 502, CHANNEL_END_TOKEN_ID, 9]


def test_sentence_cutter_max_clause_chars() -> None:
    cutter = SentenceCutter(first_comma_min_index=11, max_clause_chars=38)
    long_text = "これは非常に長い文でして、途中で読点によって分割されるべきですが、まだ句点が来ないまま長くなります。"
    out = cutter.push(long_text)
    out.extend(cutter.flush())
    assert len(out) >= 2
    assert all(len(c) <= 38 for c in out)
    assert "".join(out) == long_text


def test_zero_shadow_vad_in_runtime_and_bench() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "src/tofu_llm/demo/lv1_session.py",
        root / "src/tofu_llm/runtime/llama_lv1.py",
        root / "scripts/run_realtime_duplex_bench.py",
    ]
    forbidden = ("rms_thresh", "silero", "webrtcvad", "rms >=", "rms <", "end_quiet_chunks")
    for p in targets:
        text = p.read_text(encoding="utf-8").lower()
        for pat in forbidden:
            assert pat not in text, f"Forbidden Shadow VAD pattern {pat!r} found in {p}"
