"""Render Tofu-LLM v0.8 training WAVs (strictly NO yield fade) or --demo-render playback WAVs.

Uses Aratako/Irodori-TTS-v5-Small-Quantized (MIT) via local Irodori-TTS InferenceRuntime
+ v08/scripts/lib_acoustics.py.

CRITICAL SEPARATION:
- Default (Training mode):
    * Exact decision-point cutting (ACT_SPEAK 80-250ms, ACT_LISTEN 80-800ms, ACT_YIELD 80-200ms,
      ACT_CONTINUE 80-250ms decision-point slice matched with ACT_YIELD)
    * Micro anti-click fade (6-12ms) on sliced user audio; ZERO 40-80ms playback fade baked in
    * Symmetric random-threshold edge trimming (-45 to -30 dB, 20-50 ms margin)
    * Low-energy valley snapping + natural tail taper + post-slice reprocessing for ACT_LISTEN
    * Continuous room-tone bed (SNR 15-35 dB) + light RIR (RT60 100-300 ms) + channel degradation
    * Cross-session speaker voice cache (ref_wav + speaker_seed + duration_scale)
    * Incremental per-session JSONL append + existing WAV skip resume (--resume)
    * Periodic CUDA cache cleanup / GC and clean runtime unload() on exit
- --demo-render (Playback/Listening mode ONLY):
    * Renders continuous 2-speaker WAVs into `<output-dir>/demo_renders/`
    * Applies simulated physical latency (250-350 ms) + 40-80 ms cosine fade-out on ACT_YIELD
    * Never overwrites or contaminates training WAVs or metadata JSONL
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from math import gcd
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
_REPO_ROOT = _V08_ROOT.parent
_IRODORI_ROOT = _REPO_ROOT.parent / "Irodori-TTS"
for _p in (_SRC_DIR, _SCRIPT_DIR, _IRODORI_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lib_acoustics import (
    PROFILES,
    SR,
    apply_natural_tail_taper,
    apply_playback_yield_fade,
    apply_synth_rir,
    band_limit,
    cap_trailing_low_energy_ms,
    fade_edges,
    find_low_energy_cut_index,
    generate_room_tone_bed,
    load_pcm16_wav,
    measure_speech_tail_low_ms,
    measure_wav_stats,
    mix_training_turn,
    normalize_leading_edge_symmetric,
    normalize_rms,
    reprocess_sliced_segment,
    save_pcm16_wav,
    trim_tts_edges_symmetric,
)
from schema import (
    ActionType,
    DialogueSession,
    DialogueTurn,
    EventType,
    read_sessions_jsonl,
)

DEFAULT_HF_CKPT = "Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only"
DEFAULT_TOFU_SPEAKER = _REPO_ROOT.parent / "voice" / "tofu-v5.speaker.safetensors"
SPEAKER_ANCHOR_TEXT = "こんにちは、今日はいい天気ですね。少しお話しましょう。"


def load_speaker_map(yaml_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required (`pip install pyyaml`).") from exc
    with yaml_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    spk_map: dict[str, dict[str, Any]] = {}
    for group in ("train_speakers", "eval_speakers"):
        for item in cfg.get(group, []):
            spk_map[str(item["speaker_id"])] = dict(item)
    return spk_map, dict(cfg.get("ai_speaker", {}))


def _sample_duration_scale(spk_meta: dict[str, Any], rng: np.random.Generator) -> float:
    rate_range = spk_meta.get("speaking_rate_range")
    if isinstance(rate_range, (list, tuple)) and len(rate_range) == 2:
        lo, hi = float(rate_range[0]), float(rate_range[1])
        rate = float(rng.uniform(min(lo, hi), max(lo, hi)))
        if rate > 0.0:
            return round(float(np.clip(1.0 / rate, 0.80, 1.25)), 3)
    return 1.0


class IrodoriSynthesizer:
    """Thin wrapper around local Irodori-TTS v5 Small InferenceRuntime."""

    def __init__(self, checkpoint: str = DEFAULT_HF_CKPT, device: str = "cuda", num_steps: int = 12) -> None:
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, download_hf_checkpoint

        self._device = device
        is_cuda = device.startswith("cuda")
        ckpt = download_hf_checkpoint(checkpoint)
        t0 = time.perf_counter()
        self._rt: Any = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=ckpt,
                model_device=device,
                model_precision="bf16" if is_cuda else "fp32",
                codec_device=device,
                codec_precision="bf16" if is_cuda else "fp32",
            )
        )
        self._num_steps = num_steps
        print(f"[render_v08_audio] Irodori-TTS loaded on {device} in {time.perf_counter() - t0:.1f}s", flush=True)

    def synth_raw_16k(
        self,
        text: str,
        voice_caption: str | None,
        style_caption: str,
        ref_embed: Path | None = None,
        ref_wav: Path | None = None,
        seed: int | None = None,
        duration_scale: float = 1.0,
    ) -> np.ndarray:
        from irodori_tts.inference_runtime import SamplingRequest

        # request.py forbids combining voice_caption with ref_embed or ref_wav
        uses_ref = (ref_embed is not None) or (ref_wav is not None)
        req = SamplingRequest(
            text=text,
            voice_caption=None if uses_ref else voice_caption,
            style_caption=style_caption,
            ref_embed=str(ref_embed) if ref_embed is not None else None,
            ref_wav=str(ref_wav) if (ref_embed is None and ref_wav is not None) else None,
            num_steps=self._num_steps,
            seed=int(seed) if seed is not None else None,
            duration_scale=float(np.clip(duration_scale, 0.75, 1.35)),
        )
        res = self._rt.synthesize(req)
        wav = res.audio.detach().float().cpu().numpy()
        if wav.ndim > 1:
            wav = wav.mean(axis=0)
        src_sr = int(res.sample_rate)
        if src_sr != SR:
            g = gcd(src_sr, SR)
            wav = resample_poly(wav, SR // g, src_sr // g).astype(np.float32)
        return wav.astype(np.float32)

    def cleanup_memory(self) -> None:
        gc.collect()
        if self._device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def unload(self) -> None:
        if getattr(self, "_rt", None) is not None:
            try:
                self._rt.unload()
            finally:
                self._rt = None
                self.cleanup_memory()


class DryRunSynthesizer:
    """CPU-only formant-like synthetic placeholder ONLY when --dry-run-synth is explicitly passed."""

    def synth_raw_16k(
        self,
        text: str,
        voice_caption: str | None,
        style_caption: str,
        ref_embed: Path | None = None,
        ref_wav: Path | None = None,
        seed: int | None = None,
        duration_scale: float = 1.0,
    ) -> np.ndarray:
        base_seed = int(seed) if seed is not None else abs(hash((text, voice_caption, style_caption, str(ref_embed), str(ref_wav)))) % (2**31 - 1)
        rng = np.random.default_rng(base_seed % (2**31 - 1))
        rate_scale = float(rng.uniform(0.80, 1.25))
        dur_s = max(0.45, min(9.5, 0.11 * max(len(text), 4) * float(duration_scale) * rate_scale))
        n = int(SR * dur_s)
        t = np.arange(n, dtype=np.float32) / SR
        f0 = float(rng.uniform(115.0, 260.0))
        carrier = (
            0.5 * np.sin(2.0 * np.pi * f0 * t)
            + 0.3 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
            + 0.15 * rng.standard_normal(n)
        ).astype(np.float32)
        # Length-invariant speech-like envelope (35-65ms attack, syllable modulation, 40-75ms release)
        # so onset/tail decay and crest factor do not correlate with total utterance duration.
        syl_hz = float(rng.uniform(3.5, 6.0))
        syl_phase = float(rng.uniform(0.0, 2.0 * np.pi))
        env = (0.72 + 0.28 * np.sin(2.0 * np.pi * syl_hz * t + syl_phase)).astype(np.float32)
        attack_n = min(int(SR * float(rng.uniform(0.035, 0.065))), n // 4)
        release_n = min(int(SR * float(rng.uniform(0.040, 0.075))), n // 4)
        if attack_n > 1:
            env[:attack_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, attack_n, dtype=np.float32)))
        if release_n > 1:
            env[-release_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, release_n, dtype=np.float32)))
        pad = np.zeros(int(SR * 0.08), dtype=np.float32)
        return np.concatenate([pad, carrier * env * 0.25, pad]).astype(np.float32)

    def cleanup_memory(self) -> None:
        gc.collect()

    def unload(self) -> None:
        gc.collect()


class SpeakerVoiceCache:
    """Persistent per-speaker reference WAV cache to preserve speaker identity across turns & sessions."""

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[str, tuple[Path | None, Path | None]] = {}

    def resolve_user_reference(
        self,
        synth: IrodoriSynthesizer | DryRunSynthesizer,
        speaker_id: str,
        spk_meta: dict[str, Any],
    ) -> tuple[Path | None, Path | None]:
        """Return (ref_embed, ref_wav) for speaker_id, synthesizing & caching a deterministic anchor once."""
        if speaker_id in self._mem_cache:
            return self._mem_cache[speaker_id]

        # 1. Explicit ref_embed / ref_audio in speaker_pool_v08.yaml
        cfg_embed = spk_meta.get("ref_embed")
        if cfg_embed:
            p = Path(cfg_embed)
            if not p.is_absolute():
                p = _REPO_ROOT.parent / p
            if p.exists():
                self._mem_cache[speaker_id] = (p, None)
                return p, None

        cfg_audio = spk_meta.get("ref_audio")
        if cfg_audio:
            p = Path(cfg_audio)
            if not p.is_absolute():
                p = _REPO_ROOT.parent / p
            if p.exists():
                self._mem_cache[speaker_id] = (None, p)
                return None, p

        # 2. On-disk cached anchor WAV (shared across shards / resume runs)
        cached_wav = self._cache_dir / f"{speaker_id}.wav"
        if cached_wav.exists() and cached_wav.stat().st_size > 44:
            self._mem_cache[speaker_id] = (None, cached_wav)
            return None, cached_wav

        # 3. Synthesize one clean anchor utterance deterministically using speaker_seed + voice_caption
        voice_cap = str(spk_meta.get("voice_caption", "自然な日本語話者の声"))
        spk_seed = spk_meta.get("speaker_seed")
        anchor_seed = int(spk_seed) if spk_seed is not None else (abs(hash(speaker_id)) % (2**31 - 1))
        anchor_wav = synth.synth_raw_16k(
            text=SPEAKER_ANCHOR_TEXT,
            voice_caption=voice_cap,
            style_caption="自然な日常会話の口調",
            ref_embed=None,
            ref_wav=None,
            seed=anchor_seed,
            duration_scale=1.0,
        )
        save_pcm16_wav(cached_wav, anchor_wav)
        self._mem_cache[speaker_id] = (None, cached_wav)
        return None, cached_wav


SEMANTIC_CUT = os.environ.get("V081_SEMANTIC_CUT", "0") == "1"


def _mora_weight(text: str) -> float:
    """Rough speech-time weight of a text (kana=1, kanji/digit/latin=2, punctuation=0.3)."""
    w = 0.0
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            w += 1.0
        elif ch in "、。,.!?！？…・ー":
            w += 0.3 if ch not in "ー" else 1.0
        elif ch.isspace():
            continue
        else:
            w += 2.0
    return w


def _semantic_cut_ratio(heard: str, full: str) -> float:
    wf = _mora_weight(full)
    return float(np.clip(_mora_weight(heard) / wf, 0.05, 0.99)) if wf > 0 else 0.5


def _slice_playing_window_active_edge(
    user_wav: np.ndarray,
    cut_n: int,
    max_shift_ms: float = 80.0,
    edge_ms: float = 15.0,
    step_ms: float = 5.0,
) -> np.ndarray:
    """Slice a playing-turn window of length cut_n, sliding forward up to max_shift_ms
    if the right edge lands inside a brief post-interjection silence pause (e.g. 'あ、...').
    Applied identically to ACT_YIELD and ACT_CONTINUE.
    """
    n = len(user_wav)
    if n <= cut_n:
        return user_wav
    hop = max(1, int(SR * 0.01))
    rem = n % hop
    padded = (
        np.pad(user_wav.astype(np.float64), (0, hop - rem), mode="constant")
        if rem != 0
        else user_wav.astype(np.float64)
    )
    frm_rms = np.sqrt(np.mean(padded.reshape(-1, hop) ** 2, axis=1))
    p90 = float(np.percentile(frm_rms, 90)) if frm_rms.size else 0.0
    if p90 < 1e-6:
        return user_wav[:cut_n]
    active_thresh = max(0.14 * p90, 1e-5)
    edge_n = max(1, min(cut_n, int(SR * edge_ms / 1000.0)))
    max_shift = min(n - cut_n, int(SR * max_shift_ms / 1000.0))
    step_n = max(1, int(SR * step_ms / 1000.0))

    best_start = 0
    best_edge_rms = -1.0
    for start in range(0, max_shift + 1, step_n):
        seg = user_wav[start : start + cut_n]
        edge_rms = float(np.sqrt(np.mean(seg[-edge_n:].astype(np.float64) ** 2)))
        if edge_rms >= active_thresh:
            return seg
        if edge_rms > best_edge_rms:
            best_edge_rms = edge_rms
            best_start = start
    return user_wav[best_start : best_start + cut_n]


def _load_speak_speech_durations(ref_jsonl: Path | None) -> np.ndarray | None:
    """Load empirical ACT_SPEAK speech-only durations (seconds) from a rendered JSONL for ACT_LISTEN matching."""
    if ref_jsonl is None or not ref_jsonl.exists():
        return None
    durs: list[float] = []
    with ref_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            for t in obj.get("turns", []):
                if t.get("action") != ActionType.ACT_SPEAK.value:
                    continue
                stats = t.get("measured_audio_stats") or {}
                dur_s = stats.get("duration_s")
                if dur_s is None:
                    continue
                lead_ms = float(stats.get("lead_sil_ms", 100.0))
                trail_ms = float(stats.get("trail_sil_ms", 150.0))
                speech_s = max(0.5, float(dur_s) - (lead_ms + trail_ms) / 1000.0)
                durs.append(speech_s)
    if not durs:
        return None
    return np.asarray(durs, dtype=np.float64)


def _render_training_turn(
    synth: IrodoriSynthesizer | DryRunSynthesizer,
    voice_cache: SpeakerVoiceCache,
    sess: DialogueSession,
    turn: DialogueTurn,
    spk_meta: dict[str, Any],
    ai_ref: Path | None,
    ai_fallback_cap: str,
    out_wav: Path,
    rng: np.random.Generator,
    lead_ms: float | None = None,
    speak_dur_pool: np.ndarray | None = None,
) -> None:
    profile = PROFILES.get(sess.acoustic_profile, PROFILES["laptop_room"])
    user_cap = str(spk_meta.get("voice_caption", "自然な日本語話者の声"))
    spk_seed = spk_meta.get("speaker_seed")
    base_spk_seed = int(spk_seed) if spk_seed is not None else int(sess.seed)
    turn_seed = (base_spk_seed + turn.turn_index * 997 + (sess.seed % 100003)) % (2**31 - 1)
    dur_scale = _sample_duration_scale(spk_meta, rng)

    th_db = turn.timing.trim_threshold_db
    mg_ms = turn.timing.edge_margin_ms

    # Resolve consistent speaker reference (cached anchor WAV or explicit ref_embed/ref_audio)
    user_ref_embed: Path | None = None
    user_ref_wav: Path | None = None
    if not (turn.action == ActionType.ACT_IDLE and not turn.user_text.strip()):
        user_ref_embed, user_ref_wav = voice_cache.resolve_user_reference(synth, sess.speaker_id, spk_meta)

    is_midspeech_listen = (
        turn.action == ActionType.ACT_LISTEN
        and turn.timing.pause_ms is not None
        and float(turn.timing.pause_ms) == 0.0
    )

    # 1. Synthesize & symmetrically edge-process user speech
    if turn.action == ActionType.ACT_IDLE and not turn.user_text.strip():
        user_wav = np.zeros(0, dtype=np.float32)
        used_th = float(rng.uniform(-45.0, -30.0)) if th_db is None else float(th_db)
        used_mg = float(rng.uniform(20.0, 50.0)) if mg_ms is None else float(mg_ms)
    elif turn.user_full_text_for_slice and turn.slice_ratio is not None:
        raw_full = synth.synth_raw_16k(
            turn.user_full_text_for_slice,
            user_cap,
            turn.user_style_caption,
            ref_embed=user_ref_embed,
            ref_wav=user_ref_wav,
            seed=turn_seed,
            duration_scale=dur_scale,
        )
        trimmed_full, used_th, used_mg = trim_tts_edges_symmetric(raw_full, rng, threshold_db=th_db, margin_ms=mg_ms)
        hi_cut = max(1, int(len(trimmed_full) * 0.94))
        lo_cut = min(hi_cut, max(int(SR * 0.25), int(len(trimmed_full) * 0.42)))
        if SEMANTIC_CUT:
            # v0.8.1: cut where the *heard text* ends (meaning-based), not at a duration target
            raw_cut_idx = int(np.clip(int(len(trimmed_full) * _semantic_cut_ratio(turn.user_text, turn.user_full_text_for_slice)), int(SR * 0.2), hi_cut))
        elif speak_dur_pool is not None and speak_dur_pool.size > 0:
            target_speech_s = float(speak_dur_pool[int(rng.integers(0, speak_dur_pool.size))])
            raw_cut_idx = int(np.clip(int(SR * target_speech_s), lo_cut, hi_cut))
        else:
            # Fallback without empirical reference: match natural ACT_SPEAK speech duration distribution (no 6.2s cap)
            full_s = len(trimmed_full) / float(SR)
            if full_s >= 3.5:
                target_speech_s = float(np.clip(rng.normal(5.45, 1.15), 2.8, 8.8))
                raw_cut_idx = int(np.clip(int(SR * target_speech_s), lo_cut, hi_cut))
            else:
                eff_ratio = float(np.clip(float(turn.slice_ratio) * 1.32, 0.50, 0.92))
                raw_cut_idx = int(np.clip(int(len(trimmed_full) * eff_ratio), lo_cut, hi_cut))
        if is_midspeech_listen:
            # Plan 3.2 (1): LISTEN probe lands inside active speech (trailing silence 0ms) -> cut at an
            # arbitrary position (no valley snapping) with only a micro anti-click fade.
            if SEMANTIC_CUT:
                mid_idx = raw_cut_idx
            else:
                mid_idx = int(np.clip(int(len(trimmed_full) * float(rng.uniform(0.30, 0.90))), int(SR * 0.4), hi_cut))
            cut_idx = mid_idx
            sliced = fade_edges(trimmed_full[:cut_idx], fade_ms=float(rng.uniform(6.0, 12.0)))
        else:
            # Snap cut position to an active-speech syllable valley with natural falling slope
            cut_idx = find_low_energy_cut_index(trimmed_full, raw_cut_idx, search_window_ms=160.0)
            sliced = apply_natural_tail_taper(trimmed_full[:cut_idx], rng)
        # Mandatory post-slice symmetric edge reprocessing with identical threshold/margin
        user_wav, used_th, used_mg = reprocess_sliced_segment(sliced, rng, threshold_db=used_th, margin_ms=used_mg)
    else:
        raw_user = synth.synth_raw_16k(
            turn.user_text,
            user_cap,
            turn.user_style_caption,
            ref_embed=user_ref_embed,
            ref_wav=user_ref_wav,
            seed=turn_seed,
            duration_scale=dur_scale,
        )
        user_wav, used_th, used_mg = trim_tts_edges_symmetric(raw_user, rng, threshold_db=th_db, margin_ms=mg_ms)

    # Enforce identical leading-edge trim & margin normalization across ACT_SPEAK and ACT_LISTEN
    if user_wav.size > 0:
        user_wav, used_th, used_mg = normalize_leading_edge_symmetric(
            user_wav, rng, threshold_db=used_th, margin_ms=used_mg
        )

    # 2. Optional speaker-leak AI echo during EVT_PLAYING (STRICTLY NO YIELD FADE-OUT!)
    echo_wav: np.ndarray | None = None
    if turn.event_type == EventType.EVT_PLAYING and turn.echo_enabled and turn.ai_prev_playing_text:
        ai_seed = (sess.seed + turn.turn_index * 131 + 777) % (2**31 - 1)
        raw_ai = synth.synth_raw_16k(
            turn.ai_prev_playing_text,
            ai_fallback_cap,
            turn.ai_style_caption,
            ref_embed=ai_ref,
            seed=ai_seed,
            duration_scale=1.0,
        )
        echo_wav, _, _ = trim_tts_edges_symmetric(raw_ai, rng, threshold_db=used_th, margin_ms=used_mg)

    # 3. Exact decision-point cutting per Rev.2 audit
    lead_ms = float(rng.uniform(60.0, 140.0)) if lead_ms is None else float(lead_ms)
    if is_midspeech_listen:
        trail_ms = 0.0
    elif turn.action in (ActionType.ACT_SPEAK, ActionType.ACT_LISTEN):
        target_trail_ms = (
            float(turn.timing.decision_offset_ms or 150.0)
            if turn.action == ActionType.ACT_SPEAK
            else float(turn.timing.pause_ms or 200.0)
        )
        # Symmetrically cap excess trailing low-energy margin inside user_wav so
        # trail_ms = target_trail_ms - tail_low_ms never clamps to 0 with oversized residual silence.
        max_tail_low_ms = min(55.0, max(15.0, target_trail_ms - 15.0))
        user_wav = cap_trailing_low_energy_ms(user_wav, max_tail_low_ms, rng)
        tail_low_ms = measure_speech_tail_low_ms(user_wav)
        trail_ms = max(0.0, target_trail_ms - tail_low_ms)
    elif turn.action in (ActionType.ACT_YIELD, ActionType.ACT_CONTINUE):
        # Strictly identical decision-point cutting path for ACT_YIELD and ACT_CONTINUE.
        # Apply ONLY 6-12ms micro anti-click fade on user cut; ZERO 40-80ms playback fade!
        win_ms = (
            float(turn.timing.decision_offset_ms or 130.0)
            if turn.action == ActionType.ACT_YIELD
            else float(turn.timing.overlap_ms if turn.timing.overlap_ms is not None else 130.0)
        )
        cut_n = max(int(SR * 0.08), int(SR * win_ms / 1000.0))
        if len(user_wav) >= cut_n:
            user_wav = _slice_playing_window_active_edge(user_wav, cut_n, max_shift_ms=160.0, edge_ms=25.0, step_ms=5.0)
            user_wav = fade_edges(user_wav, fade_ms=float(rng.uniform(5.0, 9.0)))
            trail_ms = 0.0
        else:
            user_wav = fade_edges(user_wav, fade_ms=float(rng.uniform(5.0, 9.0)))
            trail_ms = max(0.0, (cut_n - len(user_wav)) / SR * 1000.0)
    else:
        trail_ms = float(turn.timing.pause_ms or 500.0)

    mixed, ac_meta = mix_training_turn(
        speech=user_wav,
        lead_ms=lead_ms,
        trail_ms=trail_ms,
        profile=profile,
        rng=rng,
        snr_db=turn.timing.snr_db,
        rt60_ms=turn.timing.rt60_ms,
        echo_src=echo_wav,
        echo_snr_db=float(turn.echo_snr_db if turn.echo_snr_db is not None else 10.0),
        apply_degradation=True,
        is_playing=(turn.event_type == EventType.EVT_PLAYING),
    )

    save_pcm16_wav(out_wav, mixed)
    turn.audio_path = str(out_wav)
    turn.timing.trim_threshold_db = round(used_th, 2)
    turn.timing.edge_margin_ms = round(used_mg, 1)
    turn.timing.snr_db = ac_meta["snr_db"]
    turn.timing.rt60_ms = ac_meta["rt60_ms"]
    turn.timing.playback_fade_ms = 0.0
    turn.timing.simulated_latency_ms = 0.0
    turn.timing.is_training_clean = True
    turn.measured_audio_stats = measure_wav_stats(mixed)


def _render_demo_session(
    synth: IrodoriSynthesizer | DryRunSynthesizer,
    voice_cache: SpeakerVoiceCache,
    sess: DialogueSession,
    spk_meta: dict[str, Any],
    ai_ref: Path | None,
    ai_fallback_cap: str,
    demo_wav_path: Path,
    simulated_latency_ms: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """DEMO / PLAYBACK RENDERING ONLY: continuous 2-speaker WAV with 40-80ms cosine yield fade."""
    profile = PROFILES.get(sess.acoustic_profile, PROFILES["laptop_room"])
    user_cap = str(spk_meta.get("voice_caption", "自然な日本語話者の声"))
    spk_seed = spk_meta.get("speaker_seed")
    base_spk_seed = int(spk_seed) if spk_seed is not None else int(sess.seed)
    user_ref_embed, user_ref_wav = voice_cache.resolve_user_reference(synth, sess.speaker_id, spk_meta)
    events: list[tuple[int, str, np.ndarray, str]] = []
    cur = int(0.35 * SR)

    for turn in sess.turns:
        turn_seed = (base_spk_seed + turn.turn_index * 997 + (sess.seed % 100003)) % (2**31 - 1)
        dur_scale = _sample_duration_scale(spk_meta, rng)
        if turn.user_text.strip():
            raw_u = synth.synth_raw_16k(
                turn.user_text,
                user_cap,
                turn.user_style_caption,
                ref_embed=user_ref_embed,
                ref_wav=user_ref_wav,
                seed=turn_seed,
                duration_scale=dur_scale,
            )
            u_wav, _, _ = trim_tts_edges_symmetric(raw_u, rng)
        else:
            u_wav = np.zeros(int(0.6 * SR), dtype=np.float32)

        if turn.action == ActionType.ACT_YIELD and events and events[-1][1] == "ai":
            # User barges in mid-AI utterance; apply 40-80ms cosine fade-out + simulated latency to AI track
            prev_start, prev_role, prev_ai_wav, prev_lbl = events[-1]
            barge_offset = min(len(prev_ai_wav) // 2, int(0.85 * SR))
            barge_start = prev_start + barge_offset
            trigger_in_ai = barge_offset + int(SR * float(turn.timing.decision_offset_ms or 130.0) / 1000.0)
            fade_ms = float(rng.uniform(40.0, 80.0))
            faded_ai = apply_playback_yield_fade(
                prev_ai_wav,
                yield_trigger_sample=trigger_in_ai,
                fade_ms=fade_ms,
                simulated_latency_ms=simulated_latency_ms,
            )
            events[-1] = (prev_start, prev_role, faded_ai, f"{prev_lbl} [demo yield fade={fade_ms:.0f}ms]")
            events.append((barge_start, "user", u_wav, f"User barge-in: {turn.user_text}"))
            cur = barge_start + len(u_wav)
        else:
            events.append((cur, "user", u_wav, f"User ({turn.action.value}): {turn.user_text}"))
            cur += len(u_wav)

        if turn.ai_text.strip():
            gap_ms = float(turn.timing.decision_offset_ms or 150.0) + simulated_latency_ms
            cur += int(SR * gap_ms / 1000.0)
            ai_seed = (sess.seed + turn.turn_index * 131 + 777) % (2**31 - 1)
            raw_a = synth.synth_raw_16k(
                turn.ai_text,
                ai_fallback_cap,
                turn.ai_style_caption,
                ref_embed=ai_ref,
                seed=ai_seed,
                duration_scale=1.0,
            )
            a_wav, _, _ = trim_tts_edges_symmetric(raw_a, rng)
            events.append((cur, "ai", a_wav, f"AI: {turn.ai_text}"))
            cur += len(a_wav)
        elif turn.action == ActionType.ACT_LISTEN:
            cur += int(SR * float(turn.timing.pause_ms or 250.0) / 1000.0)

    total_n = max(cur + int(0.5 * SR), SR)
    bed = generate_room_tone_bed(total_n, 0.068, float(rng.uniform(22.0, 32.0)), profile, rng)
    mix = bed.copy()
    timeline: list[dict[str, Any]] = []
    for st, role, w, lbl in events:
        if role == "user":
            sp = apply_synth_rir(band_limit(w, profile.hp_hz, profile.lp_hz), profile.rt60_s, profile.wet, rng)
            sp = normalize_rms(sp, 0.070)
        else:
            sp = normalize_rms(band_limit(w, 85.0, 7200.0), 0.068)
        end = min(total_n, st + len(sp))
        if end > st:
            mix[st:end] += sp[: end - st]
        timeline.append({"start_s": round(st / SR, 3), "end_s": round(end / SR, 3), "role": role, "label": lbl})

    pk = float(np.max(np.abs(mix))) if mix.size else 0.0
    if pk > 0.92:
        mix *= 0.92 / pk
    save_pcm16_wav(demo_wav_path, mix)
    return {"session_id": sess.session_id, "demo_wav": str(demo_wav_path), "duration_s": round(total_n / SR, 2), "timeline": timeline}


def _load_completed_session_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = obj.get("session_id")
                if sid:
                    done.add(str(sid))
            except json.JSONDecodeError:
                continue
    return done


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render v0.8 training WAVs or --demo-render listening WAVs.")
    p.add_argument("--input-jsonl", type=Path, required=True, help="Input script JSONL from gen_v08_scripts.py")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for WAVs and rendered JSONL")
    p.add_argument("--speaker-pool", type=Path, default=_V08_ROOT / "configs" / "speaker_pool_v08.yaml")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_HF_CKPT)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-steps", type=int, default=12)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-sessions", type=int, default=0, help="0 means all sessions in shard")
    p.add_argument("--resume", action="store_true", help="Resume by skipping completed sessions and existing WAVs")
    p.add_argument(
        "--rerender-actions",
        type=str,
        default="",
        help="Comma-separated ActionType values to force re-render even when --resume is set (e.g. ACT_LISTEN,ACT_YIELD,ACT_CONTINUE)",
    )
    p.add_argument(
        "--speak-dur-ref-jsonl",
        type=Path,
        default=None,
        help="Optional rendered JSONL to extract empirical ACT_SPEAK speech-only durations for ACT_LISTEN target matching",
    )
    p.add_argument(
        "--allow-fallback-ai-voice",
        action="store_true",
        help="Allow falling back to AI voice_caption if ref_embed safetensors is missing",
    )
    p.add_argument("--demo-render", action="store_true", help="Render playback-only demo WAVs (40-80ms cosine yield fade + latency) into demo_renders/")
    p.add_argument("--demo-latency-ms", type=float, default=300.0, help="Simulated physical latency in ms (250-350ms) for --demo-render only")
    p.add_argument("--dry-run-synth", action="store_true", help="Use CPU synthetic placeholder instead of GPU Irodori-TTS (pipeline test only)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sessions = read_sessions_jsonl(args.input_jsonl, validate=True)
    spk_map, ai_cfg = load_speaker_map(args.speaker_pool)

    # Shard selection
    selected = [s for i, s in enumerate(sessions) if i % args.num_shards == args.shard_index]
    if args.max_sessions > 0:
        selected = selected[: args.max_sessions]

    ai_ref_cfg = ai_cfg.get("ref_embed")
    ai_ref_candidate = (_REPO_ROOT.parent / ai_ref_cfg) if ai_ref_cfg else DEFAULT_TOFU_SPEAKER
    ai_ref: Path | None
    if ai_ref_candidate.exists():
        ai_ref = ai_ref_candidate
    elif args.dry_run_synth or args.allow_fallback_ai_voice:
        if not args.dry_run_synth:
            print(
                f"[render_v08_audio] WARNING: AI ref_embed not found at {ai_ref_candidate}; "
                "falling back to voice_caption (--allow-fallback-ai-voice).",
                file=sys.stderr,
                flush=True,
            )
        ai_ref = None
    else:
        raise FileNotFoundError(
            f"AI speaker ref_embed not found: {ai_ref_candidate}. "
            "Provide the safetensors file or pass --allow-fallback-ai-voice explicitly."
        )

    ai_fallback_cap = str(ai_cfg.get("fallback_voice_caption", "明るく自然な若い女性の声"))
    voice_cache = SpeakerVoiceCache(args.output_dir / ".speaker_ref_cache")

    synth: IrodoriSynthesizer | DryRunSynthesizer
    if args.dry_run_synth:
        synth = DryRunSynthesizer()
    else:
        synth = IrodoriSynthesizer(checkpoint=args.checkpoint, device=args.device, num_steps=args.num_steps)

    try:
        if args.demo_render:
            demo_dir = args.output_dir / "demo_renders"
            demo_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = demo_dir / f"demo_manifest_shard{args.shard_index:02d}.jsonl"
            completed = _load_completed_session_ids(manifest_path) if args.resume else set()
            mode = "a" if (args.resume and manifest_path.exists()) else "w"
            rendered_count = 0
            with manifest_path.open(mode, encoding="utf-8", newline="\n") as fh:
                for idx, sess in enumerate(selected):
                    if sess.session_id in completed:
                        continue
                    rng = np.random.default_rng(sess.seed)
                    spk_meta = spk_map.get(sess.speaker_id, {})
                    wav_path = demo_dir / f"{sess.session_id}_demo.wav"
                    entry = _render_demo_session(
                        synth=synth,
                        voice_cache=voice_cache,
                        sess=sess,
                        spk_meta=spk_meta,
                        ai_ref=ai_ref,
                        ai_fallback_cap=ai_fallback_cap,
                        demo_wav_path=wav_path,
                        simulated_latency_ms=args.demo_latency_ms,
                        rng=rng,
                    )
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    fh.flush()
                    rendered_count += 1
                    if (idx + 1) % 20 == 0:
                        synth.cleanup_memory()
            print(f"[render_v08_audio] DEMO rendered {rendered_count} sessions -> {manifest_path}")
            return 0

        # Training rendering mode (strictly NO yield fade-out baked in, incremental append + resume)
        wav_dir = args.output_dir / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = args.output_dir / f"rendered_shard{args.shard_index:02d}.jsonl"
        completed = _load_completed_session_ids(out_jsonl) if args.resume else set()
        mode = "a" if (args.resume and out_jsonl.exists()) else "w"
        written = 0

        rerender_actions: set[ActionType] = set()
        if args.rerender_actions.strip():
            for tok in args.rerender_actions.split(","):
                tok_s = tok.strip()
                if tok_s:
                    rerender_actions.add(ActionType(tok_s))
        speak_dur_pool = _load_speak_speech_durations(args.speak_dur_ref_jsonl)
        if speak_dur_pool is not None:
            print(
                f"[render_v08_audio] Loaded {speak_dur_pool.size} empirical ACT_SPEAK speech durations "
                f"(median={float(np.median(speak_dur_pool)):.3f}s) from {args.speak_dur_ref_jsonl}",
                flush=True,
            )

        # Stratified quantile lead_ms per action so small classes (e.g. ACT_YIELD vs ACT_CONTINUE) align
        lead_queues: dict[ActionType, list[float]] = {}
        lead_cursors: dict[ActionType, int] = {}
        lead_rng = np.random.default_rng(100003 + args.shard_index)
        for act_type in ActionType:
            cnt = sum(
                1
                for s in selected
                if s.session_id not in completed
                for t in s.turns
                if t.action == act_type
            )
            if cnt > 0:
                q_vals = np.array(
                    [60.0 + ((i + float(lead_rng.uniform(0.0, 1.0))) / float(cnt)) * 80.0 for i in range(cnt)],
                    dtype=np.float64,
                )
                lead_rng.shuffle(q_vals)
                lead_queues[act_type] = [float(x) for x in q_vals]
                lead_cursors[act_type] = 0

        with out_jsonl.open(mode, encoding="utf-8", newline="\n") as fh:
            for idx, sess in enumerate(selected):
                if sess.session_id in completed:
                    continue
                rng = np.random.default_rng(sess.seed)
                spk_meta = spk_map.get(sess.speaker_id, {})
                for turn in sess.turns:
                    out_wav = wav_dir / f"{sess.session_id}_t{turn.turn_index:02d}_{turn.action.value.lower()}.wav"
                    force_rerender = turn.action in rerender_actions
                    if (not force_rerender) and args.resume and out_wav.exists() and out_wav.stat().st_size > 44:
                        turn.audio_path = str(out_wav)
                        turn.timing.playback_fade_ms = 0.0
                        turn.timing.simulated_latency_ms = 0.0
                        turn.timing.is_training_clean = True
                        if not turn.measured_audio_stats:
                            existing_wav = load_pcm16_wav(out_wav)
                            turn.measured_audio_stats = measure_wav_stats(existing_wav)
                    else:
                        act_q = lead_queues.get(turn.action)
                        act_c = lead_cursors.get(turn.action, 0)
                        turn_lead_ms: float | None = None
                        if act_q is not None and act_c < len(act_q):
                            turn_lead_ms = act_q[act_c]
                            lead_cursors[turn.action] = act_c + 1
                        _render_training_turn(
                            synth=synth,
                            voice_cache=voice_cache,
                            sess=sess,
                            turn=turn,
                            spk_meta=spk_meta,
                            ai_ref=ai_ref,
                            ai_fallback_cap=ai_fallback_cap,
                            out_wav=out_wav,
                            rng=rng,
                            lead_ms=turn_lead_ms,
                            speak_dur_pool=speak_dur_pool,
                        )

                errs = sess.validate()
                if errs:
                    raise ValueError(f"Invalid rendered session {sess.session_id}: {'; '.join(errs)}")
                fh.write(json.dumps(sess.to_dict(), ensure_ascii=False) + "\n")
                fh.flush()
                written += 1
                if (idx + 1) % 20 == 0:
                    synth.cleanup_memory()

        print(f"[render_v08_audio] TRAIN rendered {written} sessions (skipped={len(completed)}) -> {out_jsonl}")
        return 0
    finally:
        synth.unload()


if __name__ == "__main__":
    raise SystemExit(main())
