"""Commercial-clean real-speech anchor ingestion CLI for Tofu-LLM v0.8.

Ingests Mozilla Common Voice Japanese (CC0-1.0) from either:
  1. Local extracted Mozilla Data Collective / Common Voice archive (TSV + clips/)
  2. HuggingFace `datasets` (streaming or local cache, e.g. Parquet mirrors)

Pipeline guarantees (Rev.2 Adversarial Audit compliant):
  - Commercial-clean provenance: `CC0-1.0 / Mozilla Common Voice JA`
  - Quality filter: duration in [1.0, 12.0] s, non-empty normalized text, optional vote filter
  - Speaker isolation: deterministic `client_id` grouping into disjoint Train / Val / Eval splits
    (Train ∩ Eval == ∅ on speaker_id, topic_id, and 8-gram text)
  - 16 kHz mono PCM16 WAV conversion
  - Balanced Protocol v3 (`v08/src/schema.py`) DialogueSession JSONL generation:
      * ACT_SPEAK: full utterance with symmetric edge trim [-45, -30] dB & [20, 50] ms margin
      * ACT_LISTEN: mid-utterance slice + mandatory post-slice symmetric edge reprocessing,
        with 45% of pauses in the [80, 280] ms overlap band to defeat silence-length shortcuts
  - Continuous room-tone bed (SNR 15-35 dB) + light RIR (RT60 100-300 ms) via `lib_acoustics.py`
  - Zero Shadow VAD, zero playback fade baked into training WAVs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterator
import wave

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
for _p in (_SRC_DIR, _SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lib_acoustics import (
    PROFILES,
    SR,
    apply_natural_tail_taper,
    cap_trailing_low_energy_ms,
    fade_edges,
    find_low_energy_cut_index,
    measure_speech_tail_low_ms,
    measure_wav_stats,
    mix_training_turn,
    normalize_leading_edge_symmetric,
    reprocess_sliced_segment,
    save_pcm16_wav,
    trim_tts_edges_symmetric,
)
from schema import (
    ACT_LISTEN_MAX_MS,
    ACT_LISTEN_MIN_MS,
    ACT_LISTEN_OVERLAP_MAX_MS,
    ACT_SPEAK_MAX_MS,
    ACT_SPEAK_MIN_MS,
    ActionType,
    DialogueSession,
    DialogueTurn,
    EventType,
    LicenseProvenance,
    SplitType,
    TimingAnnotation,
    write_sessions_jsonl,
)

LICENSE_PROVENANCE_STR = "CC0-1.0 / Mozilla Common Voice JA"
DEFAULT_HF_DATASET = "fsicoli/common_voice_17_0"
DEFAULT_HF_CONFIG = "ja"
DEFAULT_HF_SPLIT = "validated"
PROFILE_NAMES: tuple[str, ...] = tuple(PROFILES.keys())


@dataclass
class RawUtterance:
    clip_key: str
    client_id: str
    sentence: str
    audio: np.ndarray
    sample_rate: int
    up_votes: int = 0
    down_votes: int = 0
    source_path: str = ""


def _hash_hex(text: str, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return h


def _anonymize_speaker_id(client_id: str, seed: int) -> str:
    """Anonymize client_id into a stable opaque speaker_id (no speaker re-identification)."""
    return f"cvja_spk_{_hash_hex(client_id, seed)[:10]}"


def _char_ngrams(text: str, n: int = 8) -> set[str]:
    clean = "".join(text.split())
    if len(clean) < n:
        return set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.ndim == 2:
        # Handle both (n_samples, n_channels) and (n_channels, n_samples)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        arr = arr.astype(np.float32) / max(scale, 1.0)
    else:
        arr = arr.astype(np.float32)
    return np.clip(arr, -1.0, 1.0)


def _resample_to_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == SR or wav.size == 0:
        return wav.astype(np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(orig_sr), SR)
        up = SR // g
        down = int(orig_sr) // g
        return resample_poly(wav.astype(np.float64), up, down).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(wav) * (SR / float(orig_sr)))))
        x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        return np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)


def _decode_audio_bytes(raw_bytes: bytes, source_hint: str = "<bytes>") -> tuple[np.ndarray, int]:
    """Decode MP3/WAV/FLAC/OGG raw bytes into mono float32 waveform + sample rate.

    Fallback order: soundfile -> av (PyAV) -> torchaudio -> librosa.
    """
    if not raw_bytes:
        raise ValueError(f"Empty audio bytes for '{source_hint}'.")

    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return _to_mono_float32(data), int(sr)
    except Exception:
        pass

    try:
        import av

        with av.open(io.BytesIO(raw_bytes)) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                raise RuntimeError(f"No audio stream found in '{source_hint}'")
            sr = int(audio_stream.rate or SR)
            chunks: list[np.ndarray] = []
            for frame in container.decode(audio_stream):
                sr = int(frame.sample_rate or sr)
                arr = frame.to_ndarray()
                n_ch = len(frame.layout.channels) if frame.layout and frame.layout.channels else 1
                if frame.format.is_planar:
                    if arr.ndim == 2:
                        arr = arr.mean(axis=0)
                else:
                    if arr.ndim == 2 and arr.shape[0] == 1 and n_ch > 1:
                        arr = arr.reshape(-1, n_ch).mean(axis=1)
                    elif arr.ndim == 2 and arr.shape[0] == 1:
                        arr = arr[0]
                chunks.append(_to_mono_float32(arr))
            if not chunks:
                raise RuntimeError(f"Decoded 0 audio frames from '{source_hint}'")
            return np.concatenate(chunks).astype(np.float32), sr
    except Exception:
        pass

    try:
        import torchaudio

        tensor, sr = torchaudio.load(io.BytesIO(raw_bytes))
        return _to_mono_float32(tensor.numpy()), int(sr)
    except Exception:
        pass

    try:
        import librosa

        data, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=False)
        return _to_mono_float32(data), int(sr)
    except Exception:
        pass

    raise RuntimeError(
        f"Failed to decode audio bytes from '{source_hint}'. "
        "Tried soundfile, av (PyAV), torchaudio, and librosa. "
        "Please install PyAV (`pip install av`), `soundfile` (`pip install soundfile`), "
        "or `ffmpeg` / `torchaudio` with MP3 support."
    )


def _decode_audio_file(path: Path) -> tuple[np.ndarray, int]:
    """Decode MP3/WAV/FLAC/OGG into mono float32 waveform + sample rate."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                data = np.frombuffer(raw, dtype=np.int16)
                if n_ch > 1:
                    data = data.reshape(-1, n_ch)
                return _to_mono_float32(data), sr
        except Exception:
            pass

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return _to_mono_float32(data), int(sr)
    except Exception:
        pass

    try:
        import librosa

        data, sr = librosa.load(str(path), sr=None, mono=True)
        return _to_mono_float32(data), int(sr)
    except Exception:
        pass

    try:
        import torchaudio

        tensor, sr = torchaudio.load(str(path))
        return _to_mono_float32(tensor.numpy()), int(sr)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to decode audio file '{path}'. Install `soundfile` (with libsndfile MP3 support), "
            f"`librosa`, or `torchaudio`."
        ) from exc


def _resolve_local_tsv_and_clips(local_dir: Path, tsv_name: str) -> tuple[Path, Path]:
    """Locate TSV file and clips/ directory inside a Common Voice JA extract."""
    candidates_tsv = [
        local_dir / tsv_name,
        local_dir / "ja" / tsv_name,
    ]
    tsv_path = next((p for p in candidates_tsv if p.is_file()), None)
    if tsv_path is None:
        matches = list(local_dir.rglob(tsv_name))
        if matches:
            tsv_path = matches[0]
    if tsv_path is None:
        raise FileNotFoundError(
            f"Could not locate '{tsv_name}' under '{local_dir}'. "
            f"Download Common Voice JA (CC0-1.0) from Mozilla Data Collective and extract the archive."
        )
    clips_dir = tsv_path.parent / "clips"
    if not clips_dir.is_dir():
        raise FileNotFoundError(f"Expected clips directory at '{clips_dir}' next to '{tsv_path}'.")
    return tsv_path, clips_dir


def iter_local_common_voice(
    local_dir: Path,
    tsv_name: str,
    max_scan: int | None = None,
) -> Iterator[RawUtterance]:
    """Stream utterances from a local extracted Common Voice JA TSV + clips/ directory."""
    tsv_path, clips_dir = _resolve_local_tsv_and_clips(local_dir, tsv_name)
    scanned = 0
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if max_scan is not None and scanned >= max_scan:
                break
            scanned += 1
            rel_path = (row.get("path") or "").strip()
            client_id = (row.get("client_id") or "").strip()
            sentence = (row.get("sentence") or "").strip()
            if not rel_path or not client_id or not sentence:
                continue
            clip_path = clips_dir / rel_path
            if not clip_path.is_file():
                continue
            try:
                wav, sr = _decode_audio_file(clip_path)
            except Exception:
                continue
            up_votes = int(row.get("up_votes") or 0)
            down_votes = int(row.get("down_votes") or 0)
            yield RawUtterance(
                clip_key=clip_path.stem,
                client_id=client_id,
                sentence=sentence,
                audio=wav,
                sample_rate=sr,
                up_votes=up_votes,
                down_votes=down_votes,
                source_path=str(clip_path),
            )


def iter_hf_common_voice(
    dataset_id: str,
    config_name: str,
    split: str,
    streaming: bool = True,
    hf_token: str | None = None,
    max_scan: int | None = None,
) -> Iterator[RawUtterance]:
    """Stream utterances from a HuggingFace `datasets` Common Voice JA source."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` is not installed. Run `pip install datasets soundfile` "
            "or use `--source local --local-dir <extracted_cv_ja_dir>`."
        ) from exc

    load_kwargs: dict[str, Any] = {
        "split": split,
        "streaming": streaming,
    }
    if hf_token:
        load_kwargs["token"] = hf_token

    ds = load_dataset(dataset_id, config_name, **load_kwargs)
    if hasattr(ds, "cast_column"):
        ds = ds.cast_column("audio", Audio(decode=False))

    for idx, row in enumerate(ds):
        if max_scan is not None and idx >= max_scan:
            break
        client_id = str(row.get("client_id") or "").strip()
        sentence = str(row.get("sentence") or "").strip()
        audio_obj = row.get("audio") or {}
        if not client_id or not sentence or not isinstance(audio_obj, dict):
            continue
        raw_bytes = audio_obj.get("bytes")
        clip_raw = str(row.get("path") or audio_obj.get("path") or f"hf_{idx:07d}")
        if raw_bytes is not None:
            wav, sr = _decode_audio_bytes(raw_bytes, source_hint=clip_raw)
        elif audio_obj.get("path") and Path(str(audio_obj["path"])).is_file():
            wav, sr = _decode_audio_file(Path(str(audio_obj["path"])))
        else:
            continue
        yield RawUtterance(
            clip_key=Path(clip_raw).stem,
            client_id=client_id,
            sentence=sentence,
            audio=wav,
            sample_rate=sr,
            up_votes=int(row.get("up_votes") or 0),
            down_votes=int(row.get("down_votes") or 0),
            source_path=clip_raw,
        )


def _sample_speak_offset_ms(rng: np.random.Generator) -> float:
    """Log-normal-like ACT_SPEAK decision offset in [80, 250] ms (median ~150 ms)."""
    val = float(rng.lognormal(mean=math.log(150.0), sigma=0.28))
    return round(float(np.clip(val, ACT_SPEAK_MIN_MS, ACT_SPEAK_MAX_MS)), 1)


def _sample_listen_pause_ms(rng: np.random.Generator, overlap_prob: float = 0.45) -> float:
    """ACT_LISTEN pause length in [80, 800] ms with ~45% in [80, 280] ms overlap band."""
    if float(rng.random()) < overlap_prob:
        val = float(rng.lognormal(mean=math.log(160.0), sigma=0.30))
        return round(float(np.clip(val, ACT_LISTEN_MIN_MS, ACT_LISTEN_OVERLAP_MAX_MS)), 1)
    val = float(rng.uniform(ACT_LISTEN_OVERLAP_MAX_MS + 1.0, ACT_LISTEN_MAX_MS))
    return round(float(np.clip(val, ACT_LISTEN_MIN_MS, ACT_LISTEN_MAX_MS)), 1)


def _slice_text_by_ratio(sentence: str, ratio: float) -> str:
    clean = sentence.strip()
    if len(clean) <= 2:
        return clean
    cut = max(2, min(len(clean) - 1, int(round(len(clean) * ratio))))
    return clean[:cut]


def _assign_speaker_splits(
    speaker_ids: list[str],
    val_ratio: float,
    eval_ratio: float,
    eval_split: SplitType,
    seed: int,
) -> dict[str, SplitType]:
    """Deterministically partition unique client_id speakers into disjoint Train/Val/Eval sets."""
    ordered = sorted(set(speaker_ids), key=lambda s: _hash_hex(s, seed))
    n = len(ordered)
    if n == 0:
        return {}
    if n == 1:
        return {ordered[0]: SplitType.TRAIN}
    if n == 2:
        return {ordered[0]: SplitType.TRAIN, ordered[1]: eval_split}

    n_eval = max(1, int(round(n * eval_ratio))) if eval_ratio > 0.0 else 0
    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0.0 else 0
    if n_eval + n_val >= n:
        n_eval = 1 if eval_ratio > 0.0 else 0
        n_val = 1 if (val_ratio > 0.0 and n - n_eval >= 2) else 0

    mapping: dict[str, SplitType] = {}
    for i, spk in enumerate(ordered):
        if i < n_eval:
            mapping[spk] = eval_split
        elif i < n_eval + n_val:
            mapping[spk] = SplitType.VAL
        else:
            mapping[spk] = SplitType.TRAIN
    return mapping


def _build_real_anchor_session(
    utt: RawUtterance,
    speaker_id: str,
    split: SplitType,
    session_idx: int,
    wav_dir: Path,
    rng: np.random.Generator,
    skip_audio_write: bool = False,
) -> DialogueSession:
    """Create a 2-turn balanced real-speech anchor session (ACT_SPEAK + sliced ACT_LISTEN)."""
    wav_16k = _resample_to_16k(utt.audio, utt.sample_rate)
    profile_name = PROFILE_NAMES[int(rng.integers(0, len(PROFILE_NAMES)))]
    profile = PROFILES[profile_name]

    session_id = f"cvja_{split.value}_{session_idx:06d}_{utt.clip_key[:12]}"
    topic_id = f"cvja_{split.value}_topic_{_hash_hex(utt.sentence, session_idx)[:10]}"

    # Turn 0: ACT_SPEAK (complete real human utterance + symmetric edge trim + room tone + RIR)
    speak_trimmed, speak_th_db, speak_mg_ms = trim_tts_edges_symmetric(wav_16k, rng)
    speak_trimmed, speak_th_db, speak_mg_ms = normalize_leading_edge_symmetric(
        speak_trimmed, rng, threshold_db=speak_th_db, margin_ms=speak_mg_ms
    )
    speak_offset_ms = _sample_speak_offset_ms(rng)
    # Same trailing-margin handling as the synthetic renderer (symmetric ACT_SPEAK / ACT_LISTEN path)
    speak_trimmed = cap_trailing_low_energy_ms(speak_trimmed, min(55.0, max(15.0, speak_offset_ms - 15.0)), rng)
    speak_trail_ms = max(0.0, speak_offset_ms - measure_speech_tail_low_ms(speak_trimmed))
    speak_lead_ms = float(rng.uniform(60.0, 140.0))
    speak_mixed, speak_meta = mix_training_turn(
        speech=speak_trimmed,
        lead_ms=speak_lead_ms,
        trail_ms=speak_trail_ms,
        profile=profile,
        rng=rng,
        apply_degradation=True,
    )
    speak_wav_path = wav_dir / split.value / f"{session_id}_t0_speak.wav"
    if not skip_audio_write:
        save_pcm16_wav(speak_wav_path, speak_mixed)
    speak_stats = measure_wav_stats(speak_mixed)

    turn_speak = DialogueTurn(
        turn_index=0,
        event_type=EventType.EVT_LISTENING,
        action=ActionType.ACT_SPEAK,
        user_text=utt.sentence,
        ai_text="",
        user_style_caption="実音声アンカー（Common Voice JA 朗読・自然発話）",
        timing=TimingAnnotation(
            decision_offset_ms=speak_offset_ms,
            trim_threshold_db=round(speak_th_db, 2),
            edge_margin_ms=round(speak_mg_ms, 2),
            snr_db=speak_meta["snr_db"],
            rt60_ms=speak_meta["rt60_ms"],
            playback_fade_ms=0.0,
            simulated_latency_ms=0.0,
            is_training_clean=True,
        ),
        audio_path=str(speak_wav_path),
        measured_audio_stats=speak_stats,
    )

    # Turn 1: ACT_LISTEN (mid-utterance slice + mandatory symmetric post-slice reprocessing)
    slice_ratio = float(rng.uniform(0.38, 0.72))
    cut_samples = max(int(SR * 0.40), min(len(wav_16k) - int(SR * 0.15), int(len(wav_16k) * slice_ratio)))
    if cut_samples <= int(SR * 0.20):
        cut_samples = max(1, len(wav_16k) // 2)
    # Plan 3.2 (1): ~35% of LISTEN probes land inside active speech (trailing silence 0ms, pause_ms == 0)
    is_midspeech = float(rng.random()) < 0.35
    if is_midspeech:
        listen_pause_ms = 0.0
        mid_cut = max(int(SR * 0.4), min(len(wav_16k) - int(SR * 0.15), int(len(wav_16k) * float(rng.uniform(0.30, 0.90)))))
        sliced_raw = fade_edges(wav_16k[:mid_cut], fade_ms=float(rng.uniform(6.0, 12.0)))
        listen_trimmed, listen_th_db, listen_mg_ms = reprocess_sliced_segment(sliced_raw, rng)
        listen_trail_ms = 0.0
    else:
        # Same valley snapping + natural taper + symmetric reprocessing as the synthetic renderer
        cut_samples = find_low_energy_cut_index(wav_16k, cut_samples, search_window_ms=160.0)
        sliced_raw = apply_natural_tail_taper(wav_16k[:cut_samples], rng)
        listen_trimmed, listen_th_db, listen_mg_ms = reprocess_sliced_segment(sliced_raw, rng)
        listen_trimmed, listen_th_db, listen_mg_ms = normalize_leading_edge_symmetric(
            listen_trimmed, rng, threshold_db=listen_th_db, margin_ms=listen_mg_ms
        )
        listen_pause_ms = _sample_listen_pause_ms(rng, overlap_prob=0.45)
        listen_trimmed = cap_trailing_low_energy_ms(
            listen_trimmed, min(55.0, max(15.0, listen_pause_ms - 15.0)), rng
        )
        listen_trail_ms = max(0.0, listen_pause_ms - measure_speech_tail_low_ms(listen_trimmed))
    listen_lead_ms = float(rng.uniform(60.0, 140.0))
    listen_mixed, listen_meta = mix_training_turn(
        speech=listen_trimmed,
        lead_ms=listen_lead_ms,
        trail_ms=listen_trail_ms,
        profile=profile,
        rng=rng,
        apply_degradation=True,
    )
    listen_wav_path = wav_dir / split.value / f"{session_id}_t1_listen.wav"
    if not skip_audio_write:
        save_pcm16_wav(listen_wav_path, listen_mixed)
    listen_stats = measure_wav_stats(listen_mixed)

    sliced_text = _slice_text_by_ratio(utt.sentence, slice_ratio)
    turn_listen = DialogueTurn(
        turn_index=1,
        event_type=EventType.EVT_LISTENING,
        action=ActionType.ACT_LISTEN,
        user_text=sliced_text,
        ai_text="",
        user_style_caption="実音声アンカー（途中スライス＋対称エッジ再処理）",
        user_full_text_for_slice=utt.sentence,
        slice_ratio=round(slice_ratio, 3),
        timing=TimingAnnotation(
            pause_ms=listen_pause_ms,
            trim_threshold_db=round(listen_th_db, 2),
            edge_margin_ms=round(listen_mg_ms, 2),
            snr_db=listen_meta["snr_db"],
            rt60_ms=listen_meta["rt60_ms"],
            playback_fade_ms=0.0,
            simulated_latency_ms=0.0,
            is_training_clean=True,
        ),
        audio_path=str(listen_wav_path),
        measured_audio_stats=listen_stats,
    )

    provenance = LicenseProvenance(
        tts_engine="real_human_speech",
        license=LICENSE_PROVENANCE_STR,
        commercial_clean=True,
        source_dataset="mozilla_common_voice_ja",
        speaker_license="CC0-1.0",
    )

    return DialogueSession(
        session_id=session_id,
        split=split,
        category="real_speech_anchor_common_voice_ja",
        topic_id=topic_id,
        speaker_id=speaker_id,
        ai_speaker_id="ai_tofu_v5",
        acoustic_profile=profile_name,
        seed=session_idx,
        license_provenance=provenance,
        turns=[turn_speak, turn_listen],
        metadata={
            "license_provenance_label": LICENSE_PROVENANCE_STR,
            "orig_sample_rate": utt.sample_rate,
            "orig_duration_s": round(len(utt.audio) / max(utt.sample_rate, 1), 3),
            "up_votes": utt.up_votes,
            "down_votes": utt.down_votes,
        },
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Ingest Mozilla Common Voice JA (CC0-1.0) into Tofu-LLM v0.8 Protocol v3 "
            "real-speech anchor WAVs (16kHz mono) and DialogueSession JSONLs."
        )
    )
    p.add_argument(
        "--source",
        choices=("local", "hf"),
        default="local",
        help=(
            "Input source: 'local' for extracted Mozilla Data Collective TSV+clips archive (recommended), "
            "or 'hf' for HuggingFace datasets streaming/cache."
        ),
    )
    p.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Path to extracted Common Voice JA directory containing validated.tsv and clips/.",
    )
    p.add_argument(
        "--tsv-name",
        type=str,
        default="validated.tsv",
        help="TSV filename to read in local mode (default: validated.tsv).",
    )
    p.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_DATASET,
        help=(
            f"HuggingFace dataset ID for --source hf (default: {DEFAULT_HF_DATASET}). "
            "Note: official mozilla-foundation/common_voice_* migrated to Mozilla Data Collective in Oct 2025."
        ),
    )
    p.add_argument("--hf-config", type=str, default=DEFAULT_HF_CONFIG, help="HF dataset config (default: ja).")
    p.add_argument(
        "--hf-split",
        type=str,
        default=DEFAULT_HF_SPLIT,
        help=(
            f"HF split (default: {DEFAULT_HF_SPLIT}). "
            "Note: mirrors such as fixie-ai/common_voice_17_0 use 'train', 'validation', or 'test'."
        ),
    )
    p.add_argument("--hf-token", type=str, default=None, help="Optional HuggingFace Hub access token.")
    p.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable streaming mode for HuggingFace datasets (downloads full split to cache).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_V08_ROOT / "data" / "common_voice_ja",
        help="Output directory for JSONL manifests and summary JSON.",
    )
    p.add_argument(
        "--wav-dir",
        type=Path,
        default=None,
        help="Directory for converted 16kHz mono PCM16 WAV files (default: <output-dir>/wav16k).",
    )
    p.add_argument("--max-samples", type=int, default=1050, help="Maximum accepted utterances to convert.")
    p.add_argument("--max-scan", type=int, default=None, help="Optional cap on raw rows scanned before filtering.")
    p.add_argument("--min-duration", type=float, default=1.0, help="Minimum utterance duration in seconds.")
    p.add_argument("--max-duration", type=float, default=12.0, help="Maximum utterance duration in seconds.")
    p.add_argument("--min-chars", type=int, default=2, help="Minimum non-whitespace character count.")
    p.add_argument("--min-up-votes", type=int, default=0, help="Optional minimum up_votes filter.")
    p.add_argument("--max-down-votes", type=int, default=0, help="Maximum allowed down_votes (default: 0).")
    p.add_argument("--val-ratio", type=float, default=0.10, help="Fraction of unique client_id speakers for val.")
    p.add_argument("--eval-ratio", type=float, default=0.10, help="Fraction of unique client_id speakers for eval.")
    p.add_argument(
        "--eval-split",
        choices=("eval_real_mic_golden", "eval_synth_ood"),
        default="eval_real_mic_golden",
        help="Target SplitType for held-out eval speakers.",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG and speaker-split seed.")
    p.add_argument(
        "--skip-audio-write",
        action="store_true",
        help="Skip writing WAV files to disk (useful for metadata dry-runs).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    wav_dir = args.wav_dir if args.wav_dir is not None else (args.output_dir / "wav16k")

    if args.source == "local":
        if args.local_dir is None:
            raise SystemExit("ERROR: --local-dir is required when --source local is selected.")
        raw_iter = iter_local_common_voice(args.local_dir, args.tsv_name, max_scan=args.max_scan)
    else:
        raw_iter = iter_hf_common_voice(
            dataset_id=args.hf_dataset,
            config_name=args.hf_config,
            split=args.hf_split,
            streaming=not args.no_streaming,
            hf_token=args.hf_token,
            max_scan=args.max_scan,
        )

    accepted: list[RawUtterance] = []
    seen_texts: set[str] = set()
    filter_stats: dict[str, int] = defaultdict(int)

    for utt in raw_iter:
        filter_stats["scanned"] += 1
        norm_text = "".join(utt.sentence.split())
        if len(norm_text) < args.min_chars:
            filter_stats["drop_empty_or_short_text"] += 1
            continue
        if norm_text in seen_texts:
            filter_stats["drop_duplicate_text"] += 1
            continue
        if utt.up_votes < args.min_up_votes or utt.down_votes > args.max_down_votes:
            filter_stats["drop_votes"] += 1
            continue
        dur_s = len(utt.audio) / float(max(utt.sample_rate, 1))
        if dur_s < args.min_duration or dur_s > args.max_duration:
            filter_stats["drop_duration"] += 1
            continue

        seen_texts.add(norm_text)
        accepted.append(utt)
        filter_stats["accepted"] += 1
        if len(accepted) >= args.max_samples:
            break

    if not accepted:
        print("[fetch_common_voice_ja] No utterances passed quality filters.", file=sys.stderr)
        return 1

    eval_split_enum = SplitType(args.eval_split)
    client_to_split = _assign_speaker_splits(
        speaker_ids=[u.client_id for u in accepted],
        val_ratio=args.val_ratio,
        eval_ratio=args.eval_ratio,
        eval_split=eval_split_enum,
        seed=args.seed,
    )

    # First pass: collect train 8-grams to guarantee zero 8-gram leak into val/eval
    train_8grams: set[str] = set()
    for utt in accepted:
        if client_to_split[utt.client_id] == SplitType.TRAIN:
            train_8grams |= _char_ngrams(utt.sentence, 8)

    split_sessions: dict[SplitType, list[DialogueSession]] = {
        SplitType.TRAIN: [],
        SplitType.VAL: [],
        eval_split_enum: [],
    }
    dropped_8gram_leak = 0

    for idx, utt in enumerate(accepted):
        split = client_to_split[utt.client_id]
        if split != SplitType.TRAIN and (_char_ngrams(utt.sentence, 8) & train_8grams):
            dropped_8gram_leak += 1
            continue
        speaker_id = _anonymize_speaker_id(utt.client_id, args.seed)
        sess = _build_real_anchor_session(
            utt=utt,
            speaker_id=speaker_id,
            split=split,
            session_idx=idx,
            wav_dir=wav_dir,
            rng=rng,
            skip_audio_write=args.skip_audio_write,
        )
        split_sessions[split].append(sess)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {
        "train": args.output_dir / "common_voice_ja_train.jsonl",
        "val": args.output_dir / "common_voice_ja_val.jsonl",
        "eval": args.output_dir / "common_voice_ja_eval.jsonl",
    }
    counts = {
        "train": write_sessions_jsonl(out_paths["train"], split_sessions[SplitType.TRAIN], validate=True),
        "val": write_sessions_jsonl(out_paths["val"], split_sessions[SplitType.VAL], validate=True),
        "eval": write_sessions_jsonl(out_paths["eval"], split_sessions[eval_split_enum], validate=True),
    }

    summary = {
        "license_provenance": LICENSE_PROVENANCE_STR,
        "commercial_clean": True,
        "source_mode": args.source,
        "filter_stats": dict(filter_stats),
        "dropped_eval_val_8gram_leak": dropped_8gram_leak,
        "session_counts": counts,
        "speaker_counts": {
            "train": len({s.speaker_id for s in split_sessions[SplitType.TRAIN]}),
            "val": len({s.speaker_id for s in split_sessions[SplitType.VAL]}),
            "eval": len({s.speaker_id for s in split_sessions[eval_split_enum]}),
        },
        "outputs": {k: str(v) for k, v in out_paths.items()},
        "wav_dir": str(wav_dir),
    }
    summary_path = args.output_dir / "common_voice_ja_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
