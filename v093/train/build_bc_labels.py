"""Build backchannel pause labels and acoustic-shortcut audit statistics."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex import audio_dsp as dsp

FRAME_MS = 20.0
MIN_PAUSE_MS = 180.0
MIN_LEADING_SPEECH_MS = 1200.0
MIN_TRAILING_SPEECH_MS = 360.0
MIN_EVENT_SPACING_MS = 2000.0
LONG_SUBTYPES = {"listen_long20s", "listen_pause"}
GAP_SUBTYPES = {"listen_gap_clean", "listen_gap_v5", "listen_gap_slice"}
SPEAK_SUBTYPES = {"speak_tts", "speak_cv", "tofu_audio_sft", "speak_general", "tofulive_audio"}


def _meta(rec: dict[str, Any]) -> dict[str, Any]:
    return rec.get("meta") if isinstance(rec.get("meta"), dict) else {}


def meta_float(rec: dict[str, Any], key: str) -> float | None:
    val = rec.get(key)
    if val is None:
        val = _meta(rec).get(key)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def frame_rms_db(pcm: np.ndarray, frame_ms: float = FRAME_MS, sr: int = 16000) -> np.ndarray:
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n = int(round(sr * frame_ms / 1000.0))
    if n <= 0 or x.size < n:
        return np.zeros(0, dtype=np.float32)
    x = x[: x.size // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(x * x, axis=1) + 1e-12)
    return (20.0 * np.log10(rms + 1e-12)).astype(np.float32)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    groups = np.split(idx, cuts)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups]


def detect_internal_pauses_ms(
    pcm: np.ndarray,
    *,
    sr: int = 16000,
    min_pause_ms: float = MIN_PAUSE_MS,
    min_leading_speech_ms: float = MIN_LEADING_SPEECH_MS,
    min_trailing_speech_ms: float = MIN_TRAILING_SPEECH_MS,
    min_spacing_ms: float = MIN_EVENT_SPACING_MS,
) -> list[list[float]]:
    """Detect internal pause candidates in a long monologue with a deterministic RMS gate."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    db = frame_rms_db(x, sr=sr)
    if db.size == 0:
        return []
    thr = max(float(np.percentile(db, 90.0)) - 22.0, -48.0)
    voiced = db >= thr
    voice_idx = np.flatnonzero(voiced)
    if voice_idx.size == 0:
        return []
    first_voice_ms = float(voice_idx[0]) * FRAME_MS
    silence_runs = _runs(~voiced)
    long_silence_starts = [a for a, b in silence_runs if (b - a) * FRAME_MS >= min_pause_ms]
    total_ms = len(x) / float(sr) * 1000.0
    out: list[list[float]] = []
    last_end = -float("inf")
    for a, b in silence_runs:
        start_ms = a * FRAME_MS
        end_ms = b * FRAME_MS
        if end_ms - start_ms < min_pause_ms:
            continue
        if start_ms - first_voice_ms < min_leading_speech_ms:
            continue
        following = [s * FRAME_MS for s in long_silence_starts if s > a]
        speech_end_ms = following[0] if following else total_ms
        if speech_end_ms - end_ms < min_trailing_speech_ms:
            continue
        if start_ms - last_end < min_spacing_ms:
            continue
        out.append([round(start_ms, 1), round(end_ms, 1)])
        last_end = end_ms
    return out


def interval_rms_db(pcm: np.ndarray, start_ms: float, end_ms: float, sr: int = 16000) -> float:
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    a = max(0, min(x.size, int(round(start_ms * sr / 1000.0))))
    b = max(a, min(x.size, int(round(end_ms * sr / 1000.0))))
    if b <= a:
        return -120.0
    seg = x[a:b]
    return float(20.0 * np.log10(np.sqrt(np.mean(seg * seg) + 1e-12) + 1e-12))


def roc_auc(pos: Iterable[float], neg: Iterable[float]) -> float | None:
    p = [float(x) for x in pos]
    n = [float(x) for x in neg]
    if not p or not n:
        return None
    wins = 0.0
    for x in p:
        for y in n:
            wins += 1.0 if x > y else 0.5 if x == y else 0.0
    return wins / (len(p) * len(n))


def resolve_audio_path(audio_root: Path, audio_path: str) -> Path:
    p = Path(audio_path)
    return p if p.is_absolute() else audio_root / p


def make_label_entry(rec: dict[str, Any], pcm: np.ndarray, split: str, source_dataset: str) -> dict[str, Any]:
    subtype = str(rec.get("subtype", ""))
    duration_ms = len(np.asarray(pcm).reshape(-1)) / 16000.0 * 1000.0
    total_ms = meta_float(rec, "total_ms") or duration_ms
    measured_pause_ms = meta_float(rec, "measured_pause_ms") or 0.0
    speech_dur_ms = meta_float(rec, "speech_dur_ms") or 0.0
    bc_events: list[list[float]] = []
    speak_end_pause: list[float] | None = None
    if subtype in LONG_SUBTYPES:
        bc_events = detect_internal_pauses_ms(pcm)
    elif subtype in GAP_SUBTYPES:
        if speech_dur_ms >= 1200.0 and measured_pause_ms >= MIN_PAUSE_MS:
            speech_end = total_ms - measured_pause_ms
            bc_events = [[round(speech_end, 1), round(total_ms, 1)]]
    if subtype in SPEAK_SUBTYPES and measured_pause_ms >= MIN_PAUSE_MS:
        speech_end = total_ms - measured_pause_ms
        speak_end_pause = [round(speech_end, 1), round(total_ms, 1)]
    return {
        "id": str(rec.get("id")),
        "split": split,
        "source_dataset": source_dataset,
        "category": str(rec.get("category", "")),
        "subtype": subtype,
        "audio_path": str(rec.get("audio_path", "")),
        "total_ms": round(float(total_ms), 1),
        "speech_dur_ms": round(float(speech_dur_ms), 1) if speech_dur_ms else 0.0,
        "measured_pause_ms": round(float(measured_pause_ms), 1),
        "bc_events_ms": bc_events,
        "speak_end_pause_ms": speak_end_pause,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_v4_long(v091_root: Path, v09_root: Path, split: str) -> list[dict[str, Any]]:
    local = v091_root / "work" / "v4_long_assets" / f"v4_long_{split}.jsonl"
    if local.is_file():
        return read_jsonl(local)
    fallback = v09_root / "work" / "option_c_v4" / "data" / f"{split}.jsonl"
    if not fallback.is_file():
        raise FileNotFoundError(f"Missing both {local} and fallback {fallback}")
    rows = read_jsonl(fallback)
    return [r for r in rows if int(r.get("evt_id", -1)) == 10 and r.get("subtype") in {"listen_pause", "noise_listen"}]


def collect_split(
    duplex_path: Path,
    v4_rows: list[dict[str, Any]],
    audio_root: Path,
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [r for r in read_jsonl(duplex_path) if int(r.get("evt_id", -1)) == 10]
    rows = [("duplex_v2", r) for r in rows] + [("v4_long", r) for r in v4_rows]
    entries: list[dict[str, Any]] = []
    pos_durations: list[float] = []
    neg_durations: list[float] = []
    pos_rms: list[float] = []
    neg_rms: list[float] = []
    missing: list[str] = []
    for source_dataset, rec in rows:
        wav = resolve_audio_path(audio_root, str(rec.get("audio_path", "")))
        if not wav.is_file():
            missing.append(str(wav))
            continue
        pcm = dsp.read_wav_16k(wav)
        ent = make_label_entry(rec, pcm, split, source_dataset)
        for s, e in ent["bc_events_ms"]:
            pos_durations.append(e - s)
            pos_rms.append(interval_rms_db(pcm, s, e))
        if ent["speak_end_pause_ms"] is not None:
            s, e = ent["speak_end_pause_ms"]
            neg_durations.append(e - s)
            neg_rms.append(interval_rms_db(pcm, s, e))
        entries.append(ent)
    stats = {
        "clips": len(entries),
        "bc_events": sum(len(e["bc_events_ms"]) for e in entries),
        "bc_positive_clips": sum(bool(e["bc_events_ms"]) for e in entries),
        "speak_end_pauses": sum(e["speak_end_pause_ms"] is not None for e in entries),
        "duration_only_auc": roc_auc(pos_durations, neg_durations),
        "rms_only_auc": roc_auc(pos_rms, neg_rms),
        "missing_audio": len(missing),
        "subtype_counts": dict(sorted(Counter(e["subtype"] for e in entries).items())),
    }
    if missing:
        stats["missing_audio_examples"] = missing[:10]
    return entries, stats


def write_output(path: Path, train_entries: list[dict[str, Any]], val_entries: list[dict[str, Any]], stats: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "clips": train_entries + val_entries, "meta": stats}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--audio-root", type=Path, default=None)
    ap.add_argument("--out-train-val", type=Path, default=None)
    ap.add_argument("--out-eval-v2", type=Path, default=None)
    args = ap.parse_args()
    root = args.repo_root.resolve()
    v091_root = root / "v091"
    v09_root = root / "v09"
    audio_root = (args.audio_root or v09_root).resolve()
    out_train_val = args.out_train_val or v091_root / "work" / "bc_labels_train_val.json"
    out_eval = args.out_eval_v2 or v091_root / "work" / "bc_labels_eval_v2.json"

    v4_train = load_v4_long(v091_root, v09_root, "train")
    v4_val = load_v4_long(v091_root, v09_root, "val")
    train_entries, train_stats = collect_split(v09_root / "data" / "duplex_v2" / "train.jsonl", v4_train, audio_root, "train")
    val_entries, val_stats = collect_split(v09_root / "data" / "duplex_v2" / "val.jsonl", v4_val, audio_root, "val")
    if train_stats["missing_audio"] or val_stats["missing_audio"]:
        raise RuntimeError(f"Missing train/val audio: train={train_stats['missing_audio']} val={val_stats['missing_audio']}")
    stats = {"train": train_stats, "val": val_stats}
    write_output(out_train_val, train_entries, val_entries, stats)

    eval_rows = [r for r in read_jsonl(v09_root / "data" / "duplex_v2" / "eval_v2.jsonl") if int(r.get("evt_id", -1)) == 10]
    eval_entries: list[dict[str, Any]] = []
    missing_eval = []
    for rec in eval_rows:
        wav = resolve_audio_path(audio_root, str(rec.get("audio_path", "")))
        if not wav.is_file():
            missing_eval.append(str(wav))
            continue
        eval_entries.append(make_label_entry(rec, dsp.read_wav_16k(wav), "eval_v2", "duplex_v2"))
    if missing_eval:
        raise RuntimeError(f"Missing eval_v2 audio: {len(missing_eval)} examples={missing_eval[:5]}")
    eval_payload = {
        "version": 1,
        "clips": eval_entries,
        "meta": {
            "eval_v2": {
                "clips": len(eval_entries),
                "bc_events": sum(len(e["bc_events_ms"]) for e in eval_entries),
                "bc_positive_clips": sum(bool(e["bc_events_ms"]) for e in eval_entries),
                "speak_end_pauses": sum(e["speak_end_pause_ms"] is not None for e in eval_entries),
                "subtype_counts": dict(sorted(Counter(e["subtype"] for e in eval_entries).items())),
            }
        },
    }
    out_eval.parent.mkdir(parents=True, exist_ok=True)
    out_eval.write_text(json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"train": train_stats, "val": val_stats, "eval_v2": eval_payload["meta"]["eval_v2"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
