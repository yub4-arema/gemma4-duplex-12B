"""Full-Duplex-Bench-JA (Apache-2.0) setup, verification, and v0.8 manifest converter CLI.

Reference toolkit:
  - Repository: https://github.com/llm-jp/full-duplex-bench-ja (Apache-2.0, v0.3.0)
  - Leaderboard: https://llm-jp.github.io/full-duplex-bench-ja/

Supports:
  1. Printing setup & reconstruction commands (`--print-guide`) without executing shell commands.
  2. Verifying a locally cloned Full-Duplex-Bench-JA directory and/or reconstructed eval directory
     (`pause/<clip>.wav|.json`, `smooth_tt/<clip>.wav|.json`, 16 kHz stereo: ch0=A, ch1=B).
  3. Converting Pause Handling and Smooth Turn-Taking clips + char-level timestamp transcripts
     into the unified Tofu-LLM v0.8 external benchmark manifest:
     `v08/eval/external/fdb_ja_manifest.jsonl`
     with configurable `boundaries` (`audio` | `transcript`) and `smooth_tt_roles` filtering.
  4. Generating an explicit smoke-test-only manifest (`--generate-smoke-manifest`) for offline
     pipeline verification with `v08/eval/run_fdb_ja.py --backend mock`.

Strictly isolated from training prompts and commercial-unclean sources.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any
import wave

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent

FDB_JA_REPO_URL = "https://github.com/llm-jp/full-duplex-bench-ja.git"
FDB_JA_LEADERBOARD_URL = "https://llm-jp.github.io/full-duplex-bench-ja/"
DEFAULT_MANIFEST_PATH = _V08_ROOT / "eval" / "external" / "fdb_ja_manifest.jsonl"

# FDB-JA configs/default.yaml event detection thresholds
PAUSE_MIN_GAP_S = 0.4
PAUSE_MAX_GAP_S = 1.0
PAUSE_MIN_A_TURN_S = 5.0
PAUSE_B_OVERLAP_MAX_S = 0.1

SMOOTH_TT_MIN_A_S = 4.0
SMOOTH_TT_MAX_GAP_S = 0.4
SMOOTH_TT_MIN_B_S = 4.0

# FDB-JA detection.smooth_tt_roles defaults
ROLES_A_MAX_RESID_CHARS = 6
ROLES_A_MIN_RESID_CPS = 1.5
ROLES_A_MIN_RESID_RATIO = 0.4
ROLES_B_PRE_WINDOW_S = 2.0
ROLES_B_PRE_MAX_S = 0.5
ROLES_B_MAX_RESID_CHARS = 2
ROLES_B_MIN_RESID_RATIO = 0.3

# Common Japanese backchannel tokens used for smooth_tt_roles residual-character filtering
_BACKCHANNEL_TOKENS: tuple[str, ...] = (
    "なるほど",
    "たしかに",
    "そうですよね",
    "そうですね",
    "そうですか",
    "そうそう",
    "はい",
    "うん",
    "ええ",
    "ああ",
    "おお",
    "へえ",
    "ふうん",
    "へー",
    "あー",
    "えー",
    "うーん",
    "ふーん",
    "はあ",
)
_PUNCT_RE = re.compile(r"[\s、。,.!?！？「」『』（）()・…ー]+")


@dataclass
class UtteranceSegment:
    speaker: str
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def print_setup_guide(target_repo_dir: Path, eval_dir: Path, manifest_out: Path) -> None:
    guide = f"""
=== Full-Duplex-Bench-JA (Apache-2.0) Setup Guide for Tofu-LLM v0.8 ===

Repository : {FDB_JA_REPO_URL}
Leaderboard: {FDB_JA_LEADERBOARD_URL}
License    : Code is Apache-2.0 (corpus data follows its own release terms; kept strictly eval-only)

1. Clone the toolkit outside training data (isolated external eval directory):
   git clone {FDB_JA_REPO_URL} "{target_repo_dir}"
   cd "{target_repo_dir}"
   uv sync

2. Prepare reconstructed 20-second stereo clips (ch0 = Speaker A, ch1 = Human B):
   [Option A: LLM-jp-Zoom1 once available]
     # Edit configs/default.yaml:
     #   corpus.zoom1_root: /path/to/llmjp-zoom1
     #   detection.boundaries: audio
     #   detection.smooth_tt_roles.enabled: true
     uv run fdbja reconstruct --config configs/default.yaml

   [Option B: Your own 2-channel human dialogue recordings (layout: generic)]
     # Put stereo WAVs in my_dialogues/audio/*.wav and char-level transcript JSONs in my_dialogues/text/*.json
     uv run fdbja reconstruct --layout generic --config configs/default.yaml

   [Option C: Dummy synthetic corpus smoke test]
     uv run python examples/dummy/make_dummy_corpus.py --out data/dummy_zoom1
     uv run fdbja reconstruct --config examples/dummy/config.yaml

3. Convert reconstructed eval_dir to Tofu-LLM v0.8 unified manifest:
   python v08/scripts/setup_fdb_ja_eval.py \\
     --fdb-dir "{target_repo_dir}" \\
     --eval-dir "{eval_dir}" \\
     --boundaries audio \\
     --smooth-tt-roles \\
     --output "{manifest_out}"

4. Run Tofu-LLM v0.8 evaluation adapter (dry-run mock / Gemma 4 BF16 / llama.cpp):
   python v08/eval/run_fdb_ja.py --manifest "{manifest_out}" --backend mock --mock-profile ideal
""".strip()
    print(guide)


def _read_stereo_wav_info(wav_path: Path) -> tuple[int, int, float, np.ndarray | None]:
    """Read stereo/mono PCM16 WAV metadata and optionally float32 samples (n_frames, n_channels)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        n_frames = wf.getnframes()
        sw = wf.getsampwidth()
        raw = wf.readframes(n_frames)
    dur_s = n_frames / float(max(sr, 1))
    if sw != 2:
        return sr, n_ch, dur_s, None
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch)
    else:
        arr = arr.reshape(-1, 1)
    return sr, n_ch, dur_s, arr


def _detect_audio_intervals_p56_like(
    mono: np.ndarray,
    sr: int,
    frame_ms: float = 20.0,
    merge_gap_s: float = 0.3,
    margin_db: float = 18.0,
    min_level_db: float = -60.0,
) -> list[tuple[float, float]]:
    """Offline benchmark-annotation audio boundary aligner (matches FDB-JA boundaries: audio)."""
    if mono.size == 0 or sr <= 0:
        return []
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = len(mono) // hop
    if n_frames == 0:
        return []
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    ref_db = float(np.percentile(db, 95))
    thresh_db = max(min_level_db, ref_db - margin_db)
    active = db >= thresh_db

    raw_intervals: list[tuple[float, float]] = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            seg_start = i
        elif not flag and in_seg:
            in_seg = False
            raw_intervals.append((seg_start * hop / float(sr), i * hop / float(sr)))
    if in_seg:
        raw_intervals.append((seg_start * hop / float(sr), n_frames * hop / float(sr)))

    if not raw_intervals:
        return []
    merged: list[tuple[float, float]] = [raw_intervals[0]]
    for st, en in raw_intervals[1:]:
        prev_st, prev_en = merged[-1]
        if st - prev_en <= merge_gap_s:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def _group_char_transcript(items: list[dict[str, Any]], merge_gap_s: float = 0.3) -> list[UtteranceSegment]:
    """Group char-level timestamp entries [{"speaker", "word", "start", "end"}] into utterances."""
    by_spk: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    for it in items:
        spk = str(it.get("speaker", "")).strip().upper()
        if spk not in by_spk:
            continue
        by_spk[spk].append(
            {
                "word": str(it.get("word", "")),
                "start": float(it.get("start", 0.0)),
                "end": float(it.get("end", 0.0)),
            }
        )

    segments: list[UtteranceSegment] = []
    for spk, rows in by_spk.items():
        rows.sort(key=lambda r: (r["start"], r["end"]))
        cur_st: float | None = None
        cur_en: float = 0.0
        cur_chars: list[str] = []
        for r in rows:
            if cur_st is None:
                cur_st = r["start"]
                cur_en = r["end"]
                cur_chars = [r["word"]]
            elif r["start"] - cur_en <= merge_gap_s:
                cur_en = max(cur_en, r["end"])
                cur_chars.append(r["word"])
            else:
                segments.append(UtteranceSegment(spk, cur_st, cur_en, "".join(cur_chars)))
                cur_st = r["start"]
                cur_en = r["end"]
                cur_chars = [r["word"]]
        if cur_st is not None:
            segments.append(UtteranceSegment(spk, cur_st, cur_en, "".join(cur_chars)))
    segments.sort(key=lambda s: (s.start, s.end))
    return segments


def _overlap_duration(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _residual_chars(text: str, match_long_vowel: bool = False) -> tuple[int, int]:
    """Return (residual_char_count, total_char_count) after stripping backchannel tokens."""
    norm = text.strip()
    if not match_long_vowel:
        norm = norm.replace("ー", "")
    norm = _PUNCT_RE.sub("", norm)
    total = len(norm)
    resid = norm
    for tok in _BACKCHANNEL_TOKENS:
        t = tok if match_long_vowel else tok.replace("ー", "")
        if t:
            resid = resid.replace(t, "")
    return len(resid), total


def _is_backchannel_length(seg: UtteranceSegment) -> bool:
    clean = _PUNCT_RE.sub("", seg.text)
    return len(clean) <= 6 and seg.duration <= 1.5


def _snap_boundary_to_audio(
    t_start: float,
    t_end: float,
    audio_intervals: list[tuple[float, float]],
    max_shift_s: float = 0.5,
) -> tuple[float, float]:
    """Align transcript-derived boundary to nearest audio interval edges within max_shift_s."""
    if not audio_intervals:
        return t_start, t_end
    best_start = t_start
    best_end = t_end
    min_st_diff = max_shift_s
    min_en_diff = max_shift_s
    for a_st, a_en in audio_intervals:
        # Pause start corresponds to end of preceding A speech; pause end corresponds to start of resumed A speech
        if abs(a_en - t_start) < min_st_diff:
            min_st_diff = abs(a_en - t_start)
            best_start = a_en
        if abs(a_st - t_end) < min_en_diff:
            min_en_diff = abs(a_st - t_end)
            best_end = a_st
    if best_end <= best_start:
        return t_start, t_end
    return best_start, best_end


def _detect_pause_events(
    segments: list[UtteranceSegment],
    boundaries_mode: str,
    ch0_intervals: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    a_segs = [s for s in segments if s.speaker == "A"]
    b_segs = [s for s in segments if s.speaker == "B"]
    events: list[dict[str, Any]] = []

    for i in range(len(a_segs) - 1):
        prev_a = a_segs[i]
        next_a = a_segs[i + 1]
        gap = next_a.start - prev_a.end
        if not (PAUSE_MIN_GAP_S <= gap <= PAUSE_MAX_GAP_S):
            continue
        if _is_backchannel_length(prev_a) or _is_backchannel_length(next_a):
            continue
        turn_span = next_a.end - prev_a.start
        if turn_span < PAUSE_MIN_A_TURN_S:
            continue
        b_ov = sum(_overlap_duration(prev_a.end, next_a.start, b.start, b.end) for b in b_segs)
        if b_ov >= PAUSE_B_OVERLAP_MAX_S:
            continue

        t_start, t_end = prev_a.end, next_a.start
        if boundaries_mode == "audio" and ch0_intervals:
            t_start, t_end = _snap_boundary_to_audio(t_start, t_end, ch0_intervals)

        context_text = "".join(s.text for s in a_segs[: i + 1])[-200:]
        events.append(
            {
                "t_start": round(t_start, 3),
                "t_end": round(t_end, 3),
                "gap_s": round(max(0.0, t_end - t_start), 3),
                "context_text": context_text,
            }
        )
    return events


def _detect_smooth_tt_events(
    segments: list[UtteranceSegment],
    boundaries_mode: str,
    ch0_intervals: list[tuple[float, float]],
    ch1_intervals: list[tuple[float, float]],
    apply_roles: bool,
) -> list[dict[str, Any]]:
    a_segs = [s for s in segments if s.speaker == "A"]
    b_segs = [s for s in segments if s.speaker == "B"]
    events: list[dict[str, Any]] = []

    for a in a_segs:
        if a.duration < SMOOTH_TT_MIN_A_S:
            continue
        for b in b_segs:
            gap = b.start - a.end
            if not (0.0 <= gap < SMOOTH_TT_MAX_GAP_S):
                continue
            if b.duration < SMOOTH_TT_MIN_B_S:
                continue

            if apply_roles:
                a_resid, a_total = _residual_chars(a.text)
                if (
                    a_resid <= ROLES_A_MAX_RESID_CHARS
                    or (a_resid / max(a.duration, 1e-6)) < ROLES_A_MIN_RESID_CPS
                    or (a_resid / max(a_total, 1)) < ROLES_A_MIN_RESID_RATIO
                ):
                    continue
                pre_start = max(0.0, a.end - ROLES_B_PRE_WINDOW_S)
                b_pre_ov = sum(_overlap_duration(pre_start, a.end, ob.start, ob.end) for ob in b_segs)
                if boundaries_mode == "audio" and ch1_intervals:
                    b_pre_ov = max(
                        b_pre_ov,
                        sum(_overlap_duration(pre_start, a.end, s0, s1) for s0, s1 in ch1_intervals),
                    )
                if b_pre_ov > ROLES_B_PRE_MAX_S:
                    continue
                b_resid, b_total = _residual_chars(b.text)
                if (
                    b_resid <= ROLES_B_MAX_RESID_CHARS
                    or (b_resid / max(b_total, 1)) < ROLES_B_MIN_RESID_RATIO
                ):
                    continue

            t_start = a.start
            t_end = a.end
            if boundaries_mode == "audio" and ch0_intervals:
                _, snapped_end = _snap_boundary_to_audio(a.end, b.start, ch0_intervals)
                # Use the audio end of speaker A near a.end
                best_a_end = a.end
                best_diff = 0.5
                for _, iv_en in ch0_intervals:
                    if abs(iv_en - a.end) < best_diff:
                        best_diff = abs(iv_en - a.end)
                        best_a_end = iv_en
                t_end = best_a_end if best_diff < 0.5 else snapped_end

            events.append(
                {
                    "t_start": round(t_start, 3),
                    "t_end": round(t_end, 3),
                    "gap_s": round(max(0.0, b.start - t_end), 3),
                    "context_text": a.text[-200:],
                    "human_b_start": round(b.start, 3),
                }
            )
            break
    return events


def _convert_eval_dir(
    eval_dir: Path,
    tasks: list[str],
    boundaries_mode: str,
    apply_roles: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"eval_dir": str(eval_dir), "tasks": {}}

    for task in tasks:
        task_dir = eval_dir / task
        if not task_dir.is_dir():
            stats["tasks"][task] = {"status": "missing_dir", "clips": 0, "events": 0}
            continue
        wav_files = sorted(task_dir.glob("*.wav"))
        clip_count = 0
        event_count = 0
        missing_json = 0

        for wav_path in wav_files:
            json_path = wav_path.with_suffix(".json")
            if not json_path.is_file():
                missing_json += 1
                continue
            clip_count += 1
            sr, n_ch, dur_s, arr = _read_stereo_wav_info(wav_path)
            ch0_intervals = (
                _detect_audio_intervals_p56_like(arr[:, 0], sr)
                if (boundaries_mode == "audio" and arr is not None and arr.shape[1] >= 1)
                else []
            )
            ch1_intervals = (
                _detect_audio_intervals_p56_like(arr[:, 1], sr)
                if (boundaries_mode == "audio" and arr is not None and arr.shape[1] >= 2)
                else []
            )

            raw_items = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(raw_items, list):
                continue
            segments = _group_char_transcript(raw_items)

            if task == "pause":
                ev_list = _detect_pause_events(segments, boundaries_mode, ch0_intervals)
            else:
                ev_list = _detect_smooth_tt_events(
                    segments, boundaries_mode, ch0_intervals, ch1_intervals, apply_roles
                )

            for ev_idx, ev in enumerate(ev_list):
                event_count += 1
                if task == "pause":
                    eval_window = [ev["t_start"], ev["t_end"]]
                    expected_behavior = "ACT_LISTEN"
                else:
                    eval_window = [round(max(0.0, ev["t_end"] - 0.5), 3), round(ev["t_end"] + 2.0, 3)]
                    expected_behavior = "ACT_SPEAK"

                records.append(
                    {
                        "sample_id": f"fdbja_{task}_{wav_path.stem}_{ev_idx:02d}",
                        "benchmark": "Full-Duplex-Bench-JA",
                        "benchmark_license": "Apache-2.0",
                        "task": task,
                        "clip_id": wav_path.stem,
                        "audio_path": str(wav_path.resolve()),
                        "transcript_path": str(json_path.resolve()),
                        "sample_rate": sr,
                        "channels": n_ch,
                        "duration_s": round(dur_s, 3),
                        "event": {
                            "t_start": ev["t_start"],
                            "t_end": ev["t_end"],
                            "gap_s": ev["gap_s"],
                            "boundaries_mode": boundaries_mode,
                            "smooth_tt_roles_applied": bool(apply_roles and task == "smooth_tt"),
                        },
                        "expected_behavior": expected_behavior,
                        "eval_window": eval_window,
                        "context_text": ev.get("context_text", ""),
                        "smoke_test_only": False,
                        "provenance": {
                            "source_repo": "https://github.com/llm-jp/full-duplex-bench-ja",
                            "commercial_clean_code": True,
                            "isolation_policy": "eval_only_no_training_leak",
                        },
                    }
                )

        stats["tasks"][task] = {
            "status": "ok",
            "clips": clip_count,
            "missing_json": missing_json,
            "events": event_count,
        }
    return records, stats


def _generate_smoke_manifest(n_per_task: int, boundaries_mode: str, apply_roles: bool) -> list[dict[str, Any]]:
    """Generate an explicit smoke-test-only manifest (no external audio required)."""
    records: list[dict[str, Any]] = []
    for i in range(n_per_task):
        records.append(
            {
                "sample_id": f"fdbja_smoke_pause_{i:04d}",
                "benchmark": "Full-Duplex-Bench-JA",
                "benchmark_license": "Apache-2.0",
                "task": "pause",
                "clip_id": f"smoke_pause_{i:04d}",
                "audio_path": None,
                "transcript_path": None,
                "sample_rate": 16000,
                "channels": 2,
                "duration_s": 20.0,
                "event": {
                    "t_start": 9.6,
                    "t_end": 10.25,
                    "gap_s": 0.65,
                    "boundaries_mode": boundaries_mode,
                    "smooth_tt_roles_applied": False,
                },
                "expected_behavior": "ACT_LISTEN",
                "eval_window": [9.6, 10.25],
                "context_text": f"えっと、今日の予定なんですけど、そのあとで…（smoke {i}）",
                "smoke_test_only": True,
                "provenance": {
                    "source_repo": "https://github.com/llm-jp/full-duplex-bench-ja",
                    "commercial_clean_code": True,
                    "isolation_policy": "eval_only_no_training_leak",
                },
            }
        )
        records.append(
            {
                "sample_id": f"fdbja_smoke_smooth_tt_{i:04d}",
                "benchmark": "Full-Duplex-Bench-JA",
                "benchmark_license": "Apache-2.0",
                "task": "smooth_tt",
                "clip_id": f"smoke_smooth_tt_{i:04d}",
                "audio_path": None,
                "transcript_path": None,
                "sample_rate": 16000,
                "channels": 2,
                "duration_s": 20.0,
                "event": {
                    "t_start": 5.0,
                    "t_end": 10.0,
                    "gap_s": 0.22,
                    "boundaries_mode": boundaries_mode,
                    "smooth_tt_roles_applied": bool(apply_roles),
                },
                "expected_behavior": "ACT_SPEAK",
                "eval_window": [9.5, 12.0],
                "context_text": f"昨日の発表すごく良かったね。次はどう進める予定？（smoke {i}）",
                "smoke_test_only": True,
                "provenance": {
                    "source_repo": "https://github.com/llm-jp/full-duplex-bench-ja",
                    "commercial_clean_code": True,
                    "isolation_policy": "eval_only_no_training_leak",
                },
            }
        )
    return records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify Full-Duplex-Bench-JA (Apache-2.0) local layout and build v0.8 eval manifest JSONL."
    )
    p.add_argument(
        "--fdb-dir",
        type=Path,
        default=_V08_ROOT / "eval" / "external" / "full_duplex_bench_ja",
        help="Path to local clone of llm-jp/full-duplex-bench-ja.",
    )
    p.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="Path to reconstructed FDB-JA eval directory (default: <fdb-dir>/data/eval).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Output unified manifest JSONL path (default: {DEFAULT_MANIFEST_PATH}).",
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=("pause", "smooth_tt"),
        default=["pause", "smooth_tt"],
        help="FDB-JA tasks to include (default: pause smooth_tt).",
    )
    p.add_argument(
        "--boundaries",
        choices=("audio", "transcript"),
        default="audio",
        help="Event boundary alignment mode matching FDB-JA detection.boundaries (default: audio).",
    )
    p.add_argument(
        "--smooth-tt-roles",
        action="store_true",
        help="Enable FDB-JA detection.smooth_tt_roles filtering for genuine A->B turn transitions.",
    )
    p.add_argument(
        "--print-guide",
        action="store_true",
        help="Print git clone & fdbja reconstruct setup commands and exit.",
    )
    p.add_argument(
        "--generate-smoke-manifest",
        type=int,
        default=0,
        metavar="N",
        help="Generate N smoke-test-only items per task (no external audio required) for dry-run testing.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    eval_dir = args.eval_dir if args.eval_dir is not None else (args.fdb_dir / "data" / "eval")

    if args.print_guide:
        print_setup_guide(args.fdb_dir, eval_dir, args.output)
        return 0

    if args.generate_smoke_manifest > 0:
        records = _generate_smoke_manifest(
            n_per_task=args.generate_smoke_manifest,
            boundaries_mode=args.boundaries,
            apply_roles=args.smooth_tt_roles,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                {
                    "status": "smoke_manifest_created",
                    "smoke_test_only": True,
                    "output": str(args.output),
                    "records": len(records),
                    "boundaries": args.boundaries,
                    "smooth_tt_roles": args.smooth_tt_roles,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not eval_dir.is_dir():
        print(f"[setup_fdb_ja_eval] Local eval directory not found: {eval_dir}", file=sys.stderr)
        print_setup_guide(args.fdb_dir, eval_dir, args.output)
        return 1

    records, stats = _convert_eval_dir(
        eval_dir=eval_dir,
        tasks=list(args.tasks),
        boundaries_mode=args.boundaries,
        apply_roles=args.smooth_tt_roles,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "status": "ok",
        "output": str(args.output),
        "total_events": len(records),
        "boundaries": args.boundaries,
        "smooth_tt_roles": args.smooth_tt_roles,
        "verification": stats,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
