"""Gate 4 automated audio & timeline diagnostics for VAD-less 1.0x runs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

import numpy as np

from tofu_llm.eval.real_mic_gate import char_error_rate

SPEECH_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp" / "current" / "speech.exe"

PERSONA_LEAK_TERMS = ("トウフ", "ご学友", "履修", "単位", "大学2年生")


def parse_vtt_cues(vtt_path: Path) -> list[tuple[float, float, str]]:
    """Parse VTT cues into (start_s, end_s, text)."""
    lines = vtt_path.read_text(encoding="utf-8").splitlines()
    cues: list[tuple[float, float, str]] = []
    ts_re = re.compile(r"(\d+):(\d+):(\d+\.\d+)\s+-->\s+(\d+):(\d+):(\d+\.\d+)")
    i = 0
    while i < len(lines):
        m = ts_re.search(lines[i])
        if m:
            h1, m1, s1, h2, m2, s2 = m.groups()
            t0 = int(h1) * 3600 + int(m1) * 60 + float(s1)
            t1 = int(h2) * 3600 + int(m2) * 60 + float(s2)
            i += 1
            txt_parts = []
            while i < len(lines) and lines[i].strip():
                txt_parts.append(lines[i].strip())
                i += 1
            cues.append((t0, t1, " ".join(txt_parts)))
        i += 1
    return cues


def merge_speech_windows(cues: list[tuple[float, float, str]], gap_s: float = 1.5) -> list[tuple[float, float, str]]:
    """Group nearby VTT cues into logical interviewer question windows."""
    if not cues:
        return []
    merged: list[tuple[float, float, str]] = []
    cur_s, cur_e, cur_t = cues[0]
    for s, e, t in cues[1:]:
        if s - cur_e <= gap_s:
            cur_e = max(cur_e, e)
            cur_t = f"{cur_t} {t}"
        else:
            merged.append((cur_s, cur_e, cur_t))
            cur_s, cur_e, cur_t = s, e, t
    merged.append((cur_s, cur_e, cur_t))
    return merged


def normalize_sentence(text: str) -> str:
    return re.sub(r"[\s、。,.!?！？「」『』()（）]+", "", text).strip()


def run_tts_clause_asr_check(tts_wav: Path, clauses: list[dict], max_cer: float = 0.20) -> list[dict]:
    """Slice isolated `.tts.wav` at each clause window and run Qwen3-ASR to catch gibberish."""
    if not tts_wav.exists() or not SPEECH_EXE.exists() or not clauses:
        return []

    with wave.open(str(tts_wav), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    bad_clauses: list[dict] = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        wav_paths: list[Path] = []
        meta: list[dict] = []
        for idx, c in enumerate(clauses):
            s = float(c.get("play_start_s", 0.0))
            d = float(c.get("play_dur_s", 0.0))
            if d < 0.35:
                continue
            s_idx = max(0, int((s - 0.05) * sr))
            e_idx = min(len(pcm), int((s + d + 0.05) * sr))
            if e_idx <= s_idx + sr // 4:
                continue
            seg_path = td_path / f"c_{idx:04d}.wav"
            with wave.open(str(seg_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm[s_idx:e_idx].tobytes())
            wav_paths.append(seg_path)
            meta.append({"idx": idx, "start_s": s, "dur_s": d, "ref": str(c.get("text", "")), "file": seg_path.name})

        if not wav_paths:
            return []

        cmd = [
            str(SPEECH_EXE),
            "asr",
            "qwen3-asr-1.7b:q6_k",
            "--language",
            "ja",
            "--format",
            "json",
            *[str(p) for p in wav_paths],
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
        asr_map: dict[str, str] = {}
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            asr_map[Path(obj["file"]).name] = str(obj.get("text") or "").strip()

        for m in meta:
            hyp = asr_map.get(m["file"], "")
            ref = re.sub(r"AI", "エーアイ", m["ref"], flags=re.IGNORECASE)
            hyp_n = re.sub(r"AI", "エーアイ", hyp, flags=re.IGNORECASE)
            cer = char_error_rate(ref, hyp_n)
            if cer > max_cer:
                bad_clauses.append(
                    {
                        "start_s": m["start_s"],
                        "ref": m["ref"],
                        "hyp": hyp,
                        "cer": round(cer, 4),
                    }
                )
    return bad_clauses


def analyze(
    json_path: Path,
    vtt_path: Path | None,
    tts_wav_path: Path | None,
    persona: str,
    run_asr: bool,
) -> dict:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    events = data.get("events", data) if isinstance(data, dict) else data
    turn_ends = [e for e in events if e.get("event") == "turn_end"]
    clauses = [e for e in events if e.get("event") == "tts_clause"]
    yields = [e for e in events if e.get("event") == "yield"]

    # 1. Repetition loop check
    phrase_counts: Counter[str] = Counter()
    for te in turn_ends:
        txt = str(te.get("plain_text") or "")
        for part in re.split(r"[。！？!?\n]+", txt):
            norm = normalize_sentence(part)
            if len(norm) >= 6:
                phrase_counts[norm] += 1
    repeated_phrases = {k: v for k, v in phrase_counts.items() if v >= 3}

    # 2. Persona leakage check (when general)
    persona_leaks: list[dict] = []
    if persona == "general":
        for te in turn_ends:
            txt = str(te.get("plain_text") or "")
            hits = [term for term in PERSONA_LEAK_TERMS if term in txt]
            if hits:
                persona_leaks.append({"at_s": te.get("at_s"), "hits": hits, "text": txt})

    # 3. VTT silence-window false trigger & question coverage checks
    false_silence_triggers: list[dict] = []
    missed_questions: list[dict] = []
    if vtt_path is not None and vtt_path.exists():
        cues = parse_vtt_cues(vtt_path)
        windows = merge_speech_windows(cues, gap_s=1.8)
        # Skip intro window (<20s) and closing farewell (>545s) for interview question coverage
        question_windows = [w for w in windows if 22.0 <= w[0] <= 535.0]
        for idx, (ws, we, wt) in enumerate(question_windows):
            next_start = question_windows[idx + 1][0] if idx + 1 < len(question_windows) else we + 20.0
            # Expect an AI response starting within [we - 1.5, min(next_start, we + 12.0)]
            resp_turns = [
                te
                for te in turn_ends
                if te.get("action") == "speak"
                and (we - 1.5) <= float(te.get("at_s", -1.0)) <= min(next_start, we + 12.0)
            ]
            if not resp_turns:
                missed_questions.append({"window_start": round(ws, 1), "window_end": round(we, 1), "text": wt})

            # False silence triggers: turns starting > 18s after question end and > 4s before next question
            if next_start - we > 22.0:
                spurious = [
                    te
                    for te in turn_ends
                    if te.get("action") == "speak"
                    and (we + 18.0) < float(te.get("at_s", -1.0)) < (next_start - 3.0)
                ]
                for sp in spurious:
                    false_silence_triggers.append(
                        {"at_s": sp.get("at_s"), "text": sp.get("plain_text"), "silence_gap": f"{we:.1f}..{next_start:.1f}"}
                    )

    # 4. TTS gibberish ASR check
    tts_gibberish = run_tts_clause_asr_check(tts_wav_path, clauses) if (run_asr and tts_wav_path) else []

    e2e_vals = [float(c["e2e_ms"]) for c in clauses if c.get("clause_index") == 0 and c.get("e2e_ms") is not None]
    median_e2e = float(np.median(e2e_vals)) if e2e_vals else None

    passed = (
        len(false_silence_triggers) == 0
        and len(missed_questions) == 0
        and len(repeated_phrases) == 0
        and len(persona_leaks) == 0
        and len(tts_gibberish) == 0
    )

    return {
        "passed": passed,
        "total_speak_turns": sum(1 for te in turn_ends if te.get("action") == "speak"),
        "total_tts_clauses": len(clauses),
        "total_yields": len(yields),
        "median_first_clause_e2e_ms": round(median_e2e, 1) if median_e2e is not None else None,
        "false_silence_triggers": false_silence_triggers,
        "missed_questions": missed_questions,
        "repeated_phrases": repeated_phrases,
        "persona_leaks": persona_leaks,
        "tts_gibberish_clauses": tts_gibberish,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Gate 4 1.0x real-time run.")
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--vtt", type=Path, default=None)
    ap.add_argument("--tts-wav", type=Path, default=None)
    ap.add_argument("--persona", choices=("tofu", "general"), default="general")
    ap.add_argument("--asr-check", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tts_wav = args.tts_wav or args.json.with_suffix(".tts.wav")
    report = analyze(args.json, args.vtt, tts_wav, persona=args.persona, run_asr=args.asr_check)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
