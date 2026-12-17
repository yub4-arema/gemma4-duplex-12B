"""Make the answer key for G7: when the user started speaking before each stop in the variational-calculus log.

    python v091/scripts/yield_ref.py cut               # clips of the mic recording into v091/work/yield_ref/
    python v091/scripts/yield_ref.py ask [--runs 2]    # Gemini (agy -p) listens; raw answers saved next to the clips
    python v091/scripts/yield_ref.py build             # rail/data/yield_ref.jsonl from the raw answers

The recording is the user's voice: it stays under v091/work/ (git-ignored) and only the times go to rail/data/.
Audio is judged by Gemini only (v091/AGENTS.md rule 2); this script never estimates the onset from the waveform.
Two independent answers must agree within 0.3 s; otherwise the row is written with `needs_human: true`.
Reads v09/work/talk_logs/ and never writes to v09/.
"""

import hashlib
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOG = REPO / "v09" / "work" / "talk_logs" / "20261216_000545"
WORK = REPO / "v091" / "work" / "yield_ref"
OUT = REPO / "v091" / "rail" / "data" / "yield_ref.jsonl"
BEFORE_S, AFTER_S, AGREE_S = 6.0, 0.5, 0.3
PROMPT = (
    "添付の音声は、利用者とAIが声で会話している録音のうち約 6 秒です。{wav} を聴いてください。"
    "録音の最後で、利用者（人間の声）はまだ話しています。その、最後の発話の話し始めの時刻を、"
    "録音の先頭からの秒数で、小数第 1 位まで答えてください。それより前に別の発話があっても、数えません。"
    "AIの合成音声の声は無視します。最後に利用者の声が聞こえなければ none と答えます。"
    "最後の行は `時刻: 4.3` または `時刻: none` の形にしてください。"
)


def clips() -> list[dict]:
    events = [json.loads(line) for line in LOG.joinpath("events.jsonl").read_text(encoding="utf-8").splitlines()]
    t0 = next(e["rel_s"] for e in events if e["type"] == "session.start")
    return [
        {"id": f"yield_{e['playback_id']}", "reason": e["reason"], "yield_wav_s": round(e["rel_s"] - t0, 3)}
        for e in events
        if e["type"] == "yield"
    ]


def cut() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    with wave.open(str(LOG / "mic_conn1.wav")) as w:
        rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        for c in clips():
            start = max(0.0, c["yield_wav_s"] - BEFORE_S)
            w.setpos(int(start * rate))
            frames = w.readframes(int((c["yield_wav_s"] + AFTER_S - start) * rate))
            with wave.open(str(WORK / f"{c['id']}.wav"), "wb") as o:
                o.setnchannels(ch), o.setsampwidth(width), o.setframerate(rate), o.writeframes(frames)
            c["clip_start_s"] = start
            print(c)
    (WORK / "clips.json").write_text(json.dumps([{**c, "clip_start_s": max(0.0, c["yield_wav_s"] - BEFORE_S)} for c in clips()], ensure_ascii=False, indent=1), encoding="utf-8")


def ask(runs: int) -> None:
    for c in clips():
        for k in range(runs):
            wav = WORK / f"{c['id']}.wav"
            r = subprocess.run(
                ["agy", "-p", PROMPT.format(wav=wav), "--add-dir", str(WORK), "--mode", "plan"],
                capture_output=True, text=True, encoding="utf-8",
            )
            (WORK / f"{c['id']}.run{k + 1}.txt").write_text(r.stdout, encoding="utf-8")
            print(c["id"], k + 1, r.stdout.strip().splitlines()[-1:] or r.stderr[:200])


def answer(path: Path) -> float | None:
    m = re.findall(r"時刻:\s*(none|[0-9]+(?:\.[0-9]+)?)", path.read_text(encoding="utf-8"))
    return None if not m or m[-1] == "none" else float(m[-1])


def build() -> None:
    meta = {c["id"]: c for c in json.loads((WORK / "clips.json").read_text(encoding="utf-8"))}
    mic = hashlib.sha256((LOG / "mic_conn1.wav").read_bytes()).hexdigest()
    rows = []
    for cid, c in meta.items():
        runs = [answer(p) for p in sorted(WORK.glob(f"{cid}.run*.txt"))]
        ok = len(runs) >= 2 and all(r is not None and r > 0.1 for r in runs) and max(runs) - min(runs) <= AGREE_S + 1e-9  # 0.0 = already talking at the clip start
        onset = round(c["clip_start_s"] + sum(runs) / len(runs), 2) if ok else None
        rows.append({"id": cid, "reason": c["reason"], "mic_sha256": mic, "yield_wav_s": c["yield_wav_s"], "answers_s": runs, "onset_wav_s": onset, "needs_human": not ok})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(OUT.relative_to(REPO), len(rows), "needs_human:", sum(r["needs_human"] for r in rows))


if __name__ == "__main__":
    args = sys.argv[1:]
    {"cut": cut, "ask": lambda: ask(int(args[args.index("--runs") + 1]) if "--runs" in args else 2), "build": build}[args[0]]()
