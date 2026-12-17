"""Write the answer keys of the v0.9.1 goals into `v091/rail/data/`.

    python v091/scripts/build_rail_data.py

Audio stays where it is (it is large, and some of it must not go public); only its SHA-256 is written, so a
run log can be matched to the exact clip it heard. Reads `v09/` and `v091_prev/` without writing to them.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
V09 = REPO / "v09"
PREV = REPO / "v091_prev" / "work" / "backchannel"
OUT = REPO / "v091" / "rail" / "data"
BATCHES = ("b1", "b2", "b3", "b4")
EVAL_V2_KEYS = ("lead_in_ms", "speech_dur_ms", "total_ms", "measured_pause_ms")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(path.relative_to(REPO), len(rows))


def eval_v2() -> None:
    rows = []
    for line in open(V09 / "data" / "duplex_v2" / "eval_v2.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("audio_path") is None or r.get("evt_id") is None:
            continue
        meta = r.get("meta") or {}
        rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "evt_id": int(r["evt_id"]),
                "action_id": int(r["action_id"]),
                "audio": "v09/" + r["audio_path"],
                "audio_sha256": sha256(V09 / r["audio_path"]),
                **{k: meta.get(k) for k in EVAL_V2_KEYS},
            }
        )
    write_jsonl(OUT / "eval_v2.jsonl", rows)
    amb = V09 / "work" / "duplex_v2_wavs" / "eval_v2" / "ambient_5min.wav"
    (OUT / "eval_v2_ambient.json").write_text(
        json.dumps({"audio": "v09/work/duplex_v2_wavs/eval_v2/ambient_5min.wav", "audio_sha256": sha256(amb), "seconds": 300.0})
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def talks_test() -> None:
    """The `test` split of the four Gemini Task batches: long talks, short turns, and talk during playback."""
    rows = []
    for b in BATCHES:
        d = PREV / b
        cuts = {r["key"]: r["word_cuts"] for r in map(json.loads, open(d / "align.jsonl", encoding="utf-8")) if r.get("ok")}
        votes = {r["id"]: r for r in map(json.loads, open(d / "labels_listener.jsonl", encoding="utf-8"))}
        for c in map(json.loads, open(d / "clips.jsonl", encoding="utf-8")):
            if c["split"] != "test":
                continue
            row = {
                "id": c["id"],
                "source": c["source"],
                "field": c["field"],
                "expect": c.get("expect"),
                "audio": f"v091_prev/work/backchannel/{b}/{c['audio']}",
                "audio_sha256": sha256(d / c["audio"]),
                "lead_ms": c["lead_ms"],
                "speech_ms": c["speech_ms"],
            }
            if c["source"] == "interrupts":
                row["ai_text"] = c["ai_text"]
            if c["source"] == "talks":
                # Word boundary times where the two Gemini listeners reacted (both = agreed, one = disputed).
                v = votes[c["id"]]
                end_ms = {k["chars"]: c["lead_ms"] + 1000.0 * k["end_s"] for k in cuts[c["id"]]}
                at = [round(end_ms[pos], 1) for pos in v["positions"]]
                p = np.asarray(v["p"])
                row["reactions_ms"] = [t for t, q in zip(at, p) if q >= 1.0]
                row["disputed_ms"] = [t for t, q in zip(at, p) if 0.0 < q < 1.0]
            rows.append(row)
    write_jsonl(OUT / "talks_test.jsonl", rows)


def v09_stat_digest() -> str:
    """SHA-256 over (path, size, mtime) of every file under v09/: any write to v09, even to ignored files, changes it."""
    h = hashlib.sha256()
    for p in sorted((q for q in V09.rglob("*") if q.is_file() and "__pycache__" not in q.parts), key=lambda q: q.as_posix()):
        st = p.stat()
        h.update(f"{p.relative_to(V09).as_posix()}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def v09_frozen() -> None:
    import subprocess

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    out = {"tree": git("rev-parse", "HEAD:v09"), "last_commit": git("log", "-1", "--format=%H", "--", "v09"), "stat_sha256": v09_stat_digest()}
    (OUT / "v09_frozen.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(out)


def blind_sides() -> None:
    """Which version sits at A in each blind pair: exactly half and half, drawn at random once, then fixed (the user's choice)."""
    import random
    import secrets

    ids = [json.loads(l)["id"] for l in open(OUT / "blind_scenarios.jsonl", encoding="utf-8")]
    sides = ["v091"] * (len(ids) // 2) + ["v090"] * (len(ids) - len(ids) // 2)
    random.Random(secrets.randbits(64)).shuffle(sides)
    write_jsonl(OUT / "blind_sides.jsonl", [{"id": i, "a_is": a} for i, a in zip(ids, sides)])


def baseline() -> None:
    """The state of every guarded place right now; uncommitted and untracked files that already exist are part of it."""
    sys.path.insert(0, str(REPO / "v091" / "rail" / "checks"))
    from _common import guarded_state

    out = {"taken_at": "2026-12-17", "scopes": guarded_state()}
    (OUT / "baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("baseline", {k: (v["last_commit"][:8], len(v["dirty"])) for k, v in out["scopes"].items()})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["blind_sides"]:
        blind_sides()
        raise SystemExit
    if sys.argv[1:] == ["baseline"]:
        baseline()
        raise SystemExit
    v09_frozen()
    eval_v2()
    talks_test()
