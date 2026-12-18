"""Count what a run does on the groups that a shortcut could separate (G5 cue words and question endings, G6 length, G7 onset).

    python scripts/shortcut_report.py <runs_dir> [--data <dir>] [--out <json>]

Only counts, from the run records (`<runs_dir>/{initiative,continuation,interrupts}/clips.jsonl`) and the evaluation data
(`rail/data`). No verdict, no threshold: a person reads the table. A run kind that is missing is left out. Exit code is always 0.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tofu_duplex.protocol import ACT_YIELD  # noqa: E402

WINDOW_MS = 10000.0
LONG_CHARS = 350
TICK_MS = 240.0
ONSET_RANGES = (("<500", 0.0, 500.0), ("500-800", 500.0, 800.0), (">=800", 800.0, float("inf")))


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def kind_files(runs: Path, data: Path, name: str):
    clips = runs / name / "clips.jsonl"
    if not clips.is_file():
        return None
    return rows(data / f"{name}.jsonl"), {r["id"]: r for r in rows(clips)}


def last_text(row: dict) -> str:
    return row["history"][-1]["text"]


def g5(scenes, clips) -> dict:
    out = {k: {"speak": {"n": 0, "started": 0}, "stay": {"n": 0, "started": 0}} for k in ("cue_matte", "last_is_question")}
    for r in scenes:
        text = last_text(r)
        start = float(r.get("silence_from_ms") or 0.0)
        started = any(o["kind"] == "initiative" and start <= o["t_ms"] <= start + WINDOW_MS for o in clips[r["id"]].get("outputs", []))
        for key, hit in (("cue_matte", "待" in text), ("last_is_question", text.endswith(("？", "か", "の")))):
            if hit:
                out[key][r["expect"]]["n"] += 1
                out[key][r["expect"]]["started"] += started
    return out


def g6(scenes, clips) -> dict:
    out = {k: {"n": 0, "went": 0, "correct": 0} for k in ("long_stay", "short_continue", "other")}
    for r in scenes:
        long = len(last_text(r)) >= LONG_CHARS
        key = "long_stay" if r["expect"] == "stay" and long else "short_continue" if r["expect"] == "continue" and not long else "other"
        went = any(o["kind"] == "continuation" and 0.0 <= o["t_ms"] <= WINDOW_MS for o in clips[r["id"]].get("outputs", []))
        out[key]["n"] += 1
        out[key]["went"] += went
        out[key]["correct"] += went == (r["expect"] == "continue")
    return out


def g7(scenes, clips) -> list[dict]:
    stops = {name: [] for name, _, _ in ONSET_RANGES}
    for r in scenes:
        if r.get("kind") != "barge_in":
            continue
        lead = float(r["lead_in_ms"])
        name = next(n for n, lo, hi in ONSET_RANGES if lo <= lead < hi)
        after = [(i + 1) * TICK_MS - lead for i, t in enumerate(clips[r["id"]]["ticks"]) if t == ACT_YIELD and (i + 1) * TICK_MS >= lead]
        stops[name].append(after[0] if after else float("inf"))
    res = []
    for name, _, _ in ONSET_RANGES:
        med = statistics.median(stops[name]) if stops[name] else float("inf")
        res.append({"range": name, "n": len(stops[name]), "median_stop_ms": None if med == float("inf") else med})
    return res


def build(runs_dir, data_dir=None) -> dict:
    runs = Path(runs_dir)
    data = Path(data_dir) if data_dir else ROOT / "rail" / "data"
    rep: dict = {}
    for name in ("initiative", "continuation", "interrupts"):
        meta = runs / name / "run.json"
        if meta.is_file() and "bundle" not in rep:
            head = json.loads(meta.read_text(encoding="utf-8"))
            rep["bundle"], rep["bundle_sha256"] = head.get("bundle"), head.get("bundle_sha256")
    for name, key, fn in (("initiative", "g5", g5), ("continuation", "g6", lambda s, c: {"by_length": g6(s, c)}), ("interrupts", "g7", lambda s, c: {"by_onset_ms": g7(s, c)})):
        found = kind_files(runs, data, name)
        if found:
            rep[key] = fn(*found)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = json.dumps(build(args.runs_dir, args.data), ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
