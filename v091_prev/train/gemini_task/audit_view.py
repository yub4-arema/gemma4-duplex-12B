"""Write the spoken clips as records that `scripts/audit_dataset.py --text-only` can read.

    python audit_view.py <out_dir> <clips data dir>...
    python v091/scripts/audit_dataset.py --text-only --data-dir <out_dir> --builder v091/train/backchannel/synth.py

Talks, interrupted replies and interruptions go in as responses, so the repetition checks T1-T6 see all of them.
Short turns ("おはよう。") and backchannels repeat in real life; they are only recorded as heard text.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> None:
    out, rows, seen = Path(sys.argv[1]), [], set()
    for d in map(Path, sys.argv[2:]):
        for line in open(d / "clips.jsonl", encoding="utf-8"):
            c = json.loads(line)
            row = {"id": c["id"], "split": "eval" if c["split"] == "test" else c["split"], "script_id": c["script"], "speaker": c["speaker"],
                   "subtype": c["field"], "heard_text": "", "full_text": c["audio_text"],
                   "history": [{"user_text": "", "ai_text": h["text"]} for h in c.get("history", []) if h["role"] == "model"]}
            if c["source"] == "talks":
                row |= {"subtype": "talk_long20s", "response_text": c["audio_text"]}
            elif c["field"] == "barge_in":
                row["response_text"] = c["audio_text"]
            rows.append(row)
            if c["source"] == "interrupts" and c["script"] not in seen:
                seen.add(c["script"])
                rows.append({**row, "id": c["script"] + "_ai", "subtype": "interrupted_reply", "full_text": "", "response_text": c["ai_text"]})
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "eval"):
        part = [r for r in rows if r["split"] == split]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8", newline="\n")
        print(split, len(part))


if __name__ == "__main__":
    main()
