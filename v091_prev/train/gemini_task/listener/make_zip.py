"""Pack the listener request: the spoken talks without their kind or split, so neither can steer the answers.

    python make_zip.py <out.zip> <batch dir>...
"""

import json
from pathlib import Path
import random
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "backchannel"))
from synth import load_scripts  # noqa: E402

rows = [r for d in sys.argv[2:] for r in load_scripts(Path(d)) if r["source"] == "talks"]
random.Random(17).shuffle(rows)
line = lambda r: json.dumps({"id": r["script"], "text": r["audio_text"]}, ensure_ascii=False) + "\n"  # noqa: E731
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("PROMPT.md", "check.py"):
        z.write(HERE / name, name)
    for k in range(4):
        z.writestr(f"talks_{k + 1}.jsonl", "".join(map(line, rows[k::4])))
    again = [r for r in rows if r["split"] != "train"]
    z.writestr("talks_second.jsonl", "".join(map(line, again)))
print(len(rows), "talks,", len(again), "for the second listener")
