"""Pack the request for Gemini Task: the prompt, the checker, and the hashes of existing eval text.

    python make_zip.py <out.zip> [<dir with the accepted continuation/interrupts/blind_scenarios/initiative(speak only)/previous_stay .jsonl>]

The accepted files go into accepted/ of the zip: they are not asked for again, only checked against.
"""

import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("PROMPT.md", "check.py", "used_hashes.txt"):
        z.write(HERE / name, name)
if len(sys.argv) > 2:
    with zipfile.ZipFile(sys.argv[1], "a", zipfile.ZIP_DEFLATED) as z:
        for name in ("continuation.jsonl", "interrupts.jsonl", "blind_scenarios.jsonl", "initiative.jsonl", "previous_stay.jsonl"):
            z.write(Path(sys.argv[2]) / name, f"accepted/{name}")
print("packed", sys.argv[1])
