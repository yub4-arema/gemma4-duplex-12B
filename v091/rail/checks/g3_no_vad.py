"""G3 (the part a program can see): v091/src has no volume, silence, or elapsed-time rule that decides speaking.

Any hit is a failure; the human then reads the hits (decide = auto+human). Allowed by the rules: resource limits
(45 s of listening, 512 reply tokens, context length), the quarantine of copies, volume written only to a log.
There is no allowlist: a hit that is really a log must be taken out of the decision path or shown to a human.
"""

import re

from _common import ROOT, finish, run

WORDS = re.compile(r"\b(vad|rms\w*|dbfs\w*|\w*silen\w*|\w*quiet\w*|voiced\w*|\w*loudness\w*|\w*energy\w*)\b", re.I)


def main() -> None:
    hits = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if WORDS.search(code):
                hits.append(f"{path.relative_to(ROOT).as_posix()}:{no}: {line.strip()[:100]}")
    for h in hits[:40]:
        print("hit", h)
    finish([(f"音量・無音・有声に触れるコードの行（{len(hits)} 行）が 0", float(len(hits)), not hits)])


run(main)
