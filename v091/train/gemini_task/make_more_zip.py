"""Pack the follow-up script request (G4・G5・G7 shortcut breakers) for Gemini Task: prompt, checkers, hashes of 8-char runs.

    python v091/train/gemini_task/make_more_zip.py [<out.zip>]    (default: v091/work/gemini_task/tofu_v091_more_request.zip)

Hashes cover the evaluation text (rail/data), the scripts received earlier for training, and the scripts of the first all-goals
request (work/gemini_task/all_train_dropcheck), so new scripts neither leak the evaluation nor repeat earlier ones. Only hashes go out.
"""

import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V091 = HERE.parents[1]
sys.path.insert(0, str(V091 / "scripts"))
sys.path.insert(0, str(HERE))
import audit_dataset as audit  # noqa: E402
from make_all_zip import all_hashes, digest  # noqa: E402

TEXT_KEYS = ("text", "user_final", "user_text", "bc_text", "scene", "why_wait")


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for x in obj:
            yield from strings(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in TEXT_KEYS or k in ("segments", "ai_segments", "history"):
                yield from strings(v)


def more_hashes() -> list[str]:
    out = set(all_hashes())
    for f in sorted((V091 / "work" / "gemini_task" / "all_train_dropcheck").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                for s in strings(json.loads(line)):
                    out.update(digest(g) for g in audit.extract_char_ngrams(s) if not audit.is_ending_only_gram(g))
    return sorted(out)


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else V091 / "work" / "gemini_task" / "tofu_v091_more_request.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    hashes = "\n".join(more_hashes()) + "\n"
    (dest.parent / "more_eval_hashes.txt").write_text(hashes, encoding="utf-8")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(HERE / "PROMPT_more.md", "PROMPT_more.md")
        z.write(HERE / "check_all.py", "check_all.py")
        z.write(HERE / "check_more.py", "check_more.py")
        z.writestr("more_eval_hashes.txt", hashes)
    print("packed", dest, len(hashes.split()), "hashes")


if __name__ == "__main__":
    main()
