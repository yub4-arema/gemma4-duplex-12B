"""Pack the all-goals (G4-G8) script request for Gemini Task: prompt, checker, hashes of 8-char runs.

    python v091/train/gemini_task/make_all_zip.py [<out.zip>]    (default: v091/work/gemini_task/tofu_v091_all_request.zip)

Hashes cover the evaluation text (rail/data) and the scripts already received for training (work/gemini_task/received/head_train),
so new scripts neither leak the evaluation nor repeat earlier ones. Only hashes go out, never text.
"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V091 = HERE.parents[1]
sys.path.insert(0, str(V091 / "scripts"))
import audit_dataset as audit  # noqa: E402


def digest(g: str) -> str:
    return hashlib.blake2b(g.encode("utf-8"), digest_size=6).hexdigest()


def all_hashes() -> list[str]:
    out: set[str] = set()
    for text in audit.rail_eval_index()["texts"]:
        out.update(digest(g) for g in audit.extract_char_ngrams(text) if not audit.is_ending_only_gram(g))
    prev = V091 / "work" / "gemini_task" / "received" / "head_train"
    for f in sorted(prev.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                text = json.loads(line).get("text", "")
                out.update(digest(g) for g in audit.extract_char_ngrams(text) if not audit.is_ending_only_gram(g))
    return sorted(out)


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else V091 / "work" / "gemini_task" / "tofu_v091_all_request.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    hashes = "\n".join(all_hashes()) + "\n"
    (dest.parent / "all_eval_hashes.txt").write_text(hashes, encoding="utf-8")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(HERE / "PROMPT_all.md", "PROMPT_all.md")
        z.write(HERE / "check_all.py", "check_all.py")
        z.writestr("all_eval_hashes.txt", hashes)
    print("packed", dest, len(hashes.split()), "hashes")


if __name__ == "__main__":
    main()
