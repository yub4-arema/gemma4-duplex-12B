"""Pack the head-training request for Gemini Task: the prompt, the checker, and the hashes of the evaluation text's 8-grams.

    python v091/train/gemini_task/make_head_zip.py [<out.zip>]    (default: v091/work/gemini_task/tofu_v091_head_request.zip)

Only hashes of 8-character runs go out, never the evaluation text. Runs made only of particles and endings are left
out of the hashes with audit_dataset.is_ending_only_gram, so the checker needs no morphology list.
"""

import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V091 = HERE.parents[1]
sys.path.insert(0, str(V091 / "scripts"))
import audit_dataset as audit  # noqa: E402


def head_hashes() -> list[str]:
    out: set[str] = set()
    for text in audit.rail_eval_index()["texts"]:
        for g in audit.extract_char_ngrams(text):
            if not audit.is_ending_only_gram(g):
                out.add(hashlib.blake2b(g.encode("utf-8"), digest_size=6).hexdigest())
    return sorted(out)


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else V091 / "work" / "gemini_task" / "tofu_v091_head_request.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    hashes = "\n".join(head_hashes()) + "\n"
    (dest.parent / "head_eval_hashes.txt").write_text(hashes, encoding="utf-8")
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(HERE / "PROMPT_head.md", "PROMPT_head.md")
        z.write(HERE / "check_head.py", "check_head.py")
        z.writestr("head_eval_hashes.txt", hashes)
    print("packed", dest, len(hashes.split()), "hashes")


if __name__ == "__main__":
    main()
