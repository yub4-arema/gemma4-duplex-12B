"""Checker for the head-training scripts Gemini Task writes. Standard library only.

    python check_head.py <folder with talks.jsonl, short_reply.jsonl, short_wait.jsonl> [--hashes head_eval_hashes.txt]

Prints the result, writes check_head_report.txt into the folder, exits 1 on failure.
What it looks for: the format, the allowed characters, the length range, duplicated ids and sentences,
the same opening (or ending) in too many items, and 8-character runs shared with the evaluation text
(only their hashes are given: head_eval_hashes.txt). Runs made only of particles and word endings are not counted.
It never judges meaning. The formal gate after you hand the files in is audit_dataset.py.
`--no-counts` (for trying the checker on existing text) skips the item counts.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# file -> (id pattern, count, min chars, max chars, max share of the most common first 4 chars, max share of the most common last 5 chars)
SPEC = {
    "talks.jsonl": (r"t_\d{4}", 800, 110, 200, 0.05, 0.10),
    "short_reply.jsonl": (r"r_\d{4}", 600, 3, 20, 0.06, 0.15),
    "short_wait.jsonl": (r"w_\d{4}", 400, 3, 20, 0.12, 0.15),
}
BAD_CHAR = re.compile(r"[^ぁ-ゖァ-ヺー一-鿿々〆、。？！]")
SENTENCE_END = re.compile(r"[。！？]")
TALK_SENTENCES = (2, 8)  # sentence ends (。！？) in a talk, counting the close
MAX_OVERLAP_ITEMS = 0  # items sharing a content 8-gram with the evaluation text
N = 8

errors: list[str] = []


def fail(where: str, why: str) -> None:
    errors.append(f"{where}: {why}")


def digest(gram: str) -> str:
    return hashlib.blake2b(gram.encode("utf-8"), digest_size=6).hexdigest()


def grams(text: str) -> set[str]:
    """Same as audit_dataset.extract_char_ngrams: text of 12 characters or less has none."""
    cleaned = re.sub(r"\s+", "", text).replace("｜", "")
    if len(cleaned) < 13:
        return set()
    return {cleaned[i : i + N] for i in range(len(cleaned) - N + 1)}


def load(folder: Path, name: str) -> list[dict]:
    path = folder / name
    if not path.exists():
        fail(name, "ファイルがない")
        return []
    rows = []
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("オブジェクトではない")
            rows.append(row)
        except ValueError as exc:
            fail(f"{name}:{no}", f"JSON として読めない ({exc})")
    return rows


def top_share(texts: list[str], cut) -> tuple[str, float]:
    got = Counter(cut(t) for t in texts if t)
    if not got:
        return "", 0.0
    key, n = got.most_common(1)[0]
    return key, n / len(texts)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(args[0])
    hashes_path = HERE / "head_eval_hashes.txt"
    if "--hashes" in sys.argv:
        hashes_path = Path(sys.argv[sys.argv.index("--hashes") + 1])
        args = [a for a in args if a != str(hashes_path)]
        folder = Path(args[0])
    counts = "--no-counts" not in sys.argv
    if not hashes_path.exists():
        print(f"評価の 8 文字のハッシュ {hashes_path} がない")
        sys.exit(1)
    eval_hashes = set(hashes_path.read_text(encoding="utf-8").split())
    report: list[str] = []
    all_ids: set[str] = set()
    all_texts: Counter = Counter()
    sentence_owner: dict[str, str] = {}
    for name, (id_re, count, low, high, head_max, tail_max) in SPEC.items():
        rows = load(folder, name)
        if counts and len(rows) != count:
            fail(name, f"{len(rows)} 件（{count} 件にする）")
        texts: list[str] = []
        overlap: list[str] = []
        for r in rows:
            rid = r.get("id")
            where = f"{name}:{rid}"
            if not isinstance(rid, str) or not re.fullmatch(id_re, rid):
                fail(where, f"id が {id_re} の形でない")
            elif rid in all_ids:
                fail(where, "id が重複している")
            else:
                all_ids.add(rid)
            for key in ("topic", "speaker_note"):
                if name == "talks.jsonl" and not (isinstance(r.get(key), str) and r[key].strip()):
                    fail(where, f"{key} が空か、型が違う")
            text = r.get("text")
            if not isinstance(text, str) or not text:
                fail(where, "text が空か、型が違う")
                continue
            texts.append(text)
            bad = sorted(set(BAD_CHAR.findall(text)))
            if bad:
                fail(where, f"使えない文字 {bad}")
            if not low <= len(text) <= high:
                fail(where, f"{len(text)} 字（{low}〜{high} 字にする）")
            if name == "talks.jsonl":
                ends = len(SENTENCE_END.findall(text))
                if not TALK_SENTENCES[0] <= ends <= TALK_SENTENCES[1]:
                    fail(where, f"文末（。！？）が {ends} か所（{TALK_SENTENCES[0]}〜{TALK_SENTENCES[1]} か所にする）")
                if not text.endswith(("。", "！", "？")):
                    fail(where, "終わりが 。！？ でない")
            all_texts[text] += 1
            for s in (s for s in re.split(r"(?<=[。！？])", text) if len(s) >= 8):
                if s in sentence_owner and sentence_owner[s] != rid:
                    fail(where, f"同じ文が {sentence_owner[s]} にもある「{s[:20]}…」")
                sentence_owner.setdefault(s, rid)
            if any(digest(g) in eval_hashes for g in grams(text)):
                overlap.append(rid)
        if len(overlap) > MAX_OVERLAP_ITEMS:
            fail(name, f"評価の文と 8 文字が重なる件が {len(overlap)} 件: {overlap[:10]}（その部分を言い換える）")
        key, share = top_share(texts, lambda t: t[:4])
        report.append(f"{name}: {len(rows)} 件、書き出し最多「{key}」{share:.1%}")
        if share > head_max:
            fail(name, f"書き出し「{key}」が {share:.1%}（{head_max:.0%} 以下にする）")
        key, share = top_share(texts, lambda t: t[-5:])
        report.append(f"{name}: 終わり最多「{key}」{share:.1%}")
        if share > tail_max:
            fail(name, f"終わり「{key}」が {share:.1%}（{tail_max:.0%} 以下にする）")
    for text, n in all_texts.items():
        if n > 1:
            fail("全体", f"同じ text が {n} 件「{text[:20]}」")
    report.append("PASS" if not errors else f"FAIL {len(errors)} 件")
    out = report + errors[:200]
    (folder / "check_head_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
