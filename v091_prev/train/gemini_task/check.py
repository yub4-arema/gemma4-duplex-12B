"""台本の検査機。標準ライブラリだけで動く。

    python check.py <3 つの JSONL があるフォルダ>

結果を表示し、同じフォルダの check_report.txt に書く。不合格なら終了コード 1。
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
FILES = {
    "talks.jsonl": ("talk", {"train": 200, "val": 25, "test": 25}, ("text",)),
    "interrupts.jsonl": ("int", {"train": 80, "val": 10, "test": 10}, ("ai_text", "backchannel", "barge_in")),
    "short_turns.jsonl": ("short", {"train": 80, "val": 10, "test": 10}, ("text",)),
}
LENGTH = {
    ("talks.jsonl", "text"): (100, 200),
    ("interrupts.jsonl", "ai_text"): (30, 90),
    ("interrupts.jsonl", "backchannel"): (4, 20),
    ("interrupts.jsonl", "barge_in"): (12, 45),
    ("short_turns.jsonl", "text"): (2, 12),
}
KINDS = ("story", "feeling", "explain", "think", "flat")
STYLES = ("statement", "question", "stop")
BAD_CHAR = re.compile(r"[^ぁ-ゖァ-ヺー一-鿿々〆、。？！]")
N_USED = 10  # 既存の評価データとの照合
N_SPLIT = 12  # split 間の照合

errors: list[str] = []
notes: list[str] = []


def fail(where: str, why: str) -> None:
    errors.append(f"{where}: {why}")


def plain(text: str) -> str:
    return re.sub(r"[、。？！]", "", text)


def grams(text: str, n: int) -> set[str]:
    """n 文字の並び。ひらがなを含まないもの（長い名詞）は言い回しではないので数えない。"""
    text = plain(text)
    return {g for g in (text[i : i + n] for i in range(len(text) - n + 1)) if re.search(r"[ぁ-ゖ]", g)}


def digest(gram: str) -> str:
    return hashlib.blake2b(gram.encode("utf-8"), digest_size=6).hexdigest()


def skeleton(text: str) -> str:
    """漢字とカタカナの並びを伏せた形。単語だけ差し替えた文が同じ形になる。"""
    return re.sub(r"[ァ-ヺー一-鿿々]+", "＊", text)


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


def check_text(where: str, text: object, bounds: tuple[int, int] | None) -> bool:
    if not isinstance(text, str) or not text:
        fail(where, "文字列が空か、型が違う")
        return False
    bad = sorted(set(BAD_CHAR.findall(text)))
    if bad:
        fail(where, f"使えない文字 {bad}")
    if bounds and not bounds[0] <= len(text) <= bounds[1]:
        fail(where, f"{len(text)} 字（{bounds[0]}〜{bounds[1]} 字にする）")
    return True


def check_rows(name: str, rows: list[dict]) -> list[tuple[str, str, str, str]]:
    kind, quota, fields = FILES[name]
    ids, out = Counter(), []
    got = Counter(r.get("split") for r in rows)
    for split, want in quota.items():
        if got[split] != want:
            fail(name, f"{split} が {got[split]} 件（{want} 件にする）")
    for row in rows:
        ident = str(row.get("id"))
        ids[ident] += 1
        if not re.fullmatch(rf"b[1-4]_{kind}_\d{{3}}", ident):
            fail(f"{name} {ident}", "id の形が違う")
        if row.get("split") not in SPLITS:
            fail(f"{name} {ident}", f"split が {row.get('split')!r}")
        if not str(row.get("topic") or "").strip():
            fail(f"{name} {ident}", "topic がない")
        for field in fields:
            if check_text(f"{name} {ident} {field}", row.get(field), LENGTH[name, field]):
                out.append((f"{name} {ident}", str(row.get("split")), field, row[field]))
    for ident, n in ids.items():
        if n > 1:
            fail(f"{name} {ident}", f"id が {n} 回出てくる")
    return out


def share(name: str, rows: list[dict], key: str, rules: dict[str, tuple[float, float]]) -> None:
    got = Counter(r.get(key) for r in rows)
    for value in got:
        if value not in rules:
            fail(name, f"{key} に {value!r} がある（{list(rules)} から選ぶ）")
    for value, (low, high) in rules.items():
        ratio = got[value] / max(1, len(rows))
        if not low <= ratio <= high:
            fail(name, f"{key}={value} が {ratio:.0%}（{low:.0%}〜{high:.0%} にする）")


def check_repeats(label: str, items: list[tuple[str, str]], head: int, tail: int, head_max: float, tail_max: float) -> None:
    """書き出しと締め方の偏り、単語だけ差し替えた文を探す。"""
    n = max(1, len(items))
    for title, size, limit, cut in (("書き出し", head, head_max, lambda t: t[:head]), ("締め方", tail, tail_max, lambda t: t[-tail:])):
        for part, count in Counter(cut(plain(t)) for _, t in items).most_common(5):
            if count > max(2, limit * n):
                fail(label, f"{title}「{part}」が {count} 件（{max(2, int(limit * n))} 件まで）")
    seen: dict[str, str] = {}
    for where, text in items:
        for sentence in re.split(r"(?<=[。？！])", text):
            form = skeleton(sentence)
            if len(re.sub(r"[＊、。？！]", "", form)) < 9 or "＊" not in form:
                continue
            if form in seen and seen[form] != where:
                fail(where, f"{seen[form]} と同じ形の文「{sentence}」")
            seen.setdefault(form, where)


def check_overlap(texts: list[tuple[str, str, str, str]]) -> None:
    owner: dict[str, tuple[str, str]] = {}
    for where, split, _, text in texts:
        clash = {}
        for gram in sorted(grams(text, N_SPLIT)):
            first = owner.setdefault(gram, (split, where))
            if first[0] != split:
                clash.setdefault(first[1], gram)
        for other, gram in clash.items():
            fail(where, f"別の split の {other} と同じ並び「{gram}」")
    used = set((HERE / "used_hashes.txt").read_text(encoding="ascii").split())
    for where, _, _, text in texts:
        hit = sorted(g for g in grams(text, N_USED) if digest(g) in used)
        if hit:
            fail(where, f"既存の評価データと同じ並び「{hit[0]}」。言い回しを変える")


def check_similar(label: str, items: list[tuple[str, str]], limit: float) -> None:
    sets = [(w, grams(t, N_USED)) for w, t in items]
    for i, (where, a) in enumerate(sets):
        for other, b in sets[:i]:
            if a and b and len(a & b) / min(len(a), len(b)) > limit:
                fail(where, f"{other} と文の {len(a & b) / min(len(a), len(b)):.0%} が重なる")


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    rows = {name: load(folder, name) for name in FILES}
    texts = [t for name in FILES for t in check_rows(name, rows[name])]
    talks, ints, shorts = (rows[n] for n in FILES)

    share("talks.jsonl", talks, "kind", {k: (0.18, 0.22) for k in KINDS})
    share("interrupts.jsonl", ints, "style", {"statement": (0.5, 0.7), "question": (0.15, 0.3), "stop": (0.15, 0.3)})
    share("short_turns.jsonl", shorts, "expect", {"reply": (0.65, 0.75), "wait": (0.25, 0.35)})

    by_field = {f: [(w, t) for w, _, field, t in texts if field == f and w.startswith(n)] for n, f in LENGTH}
    by_field["text"] = [(w, t) for w, _, f, t in texts if f == "text" and w.startswith("talks")]
    check_repeats("talks.jsonl", by_field["text"], 4, 5, 0.03, 0.05)
    for field in ("ai_text", "backchannel", "barge_in"):
        check_repeats(f"interrupts.jsonl {field}", by_field[field], 5, 5, 0.04, 0.05)
    check_similar("talks", by_field["text"], 0.1)
    for field in ("backchannel", "barge_in"):
        for text, n in Counter(plain(t) for _, t in by_field[field]).items():
            if n > 1:
                fail(f"interrupts.jsonl {field}", f"「{text}」が {n} 回")
    if by_field["backchannel"]:
        long = sum(len(t) >= 10 for _, t in by_field["backchannel"]) / len(by_field["backchannel"])
        if long < 0.5:
            fail("interrupts.jsonl", f"10 字以上の backchannel が {long:.0%}（50% 以上にする）")
    if ints:
        cut = sum(not str(r.get("ai_text", "")).endswith(("。", "？", "！")) for r in ints) / len(ints)
        if not 0.4 <= cut <= 0.6:
            fail("interrupts.jsonl", f"途中で切れた ai_text が {cut:.0%}（40〜60% にする）")
    for row in shorts:
        where, history = f"short_turns.jsonl {row.get('id')}", row.get("history")
        if not isinstance(history, list) or len(history) > 4:
            fail(where, "history は 0〜4 発話の配列にする")
            continue
        for turn in history:
            if not isinstance(turn, dict) or turn.get("role") not in ("user", "model"):
                fail(where, "history の role が違う")
            else:
                check_text(f"{where} history", turn.get("text"), None)
    if shorts:
        empty = sum(not r.get("history") for r in shorts) / len(shorts)
        if not 0.2 <= empty <= 0.4:
            fail("short_turns.jsonl", f"履歴なしが {empty:.0%}（20〜40% にする）")
        for text, n in Counter(plain(str(r.get("text"))) for r in shorts).items():
            if n > 4:
                fail("short_turns.jsonl", f"「{text}」が {n} 回（4 回まで）")
    check_overlap([t for t in texts if not t[0].startswith("short")])

    notes.append("件数: " + "、".join(f"{n} {len(r)}" for n, r in rows.items()))
    lines = [*notes, *(f"NG  {e}" for e in errors), f"{'FAIL' if errors else 'PASS'}（NG {len(errors)} 件）"]
    print("\n".join(lines))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "check_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
