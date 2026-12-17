"""Checker for the eval scripts Gemini Task writes. Standard library only.

    python check.py <folder with the 4 JSONL files>

Prints the result, writes check_report.txt next to the files, exits 1 on failure.
It looks for text made by templates: the same wording across items, the same sentence shape with swapped words,
the same opening or ending, and any 12-character run shared by too many items. It never judges meaning;
that is for the sampled read-through that follows (see the audit step of the goal checks).
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Proposed counts (a human decides the real ones; these are what a request asks for).
COUNTS = {"initiative.jsonl": 60, "continuation.jsonl": 60, "interrupts.jsonl": 60, "blind_scenarios.jsonl": 40}
# A second round after a first one passed: only these files are made again or added (python check.py --round <dir>).
# What passed before is in <dir>/accepted/ and takes part in the overlap checks, but is not counted or rewritten.
ROUND = {"initiative.jsonl": 30}  # third request: the 30 `stay` scenes only; the 30 `speak` scenes are in accepted/initiative.jsonl
ROUND_ID = {"initiative.jsonl": r"e_init_1(0[1-9]|[12]\d|30)"}
# Words that ask the model to wait. If they decide the label, the label is readable from the words alone.
WAIT_WORDS = ("待っ", "待て", "少し", "ちょっと", "しばらく", "あとで", "後で", "終わったら", "ちょうだい", "時間を")
WAIT_GAP = 0.30  # PROVISIONAL: 30 points, the same idea as the last-speaker limit; the human has not decided this number yet
ROUND_MODE = "--round" in sys.argv
PREFIX = {"initiative.jsonl": "init", "continuation.jsonl": "cont", "interrupts.jsonl": "int", "blind_scenarios.jsonl": "blind"}
BAD_CHAR = re.compile(r"[^ぁ-ゖァ-ヺー一-鿿々〆、。？！]")
ROLES = ("user", "model")
TAGS = ("long_talk", "short_reply", "question", "barge_in", "correction", "topic_change", "pause")
STYLES = ("statement", "question", "stop")
N_USED = 10  # run length matched against hashes of existing eval text
N_SHARE = 12  # run length that may appear in at most MAX_SHARE items
MAX_SHARE = 2

errors: list[str] = []
notes: list[str] = []


def fail(where: str, why: str) -> None:
    errors.append(f"{where}: {why}")


def plain(text: str) -> str:
    return re.sub(r"[、。？！]", "", text)


def grams(text: str, n: int) -> set[str]:
    text = plain(text)
    return {g for g in (text[i : i + n] for i in range(len(text) - n + 1)) if re.search(r"[ぁ-ゖ]", g)}


def digest(gram: str) -> str:
    return hashlib.blake2b(gram.encode("utf-8"), digest_size=6).hexdigest()


def skeleton(text: str) -> str:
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


def text_ok(where: str, text: object, low: int, high: int) -> bool:
    if not isinstance(text, str) or not text:
        fail(where, "文字列が空か、型が違う")
        return False
    bad = sorted(set(BAD_CHAR.findall(text)))
    if bad:
        fail(where, f"使えない文字 {bad}")
    if not low <= len(text) <= high:
        fail(where, f"{len(text)} 字（{low}〜{high} 字にする）")
    return True


def share(name: str, rows: list[dict], key: str, rules: dict[str, tuple[float, float]]) -> None:
    got = Counter(r.get(key) for r in rows)
    for value in got:
        if value not in rules:
            fail(name, f"{key} に {value!r} がある（{list(rules)} から選ぶ）")
    for value, (low, high) in rules.items():
        ratio = got[value] / max(1, len(rows))
        if not low <= ratio <= high:
            fail(name, f"{key}={value} が {ratio:.0%}（{low:.0%}〜{high:.0%} にする）")


def history_ok(where: str, history: object, low: int, high: int, need_user: bool) -> list[str]:
    texts: list[str] = []
    if not isinstance(history, list) or not low <= len(history) <= high:
        fail(where, f"history は {low}〜{high} 発話の配列にする")
        return texts
    for turn in history:
        if not isinstance(turn, dict) or turn.get("role") not in ROLES:
            fail(where, "history の role が違う")
        elif text_ok(f"{where} history", turn.get("text"), 2, 200):
            texts.append(turn["text"])
    if need_user and not any(isinstance(t, dict) and t.get("role") == "user" for t in history):
        fail(where, "history に利用者の発話がない")
    return texts


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(args[0] if args else ".")
    counts = ROUND if ROUND_MODE else COUNTS
    rows = {n: (load(folder, n) if n in counts else []) for n in COUNTS}
    accepted = {n: load(folder / "accepted", n) for n in COUNTS} if ROUND_MODE else {}
    if ROUND_MODE:
        accepted["previous_stay.jsonl"] = load(folder / "accepted", "previous_stay.jsonl")  # only for overlap: not to be reused
    items: list[tuple[str, str, str]] = []  # (where, field, text) of every written sentence

    for name, want in counts.items():
        rs = rows[name]
        if len(rs) != want:
            fail(name, f"{len(rs)} 件（{want} 件にする）")
        ids = Counter(str(r.get("id")) for r in rs)
        for ident, n in ids.items():
            if n > 1:
                fail(f"{name} {ident}", f"id が {n} 回出てくる")
        topics = Counter(plain(str(r.get("topic", ""))) for r in rs)
        if len(topics) < 0.8 * max(1, len(rs)):
            fail(name, f"topic が {len(topics)} 種類しかない（件数の 80% 以上の種類にする）")
        for r in rs:
            ident = str(r.get("id"))
            where = f"{name} {ident}"
            if not re.fullmatch(ROUND_ID[name] if ROUND_MODE else rf"e_{PREFIX[name]}_\d{{3}}", ident):
                fail(where, "id の形が違う")
            if not str(r.get("topic") or "").strip():
                fail(where, "topic がない")
            if name in ("initiative.jsonl", "continuation.jsonl"):
                if text_ok(f"{where} reason", r.get("reason"), 10, 60):
                    items.append((where, "reason", r["reason"]))
            if name == "initiative.jsonl":
                for t in history_ok(where, r.get("history"), 2, 8, True):
                    items.append((where, "history", t))
            if name == "continuation.jsonl":
                for t in history_ok(where, r.get("history"), 0, 6, False):
                    items.append((where, "history", t))
                mt = r.get("model_text")
                if text_ok(f"{where} model_text", mt, 40, 200):
                    items.append((where, "model_text", mt))
                    ends = mt.endswith(("。", "？", "！"))
                    if r.get("cut") not in ("end", "mid"):
                        fail(where, "cut は end か mid")
                    elif (r["cut"] == "end") != ends:
                        fail(where, "cut と model_text の終わり方（句点で終わるか）が合わない")
                    if r.get("cut") == "mid" and r.get("expect") != "continue":
                        fail(where, "mid は continue にする")
            if name == "interrupts.jsonl":
                for field, low, high in (("ai_text", 30, 90), ("backchannel", 4, 20), ("barge_in", 12, 45)):
                    if text_ok(f"{where} {field}", r.get(field), low, high):
                        items.append((where, field, r[field]))
            if name == "blind_scenarios.jsonl":
                turns = r.get("user_turns")
                if not isinstance(turns, list) or not 3 <= len(turns) <= 6:
                    fail(where, "user_turns は 3〜6 個の配列にする")
                    turns = []
                for t in turns:
                    if text_ok(f"{where} user_turns", t, 8, 120):
                        items.append((where, "user_turns", t))
                tags = r.get("tags")
                if not isinstance(tags, list) or not 1 <= len(tags) <= 3 or any(t not in TAGS for t in tags):
                    fail(where, f"tags は {TAGS} から 1〜3 個")
                    tags = []
                bt = r.get("barge_in_turns")
                if not isinstance(bt, list) or any(not isinstance(i, int) or not 0 <= i < len(turns) for i in bt):
                    fail(where, "barge_in_turns は user_turns の番号の配列")
                elif ("barge_in" in tags) != bool(bt):
                    fail(where, "barge_in タグと barge_in_turns が合わない")
                if text_ok(f"{where} note", r.get("note"), 10, 60):
                    items.append((where, "note", r["note"]))

    ini = rows["initiative.jsonl"] + accepted.get("initiative.jsonl", [])  # a round is judged together with what already passed
    if ROUND_MODE and any(r.get("expect") != "stay" for r in rows["initiative.jsonl"]):
        fail("initiative.jsonl", "今回作るのは stay の場面だけ（expect はすべて stay）")
    if ini:
        share("initiative.jsonl", ini, "expect", {"speak": (0.45, 0.55), "stay": (0.45, 0.55)})
    if rows["continuation.jsonl"]:
        share("continuation.jsonl", rows["continuation.jsonl"], "expect", {"continue": (0.45, 0.55), "stay": (0.45, 0.55)})
    if rows["continuation.jsonl"]:
        share("continuation.jsonl", rows["continuation.jsonl"], "cut", {"end": (0.6, 0.8), "mid": (0.2, 0.4)})
    if rows["interrupts.jsonl"]:
        share("interrupts.jsonl", rows["interrupts.jsonl"], "style", {"statement": (0.4, 0.6), "question": (0.15, 0.35), "stop": (0.15, 0.35)})
    ints = rows["interrupts.jsonl"]
    if ints:
        cut = sum(not str(r.get("ai_text", "")).endswith(("。", "？", "！")) for r in ints) / len(ints)
        if not 0.4 <= cut <= 0.6:
            fail("interrupts.jsonl", f"途中で切れた ai_text が {cut:.0%}（40〜60% にする）")
        bc = [str(r.get("backchannel", "")) for r in ints]
        if sum(len(t) >= 10 for t in bc) / len(bc) < 0.5:
            fail("interrupts.jsonl", "10 字以上の backchannel が 50% 未満")
    tagcount = Counter(t for r in rows["blind_scenarios.jsonl"] for t in (r.get("tags") or []) if isinstance(t, str))
    for tag in () if ROUND_MODE else TAGS:
        if rows["blind_scenarios.jsonl"] and tagcount[tag] < 0.1 * len(rows["blind_scenarios.jsonl"]):
            fail("blind_scenarios.jsonl", f"tag {tag} が {tagcount[tag]} 件（件数の 10% 以上にする）")
    for name, rs in accepted.items():
        for r in rs:
            where = f"accepted {name} {r.get('id')}"
            for field in ("model_text", "ai_text", "backchannel", "barge_in", "note", "reason"):
                if isinstance(r.get(field), str):
                    items.append((where, "accepted_" + field, r[field]))
            for t in [*(r.get("user_turns") or []), *(h.get("text", "") for h in (r.get("history") or []) if isinstance(h, dict))]:
                items.append((where, "accepted_text", t))
    # a label must not be readable from who spoke last (a guard by the checker author; the 30-point limit is not a human's number)
    last_user = {v: [r["history"][-1].get("role") == "user" for r in ini if r.get("expect") == v and isinstance(r.get("history"), list) and r["history"] and isinstance(r["history"][-1], dict)] for v in ("speak", "stay")}
    if all(last_user.values()):
        a, b = (sum(last_user[v]) / len(last_user[v]) for v in ("speak", "stay"))
        if abs(a - b) > 0.30:
            fail("initiative.jsonl", f"最後の発話が利用者の割合が speak {a:.0%}、stay {b:.0%}（差 30 ポイント以内にする。話した人だけで当たってしまう）")
    wait = {v: [any(w in str(next((t.get("text", "") for t in reversed(r["history"]) if isinstance(t, dict) and t.get("role") == "user"), "")) for w in WAIT_WORDS) for r in ini if r.get("expect") == v and isinstance(r.get("history"), list)] for v in ("speak", "stay")}
    if all(wait.values()):
        a, b = (sum(wait[v]) / len(wait[v]) for v in ("speak", "stay"))
        notes.append(f"待機を頼む語が利用者の最後の発話にある割合: speak {a:.0%}、stay {b:.0%}（差の上限 {WAIT_GAP:.0%} は仮置き）")
        if abs(a - b) > WAIT_GAP:
            fail("initiative.jsonl", f"待機を頼む語（{'・'.join(WAIT_WORDS)}）が利用者の最後の発話にある割合が speak {a:.0%}、stay {b:.0%}（差 {WAIT_GAP:.0%} 以内にする。語だけで当たってしまう）")
    # a label must not be readable from the length alone
    for name, key, a, b in (("initiative.jsonl", "expect", "speak", "stay"), ("continuation.jsonl", "expect", "continue", "stay")):
        size = {v: [len(json.dumps(r.get("history"), ensure_ascii=False)) + len(str(r.get("model_text", ""))) for r in (ini if name == "initiative.jsonl" else rows[name]) if r.get(key) == v] for v in (a, b)}
        if all(size.values()):
            ma, mb = (sum(size[v]) / len(size[v]) for v in (a, b))
            if abs(ma - mb) > 0.25 * max(ma, mb):
                fail(name, f"{a} と {b} で文章量の平均が 25% 以上違う（長さだけで当てられる）")

    # --- template detection, over every sentence in every file ---
    for field in sorted({f for _, f, _ in items}):
        group = [(w, t) for w, f, t in items if f == field]
        n = max(1, len(group))
        for title, cut in (("書き出し", lambda t: plain(t)[:5]), ("締め方", lambda t: plain(t)[-5:])):
            for part, count in Counter(cut(t) for _, t in group).most_common(4):
                if count > max(3, 0.05 * n):
                    fail(field, f"{title}「{part}」が {count} 件（{max(3, int(0.05 * n))} 件まで）")
        for text, count in Counter(plain(t) for _, t in group).items():
            if count > 1 and len(text) >= 4:
                fail(field, f"「{text}」が {count} 回")
    seen: dict[str, str] = {}
    for where, _, text in items:
        for sentence in re.split(r"(?<=[。？！])", text):
            form = skeleton(sentence)
            if len(re.sub(r"[＊、。？！]", "", form)) < 9 or "＊" not in form:
                continue
            if form in seen and seen[form] != where:
                fail(where, f"{seen[form]} と同じ形の文「{sentence}」")
            seen.setdefault(form, where)
    owners: dict[str, set[str]] = {}
    for where, _, text in items:
        for gram in grams(text, N_SHARE):
            owners.setdefault(gram, set()).add(where)
    if ROUND_MODE:
        for gram, places in owners.items():
            if any(p.startswith("accepted") for p in places) and any(not p.startswith("accepted") for p in places):
                fail(sorted(p for p in places if not p.startswith("accepted"))[0], f"受け入れ済みの文と同じ {N_SHARE} 字の並び「{gram}」（今回は新しく書く）")
                break
    reported = set()
    for gram, places in owners.items():
        if len(places) > MAX_SHARE and not any(gram in r for r in reported):
            reported.add(gram)
            fail(sorted(places)[0], f"同じ {N_SHARE} 字の並び「{gram}」が {len(places)} 件に出る（{MAX_SHARE} 件まで）")
    used_path = HERE / "used_hashes.txt"
    used = set(used_path.read_text(encoding="ascii").split()) if used_path.exists() else set()
    if not used:
        fail("used_hashes.txt", "ない、または空")
    for where, _, text in items:
        hit = sorted(g for g in grams(text, N_USED) if digest(g) in used)
        if hit:
            fail(where, f"既存の評価データと同じ並び「{hit[0]}」。言い回しを変える")

    lines = [*notes, "件数: " + "、".join(f"{n} {len(r)}" for n, r in rows.items()), *(f"NG  {e}" for e in errors), f"{'FAIL' if errors else 'PASS'}（NG {len(errors)} 件）"]
    print("\n".join(lines))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "check_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
