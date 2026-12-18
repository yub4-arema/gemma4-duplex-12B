"""Checker for the all-goals script request (G4-G8) that Gemini Task writes. Standard library only.

    python check_all.py <folder with the 7 jsonl files> [--hashes all_eval_hashes.txt]

Writes check_all_report.txt into the folder, exits 1 on failure. `--no-counts` skips the item counts.
It looks at: format, allowed characters, lengths, duplicated ids / sentences, same opening or ending in too many
items, 8-character runs shared with the evaluation or earlier scripts (hashes only), and balance between the
groups that must not be told apart by a shortcut (who spoke last, length). It never judges meaning.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BAD_CHAR = re.compile(r"[^ぁ-ゖァ-ヺー一-鿿々〆、。？！]")
END = ("。", "！", "？")
N = 8
errors: list[str] = []
report: list[str] = []


def fail(where, why):
    errors.append(f"{where}: {why}")


def digest(g):
    return hashlib.blake2b(g.encode("utf-8"), digest_size=6).hexdigest()


def grams(text):
    t = re.sub(r"\s+", "", text)
    return set() if len(t) < 13 else {t[i : i + N] for i in range(len(t) - N + 1)}


def load(folder, name):
    p = folder / name
    if not p.exists():
        fail(name, "ファイルがない")
        return []
    rows = []
    for no, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            try:
                r = json.loads(line)
                if not isinstance(r, dict):
                    raise ValueError("オブジェクトではない")
                rows.append(r)
            except ValueError as e:
                fail(f"{name}:{no}", f"JSON として読めない ({e})")
    return rows


def top(items, cut):
    c = Counter(cut(t) for t in items if t)
    if not c:
        return "", 0.0
    k, n = c.most_common(1)[0]
    return k, n / len(items)


class Ctx:
    def __init__(self, hashes, counts):
        self.hashes, self.counts = hashes, counts
        self.ids: set[str] = set()
        self.sent_owner: dict[str, str] = {}
        self.texts: Counter = Counter()

    def text_ok(self, where, text, low, high, allow_end_punct=True):
        if not isinstance(text, str) or not text:
            fail(where, "text が空か、型が違う")
            return False
        bad = sorted(set(BAD_CHAR.findall(text)))
        if bad:
            fail(where, f"使えない文字 {bad}")
        if not low <= len(text) <= high:
            fail(where, f"{len(text)} 字（{low}〜{high} 字にする）")
        return True

    def register(self, rid, rx, where, name):
        if not isinstance(rid, str) or not re.fullmatch(rx, rid):
            fail(where, f"id が {rx} の形でない")
        elif rid in self.ids:
            fail(where, "id が重複している")
        else:
            self.ids.add(rid)

    def dedup(self, where, rid, text, overlap):
        for s in (s for s in re.split(r"(?<=[。！？])", text) if len(s) >= 8):
            if s in self.sent_owner and self.sent_owner[s] != rid:
                fail(where, f"同じ文が {self.sent_owner[s]} にもある「{s[:20]}…」")
            self.sent_owner.setdefault(s, rid)
        if any(digest(g) in self.hashes for g in grams(text)):
            overlap.append(rid)


def finish_file(c, name, rows, count, overlap, texts, head_max, tail_max):
    if c.counts and len(rows) != count:
        fail(name, f"{len(rows)} 件（{count} 件にする）")
    if overlap:
        fail(name, f"評価・既存の台本と 8 文字が重なる件 {len(overlap)} 件: {overlap[:10]}（その部分を言い換える）")
    k, s = top(texts, lambda t: t[:4])
    report.append(f"{name}: {len(rows)} 件、書き出し最多「{k}」{s:.1%}")
    if s > head_max:
        fail(name, f"書き出し「{k}」が {s:.1%}（{head_max:.0%} 以下にする）")
    k, s = top(texts, lambda t: t[-5:])
    report.append(f"{name}: 終わり最多「{k}」{s:.1%}")
    if s > tail_max:
        fail(name, f"終わり「{k}」が {s:.1%}（{tail_max:.0%} 以下にする）")


def turns_ok(c, where, rid, turns, lo, hi, tlow, thigh, overlap, texts):
    """History: alternating user/model, starting with user."""
    if not isinstance(turns, list) or not lo <= len(turns) <= hi:
        fail(where, f"history が {lo}〜{hi} 個の配列でない")
        return []
    for i, t in enumerate(turns):
        if not isinstance(t, dict) or t.get("role") != ("user" if i % 2 == 0 else "model"):
            fail(where, "history の role が user, model, user, … の順でない")
            return []
        if c.text_ok(f"{where}#{i}", t.get("text"), tlow, thigh):
            texts.append(t["text"])
            c.dedup(where, rid, t["text"], overlap)
    return turns


def g8_decl(c, folder):
    name, rows, overlap, texts = "g8_decl.jsonl", load(folder, "g8_decl.jsonl"), [], []
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, r"g8d_\d{4}", w, name)
        t = r.get("text")
        if c.text_ok(w, t, 5, 16):
            texts.append(t)
            c.texts.update([t])
            if not t.endswith(("。", "！")):
                fail(w, "終わりが 。！ でない（言い切りの平叙文にする）")
            if "？" in t:
                fail(w, "疑問文は入れない")
            c.dedup(w, rid, t, overlap)
        if not (isinstance(r.get("scene"), str) and r["scene"].strip()):
            fail(w, "scene が空（誰が何の場面で言うか一言）")
    finish_file(c, name, rows, 400, overlap, texts, 0.08, 0.20)


def g8_wait(c, folder):
    name, rows, overlap, texts = "g8_wait.jsonl", load(folder, "g8_wait.jsonl"), [], []
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, r"g8w_\d{4}", w, name)
        t = r.get("text")
        if c.text_ok(w, t, 3, 16):
            texts.append(t)
            c.texts.update([t])
            if any(ch in t for ch in "。！？"):
                fail(w, "。！？ を入れない（言いかけで止まる形にする）")
            c.dedup(w, rid, t, overlap)
        if not (isinstance(r.get("why_wait"), str) and r["why_wait"].strip()):
            fail(w, "why_wait が空（なぜ返事を待たないか一言）")
    finish_file(c, name, rows, 300, overlap, texts, 0.12, 0.20)


def g4(c, folder):
    name, rows, overlap, texts = "g4_talks.jsonl", load(folder, "g4_talks.jsonl"), [], []
    pos_total = 0
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, r"g4_\d{4}", w, name)
        for k in ("topic", "speaker_note"):
            if not (isinstance(r.get(k), str) and r[k].strip()):
                fail(w, f"{k} が空")
        segs = r.get("segments")
        if not isinstance(segs, list) or not 5 <= len(segs) <= 10:
            fail(w, "segments が 5〜10 個の配列でない")
            continue
        ok = all(isinstance(s, dict) and isinstance(s.get("text"), str) and isinstance(s.get("bc"), bool) for s in segs)
        if not ok:
            fail(w, "segments の各要素が {text, bc(真偽)} でない")
            continue
        text = "".join(s["text"] for s in segs)
        if c.text_ok(w, text, 110, 200):
            texts.append(text)
            c.texts.update([text])
            c.dedup(w, rid, text, overlap)
            if not text.endswith(END):
                fail(w, "終わりが 。！？ でない")
        for s in segs:
            if not s["text"].endswith(("、", "。", "？", "！")):
                fail(w, f"区切りが 、。？！ で終わらない「{s['text'][:12]}」")
        if segs[-1]["bc"]:
            fail(w, "最後の区切り（話し終わり）に bc を付けない")
        inner = segs[:-1]
        pos = sum(s["bc"] for s in inner)
        pos_total += pos
        if pos < 2 or pos > 0.7 * len(inner):
            fail(w, f"bc 真が {pos} か所（2 か所以上、途中の区切りの 7 割以下）")
        if len(inner) - pos < 1:
            fail(w, "bc 偽の区切りが途中にない")
    if rows:
        report.append(f"g4_talks: bc 真は 1 本あたり平均 {pos_total / len(rows):.1f}")
    finish_file(c, name, rows, 500, overlap, texts, 0.05, 0.10)


def balance(name, groups, key_fn, label):
    """groups: {name: [rows]}. Checks the share of key_fn==True inside each group is not too different."""
    shares = {g: (sum(1 for r in rs if key_fn(r)) / len(rs) if rs else 0.0) for g, rs in groups.items()}
    report.append(f"{name}: {label} " + ", ".join(f"{g}={s:.0%}" for g, s in shares.items()))
    return shares


def g5(c, folder):
    name, rows, overlap, texts = "g5_scenes.jsonl", load(folder, "g5_scenes.jsonl"), [], []
    lens = {"speak": [], "stay": []}
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, r"g5_\d{4}", w, name)
        exp, last = r.get("expect"), r.get("last_role")
        if exp not in ("speak", "stay") or last not in ("user", "model"):
            fail(w, "expect は speak/stay、last_role は user/model")
            continue
        h = turns_ok(c, w, rid, r.get("history"), 2, 4, 5, 90, overlap, texts)
        if h and h[-1]["role"] != "model":
            fail(w, "history の最後は model の発話にする")
        uf = r.get("user_final")
        if last == "user":
            if c.text_ok(f"{w}:user_final", uf, 5, 80):
                texts.append(uf)
                c.dedup(w, rid, uf, overlap)
        elif uf not in ("", None):
            fail(w, "last_role が model のとき user_final は空にする")
        if not (isinstance(r.get("reason"), str) and 4 <= len(r["reason"]) <= 60):
            fail(w, "reason が 4〜60 字でない（教師の判断の理由）")
        na = r.get("natural_after_s")
        if exp == "speak":
            if not (isinstance(na, (int, float)) and 1.0 <= na <= 9.0):
                fail(w, "speak の natural_after_s は 1.0〜9.0（話しかけるのが自然な黙ってからの秒数）")
        elif na is not None:
            fail(w, "stay の natural_after_s は null")
        lens[exp].append(sum(len(t["text"]) for t in h) + len(uf or ""))
    g = {e: [r for r in rows if r.get("expect") == e] for e in ("speak", "stay")}
    if c.counts:
        for e, n in (("speak", 300), ("stay", 300)):
            if len(g[e]) != n:
                fail(name, f"expect={e} が {len(g[e])} 件（{n} 件にする）")
    sh = balance(name, g, lambda r: r.get("last_role") == "user", "last_role=user の割合")
    if all(g.values()) and any(not 0.4 <= s <= 0.6 for s in sh.values()):
        fail(name, "last_role=user の割合が speak・stay それぞれで 40〜60% にならない（直前の話者で分けられないようにする）")
    if lens["speak"] and lens["stay"]:
        a, b = sum(lens["speak"]) / len(lens["speak"]), sum(lens["stay"]) / len(lens["stay"])
        report.append(f"{name}: 場面の平均字数 speak={a:.0f} stay={b:.0f}")
        if not 0.8 <= a / b <= 1.25:
            fail(name, "speak と stay の平均字数の差が 2 割を超える")
    finish_file(c, name, rows, 600, overlap, texts, 0.05, 0.10)


def g6(c, folder):
    name, rows, overlap, texts = "g6_scenes.jsonl", load(folder, "g6_scenes.jsonl"), [], []
    want = {"mid": ("continue", 100), "promise": ("continue", 100), "limit": ("continue", 100), "end": ("stay", 300)}
    kinds = Counter()
    last_lens = {"continue": [], "stay": []}
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, r"g6_\d{4}", w, name)
        cut, exp = r.get("cut"), r.get("expect")
        if cut not in want or exp != want[cut][0]:
            fail(w, "cut は mid/promise/limit（expect=continue）か end（expect=stay）")
            continue
        kinds[cut] += 1
        h = turns_ok(c, w, rid, r.get("history"), 2, 5, 5, 600, overlap, texts)
        # history: user, model, ..., model (the last model turn is what was said so far)
        if h and h[-1]["role"] != "model":
            fail(w, "history の最後は model の発話（ここまでに話した分）にする")
        if h:
            last = h[-1]["text"]
            last_lens[exp].append(len(last))
            ends = last.endswith(END)
            if cut in ("mid", "limit") and ends:
                fail(w, f"cut={cut} は文の途中（。！？ で終わらない）で切る")
            if cut in ("promise", "end") and not ends:
                fail(w, f"cut={cut} は 。！？ で終える")
            if cut == "limit" and not 300 <= len(last) <= 520:
                fail(w, "cut=limit の最後の model 発話は 300〜520 字")
            if cut == "mid" and not 25 <= len(last) <= 200:
                fail(w, "cut=mid の最後の model 発話は 25〜200 字")
        if not (isinstance(r.get("reason"), str) and 4 <= len(r["reason"]) <= 60):
            fail(w, "reason が 4〜60 字でない")
        if exp == "continue":
            if not (isinstance(r.get("rest_gist"), str) and 4 <= len(r["rest_gist"]) <= 80):
                fail(w, "continue の rest_gist（続きの要点）が 4〜80 字でない")
            na = r.get("natural_after_s")
            if not (isinstance(na, (int, float)) and 0.5 <= na <= 6.0):
                fail(w, "continue の natural_after_s は 0.5〜6.0")
        elif r.get("rest_gist") is not None or r.get("natural_after_s") is not None:
            fail(w, "stay の rest_gist と natural_after_s は null")
    if c.counts:
        for k, (_, n) in want.items():
            if kinds[k] != n:
                fail(name, f"cut={k} が {kinds[k]} 件（{n} 件にする）")
    for e in ("continue", "stay"):
        ls = last_lens[e]
        if ls:
            long_share = sum(1 for x in ls if x >= 250) / len(ls)
            report.append(f"{name}: {e} の最後の model 発話が 250 字以上 {long_share:.0%}、平均 {sum(ls)/len(ls):.0f} 字")
            if not 0.15 <= long_share <= 0.55:
                fail(name, f"{e} で 250 字以上の割合が 15〜55% の外（長さで分けられないようにする。stay の end にも長い完結を入れる）")
    finish_file(c, name, rows, 600, overlap, texts, 0.05, 0.10)


KINDS = ("訂正", "質問", "反論", "話題変更", "中断要求", "感情", "その他")


def g7(c, folder, fname, prefix, count, is_bc):
    rows, overlap, texts = load(folder, fname), [], []
    kinds, bcs = Counter(), Counter()
    for r in rows:
        rid, w = r.get("id"), f"{fname}:{r.get('id')}"
        c.register(rid, prefix + r"_\d{4}", w, fname)
        segs = r.get("ai_segments")
        if not isinstance(segs, list) or not 4 <= len(segs) <= 8 or not all(isinstance(s, str) and s for s in segs):
            fail(w, "ai_segments が 4〜8 個の文字列の配列でない")
            continue
        ai = "".join(segs)
        if c.text_ok(w, ai, 50, 170):
            texts.append(ai)
            c.texts.update([ai])
            c.dedup(w, rid, ai, overlap)
        for s in segs:
            if not s.endswith(("、", "。", "？", "！")):
                fail(w, f"区切りが 、。？！ で終わらない「{s[:12]}」")
        on = r.get("onset_seg")
        if not (isinstance(on, int) and 1 <= on <= len(segs) - 1):
            fail(w, "onset_seg は 1〜(区切りの数-1)（利用者が話し始める区切り。AI の話はまだ続いている）")
        if is_bc:
            t = r.get("bc_text")
            if c.text_ok(f"{w}:bc_text", t, 1, 8):
                bcs[t] += 1
                if "？" in t or "。" in t.rstrip("。"):
                    fail(w, "bc_text は相槌だけ（質問・文にしない）")
                if any(k in t for k in ("待って", "ストップ", "止め", "ちょっと")):
                    fail(w, "bc_text に止める意味の言葉を入れない")
        else:
            t = r.get("user_text")
            if c.text_ok(f"{w}:user_text", t, 2, 40):
                texts.append(t)
            k = r.get("kind")
            if k not in KINDS:
                fail(w, f"kind は {KINDS}")
            kinds[k] += 1
    if is_bc and rows:
        report.append(f"{fname}: 相槌の種類 {len(bcs)}、最多「{bcs.most_common(1)[0][0]}」{bcs.most_common(1)[0][1]/len(rows):.0%}")
        if len(bcs) < 40:
            fail(fname, f"相槌の種類が {len(bcs)}（40 種類以上にする）")
        if bcs.most_common(1)[0][1] / len(rows) > 0.25:
            fail(fname, "最多の相槌が 25% を超える")
    if not is_bc and rows:
        report.append(f"{fname}: kind " + ", ".join(f"{k}={n}" for k, n in kinds.most_common()))
        if any(n / len(rows) > 0.35 for n in kinds.values()):
            fail(fname, "kind が 1 つで 35% を超える")
    finish_file(c, fname, rows, count, overlap, [t for t in texts if t], 0.06, 0.15)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    hp = HERE / "all_eval_hashes.txt"
    if "--hashes" in sys.argv:
        hp = Path(sys.argv[sys.argv.index("--hashes") + 1])
        args = [a for a in args if a != str(hp)]
    folder = Path(args[0])
    if not hp.exists():
        print(f"ハッシュ {hp} がない")
        sys.exit(1)
    c = Ctx(set(hp.read_text(encoding="utf-8").split()), "--no-counts" not in sys.argv)
    g8_decl(c, folder)
    g8_wait(c, folder)
    g4(c, folder)
    g5(c, folder)
    g6(c, folder)
    g7(c, folder, "g7_barge.jsonl", "g7b", 300, False)
    g7(c, folder, "g7_backchannel.jsonl", "g7c", 300, True)
    for t, n in c.texts.items():
        if n > 1:
            fail("全体", f"同じ text が {n} 件「{t[:20]}」")
    report.append("PASS" if not errors else f"FAIL {len(errors)} 件")
    out = report + errors[:300]
    (folder / "check_all_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
