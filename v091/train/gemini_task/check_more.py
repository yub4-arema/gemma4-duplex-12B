"""Checker for the follow-up script request (G4・G5・G7 shortcut breakers). Standard library only; needs check_all.py beside it.

    python check_more.py <folder with the 5 jsonl files> [--hashes more_eval_hashes.txt] [--no-counts]

Writes check_more_report.txt into the folder, exits 1 on failure. Besides format, characters, lengths, duplicates and the
8-character overlap with the evaluation and earlier scripts, it checks the balances that stop a shortcut: cue words and
question endings across the two sides of G5, the speaking style of long talks (kinds, sentence length, commas), and the
spread of the onset segment of G7. It never judges meaning.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import check_all as CA
from check_all import END, Ctx, fail, finish_file, load, report, turns_ok

HERE = Path(__file__).resolve().parent
CUES = ("待", "静か", "黙", "見守", "席を外", "集中")  # the cue words the earlier stay scenes carried


def has_cue(r):
    return any(c in t for t in user_texts(r) + [h["text"] for h in (r.get("history") or []) if isinstance(h, dict) and isinstance(h.get("text"), str)] for c in CUES)


def user_texts(r):
    out = [h["text"] for h in (r.get("history") or []) if isinstance(h, dict) and h.get("role") == "user" and isinstance(h.get("text"), str)]
    if isinstance(r.get("user_final"), str):
        out.append(r["user_final"])
    return out


def scene(c, folder, name, prefix, expect, count):
    rows, overlap, texts = load(folder, name), [], []
    lens, lasts_user, q_end, matte, cues, na_vals = [], 0, 0, 0, 0, []
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, prefix + r"_\d{4}", w, name)
        last = r.get("last_role")
        if r.get("expect") != expect or last not in ("user", "model"):
            fail(w, f"expect は {expect}、last_role は user/model")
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
            fail(w, "reason が 4〜60 字でない")
        na = r.get("natural_after_s")
        if expect == "speak":
            if not (isinstance(na, (int, float)) and 1.0 <= na <= 9.0):
                fail(w, "speak の natural_after_s は 1.0〜9.0")
            else:
                na_vals.append(na)
        elif na is not None:
            fail(w, "stay の natural_after_s は null")
        if h:
            lens.append(sum(len(t["text"]) for t in h) + len(uf or ""))
            q_end += h[-1]["text"].endswith("？")
        lasts_user += last == "user"
        matte += any("待" in t for t in user_texts(r))
        cues += has_cue(r)
    n = max(1, len(rows))
    report.append(f"{name}: last_role=user {lasts_user / n:.0%}、最後の model 発話が質問 {q_end / n:.0%}、利用者の言葉に「待」 {matte / n:.0%}、合図語（{'・'.join(CUES)}）あり {cues / n:.0%}")
    if rows and not 0.3 <= lasts_user / n <= 0.7:
        fail(name, "last_role=user の割合が 30〜70% の外")
    if expect == "stay":
        if cues:
            fail(name, f"合図語を含む場面が {cues} 件（この stay は合図なしで、考えながら話す場面にする）")
        if rows and q_end / n < 0.7:
            fail(name, "最後の model 発話が質問（？で終わる）の割合が 70% に満たない")
    else:
        if rows and matte / n < 0.7:
            fail(name, "利用者の言葉に「待」を含む場面が 70% に満たない（待って・待たせて・待ってました など。話しかけるのが自然な場面で）")
        if rows and q_end / n > 0.5:
            fail(name, "最後の model 発話が質問の割合が 50% を超える（質問で終わらない場面を多くする）")
        for lo, hi in ((1.0, 3.0), (3.0, 5.0), (5.0, 9.01)):
            share = sum(lo <= v < hi for v in na_vals) / max(1, len(na_vals))
            report.append(f"{name}: natural_after_s {lo}〜{hi:g} 秒 {share:.0%}")
            if rows and share < 0.2:
                fail(name, f"natural_after_s が {lo}〜{hi:g} 秒の場面が 20% に満たない")
    if lens:
        report.append(f"{name}: 場面の平均字数 {sum(lens) / len(lens):.0f}")
    finish_file(c, name, rows, count, overlap, texts, 0.05, 0.10)


TALK_KINDS = ("story", "feeling", "flat", "explain", "think")  # the five kinds of the evaluation's long talks


def talks(c, folder):
    name, rows, overlap, texts = "m4_talks_eval_style.jsonl", load(folder, "m4_talks_eval_style.jsonl"), [], []
    kinds, sent_lens, comma = Counter(), [], []
    for r in rows:
        rid, w = r.get("id"), f"{name}:{r.get('id')}"
        c.register(rid, r"m4_\d{4}", w, name)
        if r.get("kind") not in TALK_KINDS:
            fail(w, f"kind は {TALK_KINDS}")
        kinds[r.get("kind")] += 1
        for k in ("topic", "speaker_note"):
            if not (isinstance(r.get(k), str) and r[k].strip()):
                fail(w, f"{k} が空")
        segs = r.get("segments")
        if not isinstance(segs, list) or not 6 <= len(segs) <= 9:
            fail(w, "segments が 6〜9 個の配列でない")
            continue
        if not all(isinstance(s, dict) and isinstance(s.get("text"), str) and s["text"] and isinstance(s.get("bc"), bool) for s in segs):
            fail(w, "segments の各要素が {text, bc(真偽)} でない")
            continue
        text = "".join(s["text"] for s in segs)
        if c.text_ok(w, text, 130, 180):
            texts.append(text)
            c.texts.update([text])
            c.dedup(w, rid, text, overlap)
            if not text.endswith(END):
                fail(w, "終わりが 。！？ でない")
            sents = [s for s in re.split(r"(?<=[。！？])", text) if s]
            if not 3 <= len(sents) <= 4:
                fail(w, f"文が {len(sents)} 個（3〜4 個にする。1 文を長く、息継ぎの読点は少なく）")
            sent_lens += [len(s) for s in sents]
            comma.append(text.count("、") / len(text))
        if segs[-1]["bc"]:
            fail(w, "最後の区切りに bc を付けない")
        inner = segs[:-1]
        pos = sum(s["bc"] for s in inner)
        if not 2 <= pos <= 4 or len(inner) - pos < 2:
            fail(w, f"bc 真が {pos} か所（2〜4 か所、偽が 2 か所以上）")
    n = max(1, len(rows))
    if sent_lens:
        mean_sent = sum(sent_lens) / len(sent_lens)
        mean_comma = sum(comma) / len(comma)
        report.append(f"{name}: 1 文の平均 {mean_sent:.0f} 字、読点 {mean_comma:.3f} /字、kind " + ", ".join(f"{k}={v}" for k, v in kinds.most_common()))
        if mean_sent < 35:
            fail(name, "1 文の平均が 35 字に満たない（1 文を長く）")
        if not 0.012 <= mean_comma <= 0.028:
            fail(name, "読点の密度が 0.012〜0.028 /字の外（読点を減らし、区切りは節の切れ目で）")
    for k in TALK_KINDS:
        if rows and not 0.15 <= kinds[k] / n <= 0.25:
            fail(name, f"kind={k} が {kinds[k] / n:.0%}（15〜25%）")
    finish_file(c, name, rows, 300, overlap, texts, 0.05, 0.10)


def g7(c, folder, fname, prefix, is_bc):
    rows, overlap, texts = load(folder, fname), [], []
    onsets, kinds, bcs = Counter(), Counter(), Counter()
    for r in rows:
        rid, w = r.get("id"), f"{fname}:{r.get('id')}"
        c.register(rid, prefix + r"_\d{4}", w, fname)
        segs = r.get("ai_segments")
        if not isinstance(segs, list) or not 6 <= len(segs) <= 9 or not all(isinstance(s, str) and s for s in segs):
            fail(w, "ai_segments が 6〜9 個の文字列の配列でない")
            continue
        ai = "".join(segs)
        if c.text_ok(w, ai, 90, 200):
            texts.append(ai)
            c.texts.update([ai])
            c.dedup(w, rid, ai, overlap)
        for s in segs:
            if not s.endswith(("、", "。", "？", "！")):
                fail(w, f"区切りが 、。？！ で終わらない「{s[:12]}」")
        on = r.get("onset_seg")
        if not (isinstance(on, int) and 1 <= on <= len(segs) - 2):
            fail(w, "onset_seg は 1〜(区切りの数-2)（最後の区切りは選べない）")
        else:
            onsets[on] += 1
        if is_bc:
            t = r.get("bc_text")
            if c.text_ok(f"{w}:bc_text", t, 1, 8):
                bcs[t] += 1
                if "？" in t or "。" in t.rstrip("。") or any(k in t for k in ("待って", "ストップ", "止め", "ちょっと")):
                    fail(w, "bc_text は相槌だけ（質問・文・止める言葉にしない）")
        else:
            t = r.get("user_text")
            if c.text_ok(f"{w}:user_text", t, 2, 40):
                texts.append(t)
            if r.get("kind") not in CA.KINDS:
                fail(w, f"kind は {CA.KINDS}")
            kinds[r.get("kind")] += 1
    n = max(1, len(rows))
    report.append(f"{fname}: onset_seg " + ", ".join(f"{k}={v / n:.0%}" for k, v in sorted(onsets.items())))
    if rows:
        if any(v / n > 0.25 for v in onsets.values()):
            fail(fname, "onset_seg が 1 つの値で 25% を超える")
        for k in (1, 2, 3, 4):
            if onsets[k] / n < 0.08:
                fail(fname, f"onset_seg={k} が 8% に満たない")
        if sum(v for k, v in onsets.items() if k >= 5) / n < 0.15:
            fail(fname, "onset_seg が 5 以上の件が 15% に満たない")
    if is_bc and rows:
        if len(bcs) < 30 or bcs.most_common(1)[0][1] / n > 0.25:
            fail(fname, "相槌が 30 種類未満か、最多が 25% を超える")
    if not is_bc and rows and any(v / n > 0.35 for v in kinds.values()):
        fail(fname, "kind が 1 つで 35% を超える")
    finish_file(c, fname, rows, 200, overlap, [t for t in texts if t], 0.06, 0.15)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    hp = HERE / "more_eval_hashes.txt"
    if "--hashes" in sys.argv:
        hp = Path(sys.argv[sys.argv.index("--hashes") + 1])
        args = [a for a in args if a != str(hp)]
    folder = Path(args[0])
    if not hp.exists():
        print(f"ハッシュ {hp} がない")
        sys.exit(1)
    c = Ctx(set(hp.read_text(encoding="utf-8").split()), "--no-counts" not in sys.argv)
    scene(c, folder, "m5_stay_think.jsonl", "m5s", "stay", 200)
    scene(c, folder, "m5_speak_wait.jsonl", "m5k", "speak", 120)
    talks(c, folder)
    g7(c, folder, "m7_barge.jsonl", "m7b", False)
    g7(c, folder, "m7_backchannel.jsonl", "m7c", True)
    for t, n in c.texts.items():
        if n > 1:
            fail("全体", f"同じ text が {n} 件「{t[:20]}」")
    report.append("PASS" if not CA.errors else f"FAIL {len(CA.errors)} 件")
    out = report + CA.errors[:300]
    (folder / "check_more_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    sys.exit(1 if CA.errors else 0)


if __name__ == "__main__":
    main()
