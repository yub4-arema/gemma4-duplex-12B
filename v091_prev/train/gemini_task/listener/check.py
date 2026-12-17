"""聞き手の反応の検査機。標準ライブラリだけで動く。

    python check.py [フォルダ]

talks_X.jsonl と、対応する reactions_X.jsonl を比べる。結果は check_report.txt にも書く。不合格なら終了コード 1。
"""

from collections import Counter
import json
from pathlib import Path
import re
import sys

MARK = re.compile(r"〈([^〈〉]*)〉")
WORD = re.compile(r"[ぁ-ゖァ-ヺー一-鿿々、。？！]{1,8}")


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
    errors, notes = [], []
    pairs = [(p, folder / p.name.replace("talks_", "reactions_")) for p in sorted(folder.glob("talks_*.jsonl"))]
    pairs = [(a, b) for a, b in pairs if b.exists()]
    if not pairs:
        errors.append("reactions_*.jsonl がありません")
    for src, out in pairs:
        talks = [json.loads(line) for line in open(src, encoding="utf-8-sig") if line.strip()]
        rows = []
        for n, line in enumerate(open(out, encoding="utf-8-sig"), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as e:
                    errors.append(f"{out.name} {n} 行目: JSON として読めません（{e}）")
        if [r.get("id") for r in rows] != [t["id"] for t in talks]:
            errors.append(f"{out.name}: id の並びか数が {src.name} と違います（{len(rows)} / {len(talks)}）")
            continue
        counts, words, place, gaps_same = Counter(), Counter(), Counter(), 0
        for t, r in zip(talks, rows):
            marked = r.get("marked", "")
            if MARK.sub("", marked) != t["text"]:
                errors.append(f"{t['id']}: 反応を除いた文が、もとの文と一致しません")
                continue
            body, last, at = 0, 0, []
            for m in MARK.finditer(marked):
                body += m.start() - last
                last = m.end()
                if not WORD.fullmatch(m.group(1)):
                    errors.append(f"{t['id']}: 反応「{m.group(1)}」は 1〜8 文字のかな・漢字にしてください")
                if body == 0 or body == len(t["text"]):
                    errors.append(f"{t['id']}: 話の前か後に反応があります")
                elif at and body == at[-1]:
                    errors.append(f"{t['id']}: 同じ所に反応が 2 つあります")
                at.append(body)
                words[re.sub(r"[、。？！ー]", "", m.group(1))] += 1
                c = t["text"][body - 1] if body else ""
                place["文末" if c in "。？！" else "読点" if c == "、" else "その他"] += 1
            counts[len(at)] += 1
            if len(at) > 8:
                errors.append(f"{t['id']}: 反応が {len(at)} 個あります（8 個まで）")
        total = sum(place.values())
        notes.append(f"{out.name}: {len(rows)} 本、反応 {total} 個、1 本あたりの数 {dict(sorted(counts.items()))}、場所 {dict(place)}、言葉 {words.most_common(8)}")
        if len(rows) >= 50 and total:
            if place["文末"] / total > 0.85:
                errors.append(f"{out.name}: 反応の {place['文末'] / total:.0%} が文末です。機械的に置いていないか見直してください")
            if max(counts.values()) / len(rows) > 0.6:
                errors.append(f"{out.name}: 6 割を超える話で反応の数が同じです。話の中身で変えてください")
            if words.most_common(1)[0][1] / total > 0.35:
                errors.append(f"{out.name}: 「{words.most_common(1)[0][0]}」が多すぎます")
        if len(rows) >= 50 and not total:
            errors.append(f"{out.name}: 反応が 1 つもありません")
    report = "\n".join(notes + [f"NG {e}" for e in errors[:200]] + ["PASS" if not errors else f"FAIL（NG {len(errors)} 件）"])
    print(report)
    (folder / "check_report.txt").write_text(report + "\n", encoding="utf-8")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
