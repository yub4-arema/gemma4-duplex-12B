"""G10: blind listening, v0.9.1 against v0.9.0, on two axes. Data: rail/data/blind_scenarios.jsonl (id, ...);
record: work/rail_runs/blind_listen/judgments.jsonl (rail/docs/run_format.md), the raw Gemini output with the last
two lines `声: A|B|引き分け` and `中身: A|B|引き分け`."""

import json
import re

from _common import RUNS, Fail, at_least, data, finish, need, run

BAR_WIN, MIN_PAIRS = 0.50, 40
SIDE_SKEW_MAX = None  # how mixed "which version sits at A" must be; undecided, so this check fails until a human sets it


def verdict(raw: str, axis: str) -> str | None:
    m = re.findall(rf"^{axis}:\s*(A|B|引き分け)\s*$", raw, re.M)
    return m[-1] if m else None


def main() -> None:
    if SIDE_SKEW_MAX is None:
        raise Fail("A に来る版の偏りの許容が未決定（人間が決めるまで不合格）")
    need("blind_scenarios.jsonl")
    ids = [r["id"] for r in data("blind_scenarios.jsonl")]
    path = RUNS / "blind_listen" / "judgments.jsonl"
    if not path.exists():
        raise Fail("work/rail_runs/blind_listen/judgments.jsonl がない")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in rows:
                raise Fail(f"{r['id']} の判定が 2 回ある")
            rows[r["id"]] = r
    if sorted(rows) != sorted(ids):
        raise Fail("判定の id が blind_scenarios.jsonl と合わない")
    a_new = sum(r["a_is"] == "v091" for r in rows.values())
    results = [at_least("聴き比べの組", len(rows), MIN_PAIRS), ("v0.9.1 が A の割合の偏り", a_new / len(rows), abs(a_new / len(rows) - 0.5) <= SIDE_SKEW_MAX)]
    for label, axis in (("声の自然さ", "声"), ("会話の中身", "中身")):
        win = loss = 0
        for r in rows.values():
            v = verdict(r["raw"], axis)
            if v is None:
                raise Fail(f"{r['id']} の出力に「{axis}: …」の行がない")
            if v != "引き分け":
                win += (v == "A") == (r["a_is"] == "v091")
                loss += (v == "A") != (r["a_is"] == "v091")
        results.append((f"{label}で v0.9.1 の勝ち（勝ち {win}、負け {loss}、{BAR_WIN:.0%} 以上）", win / max(1, win + loss), win + loss > 0 and win / (win + loss) >= BAR_WIN))
    finish(results)


run(main)
