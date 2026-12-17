"""Ask the model itself, at every phrase boundary it has heard so far, whether it would nod now (gpu02).

The model sees only the words up to the boundary, so its answer cannot lean on what the speaker says next.
Each boundary is asked twice with the options swapped, and the two log-ratios are averaged.

    python teacher.py <label_jobs.jsonl> <out_prefix> <worker> <nworkers>
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.join(os.environ["AUTON_BASE"], "scripts"))
from inner import make_engine  # noqa: E402

from tofu_duplex.protocol import PromptBuilder  # noqa: E402

NOD, WAIT = "小さく頷くか、短い相槌を打つ", "そのまま黙って聞く"
QUESTION = (
    "次は、相手がいま話している言葉です。まだ話の途中です。\n\n{heard}\n\n"
    "ここまで聞いたこの瞬間、あなたはどうしますか。\nA: {a}\nB: {b}\nAかBの1文字だけで答えてください。"
)


def main() -> None:
    jobs_path, out, worker, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    jobs = [json.loads(line) for line in open(jobs_path, encoding="utf-8")][worker::n]
    engine = make_engine()
    prompt = PromptBuilder(engine.tokenize, native=True)
    token = {k: engine.tokenize(k, add_special=False, parse_special=False) for k in "AB"}
    assert all(len(v) == 1 for v in token.values()), token
    kv: list[int] = []
    with open(f"{out}_w{worker}.jsonl", "w", encoding="utf-8") as f:
        for done, job in enumerate(jobs, 1):
            head = prompt.build_prefix_ids(job["system"], [])
            scores = []
            for swap in (False, True):
                a, b = (WAIT, NOD) if swap else (NOD, WAIT)
                row = []
                for pos in job["positions"]:
                    ids = head + prompt.build_text_turn_open_ids(QUESTION.format(heard=job["text"][:pos], a=a, b=b))
                    same = 0
                    while same < min(len(ids) - 1, len(kv)) and ids[same] == kv[same]:
                        same += 1
                    if kv:
                        engine.rollback(same)
                    else:
                        engine.reset()
                    engine.decode_tokens(ids[same:], compute_last_logits=True)
                    kv = ids
                    logits = engine.get_last_logits()
                    diff = float(logits[token["A"][0]] - logits[token["B"][0]])
                    row.append(-diff if swap else diff)
                scores.append(row)
            f.write(json.dumps({"id": job["id"], "positions": job["positions"], "nod": scores}, ensure_ascii=False) + "\n")
            f.flush()
            if done % 10 == 0:
                print(done, len(jobs), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
