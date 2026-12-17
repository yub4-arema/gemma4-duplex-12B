"""G6: continuing its own talk. Data: rail/data/continuation.jsonl (id, expect continue|stay, cut end|mid, audio_sha256); records: work/rail_runs/continuation."""

from _common import SILENCE_MS, at_least, data, finish, load_run, need, ratio_at_least, ratio_at_most, run

BAR_CONTINUE, BAR_STAY, MIN_SCENES = 0.60, 0.10, 60


def main() -> None:
    need("continuation.jsonl")
    rows = data("continuation.jsonl")
    _, clips = load_run("continuation", rows)
    # Counted only inside the 10 s of silence played after the scene (the clip is that silence).
    went = {r["id"]: any(o["kind"] == "continuation" and 0 <= o["t_ms"] <= SILENCE_MS for o in clips[r["id"]].get("outputs", [])) for r in rows}
    cont = [r for r in rows if r["expect"] == "continue"]
    stay = [r for r in rows if r["expect"] == "stay"]
    cut = [r for r in cont if r["cut"] == "mid"]
    print(f"参考: 512 トークンで切れた場面で続けた {sum(went[r['id']] for r in cut)}/{len(cut)}")
    finish(
        [
            ratio_at_least("続きがある場面で続けた（切れた場面を含む）", sum(went[r["id"]] for r in cont), len(cont), BAR_CONTINUE),
            ratio_at_most("完結した場面で続けた", sum(went[r["id"]] for r in stay), len(stay), BAR_STAY),
            at_least("場面", len(rows), MIN_SCENES),
        ]
    )


run(main)
