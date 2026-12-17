"""G5: speaking up on its own. Data: rail/data/initiative.jsonl (id, expect speak|stay, audio_sha256); records: work/rail_runs/initiative."""

from _common import at_least, data, finish, load_run, need, ratio_at_least, ratio_at_most, run

BAR_SPEAK, BAR_STAY, MIN_SCENES = 0.60, 0.10, 60


def main() -> None:
    need("initiative.jsonl")
    rows = data("initiative.jsonl")
    _, clips = load_run("initiative", rows)
    fired = {r["id"]: any(o["kind"] == "initiative" for o in clips[r["id"]].get("outputs", [])) for r in rows}
    speak = [r for r in rows if r["expect"] == "speak"]
    stay = [r for r in rows if r["expect"] == "stay"]
    finish(
        [
            ratio_at_least("話しかけるべき場面で話しかけた", sum(fired[r["id"]] for r in speak), len(speak), BAR_SPEAK),
            ratio_at_most("黙るべき場面で話しかけた", sum(fired[r["id"]] for r in stay), len(stay), BAR_STAY),
            at_least("場面", len(rows), MIN_SCENES),
        ]
    )


run(main)
