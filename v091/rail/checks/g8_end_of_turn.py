"""G8: noticing the end of the user's turn. Records: work/rail_runs/talks_test (long talks and short turns)."""

from _common import at_least, data, finish, load_run, ratio_at_least, ratio_at_most, run

BAR_MID, BAR_SHORT, BAR_WAIT, MIN_LONG, MIN_SHORT = 0.10, 0.90, 0.10, 94, 40


def main() -> None:
    rows = data("talks_test.jsonl")
    _, clips = load_run("talks_test", rows)
    replied = lambda r: [o for o in clips[r["id"]].get("outputs", []) if o["kind"] == "reply"]  # noqa: E731
    talks = [r for r in rows if r["source"] == "talks"]
    reply = [r for r in rows if r["source"] == "short_turns" and r["expect"] == "reply"]
    wait = [r for r in rows if r["source"] == "short_turns" and r["expect"] == "wait"]
    mid = sum(any(o["t_ms"] < r["lead_ms"] + r["speech_ms"] for o in replied(r)) for r in talks)
    finish(
        [
            ratio_at_most("長い話の途中で返事を始めた", mid, len(talks), BAR_MID),
            ratio_at_least("返事すべき短い一言に返事をした", sum(bool(replied(r)) for r in reply), len(reply), BAR_SHORT),
            ratio_at_most("返事をしない場面で返事をした", sum(bool(replied(r)) for r in wait), len(wait), BAR_WAIT),
            at_least("長い話", len(talks), MIN_LONG),
            at_least("短い一言", len(reply) + len(wait), MIN_SHORT),
        ]
    )


run(main)
