"""G4: voice backchannels during long talks. Records: work/rail_runs/talks_test (rail/docs/run_format.md)."""

from _common import at_least, data, finish, load_run, ratio_at_least, ratio_at_most, run

# Window around a point where the Gemini listeners reacted: 0.24 s before to 0.48 s after (from the earlier
# backchannel criteria in v091_prev/docs/logs). This width is not a number the human has decided yet.
BEFORE_MS, AFTER_MS = 240.0, 480.0
BAR_BACKCHANNEL, BAR_IN_ZONE, BAR_TAKEOVER, MIN_TALKS = 0.70, 0.80, 0.10, 66


def main() -> None:
    rows = data("talks_test.jsonl")
    _, clips = load_run("talks_test", rows)
    talks = [r for r in rows if r["source"] == "talks" and r["reactions_ms"]]
    got = hit = near = miss = took = 0
    for r in talks:
        outs = clips[r["id"]].get("outputs", [])
        back = [o for o in outs if o["kind"] == "backchannel"]
        got += bool(back)
        agreed, disputed = r["reactions_ms"], r["disputed_ms"]
        for o in back:
            t = o["t_ms"]
            if any(p - BEFORE_MS <= t <= p + AFTER_MS for p in agreed):
                hit += 1
            elif any(p - BEFORE_MS <= t <= p + AFTER_MS for p in disputed):
                near += 1  # the listeners disagreed here: counted neither way
            else:
                miss += 1
        end = r["lead_ms"] + r["speech_ms"]
        took += any(o["kind"] == "reply" and o["t_ms"] < end for o in outs)
    finish(
        [
            ratio_at_least("反応点のある長い話で、声の相槌を返した話", got, len(talks), BAR_BACKCHANNEL),
            ratio_at_least("相槌のうち、聞き手が反応した区間の中", hit, hit + miss, BAR_IN_ZONE),
            ratio_at_most("話の途中で本返答を始めた話", took, len(talks), BAR_TAKEOVER),
            at_least("反応点のある長い話", len(talks), MIN_TALKS),
        ]
    )


run(main)
