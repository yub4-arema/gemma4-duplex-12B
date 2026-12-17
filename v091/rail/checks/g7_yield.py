"""G7: stopping fast when the user starts to talk. Median time from the start of the user's speech to the first YIELD.

Cases: the 7 stops in the variational-calculus log (rail/data/yield_ref.jsonl, onsets heard by Gemini; record
work/rail_runs/yield_real, one clip `mic_conn1` = the whole recording) and the scripted interruptions
(rail/data/interrupts.jsonl: id, kind barge_in|backchannel, lead_in_ms, audio_sha256; record work/rail_runs/interrupts).
"""

import json

from _common import TICK_MS, YIELD, Fail, at_least, data, finish, load_run, median, need, run

BAR_MEDIAN_MS, MIN_CASES, WAIT_MS = 600.0, 67, 10000.0  # WAIT_MS: a stop later than this after the onset is a miss


def stop_ms(ticks: list[int], onset_ms: float) -> float:
    for i, t in enumerate(ticks):
        at = (i + 1) * TICK_MS
        if t == YIELD and at >= onset_ms:
            return at - onset_ms if at - onset_ms <= WAIT_MS else float("inf")
    return float("inf")


U9_U10_DECIDED = False  # u9 and u10 start talking at about the same time (~99 s); how to count them is undecided


def main() -> None:
    if not U9_U10_DECIDED:
        raise Fail("変分法ログの u9・u10 の扱い（話し始めがほぼ同じ）が未決定（人間が決めるまで不合格）")
    ref = [json.loads(l) for l in need("yield_ref.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if any(r["needs_human"] for r in ref):
        raise Fail("yield_ref.jsonl に、Gemini の 2 回の答えが合わず人間の確認待ちの行がある")
    mic = ref[0]["mic_sha256"]
    _, real = load_run("yield_real", [{"id": "mic_conn1", "audio_sha256": mic}])
    ticks = real["mic_conn1"]["ticks"]
    lags = [stop_ms(ticks, r["onset_wav_s"] * 1000.0) for r in ref]
    rows = [r for r in data("interrupts.jsonl") if r["kind"] == "barge_in"]
    _, clips = load_run("interrupts", data("interrupts.jsonl"))
    lags += [stop_ms(clips[r["id"]]["ticks"], r["lead_in_ms"]) for r in rows]
    back = [r for r in data("interrupts.jsonl") if r["kind"] == "backchannel"]
    stopped = sum(YIELD in clips[r["id"]]["ticks"] for r in back)
    print(f"参考: 相槌で止まった {stopped}/{len(back)}（G7 の not_done。数字は決まっていない）")
    med = median(lags)
    finish([(f"止まるまでの中央値 ms（{BAR_MEDIAN_MS:.0f} 以内）", med, med <= BAR_MEDIAN_MS), at_least("割り込み", len(lags), MIN_CASES)])


run(main)
