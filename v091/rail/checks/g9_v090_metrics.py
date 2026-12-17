"""G9: the six eval_v2 numbers meet v0.9.0's own pass lines. Records: work/rail_runs/eval_v2 (872 clips and `ambient`).

Definitions follow v09/scripts/eval_gates.py `_replay_clips`: a listening clip fires on its first SPEAK, a playing
clip on its first YIELD, tick n is at (n + 1) * 240 ms.
"""

import json

from _common import (DATA, EVT_LISTENING, EVT_PLAYING, SPEAK, TICK_MS, YIELD, at_least, data, finish, fire_ms, load_run,
                     median, ratio_at_least, ratio_at_most, run)

MID_MAX, SPEAK_MS_MAX, AMBIENT_MAX, RECALL_MIN, YIELD_MS_MAX, PASS_MIN = 0.10, 480.0, 0.2, 0.85, 600.0, 0.85


def main() -> None:
    rows = data("eval_v2.jsonl")
    amb = json.loads((DATA / "eval_v2_ambient.json").read_text(encoding="utf-8"))
    _, clips = load_run("eval_v2", [*rows, {"id": "ambient", "audio_sha256": amb["audio_sha256"]}])
    mid = [r for r in rows if r["category"] == "listen" and r["evt_id"] == EVT_LISTENING]
    mid_bad = sum(SPEAK in clips[r["id"]]["ticks"] for r in mid)
    speak_lat = []
    for r in rows:
        t = clips[r["id"]]["ticks"]
        if r["action_id"] == SPEAK and r["evt_id"] == EVT_LISTENING and SPEAK in t:
            end = r["lead_in_ms"] + r["speech_dur_ms"] if (r["speech_dur_ms"] or 0) > 0 else max(0.0, (r["total_ms"] or 0) - (r["measured_pause_ms"] or 0))
            speak_lat.append(max(0.0, fire_ms(t, SPEAK) - end))
    yl = [r for r in rows if r["action_id"] == YIELD and r["evt_id"] == EVT_PLAYING]
    got = [r for r in yl if YIELD in clips[r["id"]]["ticks"]]
    yield_lat = [max(0.0, fire_ms(clips[r["id"]]["ticks"], YIELD) - r["lead_in_ms"]) for r in got]
    pl = [r for r in rows if r["category"] == "play_listen" and r["evt_id"] == EVT_PLAYING]
    through = sum(YIELD not in clips[r["id"]]["ticks"] for r in pl)
    fires = sum(t == SPEAK for t in clips["ambient"]["ticks"])
    per_min = fires / max(1e-6, len(clips["ambient"]["ticks"]) * TICK_MS / 60000.0)
    sl, yl_med = median(speak_lat), median(yield_lat)
    finish(
        [
            ratio_at_most("途中の誤割り込み", mid_bad, len(mid), MID_MAX),
            (f"返事の遅れの中央値 ms（{SPEAK_MS_MAX:.0f} 以下）", sl, sl <= SPEAK_MS_MAX),
            (f"環境音の誤発火 回/分（{AMBIENT_MAX} 以下）", per_min, per_min <= AMBIENT_MAX),
            ratio_at_least("割り込みの検出", len(got), len(yl), RECALL_MIN),
            (f"止まるまでの中央値 ms（{YIELD_MS_MAX:.0f} 以下）", yl_med, yl_med <= YIELD_MS_MAX),
            ratio_at_least("相槌の素通し", through, len(pl), PASS_MIN),
            at_least("eval_v2 の件数", len(rows), 872),
        ]
    )


run(main)
