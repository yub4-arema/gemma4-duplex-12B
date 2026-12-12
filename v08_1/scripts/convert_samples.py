"""Convert v0.8.1 simplified sample scripts (see docs spec) into v0.8 DialogueSession JSONL for rendering."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

PROFILES = ["headset_clean", "laptop_room", "living_room_far", "distant_room", "voip_compressed", "discord_call"]


def _timing(**kw):
    base = dict(decision_offset_ms=None, pause_ms=None, overlap_ms=None, trim_threshold_db=None, edge_margin_ms=None,
                snr_db=None, rt60_ms=None, playback_fade_ms=0.0, simulated_latency_ms=0.0, is_training_clean=True)
    base.update(kw)
    return base


def _turn(idx, event, action, **kw):
    t = dict(turn_index=idx, event_type=event, action=action, user_text="", ai_text="",
             user_style_caption="自然な日常会話の口調", ai_style_caption="明るく自然な日常会話の口調",
             user_full_text_for_slice=None, slice_ratio=None, ai_prev_playing_text=None, echo_enabled=False,
             echo_snr_db=None, timing=_timing(), audio_path=None, echo_audio_path=None, is_minimal_pair=False,
             pair_id=None, pair_variant=None, available_tags=[], available_tools=[], tags=[], tool_calls=[],
             measured_audio_stats={})
    t.update(kw)
    return t


def convert(sample: dict, spk: str, rng: random.Random) -> dict:
    turns, reasons = [], []
    tools = [x["name"] if isinstance(x, dict) else str(x) for x in sample.get("available_tools", [])]
    is_pair = sample.get("kind") == "minimal_pair"
    for t in sample["turns"]:
        ev = t["event"]
        if ev == "TOOL_RESULT":
            continue  # not representable in the v0.8 schema; kept only in the sample text file
        idx = len(turns)
        style = t.get("style") or "自然な日常会話の口調"
        if ev == "LISTENING":
            utt, heard, act = t["utterance"].strip(), t["heard"].strip(), t["action"]
            pause = float(t.get("pause_ms", 150))
            if act == "SPEAK":
                tc = []
                if t.get("tool"):
                    tc = [{"name": t["tool"]["name"], "arguments": t["tool"].get("arguments", {})}]
                turn = _turn(idx, "EVT_LISTENING", "ACT_SPEAK", user_text=heard, ai_text=t.get("ai_reply", ""),
                             user_style_caption=style, timing=_timing(decision_offset_ms=min(250.0, max(80.0, pause))),
                             available_tools=tools, tool_calls=tc)
            elif act == "LISTEN":
                sliced = heard != utt
                turn = _turn(idx, "EVT_LISTENING", "ACT_LISTEN", user_text=heard, user_style_caption=style,
                             user_full_text_for_slice=utt if sliced else None,
                             slice_ratio=round(len(heard) / max(1, len(utt)), 3) if sliced else None,
                             timing=_timing(pause_ms=0.0 if pause == 0 else min(800.0, max(80.0, pause))),
                             available_tools=tools)
            else:  # IDLE
                txt = "" if utt.startswith("(") or utt.startswith("（") else utt
                turn = _turn(idx, "EVT_IDLE", "ACT_IDLE", user_text=txt, user_style_caption=style,
                             timing=_timing(pause_ms=rng.choice([300.0, 500.0, 800.0])))
        elif ev == "PLAYING":
            ms = round(rng.uniform(80.0, 200.0), 1)
            act = "ACT_YIELD" if t["action"] == "YIELD" else "ACT_CONTINUE"
            turn = _turn(idx, "EVT_PLAYING", act, user_text=t["user_overlap"], user_style_caption=style,
                         ai_prev_playing_text=t["ai_playing"], echo_enabled=rng.random() < 0.7,
                         echo_snr_db=round(rng.uniform(8.0, 15.0), 1),
                         timing=_timing(decision_offset_ms=ms if act == "ACT_YIELD" else None, overlap_ms=ms))
        else:
            continue
        if is_pair:
            turn["is_minimal_pair"] = True
            turn["pair_id"] = sample.get("pair_id")
            turn["pair_variant"] = "speak" if t.get("action") == "SPEAK" else "listen"
        reasons.append(t.get("reason", ""))
        turns.append(turn)
    return dict(session_id=f"v081_{sample['id']}", split="train", category=f"v081_{sample['kind']}",
                topic_id=f"v081_{sample['id']}", speaker_id=spk, ai_speaker_id="ai_tofu_v5",
                acoustic_profile=rng.choice(PROFILES), seed=rng.randint(1, 2**31 - 1),
                license_provenance=dict(tts_engine="Irodori-TTS-v5-Small", license="MIT", commercial_clean=True,
                                        source_dataset="v081_samples", speaker_license="MIT"),
                turns=turns, metadata=dict(persona=sample.get("persona"), now=sample.get("now"), reasons=reasons))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=81)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out, pair_spk, n = [], {}, 0
    for p in a.inputs:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            key = s.get("pair_id")
            if key and key in pair_spk:
                spk = pair_spk[key]
            else:
                n += 1
                spk = f"spk_tr_{(n * 7) % 48 + 1:03d}"
                if key:
                    pair_spk[key] = spk
            out.append(convert(s, spk, rng))
    a.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(f"{len(out)} sessions, {sum(len(x['turns']) for x in out)} turns -> {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
