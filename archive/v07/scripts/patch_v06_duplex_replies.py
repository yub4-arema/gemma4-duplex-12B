"""Patch ReazonSpeech v0.6 duplex replay JSONL with handcrafted subagent replies.

Validates all 150 sessions against the strict StreamSession Pydantic schema.
"""

from __future__ import annotations

import json
from pathlib import Path

from tofu_llm.schema import StreamSession


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    outputs = root / "outputs"

    replies: dict[str, dict] = {}
    for b in range(5):
        p = outputs / f"batch_{b}_replies.json"
        items = json.loads(p.read_text(encoding="utf-8"))
        assert len(items) == 30, f"{p} has {len(items)} items (expected 30)"
        for it in items:
            sid = it["session_id"]
            assert sid not in replies, f"Duplicate session_id: {sid}"
            replies[sid] = it

    assert len(replies) == 150, f"Expected 150 replies, got {len(replies)}"

    src = outputs / "reazon_v06_duplex_replay.jsonl"
    dst = outputs / "reazon_v06_duplex_replay_handcrafted.jsonl"

    stats = {
        "total": 0,
        "speak": 0,
        "backchannel": 0,
        "has_prefix_turn": 0,
        "prefix_thought_nonempty": 0,
        "reply_thought_nonempty": 0,
        "tag_nonnull": 0,
    }

    patched_lines: list[str] = []
    for raw_line in src.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        sid = row["session_id"]
        rep = replies[sid]

        valid_tags = {t["name"] for t in row.get("available_tags", [])}
        tag = rep.get("tag")
        if tag is not None:
            assert tag in valid_tags, f"{sid}: invalid tag {tag!r} not in {valid_tags}"
            stats["tag_nonnull"] += 1

        action = rep["action"]
        assert action in {"speak", "backchannel"}, f"{sid}: invalid action {action!r}"
        stats[action] += 1

        reply_text = str(rep["reply_text"]).strip()
        assert reply_text, f"{sid}: empty reply_text"
        assert "ってことだね！" not in reply_text, f"{sid}: template parrot detected"

        prefix_thought = str(rep.get("prefix_thought") or "").strip()
        reply_thought = str(rep.get("reply_thought") or "").strip()

        turns = row["turns"]
        if len(turns) == 2:
            stats["has_prefix_turn"] += 1
            turns[0]["response"]["thought"] = prefix_thought
            if prefix_thought:
                stats["prefix_thought_nonempty"] += 1
            final_turn = turns[1]
        elif len(turns) == 1:
            final_turn = turns[0]
        else:
            raise AssertionError(f"{sid}: unexpected turn count {len(turns)}")

        segments: list[dict[str, str]] = []
        if tag:
            segments.append({"kind": "tag", "value": tag})
        segments.append({"kind": "text", "value": reply_text})

        final_turn["response"]["action"] = action
        final_turn["response"]["thought"] = reply_thought
        final_turn["response"]["segments"] = segments
        if reply_thought:
            stats["reply_thought_nonempty"] += 1

        # Strict Pydantic schema validation
        validated = StreamSession.model_validate(row)
        patched_lines.append(validated.model_dump_json())
        stats["total"] += 1

    dst.write_text("\n".join(patched_lines) + "\n", encoding="utf-8")
    print(f"Wrote {stats['total']} validated sessions -> {dst}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
