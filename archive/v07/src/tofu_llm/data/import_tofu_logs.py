"""Import voice/partner turns from existing Tofu live NDJSON logs into v2 StreamSession JSONL."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from tofu_llm.data.personas import EVAL_HELD_OUT_PERSONAS
from tofu_llm.protocol import segments_from_bracket_text
from tofu_llm.schema import (
    ModelAction,
    StreamEvent,
    StreamSession,
    StreamTurn,
    VoiceInput,
)


def convert_tofu_ndjson(log_path: Path) -> StreamSession | None:
    """Extract voice/partner and silence turns from one Tofu live log (`*.ndjson`) into v2 schema."""
    tofu_persona = next(p for p in EVAL_HELD_OUT_PERSONAS if p.persona_id == "eval_tofu_like")
    allowed_tags = {t.name for t in tofu_persona.tags}
    turns: list[StreamTurn] = []

    for raw in log_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue

        inp = row.get("input") or {}
        kind = inp.get("kind")
        reply = (row.get("reply") or "").strip()
        result = row.get("result") or ""

        if kind in {"voice", "partner"}:
            text = str(inp.get("text") or "").strip()
            if not text:
                continue
            event = StreamEvent(
                voice=VoiceInput(
                    status="complete",
                    speaker=str(inp.get("author") or "ゲスト"),
                    text=text,
                )
            )
        elif kind == "topic":
            event = StreamEvent(silence_seconds=15)
        else:
            # Pure viewer-comment / manual-text turns belong to the separate comment pipeline in v2.
            continue

        if result == "skipped" or reply == "[skip]" or not reply:
            response = ModelAction(action="listen")
        else:
            segs = [
                s
                for s in segments_from_bracket_text(reply)
                if s.kind == "text" or s.value in allowed_tags
            ]
            if not any(s.kind == "text" and s.value.strip() for s in segs):
                response = ModelAction(action="listen")
            else:
                response = ModelAction(action="speak", segments=segs)

        turns.append(StreamTurn(event=event, response=response))

    if not turns:
        return None

    return StreamSession(
        session_id=f"tofu-voice-log-{log_path.stem}",
        persona_id=tofu_persona.persona_id,
        persona_prompt=tofu_persona.prompt,
        available_tags=tofu_persona.tags,
        scenario_category="real_tofu_voice_log",
        turns=turns,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Tofu live NDJSON voice logs into v2 StreamSession JSONL.")
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path(r"C:\Users\tsuch\dev\tofu\Tofu\apps\aituber\.data\logs\live"),
    )
    parser.add_argument("--out", type=Path, default=Path("data/eval/tofu_real_logs.jsonl"))
    args = parser.parse_args()

    files = sorted(
        p for p in args.logs_dir.glob("*.ndjson") if not p.name.endswith("_thoughts.ndjson")
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    action_counts: Counter[str] = Counter()
    sessions_written = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for path in files:
            session = convert_tofu_ndjson(path)
            if session is None:
                continue
            for t in session.turns:
                action_counts[t.response.action] += 1
            fh.write(session.model_dump_json() + "\n")
            sessions_written += 1

    print(f"Converted {sessions_written} voice log sessions -> {args.out}")
    print("Action distribution:", dict(action_counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
