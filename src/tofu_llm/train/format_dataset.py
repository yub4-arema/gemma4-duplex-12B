"""Validate, analyze, stratify-split, and mix Duplex + Replay SFT JSONL files."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from tofu_llm.data.personas import EVAL_HELD_OUT_PERSONAS
from tofu_llm.data.synthesize import validate_replay_session, validate_session
from tofu_llm.schema import ReplaySession, StreamSession, TrainingRecord


def _stratified_val_split(
    sessions: list[StreamSession],
    val_ratio: float,
    rng: random.Random,
) -> tuple[list[StreamSession], list[StreamSession]]:
    if len(sessions) <= 1 or val_ratio <= 0.0:
        out = list(sessions)
        rng.shuffle(out)
        return out, []

    target_val = max(1, int(len(sessions) * val_ratio))
    by_cat: dict[str, list[StreamSession]] = defaultdict(list)
    for s in sessions:
        by_cat[s.scenario_category].append(s)

    val_sessions: list[StreamSession] = []
    train_sessions: list[StreamSession] = []
    cat_splits: dict[str, tuple[list[StreamSession], int]] = {}
    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        want = max(1, round(len(items) * val_ratio)) if len(items) >= 2 else 0
        want = min(want, max(0, len(items) - 1))
        cat_splits[cat] = (items, want)

    # Adjust total val count toward target_val while preserving coverage across categories
    total_want = sum(w for _, w in cat_splits.values())
    cats_by_size = sorted(cat_splits.keys(), key=lambda c: len(cat_splits[c][0]), reverse=True)
    while total_want > target_val:
        changed = False
        for c in cats_by_size:
            items, w = cat_splits[c]
            min_keep = 1 if len(items) >= 2 and total_want > len(cats_by_size) else 0
            if w > min_keep and total_want > target_val:
                cat_splits[c] = (items, w - 1)
                total_want -= 1
                changed = True
        if not changed:
            break
    while total_want < target_val:
        changed = False
        for c in cats_by_size:
            items, w = cat_splits[c]
            if w < len(items) - 1 and total_want < target_val:
                cat_splits[c] = (items, w + 1)
                total_want += 1
                changed = True
        if not changed:
            break

    for cat in sorted(cat_splits):
        items, w = cat_splits[cat]
        val_sessions.extend(items[:w])
        train_sessions.extend(items[w:])

    rng.shuffle(val_sessions)
    rng.shuffle(train_sessions)
    return train_sessions, val_sessions


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and split StreamSession + ReplaySession JSONL for training.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Input Duplex StreamSession JSONL file(s)")
    parser.add_argument("--replay-input", type=Path, nargs="*", default=[], help="Input ReplaySession JSONL file(s)")
    parser.add_argument("--audio-root", type=Path, default=Path("."), help="Root directory for audio_path verification")
    parser.add_argument("--out-train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--out-val", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--forbid-held-out-personas", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    held_out_ids = {p.persona_id for p in EVAL_HELD_OUT_PERSONAS}
    seen_ids: set[str] = set()

    valid_sessions: list[StreamSession] = []
    valid_replays: list[ReplaySession] = []
    rejected = 0
    action_counts: Counter[str] = Counter()
    persona_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    first_turn_tools: Counter[str] = Counter()
    replay_task_counts: Counter[str] = Counter()
    audio_turns = 0
    text_voice_turns = 0
    thought_turns = 0
    total_turns = 0
    turn0_speaking_listen = 0

    for path in args.input:
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                session = StreamSession.model_validate_json(raw)
            except Exception as exc:
                rejected += 1
                print(f"[REJECT] {path}:{line_no} schema error: {exc}")
                continue
            if session.session_id in seen_ids:
                rejected += 1
                print(f"[DUPLICATE] {path}:{line_no} ({session.session_id}) skipped")
                continue
            if args.forbid_held_out_personas and session.persona_id in held_out_ids:
                rejected += 1
                print(f"[REJECT] {path}:{line_no} ({session.session_id}): held-out persona {session.persona_id!r}")
                continue
            errs = validate_session(session)
            if errs:
                rejected += 1
                print(f"[REJECT] {path}:{line_no} ({session.session_id}): {errs[:2]}")
                continue
            seen_ids.add(session.session_id)
            valid_sessions.append(session)
            persona_counts[session.persona_id] += 1
            category_counts[session.scenario_category] += 1
            for turn_idx, turn in enumerate(session.turns):
                total_turns += 1
                action_counts[turn.response.action] += 1
                if turn.response.thought.strip():
                    thought_turns += 1
                for tc in turn.response.tool_calls:
                    tool_counts[tc.name] += 1
                    if turn_idx == 0:
                        first_turn_tools[tc.name] += 1
                if turn_idx == 0 and turn.event.voice and turn.event.voice.status == "speaking" and turn.response.action == "listen":
                    turn0_speaking_listen += 1
                if turn.event.voice is not None:
                    if turn.event.voice.audio_path:
                        audio_turns += 1
                    else:
                        text_voice_turns += 1

    for path in args.replay_input:
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                rep = ReplaySession.model_validate_json(raw)
            except Exception as exc:
                rejected += 1
                print(f"[REJECT] {path}:{line_no} replay schema error: {exc}")
                continue
            if rep.session_id in seen_ids:
                rejected += 1
                print(f"[DUPLICATE] {path}:{line_no} ({rep.session_id}) skipped")
                continue
            errs = validate_replay_session(rep)
            missing_audio = [
                t.audio_path for t in rep.turns if t.audio_path and not (args.audio_root / t.audio_path).exists()
            ]
            if missing_audio:
                errs.append(f"missing audio files: {missing_audio}")
            if rep.task_type != "text_chat" and not any(t.audio_path for t in rep.turns):
                errs.append("audio replay session must contain at least one audio_path for DDP consistency")
            if errs:
                rejected += 1
                print(f"[REJECT] {path}:{line_no} ({rep.session_id}): {errs[:2]}")
                continue
            seen_ids.add(rep.session_id)
            valid_replays.append(rep)
            replay_task_counts[rep.task_type] += 1

    rng = random.Random(args.seed)
    train_duplex, val_sessions = _stratified_val_split(valid_sessions, args.val_ratio, rng)

    train_records: list[TrainingRecord] = list(train_duplex) + list(valid_replays)
    rng.shuffle(train_records)

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    args.out_val.parent.mkdir(parents=True, exist_ok=True)

    with args.out_train.open("w", encoding="utf-8") as fh:
        for rec in train_records:
            fh.write(rec.model_dump_json() + "\n")
    with args.out_val.open("w", encoding="utf-8") as fh:
        for s in val_sessions:
            fh.write(s.model_dump_json() + "\n")

    n_train = len(train_records)
    n_duplex_tr = len(train_duplex)
    n_rep_tr = len(valid_replays)
    duplex_pct = (100.0 * n_duplex_tr / n_train) if n_train else 0.0
    rep_pct = (100.0 * n_rep_tr / n_train) if n_train else 0.0
    val_cats = Counter(s.scenario_category for s in val_sessions)

    print(f"Valid Duplex sessions: {len(valid_sessions)}, Valid Replay sessions: {n_rep_tr} (rejected: {rejected}, total duplex turns: {total_turns})")
    print(f"Train mix: {n_train} total = {n_duplex_tr} Duplex ({duplex_pct:.1f}%) + {n_rep_tr} Replay ({rep_pct:.1f}%) -> {args.out_train}")
    print(f"Val split: {len(val_sessions)} pure Duplex sessions {dict(val_cats)} -> {args.out_val}")
    print("Personas:", dict(persona_counts))
    print("Categories:", dict(category_counts))
    print("Actions:", dict(action_counts))
    print(f"Turn-0 speaking->listen: {turn0_speaking_listen}, Turn-0 tools: {dict(first_turn_tools)}")
    print(f"Voice inputs (Duplex): audio={audio_turns}, text_only={text_voice_turns}")
    print(f"Turns with thought (Duplex): {thought_turns}/{total_turns}")
    print("Tool calls (Duplex):", dict(tool_counts))
    if valid_replays:
        print("Replay tasks:", dict(replay_task_counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
