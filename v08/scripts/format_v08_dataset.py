"""Tofu-LLM v0.8 Multimodal SFT Dataset Formatter CLI (Protocol v3).

Converts audited v0.8 JSONL (synthetic dialogues + optional CC0 real-voice anchor JSONL)
into Gemma 4 12B multimodal SFT JSONL files:
  - train_v08.jsonl
  - val_v08.jsonl
  - eval_v08.jsonl

Pre-write safety gates (hard-fail in strict mode before any file is written):
  (a) Zero legacy VOICE_* / <unused0..2> tokens and zero forbidden provenance tokens.
  (b) Zero Train ∩ Eval speaker_id and session_id leakage (plus duplicate session_id guard).
  (c) Full action distribution accounting across ACT_SPEAK, ACT_LISTEN, ACT_YIELD,
      ACT_CONTINUE, and ACT_IDLE per split.

Strictly isolated from v0.7 codebases. Zero Shadow VAD.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from protocol import (
    AUDIO_TOKEN,
    contains_legacy_tokens,
    format_turn_pair,
    validate_text_first_audio_format,
)
from schema import (
    ActionType,
    DialogueSession,
    FORBIDDEN_PROVENANCE_TOKENS,
    SplitType,
    read_sessions_jsonl,
)

DEFAULT_SYSTEM_PROMPT = (
    "あなたは自然な日本語でリアルタイムに全二重音声対話を行うAIアシスタントです。"
    "音声入力の韻律と文脈から、発話・傾聴・譲歩・継続・待機をProtocol v3に従って判断してください。"
)

ALL_ACTIONS: tuple[str, ...] = (
    ActionType.ACT_SPEAK.value,
    ActionType.ACT_LISTEN.value,
    ActionType.ACT_YIELD.value,
    ActionType.ACT_CONTINUE.value,
    ActionType.ACT_IDLE.value,
)

EVAL_SPLITS: frozenset[SplitType] = frozenset(
    {
        SplitType.EVAL_SYNTH_OOD,
        SplitType.EVAL_MINIMAL_PAIRS,
        SplitType.EVAL_REAL_MIC_GOLDEN,
    }
)


def convert_session_to_sft_record(
    session: DialogueSession,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Convert a single DialogueSession into a Gemma 4 12B text-first multimodal SFT record."""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
            "text": system_prompt,
        }
    ]
    audios: list[str] = []
    actions: list[str] = []

    for turn in session.turns:
        has_audio = bool(turn.audio_path)
        pair = format_turn_pair(turn, include_audio=True)
        user_text_full = pair["user"]
        assistant_text = pair["assistant"]

        # Preserve strict text-first ordering before <|audio|>
        text_before_audio = user_text_full.split(AUDIO_TOKEN, 1)[0].rstrip()
        user_blocks: list[dict[str, Any]] = [{"type": "text", "text": text_before_audio}]
        if has_audio and turn.audio_path is not None:
            user_blocks.append({"type": "audio", "path": turn.audio_path})
            audios.append(turn.audio_path)
        else:
            user_blocks.append({"type": "audio", "path": None})

        messages.append(
            {
                "role": "user",
                "content": user_blocks,
                "text": user_text_full,
                "event_type": turn.event_type.value,
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
                "text": assistant_text,
                "action": turn.action.value,
            }
        )
        actions.append(turn.action.value)

    return {
        "session_id": session.session_id,
        "split": session.split.value,
        "category": session.category,
        "topic_id": session.topic_id,
        "speaker_id": session.speaker_id,
        "source_dataset": session.license_provenance.source_dataset,
        "protocol_version": "v3",
        "messages": messages,
        "audios": audios,
        "actions": actions,
    }


def _partition_splits(
    sessions: Sequence[DialogueSession],
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[DialogueSession], list[DialogueSession], list[DialogueSession]]:
    """Partition sessions into (train, val, eval) respecting existing SplitType labels."""
    train_s: list[DialogueSession] = []
    val_s: list[DialogueSession] = []
    eval_s: list[DialogueSession] = []

    for s in sessions:
        if s.split == SplitType.TRAIN:
            train_s.append(s)
        elif s.split == SplitType.VAL:
            val_s.append(s)
        elif s.split in EVAL_SPLITS:
            eval_s.append(s)
        else:
            raise ValueError(f"Unsupported split: {s.split}")

    # Deterministic speaker-grouped fallback split if no explicit VAL sessions exist
    if not val_s and val_ratio > 0.0 and len(train_s) >= 2:
        by_spk: dict[str, list[DialogueSession]] = {}
        for s in train_s:
            by_spk.setdefault(s.speaker_id, []).append(s)
        speakers = sorted(by_spk.keys())
        rng = random.Random(seed)
        if len(speakers) >= 2:
            rng.shuffle(speakers)
            n_val_spk = max(1, int(round(len(speakers) * val_ratio)))
            if n_val_spk >= len(speakers):
                n_val_spk = len(speakers) - 1
            val_spks = set(speakers[:n_val_spk])
            new_train: list[DialogueSession] = []
            for s in train_s:
                if s.speaker_id in val_spks:
                    val_s.append(s)
                else:
                    new_train.append(s)
            train_s = new_train
        else:
            # Single-speaker tiny fixture fallback: split by session_id deterministically
            shuffled = list(train_s)
            rng.shuffle(shuffled)
            n_val = max(1, int(round(len(shuffled) * val_ratio)))
            if n_val >= len(shuffled):
                n_val = 1
            val_s = shuffled[:n_val]
            train_s = shuffled[n_val:]

    return train_s, val_s, eval_s


def _action_counts(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rec in records:
        for act in rec.get("actions", []):
            counts[act] += 1
    return {a: int(counts.get(a, 0)) for a in ALL_ACTIONS}


def validate_formatted_splits(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    eval_records: Sequence[dict[str, Any]],
    raw_sessions: Sequence[DialogueSession] | None = None,
) -> dict[str, Any]:
    """Run mandatory pre-write checks: legacy tokens, Train/Eval leaks, and action stats."""
    failures: list[str] = []

    # 0. Raw session schema & provenance validation (when raw sessions provided)
    provenance_hits = 0
    if raw_sessions is not None:
        for sess in raw_sessions:
            errs = sess.validate()
            if errs:
                failures.append(f"Schema error in {sess.session_id}: {errs[0]}")
            raw_blob = json.dumps(sess.to_dict(), ensure_ascii=False).lower()
            for tok in FORBIDDEN_PROVENANCE_TOKENS:
                if tok in raw_blob:
                    provenance_hits += 1
                    failures.append(f"Forbidden provenance token '{tok}' in {sess.session_id}")

    # (a) Legacy VOICE_* / <unused0..2> token check + text-first <|audio|> check
    legacy_hits = 0
    text_first_errors = 0
    all_records = list(train_records) + list(val_records) + list(eval_records)
    for rec in all_records:
        blob = json.dumps(rec, ensure_ascii=False)
        found = contains_legacy_tokens(blob)
        if found:
            legacy_hits += len(found)
            failures.append(
                f"Legacy token(s) {sorted(set(found))} detected in session {rec.get('session_id')}"
            )
        for msg in rec.get("messages", []):
            if msg.get("role") == "user":
                tf_errs = validate_text_first_audio_format(str(msg.get("text", "")))
                if tf_errs:
                    text_first_errors += len(tf_errs)
                    failures.append(
                        f"Text-first format error in {rec.get('session_id')}: {tf_errs[0]}"
                    )

    # (b) Train ∩ Eval speaker_id & session_id leak check + duplicate session_id check
    train_spks = {str(r["speaker_id"]) for r in train_records}
    val_spks = {str(r["speaker_id"]) for r in val_records}
    eval_spks = {str(r["speaker_id"]) for r in eval_records}

    train_sids = [str(r["session_id"]) for r in train_records]
    val_sids = [str(r["session_id"]) for r in val_records]
    eval_sids = [str(r["session_id"]) for r in eval_records]

    all_sids = train_sids + val_sids + eval_sids
    dup_sids = sorted(sid for sid, cnt in Counter(all_sids).items() if cnt > 1)
    if dup_sids:
        failures.append(f"Duplicate session_id(s) detected: {dup_sids[:5]}")

    spk_leak_train_eval = sorted(train_spks & eval_spks)
    if spk_leak_train_eval:
        failures.append(
            f"Train ∩ Eval speaker_id leak ({len(spk_leak_train_eval)}): {spk_leak_train_eval[:5]}"
        )

    spk_leak_val_eval = sorted(val_spks & eval_spks)
    if spk_leak_val_eval:
        failures.append(
            f"Val ∩ Eval speaker_id leak ({len(spk_leak_val_eval)}): {spk_leak_val_eval[:5]}"
        )

    sid_leak_train_eval = sorted(set(train_sids) & set(eval_sids))
    if sid_leak_train_eval:
        failures.append(
            f"Train ∩ Eval session_id leak ({len(sid_leak_train_eval)}): {sid_leak_train_eval[:5]}"
        )

    # (c) Action distribution across all 5 actions
    train_act = _action_counts(train_records)
    val_act = _action_counts(val_records)
    eval_act = _action_counts(eval_records)
    total_act = {a: train_act[a] + val_act[a] + eval_act[a] for a in ALL_ACTIONS}

    return {
        "passed": len(failures) == 0,
        "legacy_token_hits": legacy_hits,
        "provenance_hits": provenance_hits,
        "text_first_errors": text_first_errors,
        "leaks": {
            "train_eval_speaker_overlap": spk_leak_train_eval,
            "val_eval_speaker_overlap": spk_leak_val_eval,
            "train_eval_session_overlap": sid_leak_train_eval,
            "duplicate_session_ids": dup_sids,
        },
        "counts": {
            "train_sessions": len(train_records),
            "val_sessions": len(val_records),
            "eval_sessions": len(eval_records),
            "train_speakers": len(train_spks),
            "val_speakers": len(val_spks),
            "eval_speakers": len(eval_spks),
        },
        "action_distribution": {
            "train": train_act,
            "val": val_act,
            "eval": eval_act,
            "total": total_act,
        },
        "failures": failures,
    }


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def format_dataset(
    synth_paths: Sequence[Path],
    output_dir: Path,
    real_anchor_paths: Sequence[Path] = (),
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    val_ratio: float = 0.05,
    seed: int = 42,
    strict: bool = True,
) -> dict[str, Any]:
    """Load, merge, validate, and write train_v08.jsonl, val_v08.jsonl, eval_v08.jsonl."""
    sessions: list[DialogueSession] = []
    for p in synth_paths:
        sessions.extend(read_sessions_jsonl(p, validate=False))
    for p in real_anchor_paths:
        sessions.extend(read_sessions_jsonl(p, validate=False))

    train_s, val_s, eval_s = _partition_splits(sessions, val_ratio=val_ratio, seed=seed)

    train_recs = [convert_session_to_sft_record(s, system_prompt=system_prompt) for s in train_s]
    val_recs = [convert_session_to_sft_record(s, system_prompt=system_prompt) for s in val_s]
    eval_recs = [convert_session_to_sft_record(s, system_prompt=system_prompt) for s in eval_s]

    report = validate_formatted_splits(
        train_records=train_recs,
        val_records=val_recs,
        eval_records=eval_recs,
        raw_sessions=sessions,
    )

    if strict and not report["passed"]:
        raise ValueError(
            "Pre-write v0.8 dataset formatting validation FAILED:\n- "
            + "\n- ".join(report["failures"])
        )

    out_paths = {
        "train": output_dir / "train_v08.jsonl",
        "val": output_dir / "val_v08.jsonl",
        "eval": output_dir / "eval_v08.jsonl",
    }
    _write_jsonl(out_paths["train"], train_recs)
    _write_jsonl(out_paths["val"], val_recs)
    _write_jsonl(out_paths["eval"], eval_recs)

    report["output_files"] = {k: str(v) for k, v in out_paths.items()}
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Format audited v0.8 JSONL (+ optional CC0 real-voice anchor JSONL) into Gemma 4 12B SFT JSONL."
    )
    p.add_argument(
        "--synth-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="Audited v0.8 synthetic DialogueSession JSONL path(s).",
    )
    p.add_argument(
        "--real-anchor-jsonl",
        type=Path,
        nargs="*",
        default=[],
        help="Optional CC0 real-voice anchor DialogueSession JSONL path(s) to merge.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_V08_ROOT / "data",
        help="Output directory for train_v08.jsonl, val_v08.jsonl, eval_v08.jsonl.",
    )
    p.add_argument(
        "--system-prompt",
        type=str,
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt injected at the start of every session.",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Speaker-grouped fallback val ratio if no explicit val split is present.",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for fallback val split.")
    p.add_argument(
        "--no-strict",
        action="store_true",
        help="Write files even if validation checks fail (NOT recommended for production training).",
    )
    p.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to save JSON formatting & inspection report.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = format_dataset(
            synth_paths=args.synth_jsonl,
            output_dir=args.output_dir,
            real_anchor_paths=args.real_anchor_jsonl,
            system_prompt=args.system_prompt,
            val_ratio=args.val_ratio,
            seed=args.seed,
            strict=not args.no_strict,
        )
    except ValueError as exc:
        print(f"[format_v08_dataset] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[format_v08_dataset] STATUS=" + ("PASS" if report["passed"] else "FAIL"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
