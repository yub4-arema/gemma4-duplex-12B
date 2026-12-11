"""Tofu-LLM v0.8 Clean-Room Standalone LoRA Training Launcher (Protocol v3).

Strictly isolated from v0.7 (`tofu_llm.*` is NEVER imported).
Zero Shadow VAD: no RMS thresholds, no Silero VAD, no acoustic endpoint heuristics.

Supports:
- `v08/configs/uec_gpu01_v08.yaml` + `v08/scripts/format_v08_dataset.py` JSONL format
  (`train_v08.jsonl` / `val_v08.jsonl`)
- Text-first `<|audio|>` multimodal collator with 16kHz mono WAV loading
- Sparse partial-gradient training for `trainable_special_token_ids` (IDs 6..17) on
  input embeddings and untied `lm_head` (if present)
- Token-weighted Cross-Entropy loss with `decision_loss_weight` (2.0),
  per-action `action_class_weights`, and `tool_call_loss_weight` (3.0, ID 48 `<|call>`)
- Zero-extra-VRAM reference-model KL regularization (`kl_beta`) excluding IDs 6..17
- PyTorch FSDP1 BF16 LoRA for UEC `gpu01` (8-10 x RTX A4000 16GB)
- Startup hard-fail legacy safety guard (zero `VOICE_*` / `<unused0..2>` allowed)
- `--dry-run-config` CPU-only verification mode (YAML, JSONL, token map, loss weights)
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Sequence
import wave

import yaml

# Strictly isolated import path: v08/src ONLY (never tofu_llm.*)
_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from protocol import (  # noqa: E402
    ACT_BACKCHANNEL_ID,
    ACT_BACKCHANNEL_TOKEN,
    ACT_IDLE_ID,
    ACT_IDLE_TOKEN,
    ACT_LISTEN_ID,
    ACT_LISTEN_TOKEN,
    ACT_SPEAK_ID,
    ACT_SPEAK_TOKEN,
    ACT_YIELD_ID,
    ACT_YIELD_TOKEN,
    AUDIO_TOKEN,
    DEPRECATED_UNUSED_TOKENS,
    EVT_IDLE_ID,
    EVT_IDLE_TOKEN,
    EVT_LISTENING_ID,
    EVT_LISTENING_TOKEN,
    EVT_PLAYING_ID,
    EVT_PLAYING_TOKEN,
    RESERVED_V3_10_ID,
    RESERVED_V3_10_TOKEN,
    RESERVED_V3_11_ID,
    RESERVED_V3_11_TOKEN,
    TAG_END_ID,
    TAG_END_TOKEN,
    TAG_START_ID,
    TAG_START_TOKEN,
    THOUGHT_END_ID,
    THOUGHT_END_TOKEN,
    THOUGHT_START_TOKEN,
    TOOL_CALL_START_ID,
    TOOL_CALL_START_TOKEN,
    TRAINABLE_PROTOCOL_TOKEN_IDS,
    TURN_END_ID,
    TURN_END_TOKEN,
    TURN_START_TOKEN,
    contains_legacy_tokens,
    validate_text_first_audio_format,
)

# =============================================================================
# Protocol v3 Token Tables & Semantic Anchors (IDs 6..17 ONLY; 0..2 forbidden)
# =============================================================================
PROTOCOL_V3_ID_TO_TOKEN: dict[int, str] = {
    EVT_IDLE_ID: EVT_IDLE_TOKEN,              # 6  : <unused6>
    EVT_LISTENING_ID: EVT_LISTENING_TOKEN,    # 7  : <unused7>
    EVT_PLAYING_ID: EVT_PLAYING_TOKEN,        # 8  : <unused8>
    ACT_IDLE_ID: ACT_IDLE_TOKEN,              # 9  : <unused9>
    RESERVED_V3_10_ID: RESERVED_V3_10_TOKEN,  # 10 : <unused10>
    RESERVED_V3_11_ID: RESERVED_V3_11_TOKEN,  # 11 : <unused11>
    ACT_SPEAK_ID: ACT_SPEAK_TOKEN,            # 12 : <unused12>
    ACT_BACKCHANNEL_ID: ACT_BACKCHANNEL_TOKEN,# 13 : <unused13>
    ACT_LISTEN_ID: ACT_LISTEN_TOKEN,          # 14 : <unused14>
    ACT_YIELD_ID: ACT_YIELD_TOKEN,            # 15 : <unused15>
    TAG_START_ID: TAG_START_TOKEN,            # 16 : <unused16>
    TAG_END_ID: TAG_END_TOKEN,                # 17 : <unused17>
}

PROTOCOL_V3_SEMANTIC_ANCHORS: dict[int, str] = {
    EVT_IDLE_ID: "無音待機",
    EVT_LISTENING_ID: "聴取中",
    EVT_PLAYING_ID: "再生中",
    ACT_IDLE_ID: "無音無視",
    RESERVED_V3_10_ID: "予約スロット10",
    RESERVED_V3_11_ID: "予約スロット11",
    ACT_SPEAK_ID: "発言",
    ACT_BACKCHANNEL_ID: "相づち",
    ACT_LISTEN_ID: "聴き続ける",
    ACT_YIELD_ID: "譲って止まる",
    TAG_START_ID: "タグ開始",
    TAG_END_ID: "タグ終了",
}

DECISION_ACTION_TOKEN_IDS: frozenset[int] = frozenset(
    {ACT_IDLE_ID, ACT_SPEAK_ID, ACT_BACKCHANNEL_ID, ACT_LISTEN_ID, ACT_YIELD_ID}
)

ACTION_KEY_ALIASES: dict[str, str] = {
    "ACT_IDLE": "idle",
    "idle": "idle",
    "ACT_SPEAK": "speak",
    "speak": "speak",
    "ACT_LISTEN": "listen",
    "listen": "listen",
    "ACT_CONTINUE": "continue",
    "continue": "continue",
    "ACT_YIELD": "yield",
    "yield": "yield",
    "ACT_BACKCHANNEL": "backchannel",
    "backchannel": "backchannel",
}

ACTION_NAME_TO_TOKEN_ID: dict[str, int] = {
    "idle": ACT_IDLE_ID,
    "speak": ACT_SPEAK_ID,
    "listen": ACT_LISTEN_ID,
    "continue": ACT_LISTEN_ID,  # EVT_PLAYING + ACT_CONTINUE maps to <unused14>
    "yield": ACT_YIELD_ID,
    "backchannel": ACT_BACKCHANNEL_ID,
}

MODEL_THOUGHT_PREFIX: str = f"{TURN_START_TOKEN}model\n{THOUGHT_START_TOKEN}thought\n"
FORBIDDEN_DEPRECATED_IDS: frozenset[int] = frozenset({0, 1, 2})


# =============================================================================
# Startup Safety Guards: Legacy Token Zero-Check & Config Integrity Validation
# =============================================================================
def resolve_trainable_special_token_ids(cfg: dict[str, Any]) -> list[int]:
    """Resolve and strictly validate `trainable_special_token_ids` (IDs 6..17)."""
    ids_cfg = cfg.get("trainable_special_token_ids")
    range_cfg = cfg.get("trainable_special_token_range")

    if ids_cfg is not None:
        ids = [int(x) for x in ids_cfg]
    elif range_cfg is not None:
        start_id = int(range_cfg["start_id"])
        end_id = int(range_cfg["end_id_inclusive"])
        ids = list(range(start_id, end_id + 1))
    else:
        ids = list(TRAINABLE_PROTOCOL_TOKEN_IDS)

    if range_cfg is not None:
        expected_range = list(
            range(int(range_cfg["start_id"]), int(range_cfg["end_id_inclusive"]) + 1)
        )
        if ids != expected_range:
            raise RuntimeError(
                f"Config mismatch: trainable_special_token_ids={ids} != "
                f"trainable_special_token_range={expected_range}"
            )

    forbidden_hits = sorted(set(ids) & FORBIDDEN_DEPRECATED_IDS)
    if forbidden_hits:
        raise RuntimeError(
            f"Legacy deprecated token IDs {forbidden_hits} (<unused0..2>) are forbidden in v0.8!"
        )

    expected_v3 = list(TRAINABLE_PROTOCOL_TOKEN_IDS)
    if ids != expected_v3:
        raise RuntimeError(
            f"Protocol v3 requires trainable_special_token_ids={expected_v3}, got {ids}"
        )
    return ids


def resolve_action_class_weights(cfg: dict[str, Any]) -> dict[str, float]:
    """Normalize `action_class_weights` keys to canonical lowercase names."""
    raw = cfg.get("action_class_weights") or {}
    normalized: dict[str, float] = {
        "idle": 1.0,
        "speak": 1.0,
        "listen": 1.0,
        "continue": 1.0,
        "yield": 1.0,
        "backchannel": 1.0,
    }
    for key, val in raw.items():
        k_str = str(key)
        if k_str in ACTION_KEY_ALIASES:
            w = float(val)
            if w <= 0.0:
                raise RuntimeError(f"action_class_weights[{key!r}] must be > 0, got {w}")
            normalized[ACTION_KEY_ALIASES[k_str]] = w
        else:
            raise RuntimeError(f"Unknown action_class_weights key: {key!r}")
    return normalized


def validate_v08_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate YAML configuration for Protocol v3 compliance and zero legacy references."""
    if not isinstance(cfg, dict):
        raise RuntimeError("Training config must be a YAML mapping.")

    # 1. Check entire config payload for forbidden legacy VOICE_* / <unused0..2>
    cfg_blob = json.dumps(cfg, ensure_ascii=False)
    legacy_in_cfg = contains_legacy_tokens(cfg_blob)
    if legacy_in_cfg:
        raise RuntimeError(
            f"Legacy token(s) {sorted(set(legacy_in_cfg))} detected in training YAML config!"
        )

    # 2. Check protocol version
    proto_ver = str(cfg.get("protocol_version", ""))
    if proto_ver != "v3":
        raise RuntimeError(
            f"Expected protocol_version='v3' for Tofu-LLM v0.8, got {proto_ver!r}"
        )

    # 3. Validate trainable_special_token_ids (6..17)
    trainable_ids = resolve_trainable_special_token_ids(cfg)

    # 4. Validate loss weights and tool_call_token_id (48)
    decision_loss_weight = float(cfg.get("decision_loss_weight", 2.0))
    tool_call_token_id = int(cfg.get("tool_call_token_id", TOOL_CALL_START_ID))
    tool_call_loss_weight = float(cfg.get("tool_call_loss_weight", 3.0))
    kl_beta = float(cfg.get("kl_beta", 0.02))
    action_weights = resolve_action_class_weights(cfg)

    if tool_call_token_id != TOOL_CALL_START_ID:
        raise RuntimeError(
            f"Protocol v3 tool_call_token_id must be {TOOL_CALL_START_ID} ({TOOL_CALL_START_TOKEN}), "
            f"got {tool_call_token_id}"
        )
    if decision_loss_weight <= 0.0 or tool_call_loss_weight <= 0.0:
        raise RuntimeError("decision_loss_weight and tool_call_loss_weight must be > 0.")
    if kl_beta < 0.0:
        raise RuntimeError(f"kl_beta must be >= 0.0, got {kl_beta}")

    # 5. Validate exclude_modules regex if provided
    excl = cfg.get("exclude_modules")
    if isinstance(excl, str) and excl:
        try:
            re.compile(excl)
        except re.error as exc:
            raise RuntimeError(f"Invalid regex in exclude_modules: {exc}") from exc

    # 6. Validate FSDP1 configuration consistency
    fsdp_cfg = cfg.get("fsdp_config") or {}
    if cfg.get("fsdp") and fsdp_cfg.get("fsdp_version") not in (None, 1):
        raise RuntimeError(
            f"Only FSDP1 (fsdp_version: 1) is supported on UEC gpu01, got {fsdp_cfg.get('fsdp_version')}"
        )

    return {
        "protocol_version": proto_ver,
        "base_model": str(cfg.get("base_model", "")),
        "trainable_special_token_ids": trainable_ids,
        "trainable_special_tokens": [PROTOCOL_V3_ID_TO_TOKEN[i] for i in trainable_ids],
        "deprecated_tokens_excluded": list(DEPRECATED_UNUSED_TOKENS),
        "decision_loss_weight": decision_loss_weight,
        "tool_call_token_id": tool_call_token_id,
        "tool_call_loss_weight": tool_call_loss_weight,
        "kl_beta": kl_beta,
        "action_class_weights": action_weights,
        "effective_decision_weights": {
            act: round(decision_loss_weight * w, 4) for act, w in action_weights.items()
        },
        "fsdp": cfg.get("fsdp"),
        "fsdp_version": fsdp_cfg.get("fsdp_version"),
        "freeze_layer_boundary": cfg.get("freeze_layer_boundary"),
        "exclude_modules": excl,
        "lora_r": int(cfg.get("lora_r", 16)),
        "lora_alpha": int(cfg.get("lora_alpha", 16)),
        "learning_rate": float(cfg.get("learning_rate", 5.0e-5)),
        "token_lr": float(cfg["token_lr"]) if cfg.get("token_lr") is not None else None,
        "max_length": int(cfg.get("max_length", 4096)),
    }


def resolve_audio_path(raw_path: str, audio_root: Path) -> Path:
    """Resolve a WAV path relative to `audio_root` (or workspace/absolute) cleanly."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    cand_root = audio_root / p
    if cand_root.exists():
        return cand_root
    cand_parent = audio_root.parent / p
    if cand_parent.exists():
        return cand_parent
    if p.exists():
        return p
    return cand_root


def load_and_guard_v08_jsonl(
    path: Path,
    audio_root: Path,
    check_wavs: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load `format_v08_dataset.py` JSONL and hard-fail on any legacy token or format violation."""
    if not path.is_file():
        raise FileNotFoundError(f"v0.8 JSONL dataset file not found: {path}")

    records: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    total_turns = 0
    total_audio_refs = 0
    missing_wavs: list[str] = []

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            # Hard-fail legacy VOICE_* / <unused0..2> guard on raw JSONL line
            legacy_hits = contains_legacy_tokens(stripped)
            if legacy_hits:
                raise RuntimeError(
                    f"[LEGACY_GUARD] Forbidden legacy token(s) {sorted(set(legacy_hits))} "
                    f"found in {path}:{line_no}. Training aborted immediately."
                )

            rec = json.loads(stripped)
            if str(rec.get("protocol_version", "v3")) != "v3":
                raise RuntimeError(
                    f"[PROTOCOL_GUARD] Expected protocol_version='v3' in {path}:{line_no}, "
                    f"got {rec.get('protocol_version')!r}"
                )

            messages = rec.get("messages")
            if not isinstance(messages, list) or not messages:
                raise RuntimeError(f"Invalid or empty `messages` in {path}:{line_no}")

            for msg in messages:
                role = msg.get("role")
                if role == "user":
                    user_text = str(msg.get("text", ""))
                    tf_errs = validate_text_first_audio_format(user_text)
                    if tf_errs:
                        raise RuntimeError(
                            f"[TEXT_FIRST_GUARD] Format violation in {path}:{line_no} "
                            f"(session={rec.get('session_id')}): {tf_errs[0]}"
                        )
                    for blk in msg.get("content", []):
                        if isinstance(blk, dict) and blk.get("type") == "audio" and blk.get("path"):
                            total_audio_refs += 1
                            if check_wavs:
                                resolved = resolve_audio_path(str(blk["path"]), audio_root)
                                if not resolved.is_file():
                                    missing_wavs.append(str(resolved))
                elif role == "assistant":
                    total_turns += 1
                    act = str(msg.get("action", ""))
                    if act:
                        action_counts[act] += 1

            records.append(rec)

    stats = {
        "path": str(path),
        "sessions": len(records),
        "assistant_turns": total_turns,
        "audio_refs": total_audio_refs,
        "missing_wavs_count": len(missing_wavs),
        "missing_wavs_sample": missing_wavs[:5],
        "action_counts": dict(sorted(action_counts.items())),
        "legacy_token_hits": 0,
    }
    return records, stats


# =============================================================================
# Audio Decoding (16kHz Mono Float32, Zero Shadow VAD) & Multimodal Rendering
# =============================================================================
def load_wav_16k_mono_float32(path: Path) -> Any:
    """Decode WAV to 16kHz mono float32 numpy array (pure decoding, Zero Shadow VAD)."""
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw != 2:
        import soundfile as sf

        data, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=-1)
        sr = int(file_sr)
        arr = np.asarray(data, dtype=np.float32)
    else:
        pcm = array("h")
        pcm.frombytes(raw)
        arr = np.asarray(pcm, dtype=np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)

    if sr != 16000 and arr.size > 0:
        out_len = max(1, int(round(arr.size * 16000 / sr)))
        x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    return arr


def _extract_user_audio_path(msg: dict[str, Any]) -> str | None:
    for blk in msg.get("content", []):
        if isinstance(blk, dict) and blk.get("type") == "audio":
            p = blk.get("path")
            if p:
                return str(p)
    return None


def _extract_user_text_before_audio(msg: dict[str, Any]) -> str:
    full_text = str(msg.get("text", ""))
    if AUDIO_TOKEN in full_text:
        return full_text.split(AUDIO_TOKEN, 1)[0].rstrip()
    for blk in msg.get("content", []):
        if isinstance(blk, dict) and blk.get("type") == "text":
            return str(blk.get("text", "")).rstrip()
    return full_text.rstrip()


def render_v08_record_text_first(
    record: dict[str, Any],
    audio_turn_mask: Sequence[bool],
    audio_root: Path,
    bos_token: str = "<bos>",
) -> tuple[str, list[Path], list[str]]:
    """Render a `format_v08_dataset.py` record into Gemma 4 text-first `<|audio|>` format.

    Returns:
        (rendered_text, ordered_wav_paths, assistant_turn_actions)
    """
    parts: list[str] = [bos_token] if bos_token else []
    wav_paths: list[Path] = []
    turn_actions: list[str] = []
    user_turn_idx = 0

    for msg in record.get("messages", []):
        role = msg.get("role")
        if role == "system":
            sys_text = str(msg.get("text", "")).strip()
            parts.append(f"{TURN_START_TOKEN}system\n{sys_text}{TURN_END_TOKEN}\n")
        elif role == "user":
            include_wav = (
                user_turn_idx < len(audio_turn_mask) and bool(audio_turn_mask[user_turn_idx])
            )
            text_before = _extract_user_text_before_audio(msg)
            raw_audio = _extract_user_audio_path(msg)
            if include_wav and raw_audio:
                resolved = resolve_audio_path(raw_audio, audio_root)
                wav_paths.append(resolved)
                parts.append(
                    f"{TURN_START_TOKEN}user\n{text_before}\n{AUDIO_TOKEN}{TURN_END_TOKEN}\n"
                )
            else:
                parts.append(f"{TURN_START_TOKEN}user\n{text_before}{TURN_END_TOKEN}\n")
            user_turn_idx += 1
        elif role == "assistant":
            asst_text = str(msg.get("text", ""))
            parts.append(f"{TURN_START_TOKEN}model\n{asst_text}{TURN_END_TOKEN}\n")
            act = str(msg.get("action", "")).strip()
            turn_actions.append(ACTION_KEY_ALIASES.get(act, ""))

    return "".join(parts), wav_paths, turn_actions


def build_v08_labels_and_weights(
    input_ids: list[int],
    turn_start_prefix_ids: list[int],
    channel_end_id: int,
    turn_end_id: int,
    turn_actions: Sequence[str],
    decision_loss_weight: float,
    action_class_weights: dict[str, float],
    tool_call_token_id: int,
    tool_call_loss_weight: float,
) -> tuple[list[int], list[int], list[float]]:
    """Build assistant-only `labels`, `decision_mask`, and per-token `token_weights`.

    - Loss is computed ONLY on assistant tokens after `<|turn>model\\n<|channel>thought\\n`
      up to and including `<turn|>`.
    - The single action decision token immediately following `<channel|>` (ID 101) receives
      `decision_loss_weight * action_class_weights[turn_action]`.
    - Any `<|call>` token (ID 48) inside an assistant turn receives `tool_call_loss_weight`.
    """
    n = len(input_ids)
    labels = [-100] * n
    decision_mask = [0] * n
    token_weights = [1.0] * n
    plen = len(turn_start_prefix_ids)
    if plen == 0:
        raise ValueError("turn_start_prefix_ids must not be empty")

    turn_idx = 0
    i = 0
    while i <= n - plen:
        if input_ids[i : i + plen] == turn_start_prefix_ids:
            j = i + plen
            found_channel_end = False
            act_name = turn_actions[turn_idx] if turn_idx < len(turn_actions) else ""
            turn_idx += 1

            while j < n:
                tok = input_ids[j]
                labels[j] = tok
                if tok == tool_call_token_id:
                    token_weights[j] = max(token_weights[j], tool_call_loss_weight)

                if not found_channel_end and tok == channel_end_id:
                    found_channel_end = True
                    if j + 1 < n and input_ids[j + 1] in DECISION_ACTION_TOKEN_IDS:
                        decision_mask[j + 1] = 1
                        cls_w = action_class_weights.get(act_name, 1.0)
                        token_weights[j + 1] = decision_loss_weight * cls_w

                if tok == turn_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1

    return labels, decision_mask, token_weights


def tokenize_v08_record(
    processor: Any,
    record: dict[str, Any],
    max_length: int,
    use_audio: bool,
    audio_root: Path,
    decision_loss_weight: float,
    action_class_weights: dict[str, float],
    tool_call_token_id: int,
    tool_call_loss_weight: float,
) -> dict[str, Any]:
    """Tokenize a v0.8 SFT record with text-first `<|audio|>` alignment and loss weights."""
    tokenizer = getattr(processor, "tokenizer", processor)
    bos_token = getattr(tokenizer, "bos_token", None) or "<bos>"

    user_msgs = [m for m in record.get("messages", []) if m.get("role") == "user"]
    audio_mask: list[bool] = []
    for msg in user_msgs:
        raw_p = _extract_user_audio_path(msg)
        if use_audio and raw_p:
            resolved = resolve_audio_path(raw_p, audio_root)
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"Missing WAV referenced by session {record.get('session_id')}: {resolved}"
                )
            audio_mask.append(True)
        else:
            audio_mask.append(False)

    def _encode_once(cur_mask: list[bool]) -> tuple[list[int], list[int] | None, dict[str, Any], list[str]]:
        rendered, wav_paths, turn_actions = render_v08_record_text_first(
            record=record,
            audio_turn_mask=cur_mask,
            audio_root=audio_root,
            bos_token=bos_token,
        )
        cur_extra: dict[str, Any] = {}
        cur_mm: list[int] | None = None
        if wav_paths:
            audio_arrays = [load_wav_16k_mono_float32(p) for p in wav_paths]
            sig_params = inspect.signature(processor.__call__).parameters
            proc_kwargs: dict[str, Any] = {"text": rendered, "return_tensors": None}
            if "audio" in sig_params:
                proc_kwargs["audio"] = audio_arrays
            elif "audios" in sig_params:
                proc_kwargs["audios"] = audio_arrays
            if "sampling_rate" in sig_params:
                proc_kwargs["sampling_rate"] = 16000
            encoded = processor(**proc_kwargs)
            raw_ids = encoded["input_ids"]
            ids = list(raw_ids[0] if raw_ids and isinstance(raw_ids[0], list) else raw_ids)
            if encoded.get("mm_token_type_ids") is not None:
                raw_mm = encoded["mm_token_type_ids"]
                cur_mm = list(raw_mm[0] if raw_mm and isinstance(raw_mm[0], list) else raw_mm)
            for key, val in encoded.items():
                if key in {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}:
                    continue
                if val is not None:
                    cur_extra[key] = val
        else:
            ids = list(tokenizer.encode(rendered, add_special_tokens=False))
        return ids, cur_mm, cur_extra, turn_actions

    input_ids, mm_token_type_ids, extra_tensors, turn_actions = _encode_once(audio_mask)
    # Compact earliest audio turns first if sequence exceeds max_length so audio features stay aligned.
    while len(input_ids) > max_length and any(audio_mask):
        first_audio_idx = audio_mask.index(True)
        audio_mask[first_audio_idx] = False
        input_ids, mm_token_type_ids, extra_tensors, turn_actions = _encode_once(audio_mask)

    prefix_ids = list(tokenizer.encode(MODEL_THOUGHT_PREFIX, add_special_tokens=False))
    channel_end_id = int(tokenizer.convert_tokens_to_ids(THOUGHT_END_TOKEN))
    turn_end_id = int(tokenizer.convert_tokens_to_ids(TURN_END_TOKEN))
    if channel_end_id < 0:
        channel_end_id = THOUGHT_END_ID
    if turn_end_id < 0:
        turn_end_id = TURN_END_ID

    labels, decision_mask, token_weights = build_v08_labels_and_weights(
        input_ids=input_ids,
        turn_start_prefix_ids=prefix_ids,
        channel_end_id=channel_end_id,
        turn_end_id=turn_end_id,
        turn_actions=turn_actions,
        decision_loss_weight=decision_loss_weight,
        action_class_weights=action_class_weights,
        tool_call_token_id=tool_call_token_id,
        tool_call_loss_weight=tool_call_loss_weight,
    )

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
        decision_mask = decision_mask[:max_length]
        token_weights = token_weights[:max_length]
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids[:max_length]

    sample: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "decision_mask": decision_mask,
        "token_weights": token_weights,
    }
    if mm_token_type_ids is not None:
        sample["mm_token_type_ids"] = mm_token_type_ids
    sample.update(extra_tensors)
    return sample


# =============================================================================
# Protocol v3 Token Registration, Semantic Anchor Init & Partial Gradient Masks
# =============================================================================
def register_v08_protocol_tokens(tokenizer: Any, trainable_ids: Sequence[int]) -> list[str]:
    """Register Protocol v3 `<unused6>..<unused17>` as non-splitting AddedTokens without vocab resize."""
    proto_tokens = [PROTOCOL_V3_ID_TO_TOKEN[i] for i in trainable_ids]
    if hasattr(tokenizer, "add_tokens"):
        try:
            from tokenizers import AddedToken

            tokens_to_add = [
                AddedToken(tok, special=False, normalized=False) for tok in proto_tokens
            ]
        except ImportError:
            tokens_to_add = list(proto_tokens)
        tokenizer.add_tokens(tokens_to_add)

    actual_ids = [int(i) for i in tokenizer.convert_tokens_to_ids(proto_tokens)]
    expected_ids = [int(i) for i in trainable_ids]
    if actual_ids != expected_ids:
        raise RuntimeError(
            f"Protocol v3 token ID mismatch! Expected {expected_ids} for {proto_tokens}, "
            f"got {actual_ids}. Verify base tokenizer vocab mapping before training."
        )

    encoded_ids = [int(i) for i in tokenizer.encode("".join(proto_tokens), add_special_tokens=False)]
    if encoded_ids != expected_ids:
        raise RuntimeError(
            f"Protocol v3 tokens did not encode atomically! Expected {expected_ids}, got {encoded_ids}"
        )
    return proto_tokens


def init_v08_protocol_token_embeddings(
    model: Any,
    tokenizer: Any,
    trainable_ids: Sequence[int],
    mode: str = "semantic_anchor",
) -> None:
    """Initialize IDs 6..17 input embeddings (and untied lm_head rows if distinct) before PEFT wrap."""
    if mode == "none":
        return
    import torch

    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        out_head = model.get_output_embeddings()
        out_weight = getattr(out_head, "weight", None) if out_head is not None else None
        untied_head = out_weight is not None and (out_weight.data_ptr() != emb.data_ptr())

        if mode == "mean":
            mean_vec = emb[256:].float().mean(dim=0).to(emb.dtype)
            for tid in trainable_ids:
                emb[tid].copy_(mean_vec)
                if untied_head:
                    out_weight[tid].copy_(mean_vec.to(out_weight.dtype))
            return

        if mode != "semantic_anchor":
            raise ValueError(f"Unsupported init_protocol_tokens mode: {mode!r}")

        target_norm = emb[256:].float().norm(dim=-1).median()
        fallback_vec = emb[256:].float().mean(dim=0)
        for tid in trainable_ids:
            anchor = PROTOCOL_V3_SEMANTIC_ANCHORS[int(tid)]
            ids = [int(i) for i in tokenizer.encode(anchor, add_special_tokens=False)]
            vec = emb[ids].float().mean(dim=0) if ids else fallback_vec
            vec = vec / vec.norm().clamp_min(1e-6) * target_norm
            emb[tid].copy_(vec.to(emb.dtype))
            if untied_head:
                out_weight[tid].copy_(vec.to(out_weight.dtype))


def attach_partial_token_grad_masks(
    model: Any,
    trainable_ids: Sequence[int],
    train_untied_lm_head: bool = True,
) -> dict[str, Any]:
    """Ensure ONLY `trainable_ids` (6..17) receive non-zero gradients on embed_tokens / lm_head.

    - When PEFT wraps `embed_tokens` via `trainable_token_indices`, PEFT already allocates a
      sparse trainable parameter for IDs 6..17.
    - If `embed_tokens.weight` itself has `requires_grad=True` (fallback), attach a row mask hook.
    - If `lm_head` is untied from `embed_tokens` and `train_untied_lm_head=True`, enable
      `lm_head.weight.requires_grad_(True)` and attach a strict row gradient mask for IDs 6..17.
    """
    import torch

    id_list = [int(i) for i in trainable_ids]
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    in_w = getattr(in_emb, "weight", None) if in_emb is not None else None
    out_w = getattr(out_emb, "weight", None) if out_emb is not None else None
    is_tied = (in_w is not None) and (out_w is not None) and (in_w.data_ptr() == out_w.data_ptr())

    info: dict[str, Any] = {
        "trainable_ids": id_list,
        "lm_head_tied": is_tied,
        "embed_grad_mask_attached": False,
        "lm_head_grad_mask_attached": False,
    }

    def _make_row_mask_hook(vocab_size: int) -> Any:
        def _hook(grad: torch.Tensor) -> torch.Tensor:
            if grad is None:
                return grad
            mask = torch.zeros(vocab_size, 1, dtype=grad.dtype, device=grad.device)
            mask[id_list, 0] = 1.0
            return grad * mask

        return _hook

    if in_w is not None and in_w.requires_grad:
        in_w.register_hook(_make_row_mask_hook(in_w.shape[0]))
        info["embed_grad_mask_attached"] = True

    if (not is_tied) and train_untied_lm_head and out_w is not None:
        out_w.requires_grad_(True)
        out_w.register_hook(_make_row_mask_hook(out_w.shape[0]))
        info["lm_head_grad_mask_attached"] = True

    return info


def resolve_gemma4_model_class() -> Any:
    """Resolve the HF Transformers model class supporting `google/gemma-4-12B-it`."""
    import transformers

    for cls_name in (
        "AutoModelForMultimodalLM",
        "Gemma4UnifiedForConditionalGeneration",
        "AutoModelForImageTextToText",
        "Gemma4ForConditionalGeneration",
        "AutoModelForCausalLM",
    ):
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            return cls
    raise ImportError("Could not find a Gemma 4 compatible model class in transformers.")


def _concat_padded_batch_tensors(
    tensor_list: list[Any],
    pad_value: float | int | bool,
    dtype: Any,
) -> Any:
    import torch

    tensors = [torch.as_tensor(t, dtype=dtype) for t in tensor_list]
    if len(tensors) == 1:
        return tensors[0]
    ndim = tensors[0].dim()
    max_shape = [max(t.size(d) for t in tensors) for d in range(1, ndim)]
    padded = []
    for t in tensors:
        pad_arg: list[int] = []
        for d in range(ndim - 1, 0, -1):
            pad_arg.extend([0, max_shape[d - 1] - t.size(d)])
        padded.append(torch.nn.functional.pad(t, pad_arg, value=pad_value))
    return torch.cat(padded, dim=0)


def _infer_dtype_and_pad(sample_val: Any, float_dtype: Any) -> tuple[Any, float | int | bool]:
    import torch

    probe = torch.as_tensor(sample_val)
    if probe.dtype == torch.bool:
        return torch.bool, False
    if not probe.is_floating_point():
        return probe.dtype, 0
    return float_dtype, 0.0


# =============================================================================
# Dry-Run Config Verification Mode (CPU-Only, No GPU / Model Load Required)
# =============================================================================
def run_dry_run_config(
    cfg: dict[str, Any],
    check_wavs: bool = True,
    allow_missing_data: bool = False,
) -> dict[str, Any]:
    """Validate YAML config, Protocol v3 token mapping, loss weights, and JSONL datasets on CPU."""
    summary = validate_v08_config(cfg)
    audio_root = Path(cfg.get("audio_root", "v08"))

    datasets_report: dict[str, Any] = {}
    for split_key in ("train_file", "val_file"):
        raw_p = cfg.get(split_key)
        if not raw_p:
            continue
        p = Path(raw_p)
        if not p.is_file():
            if allow_missing_data:
                datasets_report[split_key] = {"path": str(p), "status": "missing_allowed"}
                continue
            raise FileNotFoundError(
                f"{split_key} not found: {p} (pass --allow-missing-data to validate YAML only)"
            )
        _, stats = load_and_guard_v08_jsonl(p, audio_root=audio_root, check_wavs=check_wavs)
        if check_wavs and stats["missing_wavs_count"] > 0:
            raise FileNotFoundError(
                f"{split_key} has {stats['missing_wavs_count']} missing WAVs "
                f"(sample: {stats['missing_wavs_sample']})"
            )
        datasets_report[split_key] = stats

    report = {
        "mode": "dry_run_config",
        "status": "PASS",
        "isolation": {
            "tofu_llm_imported": False,
            "zero_shadow_vad": True,
            "legacy_guard": "PASS (0 VOICE_* / <unused0..2>)",
        },
        "config_summary": summary,
        "datasets": datasets_report,
    }
    return report


# =============================================================================
# Full Training Pipeline (Gemma 4 12B BF16 LoRA + FSDP1 + KL Anchor)
# =============================================================================
def run_training(cfg: dict[str, Any]) -> None:
    # Step 0: Mandatory startup config & legacy safety checks before importing/allocating GPU
    cfg_summary = validate_v08_config(cfg)
    trainable_ids: list[int] = cfg_summary["trainable_special_token_ids"]
    decision_loss_weight: float = cfg_summary["decision_loss_weight"]
    tool_call_token_id: int = cfg_summary["tool_call_token_id"]
    tool_call_loss_weight: float = cfg_summary["tool_call_loss_weight"]
    kl_beta: float = cfg_summary["kl_beta"]
    action_class_weights: dict[str, float] = cfg_summary["action_class_weights"]

    use_audio = bool(cfg.get("use_audio", True))
    audio_root = Path(cfg.get("audio_root", "v08"))
    max_length = int(cfg.get("max_length", 4096))

    # Startup legacy VOICE_* / <unused0..2> & text-first <|audio|> guard on train/val JSONL
    train_records, train_stats = load_and_guard_v08_jsonl(
        Path(cfg["train_file"]), audio_root=audio_root, check_wavs=use_audio
    )
    if use_audio and train_stats["missing_wavs_count"] > 0:
        raise FileNotFoundError(
            f"train_file has {train_stats['missing_wavs_count']} missing WAVs "
            f"(first: {train_stats['missing_wavs_sample']})"
        )

    val_records: list[dict[str, Any]] = []
    val_path_str = cfg.get("val_file")
    if val_path_str and Path(val_path_str).is_file():
        val_records, val_stats = load_and_guard_v08_jsonl(
            Path(val_path_str), audio_root=audio_root, check_wavs=use_audio
        )
        if use_audio and val_stats["missing_wavs_count"] > 0:
            raise FileNotFoundError(
                f"val_file has {val_stats['missing_wavs_count']} missing WAVs "
                f"(first: {val_stats['missing_wavs_sample']})"
            )

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments

    ModelClass = resolve_gemma4_model_class()
    model_id = str(cfg["base_model"])
    use_gc = bool(cfg.get("gradient_checkpointing", True))
    use_qlora = bool(cfg.get("use_qlora", False))
    use_bf16 = bool(cfg.get("bf16", True))
    audio_float_dtype = torch.bfloat16 if cfg.get("audio_feature_dtype") == "bf16" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    register_v08_protocol_tokens(tokenizer, trainable_ids=trainable_ids)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16 if use_bf16 else torch.float32,
        "attn_implementation": cfg.get("attn_implementation", "sdpa"),
    }
    if use_qlora:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", "0"))}

    model = ModelClass.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = False

    init_mode = str(cfg.get("init_protocol_tokens", "semantic_anchor"))
    init_v08_protocol_token_embeddings(
        model=model,
        tokenizer=tokenizer,
        trainable_ids=trainable_ids,
        mode=init_mode,
    )

    token_lr_cfg = cfg.get("token_lr")
    token_lr = float(token_lr_cfg) if token_lr_cfg is not None else None

    fsdp_enabled = bool(cfg.get("fsdp"))
    fsdp_cfg = cfg.get("fsdp_config") or {}
    fsdp_native_ac = fsdp_enabled and bool(fsdp_cfg.get("activation_checkpointing", False))
    hf_gc_enabled = bool(use_gc and not fsdp_native_ac)
    if hf_gc_enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if use_qlora or hf_gc_enabled or fsdp_enabled:
        model.enable_input_require_grads()

    lora_kwargs: dict[str, Any] = {
        "r": int(cfg.get("lora_r", 16)),
        "lora_alpha": int(cfg.get("lora_alpha", 16)),
        "lora_dropout": float(cfg.get("lora_dropout", 0.05)),
        "target_modules": cfg.get("target_modules", "all-linear"),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": {"embed_tokens": trainable_ids},
    }
    excl = cfg.get("exclude_modules")
    if excl:
        lora_kwargs["exclude_modules"] = excl if isinstance(excl, str) else list(excl)
    lora_cfg = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, lora_cfg)

    grad_mask_info = attach_partial_token_grad_masks(
        model=model,
        trainable_ids=trainable_ids,
        train_untied_lm_head=bool(cfg.get("train_untied_lm_head", True)),
    )

    if fsdp_enabled and not use_qlora:
        # FSDP1 FlatParamHandle requires uniform parameter dtype across wrapped modules.
        model = model.to(torch.bfloat16)

    is_rank0 = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0
    if is_rank0:
        model.print_trainable_parameters()
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        trainable_layers = sorted(
            {int(m.group(1)) for n in trainable_names for m in [re.search(r"\.layers\.(\d+)\.", n)] if m}
        )
        trainable_audio = [n for n in trainable_names if "embed_audio" in n or "audio_tower" in n]
        print(f"[v0.8] Trainable layer indices ({len(trainable_layers)}): {trainable_layers}")
        print(f"[v0.8] Trainable audio params ({len(trainable_audio)}): {trainable_audio}")
        print(f"[v0.8] Partial token grad mask info: {grad_mask_info}")

    class V08ListDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self._rows[idx]

    train_rows = [
        tokenize_v08_record(
            processor=processor,
            record=rec,
            max_length=max_length,
            use_audio=use_audio,
            audio_root=audio_root,
            decision_loss_weight=decision_loss_weight,
            action_class_weights=action_class_weights,
            tool_call_token_id=tool_call_token_id,
            tool_call_loss_weight=tool_call_loss_weight,
        )
        for rec in train_records
    ]
    eval_rows = [
        tokenize_v08_record(
            processor=processor,
            record=rec,
            max_length=max_length,
            use_audio=use_audio,
            audio_root=audio_root,
            decision_loss_weight=decision_loss_weight,
            action_class_weights=action_class_weights,
            tool_call_token_id=tool_call_token_id,
            tool_call_loss_weight=tool_call_loss_weight,
        )
        for rec in val_records
    ]
    train_ds = V08ListDataset(train_rows)
    eval_ds = V08ListDataset(eval_rows) if eval_rows else None

    @dataclass
    class V08DuplexCollator:
        pad_id: int
        float_dtype: Any

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            max_len = max(len(f["input_ids"]) for f in features)
            has_mm_types = any(f.get("mm_token_type_ids") is not None for f in features)
            batch_ids, batch_attn, batch_labels, batch_dec, batch_w, batch_mm = [], [], [], [], [], []
            for f in features:
                cur_len = len(f["input_ids"])
                pad_n = max_len - cur_len
                batch_ids.append(list(f["input_ids"]) + [self.pad_id] * pad_n)
                batch_attn.append(list(f["attention_mask"]) + [0] * pad_n)
                batch_labels.append(list(f["labels"]) + [-100] * pad_n)
                batch_dec.append(list(f["decision_mask"]) + [0] * pad_n)
                batch_w.append(list(f["token_weights"]) + [1.0] * pad_n)
                if has_mm_types:
                    mm_ids = list(f.get("mm_token_type_ids") or ([0] * cur_len))
                    batch_mm.append(mm_ids + [0] * (max_len - len(mm_ids)))

            batch: dict[str, torch.Tensor] = {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_attn, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
                "decision_mask": torch.tensor(batch_dec, dtype=torch.float32),
                "token_weights": torch.tensor(batch_w, dtype=torch.float32),
            }
            if has_mm_types:
                batch["mm_token_type_ids"] = torch.tensor(batch_mm, dtype=torch.long)

            fixed_keys = {
                "input_ids",
                "attention_mask",
                "labels",
                "decision_mask",
                "token_weights",
                "mm_token_type_ids",
            }
            extra_keys = sorted({k for f in features for k in f if k not in fixed_keys})
            for key in extra_keys:
                vals = [f[key] for f in features if f.get(key) is not None]
                if not vals:
                    continue
                dtype, pad_val = _infer_dtype_and_pad(vals[0], self.float_dtype)
                batch[key] = _concat_padded_batch_tensors(vals, pad_val, dtype)
            return batch

    class V08WeightedKLTrainer(Trainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def create_optimizer(self, model: Any = None) -> Any:
            opt_model = model if model is not None else self.model
            if token_lr is None:
                return super().create_optimizer() if model is None else super().create_optimizer(model)
            if self.optimizer is not None:
                return self.optimizer

            decay_names = set(self.get_decay_parameter_names(opt_model))
            token_params, decay_params, nodecay_params = [], [], []
            for name, param in opt_model.named_parameters():
                if not param.requires_grad:
                    continue
                if "trainable_tokens" in name or "embed_tokens" in name or "lm_head" in name:
                    token_params.append(param)
                elif name in decay_names:
                    decay_params.append(param)
                else:
                    nodecay_params.append(param)

            groups = []
            if token_params:
                groups.append({"params": token_params, "lr": token_lr, "weight_decay": 0.0})
            if decay_params:
                groups.append(
                    {
                        "params": decay_params,
                        "lr": self.args.learning_rate,
                        "weight_decay": self.args.weight_decay,
                    }
                )
            if nodecay_params:
                groups.append(
                    {
                        "params": nodecay_params,
                        "lr": self.args.learning_rate,
                        "weight_decay": 0.0,
                    }
                )

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
            self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
            return self.optimizer

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ) -> Any:
            _ = inputs.pop("decision_mask", None)
            token_weights = inputs.pop("token_weights", None)
            labels = inputs.pop("labels")
            shift_labels = labels[:, 1:]
            valid_mask = shift_labels != -100

            if not return_outputs and valid_mask.any():
                keep_mask = torch.zeros_like(labels, dtype=torch.bool)
                keep_mask[:, :-1] = valid_mask
                outputs = model(**inputs, logits_to_keep=keep_mask)
                raw_logits = outputs.logits
                valid_logits = (
                    raw_logits[keep_mask].float() if raw_logits.ndim == 3 else raw_logits.float()
                )
            else:
                outputs = model(**inputs)
                if not valid_mask.any():
                    loss = outputs.logits[:, :-1, :].sum() * 0.0
                    return (loss, outputs) if return_outputs else loss
                valid_logits = outputs.logits[:, :-1, :][valid_mask].float()

            valid_targets = shift_labels[valid_mask]
            loss_per_tok = F.cross_entropy(valid_logits, valid_targets, reduction="none")

            if token_weights is not None:
                weights = token_weights[:, 1:][valid_mask].float().to(loss_per_tok.device)
            else:
                weights = torch.ones_like(loss_per_tok)

            # Enforce tool_call_loss_weight (ID 48 `<|call>`) defensively at loss time as well
            tool_mask = valid_targets == tool_call_token_id
            if tool_mask.any():
                weights = torch.where(
                    tool_mask,
                    torch.clamp_min(weights, tool_call_loss_weight),
                    weights,
                )

            loss = (loss_per_tok * weights).sum() / weights.sum().clamp_min(1.0)

            # Zero-extra-VRAM KL regularization against frozen base Gemma 4 logits
            if kl_beta > 0.0 and model.training and valid_mask.any():
                base_holder = getattr(model, "module", model)
                if hasattr(base_holder, "disable_adapter"):
                    with torch.no_grad(), base_holder.disable_adapter():
                        if not return_outputs:
                            ref_out = model(**inputs, logits_to_keep=keep_mask)
                            ref_raw = ref_out.logits
                            ref_logits = (
                                ref_raw[keep_mask].float() if ref_raw.ndim == 3 else ref_raw.float()
                            )
                        else:
                            ref_out = model(**inputs)
                            ref_logits = ref_out.logits[:, :-1, :][valid_mask].float()

                    # Exclude newly trained Protocol v3 special tokens (IDs 6..17) from KL anchor
                    proto_tensor = torch.tensor(trainable_ids, device=valid_targets.device)
                    non_proto = ~torch.isin(valid_targets, proto_tensor)
                    if non_proto.any():
                        log_p = F.log_softmax(valid_logits[non_proto], dim=-1)
                        p_ref = F.softmax(ref_logits[non_proto], dim=-1)
                        kl_loss = F.kl_div(log_p, p_ref, reduction="batchmean")
                        loss = loss + kl_beta * kl_loss

            return (loss, outputs) if return_outputs else loss

    default_optim = "paged_adamw_8bit" if use_qlora else "adamw_torch"
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    warmup_val = float(cfg.get("warmup_steps", cfg.get("warmup_ratio", 0.05)))
    save_strategy = str(cfg.get("save_strategy", "steps"))
    eval_strategy = str(cfg.get("eval_strategy", "steps" if eval_ds is not None else "no"))
    if eval_ds is None:
        eval_strategy = "no"

    def _parse_steps_or_ratio(val: Any) -> int | float | None:
        if val is None:
            return None
        f = float(val)
        return f if 0.0 < f < 1.0 else int(val)

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "num_train_epochs": float(cfg.get("epochs", 1.5)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 2)),
        "learning_rate": float(cfg.get("learning_rate", 5.0e-5)),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(cfg.get("max_grad_norm", 1.0)),
        "optim": str(cfg.get("optim", default_optim)),
        "bf16": use_bf16,
        "gradient_checkpointing": hf_gc_enabled,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_strategy": save_strategy,
        "save_total_limit": int(cfg.get("save_total_limit", 5)),
        "save_only_model": bool(cfg.get("save_only_model", True)),
        "eval_strategy": eval_strategy,
        "prediction_loss_only": True,
        "dataloader_num_workers": 0,
        "deepspeed": cfg.get("deepspeed"),
        "remove_unused_columns": False,
        "report_to": str(cfg.get("report_to", "none")),
    }
    if cfg.get("max_steps") is not None and int(cfg["max_steps"]) > 0:
        ta_kwargs["max_steps"] = int(cfg["max_steps"])
    save_steps_val = _parse_steps_or_ratio(cfg.get("save_steps"))
    if save_strategy == "steps" and save_steps_val is not None:
        ta_kwargs["save_steps"] = save_steps_val
    eval_steps_val = _parse_steps_or_ratio(cfg.get("eval_steps"))
    if eval_strategy == "steps" and eval_steps_val is not None:
        ta_kwargs["eval_steps"] = eval_steps_val
    if "warmup_steps" in ta_sig:
        ta_kwargs["warmup_steps"] = warmup_val
    elif "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = warmup_val
    if cfg.get("fsdp"):
        ta_kwargs["fsdp"] = cfg["fsdp"]
    if cfg.get("fsdp_config"):
        ta_kwargs["fsdp_config"] = cfg["fsdp_config"]
    if not cfg.get("deepspeed") and not cfg.get("fsdp"):
        ta_kwargs["ddp_find_unused_parameters"] = bool(cfg.get("ddp_find_unused_parameters", True))
    if eval_ds is not None and bool(cfg.get("load_best_model_at_end", False)):
        ta_kwargs["load_best_model_at_end"] = True
        ta_kwargs["metric_for_best_model"] = "eval_loss"
        ta_kwargs["greater_is_better"] = False

    training_args = TrainingArguments(**ta_kwargs)
    trainer = V08WeightedKLTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=V08DuplexCollator(pad_id=tokenizer.pad_token_id, float_dtype=audio_float_dtype),
    )

    trainer.train()
    if trainer.is_world_process_zero():
        out_dir = Path(cfg["output_dir"])
        if not fsdp_enabled:
            unwrapped = trainer.accelerator.unwrap_model(trainer.model)
            unwrapped.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)
        for ckpt_dir in sorted(out_dir.glob("checkpoint-*")):
            if ckpt_dir.is_dir() and not (ckpt_dir / "processor_config.json").exists():
                processor.save_pretrained(ckpt_dir)
        print(
            f"[v0.8] Saved PEFT checkpoints + processor under {out_dir} "
            f"(fsdp={fsdp_enabled}, best_metric={trainer.state.best_metric}, "
            f"best_ckpt={trainer.state.best_model_checkpoint})"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Tofu-LLM v0.8 Clean-Room BF16 LoRA + FSDP1 Training Launcher (Protocol v3)."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=_V08_ROOT / "configs" / "uec_gpu01_v08.yaml",
        help="Path to v0.8 YAML config (default: v08/configs/uec_gpu01_v08.yaml).",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional max_steps override (e.g., --max-steps 1 for smoke test).",
    )
    p.add_argument(
        "--dry-run-config",
        action="store_true",
        help="CPU-only verification of YAML, JSONL legacy guard, token mapping, and loss weights.",
    )
    p.add_argument(
        "--no-check-wavs",
        action="store_true",
        help="Skip WAV existence checks during --dry-run-config.",
    )
    p.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="Allow missing train_v08.jsonl / val_v08.jsonl during --dry-run-config (YAML-only check).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    if args.dry_run_config:
        report = run_dry_run_config(
            cfg=cfg,
            check_wavs=not args.no_check_wavs,
            allow_missing_data=args.allow_missing_data,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
