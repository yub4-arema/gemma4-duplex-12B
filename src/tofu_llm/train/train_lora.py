"""Train Audio-IN -> Text-OUT Duplex v2 LoRA + sparse protocol token embeddings on Gemma 4 12B.

Supports:
- Native multimodal audio+text via Gemma4UnifiedForConditionalGeneration + Gemma4UnifiedProcessor
- 12 custom duplex tokens (<unused0>..<unused11>, IDs 6..17) registered as non-splitting AddedTokens
  without resizing the 262,144 vocabulary, trained via PEFT `trainable_token_indices`
- Assistant-only loss masking after `<|turn>model\\n<|channel>thought\\n` up to `<turn|>`
- Memory-lean cross-entropy computed only over unmasked tokens + `decision_loss_weight`
- Multi-GPU BF16 ZeRO-3 (UEC A4000 x 8) and 4-bit QLoRA (Colab L4/A100, RTX 5070 Ti smoke)
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import re
from typing import Any
import wave

import yaml

from tofu_llm.protocol import (
    ACTION_TOKENS,
    ACTION_TOKEN_IDS,
    ALL_PROTOCOL_TOKEN_IDS,
    ALL_PROTOCOL_TOKENS,
    CHANNEL_END,
    MODEL_THOUGHT_PREFIX,
    TURN_END,
    extract_replay_audio_paths,
    extract_session_audio_paths,
    render_replay_session,
    render_session,
)
from tofu_llm.schema import ReplaySession, StreamSession, TrainingRecord, parse_training_record

PROTOCOL_TOKEN_ANCHORS: dict[int, str] = {
    6: "予約スロット0",     # RESERVED_0
    7: "予約スロット1",     # RESERVED_1
    8: "予約スロット2",     # RESERVED_2
    9: "無音無視",          # ACT_IDLE
    10: "再生中",           # EVT_PLAYING
    11: "システム通知",     # EVT_SYSTEM
    12: "発言",             # ACT_SPEAK
    13: "相づち",           # ACT_BACKCHANNEL
    14: "聴き続ける",       # ACT_LISTEN
    15: "譲って止まる",     # ACT_YIELD
    16: "タグ開始",         # TAG_START
    17: "タグ終了",         # TAG_END
}


def init_protocol_token_embeddings(model: Any, tokenizer: Any, mode: str = "semantic_anchor") -> None:
    """Initialize the 12 protocol token embeddings before wrapping with PEFT."""
    if mode == "none":
        return
    import torch

    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        if mode == "mean":
            mean_vec = emb[256:].float().mean(dim=0).to(emb.dtype)
            for tid in ALL_PROTOCOL_TOKEN_IDS:
                emb[tid].copy_(mean_vec)
            return
        if mode != "semantic_anchor":
            raise ValueError(f"Unsupported init_protocol_tokens mode: {mode!r}")

        target_norm = emb[256:].float().norm(dim=-1).median()
        fallback_vec = emb[256:].float().mean(dim=0)
        for tid in ALL_PROTOCOL_TOKEN_IDS:
            anchor = PROTOCOL_TOKEN_ANCHORS[tid]
            ids = [int(i) for i in tokenizer.encode(anchor, add_special_tokens=False)]
            vec = emb[ids].float().mean(dim=0) if ids else fallback_vec
            vec = vec / vec.norm().clamp_min(1e-6) * target_norm
            emb[tid].copy_(vec.to(emb.dtype))


def register_protocol_tokens(tokenizer: Any) -> None:
    """Register `<unused0>`..`<unused11>` as non-splitting USER_DEFINED tokens without resizing vocab.

    In Gemma 4's default `tokenizer.json`, `<unused0>`..`<unused11>` exist at IDs 6..17 as plain
    vocab entries rather than `added_tokens`, causing `tokenizer.encode("<unused8>")` to split into
    `<`, `unused`, `8`, `>`. Registering them with `AddedToken(..., special=False, normalized=False)`
    preserves `len(tokenizer) == 262144`, maps them cleanly to IDs 6..17, prevents GGUF/llama.cpp
    from splitting them, and keeps `skip_special_tokens=True` consistent with `<|channel>`.
    """
    if hasattr(tokenizer, "add_tokens"):
        try:
            from tokenizers import AddedToken

            tokens_to_add = [
                AddedToken(tok, special=False, normalized=False) for tok in ALL_PROTOCOL_TOKENS
            ]
        except ImportError:
            tokens_to_add = list(ALL_PROTOCOL_TOKENS)
        tokenizer.add_tokens(tokens_to_add)

    actual_ids = list(tokenizer.convert_tokens_to_ids(ALL_PROTOCOL_TOKENS))
    if actual_ids != ALL_PROTOCOL_TOKEN_IDS:
        raise ValueError(
            f"Protocol token ID mismatch! Expected {ALL_PROTOCOL_TOKEN_IDS}, got {actual_ids}"
        )

    encoded_ids = list(tokenizer.encode("".join(ALL_PROTOCOL_TOKENS), add_special_tokens=False))
    if encoded_ids != ALL_PROTOCOL_TOKEN_IDS:
        raise ValueError(
            f"Protocol tokens did not encode atomically! Expected {ALL_PROTOCOL_TOKEN_IDS}, got {encoded_ids}"
        )


def resolve_gemma4_model_class() -> Any:
    """Resolve the HF Transformers model class supporting `google/gemma-4-12B-it` (`gemma4_unified`)."""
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
    raise ImportError("Could not find a Gemma 4 compatible model class in transformers")


def build_labels_and_decision_mask(
    input_ids: list[int],
    turn_start_prefix_ids: list[int],
    channel_end_id: int,
    turn_end_id: int,
    action_token_ids: set[int],
) -> tuple[list[int], list[int]]:
    """Create assistant-only `labels` and 1-token `decision_mask` on already-tokenized `input_ids`.

    Works identically whether `input_ids` contains expanded `<|audio|>` feature tokens or pure text.
    Each model turn begins immediately after `turn_start_prefix_ids` (`<|turn>model\\n<|channel>thought\\n`)
    and ends at the matching `turn_end_id` (`<turn|>`). The single action token right after
    `channel_end_id` (`<channel|>`) receives `decision_mask = 1`.
    """
    n = len(input_ids)
    labels = [-100] * n
    decision_mask = [0] * n
    plen = len(turn_start_prefix_ids)
    if plen == 0:
        raise ValueError("turn_start_prefix_ids must not be empty")

    i = 0
    while i <= n - plen:
        if input_ids[i : i + plen] == turn_start_prefix_ids:
            j = i + plen
            found_channel_end = False
            while j < n:
                tok = input_ids[j]
                labels[j] = tok
                if not found_channel_end and tok == channel_end_id:
                    found_channel_end = True
                    if j + 1 < n and input_ids[j + 1] in action_token_ids:
                        decision_mask[j + 1] = 1
                if tok == turn_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1

    return labels, decision_mask


def load_wav_16k_float32(path: Path) -> Any:
    """Load a PCM16 WAV file as 16kHz mono float32 numpy array."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())

    if sw != 2:
        import soundfile as sf

        data, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=-1)
        sr = file_sr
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


def _resolve_session_audio_mask(
    session: StreamSession | ReplaySession,
    use_audio: bool,
    audio_root: Path,
) -> list[bool]:
    if not use_audio:
        return [False] * len(session.turns)
    mask: list[bool] = []
    if isinstance(session, ReplaySession):
        for turn in session.turns:
            if turn.audio_path and (audio_root / turn.audio_path).exists():
                mask.append(True)
            else:
                mask.append(False)
        return mask
    for turn in session.turns:
        v = turn.event.voice
        if v is not None and v.audio_path and (audio_root / v.audio_path).exists():
            mask.append(True)
        else:
            mask.append(False)
    return mask


def tokenize_session_with_masks(
    processor: Any,
    session: StreamSession | ReplaySession,
    max_length: int,
    use_audio: bool = True,
    audio_root: Path = Path("."),
) -> dict[str, Any]:
    """Render a Duplex or Replay session with optional native audio chunks and build aligned masks."""
    tokenizer = getattr(processor, "tokenizer", processor)
    mask = _resolve_session_audio_mask(session, use_audio=use_audio, audio_root=audio_root)
    is_replay = isinstance(session, ReplaySession)

    def _encode_with_mask(cur_mask: list[bool]) -> tuple[list[int], list[int] | None, dict[str, Any]]:
        any_audio = any(cur_mask)
        if is_replay:
            rendered = render_replay_session(
                session,
                include_bos=True,
                use_audio=any_audio,
                audio_turn_mask=cur_mask,
            )
        else:
            rendered = render_session(
                session,
                include_bos=True,
                use_audio=any_audio,
                audio_turn_mask=cur_mask,
            )
        cur_extra: dict[str, Any] = {}
        cur_mm: list[int] | None = None
        if any_audio:
            if is_replay:
                audio_paths = extract_replay_audio_paths(session, use_audio=True, audio_turn_mask=cur_mask)
            else:
                audio_paths = extract_session_audio_paths(session, use_audio=True, audio_turn_mask=cur_mask)
            audio_arrays = [load_wav_16k_float32(audio_root / p) for p in audio_paths]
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
        return ids, cur_mm, cur_extra

    input_ids, mm_token_type_ids, extra_tensors = _encode_with_mask(mask)
    while len(input_ids) > max_length and any(mask):
        # Compact the earliest audio turn back to text so `<|audio|>` tokens stay aligned with features.
        first_audio_idx = mask.index(True)
        mask[first_audio_idx] = False
        input_ids, mm_token_type_ids, extra_tensors = _encode_with_mask(mask)

    prefix_ids = list(tokenizer.encode(MODEL_THOUGHT_PREFIX, add_special_tokens=False))
    channel_end_id = int(tokenizer.convert_tokens_to_ids(CHANNEL_END))
    turn_end_id = int(tokenizer.convert_tokens_to_ids(TURN_END))

    labels, decision_mask = build_labels_and_decision_mask(
        input_ids=input_ids,
        turn_start_prefix_ids=prefix_ids,
        channel_end_id=channel_end_id,
        turn_end_id=turn_end_id,
        action_token_ids=set(ACTION_TOKEN_IDS),
    )

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
        decision_mask = decision_mask[:max_length]
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids[:max_length]

    sample: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "decision_mask": decision_mask,
    }
    if mm_token_type_ids is not None:
        sample["mm_token_type_ids"] = mm_token_type_ids
    sample.update(extra_tensors)
    return sample


def load_sessions(path: Path) -> list[StreamSession]:
    """Load Duplex StreamSessions from JSONL, skipping any non-Duplex replay lines."""
    sessions: list[StreamSession] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            rec = parse_training_record(raw)
            if isinstance(rec, StreamSession):
                sessions.append(rec)
    return sessions


def load_training_records(path: Path) -> list[TrainingRecord]:
    """Load mixed Duplex StreamSession and non-Duplex ReplaySession records from JSONL."""
    records: list[TrainingRecord] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            records.append(parse_training_record(raw))
    return records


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


def run_training(cfg: dict[str, Any]) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments

    ModelClass = resolve_gemma4_model_class()
    model_id = cfg["base_model"]
    max_length = int(cfg.get("max_length", 4096))
    decision_loss_weight = float(cfg.get("decision_loss_weight", 2.0))
    use_audio = bool(cfg.get("use_audio", True))
    audio_root = Path(cfg.get("audio_root", "."))
    use_gc = bool(cfg.get("gradient_checkpointing", True))
    audio_float_dtype = torch.bfloat16 if cfg.get("audio_feature_dtype") == "bf16" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    register_protocol_tokens(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_qlora = bool(cfg.get("use_qlora", False))
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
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

    init_mode = str(
        cfg.get("init_protocol_tokens")
        or ("mean" if bool(cfg.get("init_unused_with_mean", True)) else "none")
    )
    init_protocol_token_embeddings(model, tokenizer, mode=init_mode)

    raw_action_weights = cfg.get("action_class_weights") or {}
    action_id_weights: dict[int, float] = {}
    for key, val in raw_action_weights.items():
        if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
            action_id_weights[int(key)] = float(val)
        elif key in ACTION_TOKENS:
            tid = int(tokenizer.convert_tokens_to_ids(ACTION_TOKENS[key]))
            action_id_weights[tid] = float(val)
        else:
            raise ValueError(f"Unknown action_class_weights key: {key!r}")

    token_lr_cfg = cfg.get("token_lr")
    token_lr = float(token_lr_cfg) if token_lr_cfg is not None else None

    fsdp_enabled = bool(cfg.get("fsdp"))
    fsdp_cfg = cfg.get("fsdp_config") or {}
    fsdp_native_ac = fsdp_enabled and bool(fsdp_cfg.get("activation_checkpointing", False))
    hf_gc_enabled = bool(use_gc and not fsdp_native_ac)
    if hf_gc_enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if use_qlora or hf_gc_enabled or fsdp_enabled:
        # Avoid `prepare_model_for_kbit_training`'s fp32 upcast of the 262k embedding table (+2 GB VRAM).
        model.enable_input_require_grads()

    lora_kwargs: dict[str, Any] = {
        "r": int(cfg.get("lora_r", 32)),
        "lora_alpha": int(cfg.get("lora_alpha", 64)),
        "lora_dropout": float(cfg.get("lora_dropout", 0.05)),
        "target_modules": cfg.get("target_modules", "all-linear"),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": {"embed_tokens": ALL_PROTOCOL_TOKEN_IDS},
    }
    excl = cfg.get("exclude_modules")
    if excl:
        lora_kwargs["exclude_modules"] = excl if isinstance(excl, str) else list(excl)
    lora_cfg = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, lora_cfg)
    if fsdp_enabled and not use_qlora:
        # FSDP1 FlatParamHandle requires uniform parameter dtype across wrapped modules.
        model = model.to(torch.bfloat16)
    if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0:
        model.print_trainable_parameters()
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        trainable_layers = sorted(
            {int(m.group(1)) for n in trainable_names for m in [re.search(r"\.layers\.(\d+)\.", n)] if m}
        )
        trainable_audio = [n for n in trainable_names if "embed_audio" in n]
        print(f"Trainable layer indices ({len(trainable_layers)}): {trainable_layers}")
        print(f"Trainable embed_audio params ({len(trainable_audio)}): {trainable_audio}")

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self._rows[idx]

    train_sessions = load_training_records(Path(cfg["train_file"]))
    val_path = cfg.get("val_file")
    val_sessions = load_training_records(Path(val_path)) if val_path and Path(val_path).exists() else []

    train_rows = [
        tokenize_session_with_masks(processor, s, max_length, use_audio=use_audio, audio_root=audio_root)
        for s in train_sessions
    ]
    eval_rows = [
        tokenize_session_with_masks(processor, s, max_length, use_audio=use_audio, audio_root=audio_root)
        for s in val_sessions
    ]
    train_ds = ListDataset(train_rows)
    eval_ds = ListDataset(eval_rows) if eval_rows else None

    @dataclass
    class DuplexCollator:
        pad_id: int
        float_dtype: Any

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
            max_len = max(len(f["input_ids"]) for f in features)
            has_mm_types = any(f.get("mm_token_type_ids") is not None for f in features)
            batch_ids, batch_attn, batch_labels, batch_dec, batch_mm = [], [], [], [], []
            for f in features:
                cur_len = len(f["input_ids"])
                pad_n = max_len - cur_len
                batch_ids.append(list(f["input_ids"]) + [self.pad_id] * pad_n)
                batch_attn.append(list(f["attention_mask"]) + [0] * pad_n)
                batch_labels.append(list(f["labels"]) + [-100] * pad_n)
                batch_dec.append(list(f["decision_mask"]) + [0] * pad_n)
                if has_mm_types:
                    mm_ids = list(f.get("mm_token_type_ids") or ([0] * cur_len))
                    batch_mm.append(mm_ids + [0] * (max_len - len(mm_ids)))
            batch: dict[str, torch.Tensor] = {
                "input_ids": torch.tensor(batch_ids, dtype=torch.long),
                "attention_mask": torch.tensor(batch_attn, dtype=torch.long),
                "labels": torch.tensor(batch_labels, dtype=torch.long),
                "decision_mask": torch.tensor(batch_dec, dtype=torch.float32),
            }
            if has_mm_types:
                batch["mm_token_type_ids"] = torch.tensor(batch_mm, dtype=torch.long)

            fixed_keys = {"input_ids", "attention_mask", "labels", "decision_mask", "mm_token_type_ids"}
            extra_keys = sorted({k for f in features for k in f if k not in fixed_keys})
            for key in extra_keys:
                vals = [f[key] for f in features if f.get(key) is not None]
                if not vals:
                    continue
                dtype, pad_val = _infer_dtype_and_pad(vals[0], self.float_dtype)
                batch[key] = _concat_padded_batch_tensors(vals, pad_val, dtype)
            return batch

    class DecisionWeightedTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def create_optimizer(self, model=None):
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
                if "trainable_tokens" in name:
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

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            decision_mask = inputs.pop("decision_mask", None)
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
            weights = torch.ones_like(loss_per_tok)
            if decision_mask is not None:
                valid_dec = decision_mask[:, 1:][valid_mask] > 0.5
                if valid_dec.any():
                    dec_mult = torch.full_like(loss_per_tok, decision_loss_weight)
                    for tid, cls_w in action_id_weights.items():
                        dec_mult = torch.where(valid_targets == tid, dec_mult * cls_w, dec_mult)
                    weights = torch.where(valid_dec, dec_mult, weights)
            loss = (loss_per_tok * weights).sum() / weights.sum().clamp_min(1.0)
            kl_beta = float(cfg.get("kl_beta", 0.0))
            if kl_beta > 0.0 and model.training and valid_mask.any():
                # Zero-extra-VRAM KL anchor against frozen base Gemma 4 logits (arXiv:2512.22337).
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
                    # Exclude the 12 newly trained protocol tokens (IDs 6..17) from base-KL anchoring.
                    non_proto = ~torch.isin(
                        valid_targets,
                        torch.tensor(ALL_PROTOCOL_TOKEN_IDS, device=valid_targets.device),
                    )
                    if non_proto.any():
                        log_p = F.log_softmax(valid_logits[non_proto], dim=-1)
                        p_ref = F.softmax(ref_logits[non_proto], dim=-1)
                        kl_loss = F.kl_div(log_p, p_ref, reduction="batchmean")
                        loss = loss + kl_beta * kl_loss
            return (loss, outputs) if return_outputs else loss

    default_optim = "paged_adamw_8bit" if use_qlora else "adamw_torch"
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    warmup_val = float(cfg.get("warmup_steps", cfg.get("warmup_ratio", 0.05)))
    save_strategy = str(cfg.get("save_strategy", "epoch"))
    eval_strategy = str(cfg.get("eval_strategy", "epoch" if eval_ds is not None else "no"))
    if eval_ds is None:
        eval_strategy = "no"

    def _parse_steps_or_ratio(val: Any) -> int | float | None:
        if val is None:
            return None
        f = float(val)
        return f if 0.0 < f < 1.0 else int(val)

    ta_kwargs: dict[str, Any] = {
        "output_dir": cfg["output_dir"],
        "num_train_epochs": float(cfg.get("epochs", 3)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(cfg.get("learning_rate", 1.5e-4)),
        "lr_scheduler_type": cfg.get("lr_scheduler_type", "cosine"),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(cfg.get("max_grad_norm", 1.0)),
        "optim": str(cfg.get("optim", default_optim)),
        "bf16": True,
        "gradient_checkpointing": hf_gc_enabled,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_strategy": save_strategy,
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "save_only_model": bool(cfg.get("save_only_model", False)),
        "eval_strategy": eval_strategy,
        "prediction_loss_only": True,
        "dataloader_num_workers": 0,
        "deepspeed": cfg.get("deepspeed"),
        "remove_unused_columns": False,
        "report_to": cfg.get("report_to", "none"),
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

    trainer = DecisionWeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DuplexCollator(pad_id=tokenizer.pad_token_id, float_dtype=audio_float_dtype),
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
            f"Saved PEFT checkpoints + processor under {out_dir} "
            f"(fsdp={fsdp_enabled}, best_metric={trainer.state.best_metric}, best_ckpt={trainer.state.best_model_checkpoint})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Audio-IN Duplex v3 LoRA on Gemma 4 12B.")
    parser.add_argument("--config", type=Path, required=True, help="YAML training config path")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
