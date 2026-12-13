"""BF16 FSDP1 LoRA + semantic-anchor token embedding + Base KL training (`v09`).

Clean-room training entrypoint targeting UEC `gpu01`–`gpu04` (16 GB RTX A4000 cluster)
following `v09/docs/03-training-and-gates.md`:
- Base model: `google/gemma-4-12B-it` (`Gemma4UnifiedForConditionalGeneration`, BF16)
- Freeze `embed_audio`, `embed_vision`, `vision_tower`, `audio_tower`, `lm_head`, `layers.0..15`
- LoRA `r=16, alpha=16, dropout=0.05, all-linear` on un-frozen decoder layers (`layers.16..47`)
- `trainable_token_indices = [9, 10, 11, 12, 14, 15]` initialized via semantic anchors
  with `token_lr = 1.5e-4`, `weight_decay = 0.01`
- Per-sample separated decision loss (`weight=1.0`) + response loss (`weight=0.5`)
- Base KL regularization (`kl_beta=0.02`) via `disable_adapter()` excluding decision positions
- Lockstep `disable_adapter()` reference forwards on all ranks to prevent FSDP1 deadlocks
"""

from __future__ import annotations

import argparse
from collections import Counter
import functools
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import types
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextDecoderLayer,
)
from peft import LoraConfig, get_peft_model
from peft.tuners.trainable_tokens import TrainableTokensLayer

_V09_ROOT = Path(__file__).resolve().parents[1]
_V09_SRC = _V09_ROOT / "src"
if str(_V09_SRC) not in sys.path:
    sys.path.insert(0, str(_V09_SRC))
if str(_V09_ROOT) not in sys.path:
    sys.path.insert(0, str(_V09_ROOT))

from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    ALLOWED_DECISION_IDS,
    CONTROL_NAMES,
    EVT_LISTENING,
    EVT_PLAYING,
)
from train.collator import (  # noqa: E402
    DuplexDataCollator,
    DuplexDataset,
    compute_duplex_loss,
    compute_logits_to_keep,
)

TRAINABLE_TOKEN_IDS: list[int] = [ACT_IDLE, EVT_LISTENING, EVT_PLAYING, ACT_SPEAK, ACT_LISTEN, ACT_YIELD]

SEMANTIC_ANCHOR_PHRASES: dict[int, str] = {
    ACT_IDLE: "待機 無音 silence wait",
    EVT_LISTENING: "聴取 聞き取り listening user",
    EVT_PLAYING: "再生中 発話中 playing speaking",
    ACT_SPEAK: "応答 発話 speak reply",
    ACT_LISTEN: "傾聴 継続 listen continue",
    ACT_YIELD: "譲る 停止 yield interrupt stop",
}

_DECISION_CLASS_ORDER: tuple[int, ...] = (ACT_IDLE, ACT_SPEAK, ACT_LISTEN, ACT_YIELD)


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def _log0(msg: str) -> None:
    if _rank() == 0:
        print(msg, flush=True)


def _build_frozen_layer_regex(freeze_until: int) -> str:
    """Build exact regex matching `layers.0.`..`layers.<freeze_until-1>.` cleanly."""
    if freeze_until <= 0:
        return r".*(?:embed_audio|embed_vision|vision_tower|audio_tower|lm_head).*"
    nums = "|".join(str(i) for i in range(freeze_until))
    return rf".*(?:embed_audio|embed_vision|vision_tower|audio_tower|lm_head|layers\.(?:{nums})\.).*"


def _init_semantic_anchors(peft_model: Any, tokenizer: Any) -> torch.Tensor:
    """Initialize `trainable_tokens_delta` cleanly on CPU before FSDP sharding."""
    embed_wrap = peft_model.base_model.model.model.language_model.embed_tokens
    if not hasattr(embed_wrap, "token_adapter"):
        raise RuntimeError(f"Expected TrainableTokensWrapper on embed_tokens, got {type(embed_wrap).__name__}")
    lm_head_wrap = peft_model.base_model.model.lm_head
    if "TrainableTokens" not in type(lm_head_wrap).__name__:
        raise RuntimeError(f"Expected TrainableTokensWrapper on tied lm_head, got {type(lm_head_wrap).__name__}")

    token_adapter = embed_wrap.token_adapter
    base_w = token_adapter.base_layer.weight.detach()
    hi = min(10000, int(base_w.shape[0]))
    lo = min(1000, hi - 1)
    med_norm = float(base_w[lo:hi].float().norm(dim=-1).median().item())

    token_indices = [int(x) for x in token_adapter.token_indices["default"]]
    delta_param = token_adapter.trainable_tokens_delta["default"]

    with torch.no_grad():
        for tid in TRAINABLE_TOKEN_IDS:
            if tid not in token_indices:
                raise RuntimeError(f"Control ID {tid} missing from trainable token_indices={token_indices}")
            row_idx = token_indices.index(tid)
            phrase = SEMANTIC_ANCHOR_PHRASES[tid]
            ids = tokenizer(phrase, add_special_tokens=False, split_special_tokens=True)["input_ids"]
            if not ids:
                raise RuntimeError(f"Empty anchor tokenization for {tid}: {phrase!r}")
            vec = base_w[torch.tensor(ids, dtype=torch.long)].float().mean(dim=0)
            norm = float(vec.norm().item())
            if norm < 1e-8:
                raise RuntimeError(f"Degenerate zero norm anchor for {tid}")
            delta_param[row_idx].copy_((vec / norm * med_norm).to(delta_param.dtype))
    return delta_param.detach().clone().cpu()


def _fast_trainable_tokens_forward_adapters(
    self: TrainableTokensLayer,
    x: torch.Tensor,
    active_adapters: list[str],
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Zero-copy 6-row delta computation avoiding full `[262144, 3840]` `index_copy` clones."""
    active = [name for name in active_adapters if name in self.trainable_tokens_delta]
    if self.disable_adapters or not active:
        if self.disable_adapters and self.merged:
            self.unmerge()
        return self.base_layer(x, *args, **kwargs)
    if self.merged:
        return self.base_layer(x, *args, **kwargs)

    self._check_overlapping_tokens(active)
    base_layer = self.base_layer
    base_w = base_layer.weight

    idx_parts: list[torch.Tensor] = []
    delta_parts: list[torch.Tensor] = []
    for name in active:
        idx_parts.append(torch.as_tensor(self.token_indices[name], device=base_w.device, dtype=torch.long))
        delta_parts.append(self.trainable_tokens_delta[name].to(dtype=base_w.dtype))
    idx = torch.cat(idx_parts, dim=0)
    deltas = torch.cat(delta_parts, dim=0)
    diff = deltas - base_w.index_select(0, idx).detach()

    if isinstance(base_layer, torch.nn.Embedding):
        out = F.embedding(
            input=x,
            weight=base_w,
            padding_idx=base_layer.padding_idx,
            max_norm=base_layer.max_norm,
            norm_type=base_layer.norm_type,
            scale_grad_by_freq=base_layer.scale_grad_by_freq,
            sparse=base_layer.sparse,
        )
        eq_mask = (x.unsqueeze(-1) == idx.to(x.device)).to(out.dtype)
        out = out + torch.matmul(eq_mask, diff.to(device=out.device, dtype=out.dtype))
        embed_scale = self._get_embed_scale()
        if embed_scale is not None:
            out = out * embed_scale.to(device=out.device, dtype=out.dtype)
        return out

    if isinstance(base_layer, torch.nn.Linear):
        out = F.linear(input=x, weight=base_w, bias=base_layer.bias)
        delta_logits = F.linear(input=x, weight=diff.to(device=x.device, dtype=x.dtype), bias=None)
        return out.index_add(-1, idx.to(out.device), delta_logits.to(out.dtype))

    raise ValueError(f"Unsupported TrainableTokensLayer base_layer: {type(base_layer).__name__}")


def patch_memory_efficient_trainable_tokens(module: torch.nn.Module) -> int:
    """Patch all `TrainableTokensLayer` instances to compute exact sparse row deltas."""
    count = 0
    for mod in module.modules():
        if isinstance(mod, TrainableTokensLayer):
            mod.forward_adapters = types.MethodType(_fast_trainable_tokens_forward_adapters, mod)
            count += 1
    return count


def _assert_trainable_boundaries(peft_model: Any, freeze_until: int) -> tuple[int, int]:
    """Fail fast if any frozen layer/tower leaked into trainable parameters."""
    frozen_pat = re.compile(_build_frozen_layer_regex(freeze_until))
    n_trainable = 0
    n_total = 0
    tok_deltas = 0
    for name, p in peft_model.named_parameters():
        n_total += p.numel()
        if not p.requires_grad:
            continue
        n_trainable += p.numel()
        if "trainable_tokens_delta" in name:
            tok_deltas += 1
            continue
        if frozen_pat.match(name):
            raise RuntimeError(f"Frozen module leaked into trainable parameters: {name}")
    if tok_deltas != 1:
        raise RuntimeError(f"Expected exactly 1 shared trainable_tokens_delta parameter, got {tok_deltas}")
    return n_trainable, n_total


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = dict(batch)
    for key in ("input_ids", "attention_mask", "decision_labels", "response_labels"):
        out[key] = batch[key].to(device, non_blocking=True)
    if batch["input_features"] is not None:
        out["input_features"] = batch["input_features"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        out["input_features_mask"] = batch["input_features_mask"].to(device=device, non_blocking=True)
    return out


def _forward_logits(
    fsdp_model: FSDP,
    batch: dict[str, Any],
    logits_to_keep: int,
) -> torch.Tensor:
    return fsdp_model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        input_features=batch["input_features"],
        input_features_mask=batch["input_features_mask"],
        logits_to_keep=logits_to_keep,
        use_cache=False,
    ).logits


def _cosine_lr_mult(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _update_lr(optimizer: torch.optim.Optimizer, mult: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(group["base_lr"]) * mult


def _evaluate_val(
    fsdp_model: FSDP,
    val_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    fsdp_model.eval()
    cls_to_idx = {cid: i for i, cid in enumerate(_DECISION_CLASS_ORDER)}
    conf = torch.zeros((4, 4), dtype=torch.long, device=device)
    acc_buf = torch.zeros(7, dtype=torch.float64, device=device)
    # acc_buf: [loss_sum, dec_loss_sum, dec_n, resp_loss_sum, resp_n, kl_loss_sum, n_batches]

    with torch.no_grad():
        for raw_batch in val_loader:
            batch = _move_batch_to_device(raw_batch, device)
            keep = compute_logits_to_keep(batch["decision_labels"], batch["response_labels"])
            with fsdp_model.module.disable_adapter():
                ref_logits = _forward_logits(fsdp_model, batch, keep)
            cur_logits = _forward_logits(fsdp_model, batch, keep)
            loss, stats = compute_duplex_loss(
                cur_logits,
                batch["decision_labels"],
                batch["response_labels"],
                ref_logits=ref_logits,
                dec_weight=args.dec_weight,
                resp_weight=args.resp_weight,
                kl_beta=args.kl_beta,
            )
            acc_buf[0] += float(loss.item())
            acc_buf[1] += float(stats["dec_loss"]) * float(stats["dec_samples"])
            acc_buf[2] += float(stats["dec_samples"])
            acc_buf[3] += float(stats["resp_loss"]) * float(stats["resp_samples"])
            acc_buf[4] += float(stats["resp_samples"])
            acc_buf[5] += float(stats["kl_loss"]) * float(stats["resp_samples"])
            acc_buf[6] += 1.0

            # Decision confusion matrix over ALLOWED_DECISION_IDS
            tail_offset = int(batch["decision_labels"].shape[1]) - int(cur_logits.shape[1])
            dec_t = batch["decision_labels"][:, tail_offset + 1 :]
            shift_l = cur_logits[:, :-1, :]
            dec_mask = torch.full((shift_l.shape[-1],), -float("inf"), device=device, dtype=torch.float32)
            for cid in _DECISION_CLASS_ORDER:
                dec_mask[cid] = 0.0
            for b in range(shift_l.shape[0]):
                pos = torch.nonzero(dec_t[b] != -100, as_tuple=True)[0]
                if pos.numel() == 0:
                    continue
                for p in pos.tolist():
                    gt = int(dec_t[b, p].item())
                    if gt not in cls_to_idx:
                        continue
                    pred_id = int(torch.argmax(shift_l[b, p].float() + dec_mask).item())
                    conf[cls_to_idx[gt], cls_to_idx[pred_id]] += 1

    if dist.is_initialized():
        dist.all_reduce(acc_buf, op=dist.ReduceOp.SUM)
        dist.all_reduce(conf, op=dist.ReduceOp.SUM)

    fsdp_model.train()
    n_b = max(1.0, float(acc_buf[6].item()))
    n_dec = max(1.0, float(acc_buf[2].item()))
    n_resp = max(1.0, float(acc_buf[4].item()))
    conf_cpu = conf.cpu().tolist()
    total_dec = sum(sum(r) for r in conf_cpu)
    correct_dec = sum(conf_cpu[i][i] for i in range(4))
    per_class: dict[str, dict[str, float]] = {}
    for i, cid in enumerate(_DECISION_CLASS_ORDER):
        tp = conf_cpu[i][i]
        fn = sum(conf_cpu[i]) - tp
        fp = sum(conf_cpu[r][i] for r in range(4)) - tp
        prec = tp / float(max(1, tp + fp))
        rec = tp / float(max(1, tp + fn))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_class[CONTROL_NAMES[cid]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(sum(conf_cpu[i])),
        }

    return {
        "val_loss": round(float(acc_buf[0].item()) / n_b, 5),
        "val_dec_loss": round(float(acc_buf[1].item()) / n_dec, 5),
        "val_resp_loss": round(float(acc_buf[3].item()) / n_resp, 5),
        "val_kl_loss": round(float(acc_buf[5].item()) / n_resp, 5),
        "val_dec_acc": round(correct_dec / float(max(1, total_dec)), 4),
        "val_dec_total": int(total_dec),
        "per_class": per_class,
        "confusion_matrix": {
            "order": [CONTROL_NAMES[c] for c in _DECISION_CLASS_ORDER],
            "rows": conf_cpu,
        },
    }


def _save_adapter_checkpoint(
    fsdp_model: FSDP,
    processor: Any,
    ckpt_dir: Path,
    init_anchor: torch.Tensor,
) -> dict[str, float]:
    if _rank() == 0:
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    delta_stats: dict[str, float] = {}
    with FSDP.state_dict_type(
        fsdp_model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        full_sd = fsdp_model.state_dict()
        if _rank() == 0:
            fsdp_model.module.save_pretrained(str(ckpt_dir), state_dict=full_sd, safe_serialization=True)
            processor.save_pretrained(str(ckpt_dir))
            tok_key = next((k for k in full_sd if "trainable_tokens_delta" in k), None)
            if tok_key is not None:
                cur_delta = full_sd[tok_key].detach().cpu().float()
                diff = (cur_delta - init_anchor.float()).abs().max().item()
                delta_stats = {
                    "tok_delta_max_move_from_anchor": round(float(diff), 6),
                    "tok_delta_l2_med": round(float(cur_delta.norm(dim=-1).median().item()), 5),
                }
    if dist.is_initialized():
        dist.barrier()
    return delta_stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BF16 FSDP1 LoRA training for v09 duplex Gemma 4 12B")
    p.add_argument("--model-name", default="google/gemma-4-12B-it")
    p.add_argument("--train-jsonl", type=Path, default=_V09_ROOT / "data" / "duplex_v1" / "train.jsonl")
    p.add_argument("--val-jsonl", type=Path, default=_V09_ROOT / "data" / "duplex_v1" / "val.jsonl")
    p.add_argument("--v09-root", type=Path, default=_V09_ROOT)
    p.add_argument("--output-dir", type=Path, default=_V09_ROOT / "work" / "outputs" / "gemma4-12b-duplex-v09")
    p.add_argument("--epochs", type=float, default=1.5)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--token-lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--dec-weight", type=float, default=1.0)
    p.add_argument("--resp-weight", type=float, default=0.5)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--freeze-layers-until", type=int, default=16)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-steps", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _log0(f"Loading processor & BF16 model {args.model_name} (world_size={_world_size()})...")
    proc = AutoProcessor.from_pretrained(args.model_name, local_files_only=True)
    hf_tok = proc.tokenizer
    pad_id = int(hf_tok.pad_token_id) if hf_tok.pad_token_id is not None else 0

    def _tokenize_fn(text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        return [
            int(t)
            for t in hf_tok(
                text,
                add_special_tokens=bool(add_special),
                split_special_tokens=(not bool(parse_special)),
            )["input_ids"]
        ]

    train_ds = DuplexDataset(args.train_jsonl, args.v09_root, _tokenize_fn, max_length=args.max_length)
    val_ds = DuplexDataset(args.val_jsonl, args.v09_root, _tokenize_fn, max_length=args.max_length)
    _log0(f"Datasets validated: train={len(train_ds)}, val={len(val_ds)}")

    collator = DuplexDataCollator(pad_token_id=pad_id)
    train_sampler = DistributedSampler(
        train_ds, num_replicas=_world_size(), rank=_rank(), shuffle=True, seed=args.seed, drop_last=True
    )
    val_sampler = DistributedSampler(
        val_ds, num_replicas=_world_size(), rank=_rank(), shuffle=False, drop_last=False
    )
    train_loader = DataLoader(train_ds, batch_size=1, sampler=train_sampler, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler, collate_fn=collator, num_workers=0)

    base_model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    base_model.config.use_cache = False
    if hasattr(base_model.config, "text_config"):
        base_model.config.text_config.use_cache = False

    exclude_regex = _build_frozen_layer_regex(args.freeze_layers_until)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
        exclude_modules=exclude_regex,
        trainable_token_indices=TRAINABLE_TOKEN_IDS,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(dtype=torch.bfloat16)
    init_anchor = _init_semantic_anchors(peft_model, hf_tok)
    n_patched = patch_memory_efficient_trainable_tokens(peft_model)
    if n_patched != 2:
        raise RuntimeError(f"Expected 2 patched TrainableTokensLayer instances (embed + lm_head), got {n_patched}")
    n_train, n_tot = _assert_trainable_boundaries(peft_model, args.freeze_layers_until)
    _log0(f"PEFT trainable params: {n_train:,} / {n_tot:,} ({100.0 * n_train / max(1, n_tot):.3f}%), freeze_until=L{args.freeze_layers_until}, sparse_tok_patched={n_patched}")

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={Gemma4UnifiedTextDecoderLayer},
    )
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )
    fsdp_model = FSDP(
        peft_model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_POST,
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
    )
    apply_activation_checkpointing(
        fsdp_model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda mod: isinstance(mod, Gemma4UnifiedTextDecoderLayer),
    )

    lora_params: list[torch.nn.Parameter] = []
    tok_params: list[torch.nn.Parameter] = []
    for name, p in fsdp_model.named_parameters():
        if not p.requires_grad:
            continue
        if "trainable_tokens_delta" in name:
            tok_params.append(p)
        else:
            lora_params.append(p)

    # Maintain FP32 master weights on FSDP shards so small late-cosine updates never stall on BF16 ULP.
    master_lora = [p.detach().float().clone().requires_grad_(True) for p in lora_params]
    master_tok = [p.detach().float().clone().requires_grad_(True) for p in tok_params]
    param_pairs: list[tuple[torch.nn.Parameter, torch.Tensor]] = list(
        zip(lora_params + tok_params, master_lora + master_tok)
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": master_lora, "lr": args.lr, "base_lr": args.lr, "weight_decay": args.weight_decay},
            {"params": master_tok, "lr": args.token_lr, "base_lr": args.token_lr, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.95),
    )

    micro_per_epoch = len(train_loader)
    steps_per_epoch_exact = micro_per_epoch / float(args.grad_accum)
    if args.smoke_steps > 0:
        total_opt_steps = int(args.smoke_steps)
        ckpt_steps: set[int] = set()
    else:
        total_opt_steps = max(1, int(round(steps_per_epoch_exact * args.epochs)))
        ckpt_steps = {
            max(1, int(round(steps_per_epoch_exact * 0.5))),
            max(1, int(round(steps_per_epoch_exact * 1.0))),
            total_opt_steps,
        }
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))
    _log0(
        f"Schedule: micro_per_epoch={micro_per_epoch}, grad_accum={args.grad_accum}, "
        f"total_opt_steps={total_opt_steps}, warmup={warmup_steps}, ckpts={sorted(ckpt_steps)}"
    )

    metrics_path = args.output_dir / "metrics.jsonl"
    if _rank() == 0 and metrics_path.exists():
        metrics_path.unlink()

    def _append_metric(obj: dict[str, Any]) -> None:
        if _rank() == 0:
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    fsdp_model.train()
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    opt_step = 0
    accum_idx = 0
    epoch = 0
    win_loss = 0.0
    win_dec = 0.0
    win_resp = 0.0
    win_kl = 0.0
    win_n = 0
    win_dec_n = 0
    win_resp_n = 0

    while opt_step < total_opt_steps:
        train_sampler.set_epoch(epoch)
        for raw_batch in train_loader:
            if opt_step >= total_opt_steps:
                break
            batch = _move_batch_to_device(raw_batch, device)
            keep = compute_logits_to_keep(batch["decision_labels"], batch["response_labels"])

            # Always execute disable_adapter() on every rank in lockstep so FSDP never deadlocks.
            with torch.no_grad(), fsdp_model.module.disable_adapter():
                ref_logits = _forward_logits(fsdp_model, batch, keep)
            cur_logits = _forward_logits(fsdp_model, batch, keep)

            loss, stats = compute_duplex_loss(
                cur_logits,
                batch["decision_labels"],
                batch["response_labels"],
                ref_logits=ref_logits,
                dec_weight=args.dec_weight,
                resp_weight=args.resp_weight,
                kl_beta=args.kl_beta,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at opt_step={opt_step}: {loss.item()} ({stats})")

            del ref_logits, cur_logits
            (loss / float(args.grad_accum)).backward()
            win_loss += float(loss.detach().item())
            win_dec += float(stats["dec_loss"]) * float(stats["dec_samples"])
            win_dec_n += int(stats["dec_samples"])
            win_resp += float(stats["resp_loss"]) * float(stats["resp_samples"])
            win_kl += float(stats["kl_loss"]) * float(stats["resp_samples"])
            win_resp_n += int(stats["resp_samples"])
            win_n += 1
            accum_idx += 1

            if accum_idx >= args.grad_accum:
                mult = _cosine_lr_mult(opt_step, warmup_steps, total_opt_steps)
                fsdp_model.clip_grad_norm_(args.grad_clip)
                for p, mp in param_pairs:
                    mp.grad = None if p.grad is None else p.grad.detach().float()
                _update_lr(optimizer, mult)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p, mp in param_pairs:
                        p.data.copy_(mp.data.to(p.dtype))
                fsdp_model.zero_grad(set_to_none=True)
                accum_idx = 0
                opt_step += 1

                if opt_step == 1 or opt_step % 10 == 0 or opt_step in ckpt_steps or opt_step == total_opt_steps:
                    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                    ep_prog = float(opt_step) / max(1.0, steps_per_epoch_exact)
                    rec = {
                        "type": "train",
                        "step": opt_step,
                        "epoch": round(ep_prog, 3),
                        "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                        "loss": round(win_loss / max(1, win_n), 5),
                        "dec_loss": round(win_dec / max(1, win_dec_n), 5),
                        "resp_loss": round(win_resp / max(1, win_resp_n), 5),
                        "kl_loss": round(win_kl / max(1, win_resp_n), 5),
                        "peak_vram_mib": round(peak_mib, 1),
                        "elapsed_s": round(time.time() - t_start, 1),
                    }
                    _log0(
                        f"[step {opt_step}/{total_opt_steps} ep={rec['epoch']:.2f}] "
                        f"loss={rec['loss']:.4f} dec={rec['dec_loss']:.4f} "
                        f"resp={rec['resp_loss']:.4f} kl={rec['kl_loss']:.4f} "
                        f"vram={rec['peak_vram_mib']:.0f}MiB"
                    )
                    _append_metric(rec)
                    win_loss = win_dec = win_resp = win_kl = 0.0
                    win_n = win_dec_n = win_resp_n = 0

                if args.smoke_steps == 0 and opt_step in ckpt_steps:
                    ep_tag = f"ep{round(float(opt_step) / steps_per_epoch_exact * 2) * 0.5:.1f}".replace(".", "")
                    ckpt_dir = args.output_dir / f"checkpoint-{ep_tag}-step{opt_step}"
                    delta_stats = _save_adapter_checkpoint(fsdp_model, proc, ckpt_dir, init_anchor)
                    val_stats = _evaluate_val(fsdp_model, val_loader, device, args)
                    val_rec = {"type": "val", "step": opt_step, "ckpt": ckpt_dir.name, **delta_stats, **val_stats}
                    _log0(
                        f"[VAL {ckpt_dir.name}] loss={val_rec['val_loss']:.4f} dec_loss={val_rec['val_dec_loss']:.4f} "
                        f"dec_acc={val_rec['val_dec_acc']:.4f} kl={val_rec['val_kl_loss']:.4f} "
                        f"per_class={val_rec['per_class']} delta={delta_stats}"
                    )
                    _append_metric(val_rec)
        epoch += 1

    if args.smoke_steps > 0:
        ckpt_dir = args.output_dir / "checkpoint-smoke"
        delta_stats = _save_adapter_checkpoint(fsdp_model, proc, ckpt_dir, init_anchor)
        val_rec: dict[str, Any] = {}
        val_loader_smoke = DataLoader(val_ds, batch_size=1, sampler=val_sampler, collate_fn=collator, num_workers=0)
        # Run 4 val batches only to verify eval collective path cleanly
        fsdp_model.eval()
        with torch.no_grad():
            for v_i, raw_b in enumerate(val_loader_smoke):
                if v_i >= 4:
                    break
                b = _move_batch_to_device(raw_b, device)
                k = compute_logits_to_keep(b["decision_labels"], b["response_labels"])
                with fsdp_model.module.disable_adapter():
                    rl = _forward_logits(fsdp_model, b, k)
                cl = _forward_logits(fsdp_model, b, k)
                lv, _ = compute_duplex_loss(cl, b["decision_labels"], b["response_labels"], ref_logits=rl)
                val_rec[f"val_b{v_i}"] = round(float(lv.item()), 4)
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        _log0(f"[SMOKE PASS] ckpt={ckpt_dir} delta={delta_stats} peak_vram_mib={peak_mib:.1f} {val_rec}")
        _append_metric({"type": "smoke_done", "peak_vram_mib": round(peak_mib, 1), **delta_stats, **val_rec})

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
