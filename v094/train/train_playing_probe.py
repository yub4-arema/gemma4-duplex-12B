"""Train a regularized 6-member GRU PLAYING probe on runtime-aligned features."""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex.probe import CONFIG_FILE, WEIGHTS_FILE, OptionCProbe
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_YIELD

IGNORE = -100


class GRUProbeMember(nn.Module):
    def __init__(self, d_in: int = 7680, hidden: int = 128, n_classes: int = 3, drop_in: float = 0.4, drop_h: float = 0.2, noise_rel: float = 0.05) -> None:
        super().__init__()
        self.d_in = d_in
        self.hidden = hidden
        self.drop_in = drop_in
        self.drop_h = drop_h
        self.noise_rel = noise_rel
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor, prompt_shift: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        blocks = x.view(b, t, 2, d // 2)
        blocks = F.layer_norm(blocks, (d // 2,))
        h = blocks.reshape(b, t, d)
        if prompt_shift is not None:
            h = h + prompt_shift
        if self.training:
            if self.noise_rel > 0.0:
                h = h + torch.randn_like(h) * self.noise_rel
            if self.drop_in > 0.0:
                h = F.dropout(h, p=self.drop_in, training=True)
        h = F.gelu(self.body(h))
        if self.training and self.drop_h > 0.0:
            h = F.dropout(h, p=self.drop_h, training=True)
        out, _ = self.gru(h)
        if self.training and self.drop_h > 0.0:
            out = F.dropout(out, p=self.drop_h, training=True)
        return self.head(out)


def make_playing_labels(c: dict[str, Any], t_ms: np.ndarray, ignore_onset_ms: float, onset_label_mode: str) -> np.ndarray:
    cat = str(c.get("category", ""))
    y = np.zeros(len(t_ms), dtype=np.int64)
    if cat == "idle":
        return y
    spans = c.get("spans")
    if spans is not None:
        if not spans:
            return y
        barge_spans = [(float(a), float(b)) for a, b, k in spans if k == "barge"]
        bc_spans = [(float(a), float(b)) for a, b, k in spans if k != "barge"]
        a0 = min((a for a, _ in barge_spans), default=None)
        onset_value = IGNORE if onset_label_mode == "ignore" else 1
        for i, t in enumerate(t_ms):
            t = float(t)
            if a0 is not None and t >= a0 + ignore_onset_ms:
                y[i] = 2
            elif a0 is not None and a0 < t < a0 + ignore_onset_ms:
                y[i] = onset_value
            elif any(a < t <= b + 480.0 for a, b in bc_spans):
                y[i] = 1
            else:
                y[i] = 0
        return y

    lead = float(c.get("lead_in_ms") or 0.0)
    sdur = float(c.get("speech_dur_ms") or 0.0)
    for i, tv in enumerate(t_ms):
        t = float(tv)
        if cat == "play_listen":
            if t <= lead:
                y[i] = 0
                continue
            end = lead + sdur
            y[i] = 0 if sdur > 0.0 and t > end + 480.0 else 1
        elif cat == "yield":
            dt = t - lead
            if dt >= ignore_onset_ms:
                y[i] = 2
            elif 0.0 < dt < ignore_onset_ms:
                y[i] = IGNORE if onset_label_mode == "ignore" else 1
            else:
                y[i] = 0
    return y


def _barge_bounds(c: dict[str, Any]) -> tuple[float, float]:
    spans = c.get("spans") or []
    barge = [(float(a), float(b)) for a, b, k in spans if k == "barge"]
    if barge:
        return barge[0]
    lead = float(c.get("lead_in_ms") or 0.0)
    return lead, lead + float(c.get("speech_dur_ms") or 0.0)


def make_playing_weight(
    c: dict[str, Any],
    t_ms: np.ndarray,
    y: np.ndarray,
    ignore_onset_ms: float,
    early_yield_weight: float,
    hard_bc_weight: float,
) -> np.ndarray:
    w = np.ones(len(t_ms), dtype=np.float32)
    w[y == IGNORE] = 0.0
    cat = str(c.get("category", ""))
    subtype = str(c.get("subtype", ""))
    if cat == "yield":
        lead_b, end_b = _barge_bounds(c)
        tt = t_ms.astype(np.float32)
        w[(y == 2) & (tt <= end_b + 240.0)] = 2.0
        dt = tt - np.float32(lead_b)
        w[(y == 2) & (dt >= ignore_onset_ms) & (dt <= 720.0)] = float(early_yield_weight)
        if subtype == "bc_then_barge":
            w[(y == 1) & (tt < lead_b)] = float(hard_bc_weight)
    if subtype in ("play_bc_long", "bc_only"):
        w[y == 1] = float(hard_bc_weight)
    return w


def load_shard_dir(paths: list[Path], ignore_onset_ms: float, onset_label_mode: str, early_yield_weight: float, hard_bc_weight: float, quiet_weight: float = 1.0) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    for npz_path in paths:
        sidecar_path = npz_path.with_suffix(".meta.json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.is_file() else {}
        with np.load(npz_path, allow_pickle=False) as z:
            for key in sorted(z.files):
                if not key.endswith("__mean6"):
                    continue
                cid = key[: -len("__mean6")]
                if cid in sidecar:
                    info = dict(sidecar[cid])
                else:
                    raw = z[f"{cid}__clip_meta_json"]
                    info = json.loads(str(raw.item() if hasattr(raw, "item") else raw))
                mean6 = z[key].astype(np.float32)
                last1 = z[f"{cid}__last1"].astype(np.float32)
                X = np.concatenate([mean6, last1], axis=1).astype(np.float32)
                if f"{cid}__t_ms" in z.files:
                    t_ms = z[f"{cid}__t_ms"].astype(np.float32)
                else:
                    t_ms = (np.arange(X.shape[0], dtype=np.float32) + 1.0) * 240.0
                y = make_playing_labels(info, t_ms, ignore_onset_ms, onset_label_mode)
                if str(info.get("source", "")).startswith("quiet") and quiet_weight <= 0.0:
                    continue
                row = {"id": cid, "X": X, "t_ms": t_ms, "y": y, **info}
                bw = make_playing_weight(row, t_ms, y, ignore_onset_ms, early_yield_weight, hard_bc_weight)
                if str(info.get("source", "")).startswith("quiet") and quiet_weight != 1.0:
                    bw = bw * np.float32(quiet_weight)
                row["bweight"] = bw
                clips.append(row)
    return clips


def collate_batch(batch: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(c["X"].shape[0] for c in batch)
    d = batch[0]["X"].shape[1]
    X = np.zeros((len(batch), max_t, d), dtype=np.float32)
    y = np.full((len(batch), max_t), IGNORE, dtype=np.int64)
    bw = np.zeros((len(batch), max_t), dtype=np.float32)
    for i, c in enumerate(batch):
        t = c["X"].shape[0]
        X[i, :t] = c["X"]
        y[i, :t] = c["y"]
        bw[i, :t] = c["bweight"]
    return torch.from_numpy(X).to(device), torch.from_numpy(y).to(device), torch.from_numpy(bw).to(device)


def ln_features_np(X: np.ndarray) -> np.ndarray:
    z = X.reshape(X.shape[0], 2, X.shape[1] // 2).astype(np.float32)
    z = z - z.mean(axis=-1, keepdims=True)
    z = z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + 1e-5)
    return z.reshape(X.shape[0], X.shape[1])


def compute_prompt_offsets(train_clips: list[dict[str, Any]]) -> tuple[np.ndarray | None, int]:
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    d = int(train_clips[0]["X"].shape[1]) if train_clips else 7680
    for c in train_clips:
        pid = c.get("prompt_id")
        if pid is None:
            continue
        mask = c["y"] == 0
        n = int(mask.sum())
        if n == 0:
            continue
        pid = int(pid)
        feats = ln_features_np(c["X"])
        if pid not in sums:
            sums[pid] = np.zeros(d, dtype=np.float64)
            counts[pid] = 0
        sums[pid] += feats[mask].sum(axis=0, dtype=np.float64)
        counts[pid] += n
    means = {pid: sums[pid] / counts[pid] for pid in sums if counts[pid] >= 30}
    if len(means) < 2:
        return None, 0
    global_mean = np.stack(list(means.values())).mean(axis=0)
    n_prompts = max(means) + 1
    offsets = np.zeros((n_prompts, d), dtype=np.float32)
    used = 0
    for pid, mean in means.items():
        offsets[pid] = (mean - global_mean).astype(np.float32)
        used += 1
    return offsets, used


def make_train_batches(train_clips: list[dict[str, Any]], batch_size: int, rng: np.random.Generator) -> list[list[dict[str, Any]]]:
    order = rng.permutation(len(train_clips))
    items = [train_clips[int(i)] for i in order]
    lens = np.array([c["X"].shape[0] for c in items], dtype=np.float32)
    jitter = lens * rng.uniform(0.8, 1.25, size=len(items))
    sorted_items = [items[int(i)] for i in np.argsort(jitter)]
    batches = [sorted_items[i : i + batch_size] for i in range(0, len(sorted_items), batch_size)]
    batch_order = rng.permutation(len(batches))
    return [batches[int(i)] for i in batch_order]


def train_one_member(
    train_clips: list[dict[str, Any]],
    val_clips: list[dict[str, Any]],
    seed: int,
    *,
    hidden: int,
    drop_in: float,
    drop_h: float,
    noise_rel: float,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    epochs: int,
    patience: int,
    batch_size: int,
    class_weights: torch.Tensor,
    prompt_offsets: np.ndarray | None,
    use_prompt_shift: bool,
    shift: float,
    device: torch.device,
) -> tuple[GRUProbeMember, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = train_clips[0]["X"].shape[1]
    model = GRUProbeMember(d_in=d_in, hidden=hidden, drop_in=drop_in, drop_h=drop_h, noise_rel=noise_rel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    offsets_t = None
    if use_prompt_shift and prompt_offsets is not None and shift != 0.0:
        offsets_t = torch.from_numpy(prompt_offsets).to(device)

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    stale = 0
    for ep in range(1, epochs + 1):
        model.train()
        for batch in make_train_batches(train_clips, batch_size, rng):
            X, y, bw = collate_batch(batch, device)
            prompt_shift = None
            if offsets_t is not None:
                b = X.shape[0]
                n_prompts = offsets_t.shape[0]
                coef = torch.randn(b, n_prompts, device=device) * (torch.rand(b, n_prompts, device=device) < (3.0 / n_prompts)).float()
                prompt_shift = (shift * (coef @ offsets_t))[:, None, :]
            logits = model(X, prompt_shift=prompt_shift)
            y_flat = y.reshape(-1)
            losses = F.cross_entropy(
                logits.reshape(-1, 3),
                y_flat,
                ignore_index=IGNORE,
                label_smoothing=label_smoothing,
                reduction="none",
            )
            valid = y_flat != IGNORE
            weights = class_weights[y_flat[valid]] * bw.reshape(-1)[valid]
            loss = (losses[valid] * weights).sum() / weights.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for start in range(0, len(val_clips), batch_size):
                X, y, _ = collate_batch(val_clips[start : start + batch_size], device)
                logits = model(X)
                val_losses.append(float(F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1), weight=class_weights, ignore_index=IGNORE).item()))
        vloss = float(np.mean(val_losses))
        if vloss < best_val_loss - 1e-4:
            best_val_loss = vloss
            best_epoch = ep
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {"seed": seed, "best_epoch": best_epoch, "best_val_loss": round(best_val_loss, 5), "prompt_shift": bool(offsets_t is not None)}


@torch.no_grad()
def predict_logprobs(models: list[GRUProbeMember], clips: list[dict[str, Any]], device: torch.device) -> list[np.ndarray]:
    for m in models:
        m.eval()
    out: list[np.ndarray] = []
    for c in clips:
        x = torch.from_numpy(c["X"][None]).to(device)
        lp = sum(F.log_softmax(m(x)[0], dim=-1) for m in models) / len(models)
        out.append(lp.cpu().numpy())
    return out


def eval_playing_metrics(logprobs: list[np.ndarray], clips: list[dict[str, Any]]) -> dict[str, float]:
    bias = np.array([1.0, 0.0, -0.5], dtype=np.float32)
    yield_hit = yield_tot = 0
    bc_pass = bc_tot = 0
    idle_fp = idle_tot = 0
    lat_ms: list[float] = []
    for lp, c in zip(logprobs, clips):
        decs = np.argmax(lp + bias[None, :], axis=-1)
        cat = str(c.get("category", ""))
        if cat == "yield":
            yield_tot += 1
            sp = np.where(decs == 2)[0]
            if sp.size:
                yield_hit += 1
                lead, _ = _barge_bounds(c)
                lat_ms.append(max(0.0, float(c["t_ms"][sp[0]]) - lead))
        elif cat == "play_listen":
            bc_tot += 1
            bc_pass += int(not (decs == 2).any())
        elif cat == "idle":
            idle_tot += 1
            idle_fp += int((decs == 2).any())
    return {
        "yield_recall": round(yield_hit / max(1, yield_tot), 4),
        "yield_latency_ms": round(float(np.median(lat_ms)), 1) if lat_ms else None,
        "backchannel_passthrough": round(bc_pass / max(1, bc_tot), 4),
        "idle_false_yield": round(idle_fp / max(1, idle_tot), 4),
    }


def _arrays_sha256(arrays: dict[str, np.ndarray], prefix: str) -> str:
    h = hashlib.sha256()
    for key in sorted(k for k in arrays if k.startswith(prefix)):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode("utf-8"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(str(tuple(a.shape)).encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def export_bundle(models: list[GRUProbeMember], base_bundle_dir: Path, out_dir: Path, hidden: int) -> tuple[float, str, str]:
    base_cfg = json.loads((base_bundle_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    base_arrays: dict[str, np.ndarray] = {}
    with np.load(base_bundle_dir / WEIGHTS_FILE, allow_pickle=False) as bz:
        for k in bz.files:
            base_arrays[k] = bz[k]
    base_listening_sha = _arrays_sha256(base_arrays, "listening.")
    arrays: dict[str, np.ndarray] = {k: base_arrays[k].copy() for k in base_arrays if k.startswith("listening.")}
    specs = []
    for i, m in enumerate(models):
        specs.append({"arch": "gru", "norm": "ln", "hidden": hidden})
        for k, v in m.state_dict().items():
            arrays[f"playing.{i}.{k}"] = v.detach().cpu().numpy().astype(np.float32)
    cfg = {
        "version": 1,
        "feature_mode": base_cfg["feature_mode"],
        "embedding_dim": base_cfg["embedding_dim"],
        "listening_bias": copy.deepcopy(base_cfg["listening_bias"]),
        "playing_bias": {"ACT_IDLE": 1.0, "ACT_LISTEN": 0.0, "ACT_YIELD": -0.5},
        "logit_ema_alpha_listening": copy.deepcopy(base_cfg["logit_ema_alpha_listening"]),
        "logit_ema_alpha_playing": 1.0,
        "hysteresis": copy.deepcopy(base_cfg["hysteresis"]),
        "heads": {
            "listening": copy.deepcopy(base_cfg["heads"]["listening"]),
            "playing": {
                "architecture": "ensemble",
                "classes": ["ACT_IDLE", "ACT_LISTEN", "ACT_YIELD"],
                "reserved_classes": [],
                "members": specs,
            },
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / WEIGHTS_FILE, **arrays)
    (out_dir / CONFIG_FILE).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    out_listening_sha = _arrays_sha256(arrays, "listening.")
    if out_listening_sha != base_listening_sha:
        raise RuntimeError("listening weights changed during export")

    probe = OptionCProbe(out_dir)
    rng = np.random.default_rng(123)
    frames = (2.0 * rng.standard_normal((24, 6, 3840))).astype(np.float32)
    probe.reset_state("playing")
    got = np.stack([[s[tid] for tid in (ACT_IDLE, ACT_LISTEN, ACT_YIELD)] for f in frames for s in (probe.step("playing", f),)])
    pooled = np.stack([np.concatenate([f.mean(0), f[-1]]) for f in frames]).astype(np.float32)
    x_t = torch.from_numpy(pooled[None])
    with torch.no_grad():
        want = (sum(F.log_softmax(m.cpu()(x_t)[0], dim=-1) for m in models) / len(models)).numpy()
    max_diff = float(np.abs(got - want).max())
    if max_diff > 1e-4:
        raise RuntimeError(f"PyTorch vs NumPy parity failed: max_diff={max_diff}")
    return max_diff, base_listening_sha, out_listening_sha


def resolve_specs(specs: list[str]) -> list[Path]:
    out: list[Path] = []
    seen = set()
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            matches = sorted(p.glob("*.npz"))
        elif p.is_file():
            matches = [p]
        else:
            matches = [Path(x) for x in sorted(glob.glob(spec))]
        for m in matches:
            rp = str(m.resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(m)
    return out


def jsonable_args(args: argparse.Namespace) -> dict[str, Any]:
    out = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            out[k] = str(v)
        elif isinstance(v, list):
            out[k] = [str(x) for x in v]
        else:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-glob", "--train-globs", dest="train_globs", nargs="+", required=True)
    ap.add_argument("--val-glob", "--val-globs", dest="val_globs", nargs="+", required=True)
    ap.add_argument("--base-bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--class-weight-mode", choices=["sqrt", "fixed"], default="sqrt")
    ap.add_argument("--onset-label-mode", choices=["ignore", "listen"], required=True)
    ap.add_argument("--ignore-onset-ms", type=float, required=True)
    ap.add_argument("--early-yield-weight", type=float, required=True)
    ap.add_argument("--hard-bc-weight", type=float, required=True)
    ap.add_argument("--quiet-weight", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--n-members", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--drop-in", type=float, default=0.4)
    ap.add_argument("--drop-h", type=float, default=0.2)
    ap.add_argument("--noise-rel", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_paths = resolve_specs(args.train_globs)
    val_paths = resolve_specs(args.val_globs)
    train_clips = load_shard_dir(train_paths, args.ignore_onset_ms, args.onset_label_mode, args.early_yield_weight, args.hard_bc_weight, quiet_weight=args.quiet_weight)
    val_clips = load_shard_dir(val_paths, args.ignore_onset_ms, args.onset_label_mode, args.early_yield_weight, args.hard_bc_weight)
    if not train_clips or not val_clips:
        raise RuntimeError(f"No clips loaded: train={len(train_clips)} val={len(val_clips)}")

    valid_labels = np.concatenate([c["y"][c["y"] >= 0] for c in train_clips])
    if args.class_weight_mode == "sqrt":
        counts = torch.bincount(torch.from_numpy(valid_labels), minlength=3).float()
        cw = (counts.sum() / counts.clamp(min=1.0)).sqrt()
        cw = cw / cw.mean()
    else:
        counts = torch.zeros(3)
        cw = torch.tensor([1.0, 1.0, 1.25])
    class_weights = cw.to(device)
    prompt_offsets, n_prompt_offsets = compute_prompt_offsets(train_clips)
    print(
        f"Loaded train={len(train_clips)} val={len(val_clips)} shards={len(train_paths)}/{len(val_paths)} "
        f"class_weights={[round(float(x), 4) for x in cw]} prompt_offsets={n_prompt_offsets} device={device}",
        flush=True,
    )

    models: list[GRUProbeMember] = []
    member_logs = []
    shifted_members = args.n_members // 2
    for i in range(args.n_members):
        m, info = train_one_member(
            train_clips,
            val_clips,
            seed=202700 + i * 17,
            hidden=args.hidden,
            drop_in=args.drop_in,
            drop_h=args.drop_h,
            noise_rel=args.noise_rel,
            lr=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            class_weights=class_weights,
            prompt_offsets=prompt_offsets,
            use_prompt_shift=i < shifted_members,
            shift=args.shift,
            device=device,
        )
        models.append(m)
        member_logs.append(info)
        print(f"Member {i}: {info}", flush=True)

    val_lps = predict_logprobs(models, val_clips, device)
    val_metrics = eval_playing_metrics(val_lps, val_clips)
    max_diff, base_listening_sha, out_listening_sha = export_bundle(models, args.base_bundle, args.out_dir, args.hidden)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_train": len(train_clips),
        "n_val": len(val_clips),
        "class_weights": [round(float(x), 6) for x in cw],
        "class_counts": [int(x) for x in counts],
        "n_prompt_offsets": n_prompt_offsets,
        "args": jsonable_args(args),
        "members": member_logs,
        "val_metrics_fixed_bias": val_metrics,
        "parity_max_abs_diff": max_diff,
        "base_listening_sha256": base_listening_sha,
        "output_listening_sha256": out_listening_sha,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
