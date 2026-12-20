"""Train a regularized 6-member GRU LISTENING probe on runtime-aligned features."""

from __future__ import annotations

import argparse
import glob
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
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex.probe import CONFIG_FILE, WEIGHTS_FILE, OptionCProbe

IGNORE = -100


class GRUProbeMember(nn.Module):
    def __init__(
        self,
        d_in: int = 7680,
        hidden: int = 128,
        n_classes: int = 3,
        drop_in: float = 0.4,
        drop_h: float = 0.2,
        noise_rel: float = 0.05,
    ) -> None:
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


def _strip_full_suffix(cid: str) -> str:
    return cid[:-6] if cid.endswith("__full") else cid


def _base_lookup_ids(cid: str) -> list[str]:
    raw = _strip_full_suffix(cid)
    out = [raw]
    for prefix in ("div__", "v4__"):
        if raw.startswith(prefix):
            out.append(raw[len(prefix) :])
    return out


def _timing_from_jsonl_row(row: dict[str, Any]) -> tuple[float, float]:
    meta = row.get("meta") or {}
    spans = meta.get("spans")
    if "lead_in_ms" not in meta and spans is not None:
        if not spans:
            return 0.0, -1.0
        return float(spans[0][0]), float(spans[-1][1])
    lead = float(meta.get("lead_in_ms") or 0.0)
    sdur = float(meta.get("speech_dur_ms") or 0.0)
    if sdur > 0.0:
        return lead, lead + sdur
    total = float(meta.get("total_ms") or 0.0)
    return lead, max(0.0, total - float(meta.get("measured_pause_ms") or 0.0))


def load_jsonl_metadata(paths: list[Path]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for path in paths:
        if not path or not Path(path).is_file():
            continue
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["id"])] = _timing_from_jsonl_row(row)
    return out


def load_shard_dir(paths: list[Path], meta_lookup: dict[str, tuple[float, float]] | None = None) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    meta_lookup = meta_lookup or {}
    for npz_path in paths:
        meta = json.loads(npz_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as z:
            for cid, info in meta.items():
                X = z[f"{cid}__X"].astype(np.float32)
                y = z[f"{cid}__y"].astype(np.int64)
                row = {"id": cid, "X": X, "y": y, **info}
                row.setdefault("prompt_id", None)
                row.setdefault("orig_id", _strip_full_suffix(cid))
                row.setdefault("prefix_len", 0)
                row.setdefault("onset_tick", int(row.get("onset_idx", 0) or 0))
                for key in ("lead_in_ms", "speech_end_ms"):
                    if key not in row:
                        for lookup_id in [str(row.get("orig_id") or ""), *_base_lookup_ids(cid)]:
                            if lookup_id in meta_lookup:
                                lead, end = meta_lookup[lookup_id]
                                row["lead_in_ms"] = lead
                                row["speech_end_ms"] = end
                                break
                        else:
                            row[key] = 0.0 if key == "lead_in_ms" else -1.0
                row["bweight"] = make_boundary_weight(row)
                clips.append(row)
    return clips


def make_boundary_weight(c: dict[str, Any], hard_listen_weight: float = 1.0) -> np.ndarray:
    y = c["y"]
    w = np.ones(y.shape[0], dtype=np.float32)
    cat = str(c.get("category", ""))
    if cat in ("speak", "tofulive"):
        sp = np.flatnonzero(y == 2)
        if sp.size:
            w[sp[:2]] = 2.5
    if cat == "listen":
        end_ms = float(c.get("speech_end_ms") or -1.0)
        if end_ms > 0.0:
            prefix_len = int(c.get("prefix_len") or 0)
            onset_tick = int(c.get("onset_tick") or c.get("onset_idx") or 0)
            for idx in np.flatnonzero(y == 1):
                t_ms = (onset_tick + (int(idx) - prefix_len) + 1) * 240.0
                if t_ms > end_ms:
                    w[idx] = 3.0
    if str(c.get("subtype", "")) in ("listen_gap_clean", "listen_gap_v5", "listen_long20s", "listen_pause") and hard_listen_weight != 1.0:
        w[y == 1] *= hard_listen_weight
    return w


def apply_hard_listen_weight(clips: list[dict[str, Any]], weight: float) -> None:
    for c in clips:
        c["bweight"] = make_boundary_weight(c, hard_listen_weight=weight)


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


def cropped_clip(c: dict[str, Any], rng: np.random.Generator, prob: float, crop_min: int, crop_max: int) -> dict[str, Any]:
    T = int(c["X"].shape[0])
    if prob <= 0.0 or str(c.get("category", "")) != "listen" or T <= 25 or rng.random() >= prob:
        return c
    hi = min(crop_max, T)
    lo = min(crop_min, hi)
    L = int(rng.integers(lo, hi + 1))
    s = int(rng.integers(0, T - L + 1))
    out = dict(c)
    out["X"] = c["X"][s : s + L]
    out["y"] = c["y"][s : s + L]
    out["bweight"] = c["bweight"][s : s + L]
    return out


def make_train_batches(
    train_clips: list[dict[str, Any]],
    batch_size: int,
    rng: np.random.Generator,
    crop_prob: float,
    crop_min: int,
    crop_max: int,
) -> list[list[dict[str, Any]]]:
    order = rng.permutation(len(train_clips))
    items = [cropped_clip(train_clips[int(i)], rng, crop_prob, crop_min, crop_max) for i in order]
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
    boundary_weight: bool,
    prompt_offsets: np.ndarray | None,
    use_prompt_shift: bool,
    shift: float,
    listen_crop_prob: float,
    listen_crop_min: int,
    listen_crop_max: int,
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
        batches = make_train_batches(train_clips, batch_size, rng, listen_crop_prob, listen_crop_min, listen_crop_max)
        for batch in batches:
            X, y, bw = collate_batch(batch, device)
            prompt_shift = None
            if offsets_t is not None:
                b = X.shape[0]
                n_prompts = offsets_t.shape[0]
                coef = torch.randn(b, n_prompts, device=device) * (torch.rand(b, n_prompts, device=device) < (3.0 / n_prompts)).float()
                prompt_shift = (shift * (coef @ offsets_t))[:, None, :]
            logits = model(X, prompt_shift=prompt_shift)
            losses = F.cross_entropy(
                logits.reshape(-1, 3),
                y.reshape(-1),
                weight=class_weights,
                ignore_index=IGNORE,
                label_smoothing=label_smoothing,
                reduction="none",
            )
            valid = y.reshape(-1) != IGNORE
            weights = bw.reshape(-1)[valid] if boundary_weight else torch.ones_like(bw.reshape(-1)[valid])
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
                batch = val_clips[start : start + batch_size]
                X, y, _ = collate_batch(batch, device)
                logits = model(X)
                val_losses.append(
                    float(F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1), weight=class_weights, ignore_index=IGNORE).item())
                )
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


def eval_clip_metrics(logprobs: list[np.ndarray], clips: list[dict[str, Any]], idle_bias: float, speak_bias: float, alpha: float) -> dict[str, float]:
    bias = np.array([idle_bias, 0.0, speak_bias], dtype=np.float32)
    speak_hit = speak_tot = 0
    mid_err = mid_tot = 0
    idle_err = idle_tot = 0
    lat_ticks: list[float] = []
    for lp, c in zip(logprobs, clips):
        scores = np.empty_like(lp)
        prev = None
        for t in range(lp.shape[0]):
            cur = lp[t] if prev is None or alpha >= 1.0 else (alpha * lp[t] + (1.0 - alpha) * prev)
            prev = cur
            scores[t] = cur
        decs = np.argmax(scores + bias[None, :], axis=-1)
        cat = c["category"]
        if cat == "idle":
            idle_tot += 1
            idle_err += int((decs == 2).any())
        elif cat == "listen":
            mid_tot += 1
            mid_err += int((decs == 2).any())
        else:
            speak_tot += 1
            sp = np.where(decs == 2)[0]
            if sp.size > 0:
                speak_hit += 1
                end_idx = int(c.get("end_idx", -1))
                if end_idx >= 0:
                    lat_ticks.append(max(0.0, float(sp[0] - end_idx)))
    sr = speak_hit / max(1, speak_tot)
    me = mid_err / max(1, mid_tot)
    ie = idle_err / max(1, idle_tot)
    med_ms = float(np.median(lat_ticks) * 240.0) if lat_ticks else 9999.0
    obj = sr - 2.0 * max(0.0, me - 0.05) - 0.5 * me - 5.0 * ie - 0.0003 * max(0.0, med_ms - 240.0)
    return {"speak_recall": round(sr, 4), "mid_err": round(me, 4), "idle_err": round(ie, 4), "speak_lat_ms": round(med_ms, 1), "objective": round(obj, 4)}


def eval_onset_idle_rate(logprobs: list[np.ndarray], clips: list[dict[str, Any]], idle_bias: float, speak_bias: float, alpha: float) -> float:
    bias = np.array([idle_bias, 0.0, speak_bias], dtype=np.float32)
    idle_hits = total = 0
    for lp, c in zip(logprobs, clips):
        if c["category"] == "idle":
            continue
        oi = int(c.get("onset_idx", 0))
        if oi < 0 or oi >= lp.shape[0]:
            continue
        scores = np.empty_like(lp)
        prev = None
        for t in range(lp.shape[0]):
            cur = lp[t] if prev is None or alpha >= 1.0 else (alpha * lp[t] + (1.0 - alpha) * prev)
            prev = cur
            scores[t] = cur
        decs = np.argmax(scores + bias[None, :], axis=-1)
        for t in range(oi, min(lp.shape[0], oi + 2)):
            total += 1
            idle_hits += int(decs[t] == 0)
    return idle_hits / max(1, total)


def export_bundle(
    models: list[GRUProbeMember],
    base_bundle_dir: Path,
    out_dir: Path,
    cal: dict[str, Any],
    hidden: int,
) -> float:
    base_cfg = json.loads((base_bundle_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    with np.load(base_bundle_dir / WEIGHTS_FILE, allow_pickle=False) as bz:
        for k in bz.files:
            if k.startswith("playing."):
                arrays[k] = bz[k].astype(np.float32)
    specs = []
    for i, m in enumerate(models):
        specs.append({"arch": "gru", "norm": "ln", "hidden": hidden})
        for k, v in m.state_dict().items():
            arrays[f"listening.{i}.{k}"] = v.detach().cpu().numpy().astype(np.float32)
    cfg = {
        "version": 1,
        "feature_mode": "pool6_mean_last",
        "embedding_dim": 3840,
        "listening_bias": {"ACT_IDLE": float(cal["idle_bias"]), "ACT_LISTEN": 0.0, "ACT_SPEAK": float(cal["speak_bias"])},
        "playing_bias": base_cfg["playing_bias"],
        "logit_ema_alpha_listening": float(cal["alpha"]),
        "logit_ema_alpha_playing": float(base_cfg["logit_ema_alpha_playing"]),
        "hysteresis": base_cfg["hysteresis"],
        "heads": {
            "listening": {
                "architecture": "ensemble",
                "classes": ["ACT_IDLE", "ACT_LISTEN", "ACT_SPEAK"],
                "reserved_classes": ["ACT_BACKCHANNEL"],
                "members": specs,
            },
            "playing": base_cfg["heads"]["playing"],
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / WEIGHTS_FILE, **arrays)
    (out_dir / CONFIG_FILE).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    probe = OptionCProbe(out_dir)
    rng = np.random.default_rng(123)
    frames = (2.0 * rng.standard_normal((24, 6, 3840))).astype(np.float32)
    probe.reset_state("listening")
    from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK
    got = np.stack([[s[tid] for tid in (ACT_IDLE, ACT_LISTEN, ACT_SPEAK)] for f in frames for s in (probe.step("listening", f),)])
    pooled = np.stack([np.concatenate([f.mean(0), f[-1]]) for f in frames]).astype(np.float32)
    x_t = torch.from_numpy(pooled[None])
    with torch.no_grad():
        want = (sum(F.log_softmax(m.cpu()(x_t)[0], dim=-1) for m in models) / len(models)).numpy()
    max_diff = float(np.abs(got - want).max())
    if max_diff > 1e-4:
        raise RuntimeError(f"PyTorch vs NumPy parity failed: max_diff={max_diff}")
    return max_diff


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


def ambient_echo_ids(path: Path) -> set[str]:
    ids = set()
    if not path or not path.is_file():
        return ids
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "環境音や無音には反応せず待機" in str(row.get("system_text") or ""):
            ids.add(str(row["id"]))
    return ids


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
    ap.add_argument("--dataset-meta-jsonl", nargs="*", type=Path, default=[])
    ap.add_argument("--exclude-ambient-echo-from", type=Path, default=None)
    ap.add_argument("--class-weight-mode", choices=["sqrt", "fixed"], default="sqrt")
    ap.add_argument("--boundary-weight", dest="boundary_weight", action="store_true", default=True)
    ap.add_argument("--no-boundary-weight", dest="boundary_weight", action="store_false")
    ap.add_argument("--hard-listen-weight", type=float, default=1.0)
    ap.add_argument("--max-v4-speak-dur-ms", type=float, default=None)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--listen-crop-prob", type=float, default=0.0)
    ap.add_argument("--listen-crop-min", type=int, default=10)
    ap.add_argument("--listen-crop-max", type=int, default=36)
    ap.add_argument("--n-members", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--drop-in", type=float, default=0.4)
    ap.add_argument("--drop-h", type=float, default=0.2)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--noise-rel", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    if args.dropout is not None:
        args.drop_in = args.dropout
        args.drop_h = args.dropout

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_paths = resolve_specs(args.train_globs)
    val_paths = resolve_specs(args.val_globs)
    meta_lookup = load_jsonl_metadata(args.dataset_meta_jsonl)
    train_clips = load_shard_dir(train_paths, meta_lookup)
    val_clips = load_shard_dir(val_paths, meta_lookup)

    excluded = ambient_echo_ids(args.exclude_ambient_echo_from) if args.exclude_ambient_echo_from else set()
    if excluded:
        before = len(train_clips)
        train_clips = [
            c
            for c in train_clips
            if not (
                c.get("prompt_id") is None
                and any(x in excluded for x in [str(c.get("orig_id") or ""), str(c["id"]), *_base_lookup_ids(str(c["id"]))])
            )
        ]
        print(f"Excluded {before - len(train_clips)} AMBIENT_ECHO legacy-prompt train clips", flush=True)

    if args.max_v4_speak_dur_ms is not None:
        before = len(train_clips)
        if args.max_v4_speak_dur_ms <= 0.0:
            train_clips = [c for c in train_clips if c.get("subtype") != "listen_pause"]
        else:
            train_clips = [
                c
                for c in train_clips
                if not (
                    c.get("subtype") == "listen_pause"
                    and float(c.get("speech_end_ms") or 0.0) - float(c.get("lead_in_ms") or 0.0)
                    > args.max_v4_speak_dur_ms
                )
            ]
        print(f"Excluded {before - len(train_clips)} long listen_pause train clips", flush=True)

    if not train_clips or not val_clips:
        raise RuntimeError(f"No clips loaded: train={len(train_clips)} val={len(val_clips)}")
    if args.hard_listen_weight != 1.0:
        apply_hard_listen_weight(train_clips, args.hard_listen_weight)
    if not args.boundary_weight:
        for c in train_clips:
            c["bweight"] = np.ones_like(c["bweight"])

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
            seed=202600 + i * 17,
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
            boundary_weight=args.boundary_weight,
            prompt_offsets=prompt_offsets,
            use_prompt_shift=i < shifted_members,
            shift=args.shift,
            listen_crop_prob=args.listen_crop_prob,
            listen_crop_min=args.listen_crop_min,
            listen_crop_max=args.listen_crop_max,
            device=device,
        )
        models.append(m)
        member_logs.append(info)
        print(f"Member {i}: {info}", flush=True)

    val_lps = predict_logprobs(models, val_clips, device)
    best_cal: dict[str, Any] | None = None
    best_score = -1e9
    for idle_b in (0.5, 1.0, 1.5, 2.0, 2.5):
        for speak_b in (-0.5, -0.25, 0.0, 0.25, 0.5):
            for alpha in (0.6, 0.7, 0.85, 1.0):
                met = eval_clip_metrics(val_lps, val_clips, idle_b, speak_b, alpha)
                oir = eval_onset_idle_rate(val_lps, val_clips, idle_b, speak_b, alpha)
                score = met["objective"] - 0.5 * oir
                if score > best_score:
                    best_score = score
                    best_cal = {
                        "idle_bias": idle_b,
                        "speak_bias": speak_b,
                        "alpha": alpha,
                        "onset_idle_rate": round(oir, 4),
                        **met,
                        "selection_score": round(score, 4),
                    }

    assert best_cal is not None
    print(f"Best calibration on val: {best_cal}", flush=True)
    max_diff = export_bundle(models, args.base_bundle, args.out_dir, best_cal, args.hidden)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_train": len(train_clips),
        "n_val": len(val_clips),
        "class_weights": [round(float(x), 6) for x in cw],
        "class_counts": [int(x) for x in counts],
        "n_prompt_offsets": n_prompt_offsets,
        "args": jsonable_args(args),
        "members": member_logs,
        "calibration": best_cal,
        "parity_max_abs_diff": max_diff,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
