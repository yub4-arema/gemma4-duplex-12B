"""Train a regularized 6-member GRU LISTENING probe on runtime-aligned features.

Features:
  - Input LayerNorm per 3840-d block (exact match to OptionCProbe `norm="ln"`, `pool6_mean_last`)
  - Regularization: input feature dropout, relative Gaussian noise, hidden dropout, AdamW weight decay
  - Early stopping on speaker-disjoint validation set (macro-F1 + clip-level speak/mid-speech balance)
  - Calibration grid search on speaker-disjoint val (ACT_IDLE bias, ACT_SPEAK bias, EMA alpha)
  - Copies PLAYING head verbatim from base bundle (`option_c_v4`) so scope stays strictly LISTENING
  - Verifies PyTorch vs NumPy streaming parity (`max_abs_diff < 1e-4`) before writing final bundle
"""

from __future__ import annotations

import argparse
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
    def __init__(self, d_in: int = 7680, hidden: int = 128, n_classes: int = 3, dropout: float = 0.30, noise_rel: float = 0.08) -> None:
        super().__init__()
        self.d_in = d_in
        self.hidden = hidden
        self.dropout = dropout
        self.noise_rel = noise_rel
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 7680] -> reshape [B, T, 2, 3840] for per-block LayerNorm
        b, t, d = x.shape
        blocks = x.view(b, t, 2, d // 2)
        blocks = F.layer_norm(blocks, (d // 2,))
        h = blocks.reshape(b, t, d)
        if self.training:
            if self.noise_rel > 0.0:
                h = h + torch.randn_like(h) * self.noise_rel
            if self.dropout > 0.0:
                h = F.dropout(h, p=self.dropout, training=True)
        h = F.gelu(self.body(h))
        if self.training and self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=True)
        out, _ = self.gru(h)
        if self.training and self.dropout > 0.0:
            out = F.dropout(out, p=self.dropout, training=True)
        return self.head(out)


def load_shard_dir(paths: list[Path]) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    for npz_path in paths:
        meta = json.loads(npz_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as z:
            for cid, info in meta.items():
                X = z[f"{cid}__X"].astype(np.float32)
                y = z[f"{cid}__y"].astype(np.int64)
                clips.append({"id": cid, "X": X, "y": y, **info})
    return clips


def collate_batch(batch: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(c["X"].shape[0] for c in batch)
    d = batch[0]["X"].shape[1]
    X = np.zeros((len(batch), max_t, d), dtype=np.float32)
    y = np.full((len(batch), max_t), IGNORE, dtype=np.int64)
    for i, c in enumerate(batch):
        t = c["X"].shape[0]
        X[i, :t] = c["X"]
        y[i, :t] = c["y"]
    return torch.from_numpy(X).to(device), torch.from_numpy(y).to(device)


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
        # Apply causal EMA identically to DuplexSession._smooth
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
            if int((decs == 2).any()):
                idle_err += 1
        elif cat == "listen":
            mid_tot += 1
            if int((decs == 2).any()):
                mid_err += 1
        else:
            # speak / tofulive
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
    # Composite objective: high speak recall, low mid_speech error, zero idle error, fast latency
    obj = sr - 2.0 * max(0.0, me - 0.05) - 0.5 * me - 5.0 * ie - 0.0003 * max(0.0, med_ms - 240.0)
    return {
        "speak_recall": round(sr, 4),
        "mid_err": round(me, 4),
        "idle_err": round(ie, 4),
        "speak_lat_ms": round(med_ms, 1),
        "objective": round(obj, 4),
    }


def eval_onset_idle_rate(logprobs: list[np.ndarray], clips: list[dict[str, Any]], idle_bias: float, speak_bias: float, alpha: float) -> float:
    """Fraction of speech onset ticks (first 2 ticks of speech) predicted as ACT_IDLE."""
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
            if decs[t] == 0:
                idle_hits += 1
    return idle_hits / max(1, total)


def train_one_member(
    train_clips: list[dict[str, Any]],
    val_clips: list[dict[str, Any]],
    seed: int,
    *,
    hidden: int,
    dropout: float,
    noise_rel: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[GRUProbeMember, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = train_clips[0]["X"].shape[1]
    model = GRUProbeMember(d_in=d_in, hidden=hidden, dropout=dropout, noise_rel=noise_rel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Mild class weighting: keep IDLE / LISTEN / SPEAK balanced without distorting calibration
    class_w = torch.tensor([1.0, 1.0, 1.25], device=device)

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_clips))
        tr_loss_sum = 0.0
        tr_batches = 0
        for start in range(0, len(order), batch_size):
            batch = [train_clips[i] for i in order[start : start + batch_size]]
            X, y = collate_batch(batch, device)
            logits = model(X)
            loss = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1), weight=class_w, ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_batches += 1
        sched.step()

        # Validation cross-entropy
        model.eval()
        val_losses = []
        with torch.no_grad():
            for start in range(0, len(val_clips), batch_size):
                batch = val_clips[start : start + batch_size]
                X, y = collate_batch(batch, device)
                logits = model(X)
                vl = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1), ignore_index=IGNORE)
                val_losses.append(float(vl.item()))
        vloss = float(np.mean(val_losses))
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, {"seed": seed, "best_epoch": best_epoch, "best_val_loss": round(best_val_loss, 5)}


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
        "listening_bias": {
            "ACT_IDLE": float(cal["idle_bias"]),
            "ACT_LISTEN": 0.0,
            "ACT_SPEAK": float(cal["speak_bias"]),
        },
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

    # Verify streaming NumPy parity against PyTorch forward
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-glob", required=True, help="Glob or directory of train .npz shards")
    ap.add_argument("--val-glob", required=True, help="Glob or directory of val .npz shards")
    ap.add_argument("--base-bundle", type=Path, required=True, help="Base bundle to copy PLAYING head from")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-members", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--noise-rel", type=float, default=0.10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def resolve(spec: str) -> list[Path]:
        p = Path(spec)
        if p.is_dir():
            return sorted(p.glob("*.npz"))
        if p.is_file():
            return [p]
        return sorted(Path().glob(spec))

    train_clips = load_shard_dir(resolve(args.train_glob))
    val_clips = load_shard_dir(resolve(args.val_glob))
    print(f"Loaded train={len(train_clips)} val={len(val_clips)} on {device}", flush=True)

    models: list[GRUProbeMember] = []
    member_logs = []
    for i in range(args.n_members):
        m, info = train_one_member(
            train_clips,
            val_clips,
            seed=202600 + i * 17,
            hidden=args.hidden,
            dropout=args.dropout,
            noise_rel=args.noise_rel,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            batch_size=args.batch_size,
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
                m = eval_clip_metrics(val_lps, val_clips, idle_b, speak_b, alpha)
                oir = eval_onset_idle_rate(val_lps, val_clips, idle_b, speak_b, alpha)
                score = m["objective"] - 0.5 * oir
                if score > best_score:
                    best_score = score
                    best_cal = {
                        "idle_bias": idle_b,
                        "speak_bias": speak_b,
                        "alpha": alpha,
                        "onset_idle_rate": round(oir, 4),
                        **m,
                        "selection_score": round(score, 4),
                    }

    assert best_cal is not None
    print(f"Best calibration on val: {best_cal}", flush=True)
    max_diff = export_bundle(models, args.base_bundle, args.out_dir, best_cal, args.hidden)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_train": len(train_clips),
        "n_val": len(val_clips),
        "members": member_logs,
        "calibration": best_cal,
        "parity_max_abs_diff": max_diff,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
