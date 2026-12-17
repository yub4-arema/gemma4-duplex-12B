"""Train the listening head (IDLE / LISTEN / SPEAK) on the extracted features and write a probe bundle.

    python fit.py <manifest.jsonl> <feats_dir> <base_bundle> <out_bundle> [--members 6 --epochs 30]

The bundle is `base_bundle` with the `listening.*` weights replaced (the playing head, the config and the
`ACT_YIELD` calibration stay as they are). Members are the runtime's `gru / ln / 128` form (probe.py), so the bundle
loads with `OptionCProbe` unchanged. Biases and the EMA are chosen on the validation clips by a replay of the
session's own decision rule (argmax of EMA-smoothed log-probabilities + bias), not on rail/data.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import IDLE, LISTEN, SPEAK, SPEAK_DELAY_MS, TICK_MS, labels  # noqa: E402

D, H = 3840, 128


class Member(nn.Module):
    """Same layout as probe.py reads: body.0 Linear, body.1 LayerNorm, GRU, head.1 Linear."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2 * D, H), nn.LayerNorm(H))
        self.gru = nn.GRU(H, H, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(H, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [B, T, 2*D] float
        b, t, _ = x.shape
        x = F.layer_norm(x.reshape(b, t, 2, D), (D,)).reshape(b, t, 2 * D)
        h = F.gelu(self.body(x))
        out, _ = self.gru(h)
        return self.head(out)


def load(manifest: Path, feats: Path, delay_ms: float):
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    store = {}
    for f in sorted(feats.glob("f_w*.npz")):
        with np.load(f) as z:
            for k in z.files:
                store[k] = torch.from_numpy(z[k])
    out = []
    for r in rows:
        if r["id"] not in store:
            continue
        x = store[r["id"]]
        y = torch.tensor(labels(x.shape[0], r["lead_ms"], r["end_ms"], r["reply"], delay_ms), dtype=torch.long)
        out.append((r, x, y))
    return out


def batches(items, size, shuffle, rng):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        chunk = [items[j] for j in idx[i : i + size]]
        t = max(c[1].shape[0] for c in chunk)
        x = torch.zeros(len(chunk), t, 2 * D, dtype=torch.float16)
        y = torch.full((len(chunk), t), -100, dtype=torch.long)
        for k, (_, xi, yi) in enumerate(chunk):
            x[k, : xi.shape[0]] = xi
            y[k, : yi.shape[0]] = yi
        yield x, y


def train_member(train, seed: int, epochs: int, dev: str, weights: torch.Tensor) -> Member:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Member().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = epochs * (-(-len(train) // 16))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    boot = [train[i] for i in rng.integers(0, len(train), len(train))]  # a bootstrap sample per member
    for ep in range(epochs):
        m.train()
        for x, y in batches(boot, 16, True, rng):
            x, y = x.to(dev).float(), y.to(dev)
            loss = F.cross_entropy(m(x).reshape(-1, 3), y.reshape(-1), weight=weights, ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
    return m.eval()


@torch.no_grad()
def ensemble_logp(members: list[Member], x: torch.Tensor, dev: str) -> np.ndarray:
    lp = torch.stack([F.log_softmax(m(x[None].to(dev).float())[0], dim=-1) for m in members]).mean(0)
    return lp.cpu().numpy()


def decisions(lp: np.ndarray, alpha: float, bias: np.ndarray) -> np.ndarray:
    """The session's rule on one span: EMA of the scores, plus the bias, argmax.

    Before any LISTEN decision the session drops the span on every IDLE decision and rebuilds the EMA from the last
    480 ms (two ticks; `idle_lookback_frames` 12 / `STEP_FRAMES` 6), so the replay does the same."""
    out, prev, heard = [], None, False
    for i, row in enumerate(lp):
        prev = row if prev is None else alpha * row + (1 - alpha) * prev
        d = int(np.argmax(prev + bias))
        out.append(d)
        if d == 1:  # LISTEN
            heard = True
        elif d == 0 and not heard:  # IDLE, no speech heard yet
            prev = None
            for j in range(max(0, i - 1), i + 1):
                prev = lp[j] if prev is None else alpha * lp[j] + (1 - alpha) * prev
    return np.array(out)


def replay(val, lps, alpha, bias) -> dict:
    """The three G8 numbers on the validation clips (a SPEAK before the speech ended counts as 'in the middle')."""
    mid = mid_n = rep = rep_n = wait = wait_n = 0
    lat = []
    for (r, x, y), lp in zip(val, lps):
        d = decisions(lp, alpha, bias)
        spk = np.flatnonzero(d == SPEAK)
        t_end = (spk + 1) * TICK_MS
        if r["kind"] == "talks":
            mid_n += 1
            mid += bool(len(spk) and (t_end < r["end_ms"]).any())
        elif r["kind"] == "short_reply":
            rep_n += 1
            rep += bool(len(spk))
            if len(spk):
                lat.append(max(0.0, t_end[0] - r["end_ms"]))
        elif r["kind"] == "short_wait":
            wait_n += 1
            wait += bool(len(spk))
    return {"mid": mid / max(1, mid_n), "reply": rep / max(1, rep_n), "wait": wait / max(1, wait_n), "lat_ms": float(np.median(lat)) if lat else None,
            "n": [mid_n, rep_n, wait_n]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("feats", type=Path)
    ap.add_argument("base_bundle", type=Path)
    ap.add_argument("out_bundle", type=Path)
    ap.add_argument("--members", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--wait-repeat", type=int, default=1, help="how many times the trailing-off short turns (no reply due) enter an epoch")
    ap.add_argument("--delay-ms", type=float, default=SPEAK_DELAY_MS, help="SPEAK label starts at the first tick ending this long after the speech end")
    ap.add_argument("--talk-repeat", type=int, default=1, help="how many times the long talks enter an epoch")
    ap.add_argument("--v09-speak-keep", type=float, default=1.0, help="share of the v09 reply-worthy short clips kept in training (they end like a sentence inside a talk does)")
    ap.add_argument("--mid-weight", type=float, default=1.0, help="weight of the mid-talk reply rate in the bias score")
    ap.add_argument("--reply-weight", type=float, default=1.0, help="weight of the shortfall of the short-reply rate (below 0.9) in the bias score")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = load(args.manifest, args.feats, args.delay_ms)
    val_prev = [it for it in items if it[0]["split"] == "val"]
    rest = [it for it in items if it[0]["split"] != "val"]
    rng = np.random.default_rng(args.seed)
    v09 = [it for it in rest if it[0]["src"] == "v09"]
    held = set(rng.choice(len(v09), len(v09) // 10, replace=False).tolist())
    val_v09 = [v09[i] for i in sorted(held)]
    held_ids = {v09[i][0]["id"] for i in held}
    train = [it for it in rest if it[0]["id"] not in held_ids]
    val = val_prev + val_v09
    train = [it for it in train if not (it[0]["kind"] == "speak" and rng.random() > args.v09_speak_keep)]
    train = train + [it for it in train if it[0]["kind"] == "short_wait"] * (args.wait_repeat - 1)
    train = train + [it for it in train if it[0]["kind"] == "talks"] * (args.talk_repeat - 1)
    print(f"clips train {len(train)} val {len(val)} (prev {len(val_prev)}, v09 {len(val_v09)})", flush=True)
    counts = torch.bincount(torch.cat([y for _, _, y in train]), minlength=3).float()
    weights = (counts.sum() / (3 * counts)).clamp(max=5.0).to(dev)
    print("class counts", counts.tolist(), "weights", weights.tolist(), flush=True)
    members = []
    for i in range(args.members):
        members.append(train_member(train, args.seed * 100 + i, args.epochs, dev, weights))
        print("member", i, "done", flush=True)
    lps = [ensemble_logp(members, x, dev) for _, x, _ in val]
    best = None
    for ib in (0.0, 1.0):
        for sb in (-5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5):
            bias = np.array([ib, 0.0, sb])
            r = replay(val, lps, args.alpha, bias)
            # what G8 asks: few mid-talk replies, many short replies, few replies where none is due
            # and a first SPEAK within ~400 ms of the end (G9's median is 480 ms over all clips, ticks are 240 ms apart)
            score = args.mid_weight * r["mid"] + args.reply_weight * max(0.0, 0.9 - r["reply"]) + r["wait"] + max(0.0, (r["lat_ms"] or 1e4) - 400.0) / 1000.0
            print(f"idle_bias {ib:5.2f} speak_bias {sb:5.2f}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f"score {score:.3f}", flush=True)
            if best is None or score < best[0]:
                best = (score, ib, sb, r)
    _, ib, sb, r = best
    print("chosen", {"idle_bias": ib, "speak_bias": sb, **r}, flush=True)

    out = args.out_bundle
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.base_bundle / "probe_config.json").read_text(encoding="utf-8"))
    cfg["listening_bias"] = {"ACT_IDLE": ib, "ACT_LISTEN": 0.0, "ACT_SPEAK": sb}
    cfg["logit_ema_alpha_listening"] = args.alpha
    cfg["heads"]["listening"]["members"] = [{"arch": "gru", "norm": "ln", "hidden": H} for _ in members]
    (out / "probe_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    base = np.load(args.base_bundle / "probe_weights.npz")
    arrays = {k: base[k] for k in base.files if not k.startswith("listening.")}
    for i, m in enumerate(members):
        for k, v in m.state_dict().items():
            arrays[f"listening.{i}.{k}"] = v.detach().cpu().numpy().astype(np.float32)
    np.savez(out / "probe_weights.npz", **arrays)
    for extra in ("calibration.json",):
        if (args.base_bundle / extra).exists():
            shutil.copy(args.base_bundle / extra, out / extra)
    (out / "fit_report.json").write_text(json.dumps({"chosen": {"idle_bias": ib, "speak_bias": sb, **r}, "train_clips": len(train), "val_clips": len(val)}, indent=1), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
