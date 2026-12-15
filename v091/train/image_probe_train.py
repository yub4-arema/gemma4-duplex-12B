"""Fine-tune the v0.9.0 turn probe on clips heard with an image in the context, and export a bundle.

Starts from the six members of each `option_c_v4` head. Early stopping and calibration read `val` only;
eval_v2 is never read. Needs torch:

    python v091/train/image_probe_train.py <features_dir> <bundle_dir>
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V091 = Path(__file__).resolve().parents[1]
BASE = V091.parent / "v09" / "work" / "probe_bundles" / "option_c_v4"
sys.path.insert(0, str(V091 / "src"))
from tofu_duplex.probe import export_torch_probe_to_npz, max_logit_diff  # noqa: E402

DEV, DIM, TICK = torch.device("cuda"), 3840, 240.0
EPOCHS, PATIENCE, LR, BATCH = 24, 5, 3e-4, 64


class Member(nn.Module):
    def __init__(self, hidden: int, drop: float = 0.3) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2 * DIM, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gru(self.body(F.dropout(x, 0.1, self.training)))[0])


def timing(m: dict) -> tuple[float, float]:
    """(speech start, speech end) in ms, for both label styles."""
    spans = m.get("spans")
    if spans is not None:
        barge = [s for s in spans if s[2] == "barge"] or spans
        return (float(barge[0][0]), float(spans[-1][1])) if spans else (0.0, 0.0)
    lead, dur = float(m.get("lead_in_ms") or 0), float(m.get("speech_dur_ms") or 0)
    return lead, lead + dur if dur else max(0.0, float(m.get("total_ms") or 0) - float(m.get("measured_pause_ms") or 0))


class Clips:
    def __init__(self, root: Path, split: str, evt: int) -> None:
        xs, ys, self.meta = [], [], []
        for path in sorted((root / split).glob("[0-9]*.npz")):
            if path.name.endswith(".tmp.npz"):
                continue
            with np.load(path) as d:
                mean6, last1, lab = d["mean6"], d["last1"], d["label"]
                for m in json.loads(str(d["meta"])):
                    if m["evt_id"] != evt or not m["has_image"]:
                        continue
                    s = slice(m["start"], m["end"])
                    blocks = [F.layer_norm(torch.from_numpy(a[s].astype(np.float32)), (DIM,)) for a in (mean6, last1)]
                    xs.append(torch.cat(blocks, 1).half())
                    ys.append(np.minimum(lab[s], 2).astype(np.int64))
                    self.meta.append(m)
        self.n = len(xs)
        T = max(len(y) for y in ys)
        self.x = torch.zeros((self.n, T, 2 * DIM), dtype=torch.float16)
        self.y = torch.full((self.n, T), -1)
        for i, (x, y) in enumerate(zip(xs, ys)):
            self.x[i, : len(x)], self.y[i, : len(y)] = x, torch.from_numpy(y)
        self.w = torch.ones((self.n, T))
        for i, m in enumerate(self.meta):
            start, end = timing(m)
            t = (torch.arange(T) + 1) * TICK
            if evt == 10:
                if m["category"] == "listen":
                    self.w[i, t > end] = 3.0  # a pause that is not the end of the turn
                else:
                    self.w[i, torch.nonzero(self.y[i] == 2)[:2, 0]] = 2.5
            elif m["category"] == "yield":
                self.w[i, (self.y[i] == 2) & (t - start <= 720)] = 3.0
                self.w[i, (self.y[i] == 1) & (t < start)] = 2.0
            else:
                self.w[i, self.y[i] == 1] = 2.0
        print(split, evt, self.n, "clips", np.bincount(self.y[self.y >= 0].numpy(), minlength=3).tolist(), flush=True)


@torch.no_grad()
def predict(models: list[nn.Module], data: Clips) -> torch.Tensor:
    out = []
    for i in range(0, data.n, 128):
        x = data.x[i : i + 128].to(DEV).float()
        out.append(torch.stack([F.log_softmax(m.eval()(x), -1) for m in models]).mean(0).cpu())
    return torch.cat(out)


def finetune(state: dict, hidden: int, train: Clips, val: Clips, seed: int) -> tuple[Member, float, float]:
    torch.manual_seed(seed)
    model = Member(hidden).to(DEV)
    model.load_state_dict(state)
    counts = torch.bincount(train.y[train.y >= 0], minlength=3).float()
    cw = (counts.sum() / counts).sqrt()
    cw = (cw / cw.mean()).to(DEV)
    val_y = val.y[val.y >= 0]

    def val_loss() -> float:
        lp = predict([model], val)[val.y >= 0]
        return float(F.nll_loss(lp, val_y, weight=cw.cpu(), reduction="sum") / len(val_y))

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    first = best = val_loss()
    keep, stale = {k: v.clone() for k, v in model.state_dict().items()}, 0
    for _ in range(EPOCHS):
        model.train()
        for b in torch.randperm(train.n).split(BATCH):
            T = int((train.y[b] >= 0).sum(1).max())
            x, y, w = (t[b, :T].to(DEV) for t in (train.x, train.y, train.w))
            ok = y >= 0
            ce = F.cross_entropy(model(x.float())[ok], y[ok], reduction="none", label_smoothing=0.05)
            ww = w[ok] * cw[y[ok]]
            loss = (ce * ww).sum() / ww.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        now = val_loss()
        if now < best - 1e-4:
            best, stale, keep = now, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(keep)
    return model, first, best


def fire_times(lp: torch.Tensor, data: Clips, bias: list[float], alpha: float, need_speech: bool) -> np.ndarray:
    """First tick (ms) whose decision is class 2, or -1; a listening session must have heard speech first."""
    z = lp.numpy().copy()
    for k in range(1, z.shape[1]):
        z[:, k] = alpha * lp[:, k].numpy() + (1 - alpha) * z[:, k - 1]
    act = (z + np.asarray(bias, np.float32)).argmax(-1)
    act[(data.y < 0).numpy()] = 0
    heard = np.cumsum(act == 1, 1) > 0 if need_speech else np.ones(act.shape, bool)
    fire = (act == 2) & heard
    return np.where(fire.any(1), (fire.argmax(1) + 1) * TICK, -1.0)


def report(lp: torch.Tensor, data: Clips, evt: int, bias: list[float], alpha: float) -> dict[str, float]:
    ft = fire_times(lp, data, bias, alpha, evt == 10)
    cat = np.array([m["category"] for m in data.meta])
    start, end = np.array([timing(m) for m in data.meta]).T
    fired = ft > 0
    rate = lambda sel: float(fired[sel].mean()) if sel.any() else 0.0
    lat = lambda sel, ref: float(np.median(np.maximum(0, ft - ref)[sel & fired])) if (sel & fired).any() else 1e9
    if evt == 10:
        speak = (cat == "speak") | (cat == "tofulive")
        return {"mid": rate(cat == "listen"), "idle": rate(cat == "idle"), "recall": rate(speak),
                "early": float((fired & (ft < end))[speak].mean()), "latency": lat(speak, end)}
    return {"recall": rate(cat == "yield"), "latency": lat(cat == "yield", start),
            "through": 1 - rate(cat == "play_listen"), "idle": rate(cat == "idle")}


def margin(r: dict[str, float], evt: int) -> float:
    """Worst distance to the gates (the v0.9.0 limits), in units of each gate's slack."""
    if evt == 10:
        return min((0.10 - r["mid"]) / 0.03, (480 - r["latency"]) / 80, (0.005 - r["idle"]) / 0.005,
                   (r["recall"] - 0.90) / 0.03, (0.10 - r["early"]) / 0.04)
    return min((r["recall"] - 0.87) / 0.03, (600 - r["latency"]) / 60, (r["through"] - 0.87) / 0.02, (0.03 - r["idle"]) / 0.01)


def main() -> None:
    feats, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    base = torch.load(BASE / "members.pt", map_location="cpu", weights_only=True)
    conf = json.loads((BASE / "probe_config.json").read_text(encoding="utf-8"))
    info, saved, cal = {}, {}, {}
    for name, evt, side in (("listen", 10, "listening"), ("play", 11, "playing")):
        train, val = Clips(feats, "train", evt), Clips(feats, "val", evt)
        alpha = float(conf[f"logit_ema_alpha_{side}"])
        old_bias = [float(v) for v in conf[f"{side}_bias"].values()]
        stock = []
        for m in base[name]:
            stock.append(Member(int(m["cfg"]["hidden"])).to(DEV))
            stock[-1].load_state_dict(m["state"])
        before = report(predict(stock, val), val, evt, old_bias, alpha)
        models, losses = [], []
        for i, m in enumerate(base[name]):
            model, a, b = finetune(m["state"], int(m["cfg"]["hidden"]), train, val, 100 + i)
            models.append(model)
            losses.append([round(a, 4), round(b, 4)])
        lp = predict(models, val)
        # Why alpha and the confirm ticks stay: one `SessionConfig` serves both heads sets of a session.
        rows = []
        for bi in (2.0, 2.75, 3.5) if evt == 10 else np.arange(0.0, 3.01, 0.25):
            for bs in np.arange(-3.0, 3.01, 0.125):
                r = report(lp, val, evt, [float(bi), 0.0, float(bs)], alpha)
                rows.append((margin(r, evt), -abs(float(bs)), [float(bi), 0.0, float(bs)], r))
        best = max(rows, key=lambda r: r[:2])
        cal[name] = best[2]
        saved[name] = [{"cfg": m["cfg"], "state": {k: v.cpu() for k, v in mod.state_dict().items()}}
                       for m, mod in zip(base[name], models)]
        info[name] = {"val_loss_before_after": losses, "before": before, "after": best[3], "bias": best[2], "margin": best[0],
                      "clips": [train.n, val.n]}
        print(name, json.dumps(info[name]), flush=True)
        del train, val
    torch.save(saved, out / "members.pt")
    ids = {"listen": ("ACT_IDLE", "ACT_LISTEN", "ACT_SPEAK"), "play": ("ACT_IDLE", "ACT_LISTEN", "ACT_YIELD")}
    export_torch_probe_to_npz(
        out / "members.pt", out, listening_bias=dict(zip(ids["listen"], cal["listen"])),
        playing_bias=dict(zip(ids["play"], cal["play"])),
        logit_ema_alpha_listening=float(conf["logit_ema_alpha_listening"]),
        logit_ema_alpha_playing=float(conf["logit_ema_alpha_playing"]),
        hysteresis=conf["hysteresis"], feature_mode="pool6_mean_last",
    )
    info["max_abs_logit_diff_torch_vs_numpy"] = max_logit_diff(out / "members.pt", out)
    (out / "calibration.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
