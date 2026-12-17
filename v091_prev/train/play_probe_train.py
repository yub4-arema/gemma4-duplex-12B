"""Re-train the PLAYING head so that a barge-in that keeps going stops the reply.

v0.9.0's head can hold LISTEN ("a backchannel") while the user talks on: 14 % of its own training barge-ins.
Features and labels are v0.9.0's (read-only, no image). `val` chooses, the v4 holdout confirms; eval_v2 and
the talk logs are not read.

    python v091/train/play_probe_train.py <out_dir>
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
V09 = V091.parent / "v09" / "work"
BASE = V09 / "probe_bundles" / "option_c_v4"
DEV, DIM, TICK = torch.device("cuda"), 3840, 240.0
LATE_MS = 1200.0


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


class Play:
    """PLAYING clips of one split as one flat half-precision tensor on the host."""

    def __init__(self, split: str) -> None:
        files = [] if split == "holdout" else [V09 / f"option_c_v3/features_{split}.npz"]
        files += sorted(p for p in (V09 / "option_c_v4/shards" / split).glob("*.npz") if ".tmp" not in p.name)
        xs, ys, self.meta, spans, off = [], [], [], [], 0
        for path in files:
            with np.load(path, allow_pickle=False) as d:
                st, lab, metas = d["state"], d["tick_label"], json.loads(str(d["clip_meta_json"]))
                metas = [m for m in metas if st[m["start_tick"]] == 1]
                if not metas:
                    continue
                ids = np.concatenate([np.arange(m["start_tick"], m["end_tick"]) for m in metas])
                part = []
                for key in ("mean6", "last1"):
                    arr = torch.from_numpy(d[key][ids])
                    part.append(torch.cat([F.layer_norm(a.float(), (DIM,)).half() for a in arr.split(4096)]))
                    del arr
                xs.append(torch.cat(part, 1))
                ys.append(torch.from_numpy(np.minimum(lab[ids], 2).astype(np.int64)))
            for m in metas:
                n = m["end_tick"] - m["start_tick"]
                spans.append((off, n))
                self.meta.append(m)
                off += n
        self.x, self.y, self.spans, self.n = torch.cat(xs), torch.cat(ys), spans, len(spans)
        self.cat = np.array([m["category"] for m in self.meta])
        self.start, self.end = np.array([timing(m) for m in self.meta]).T
        w = []
        for m, (o, n), a, b in zip(self.meta, spans, self.start, self.end):
            t, y, ww = (torch.arange(n) + 1) * TICK, self.y[o : o + n], torch.ones(n)
            if m["category"] == "yield":
                ww[(y == 2) & (t <= b + TICK)] = 2.0
                ww[(y == 2) & (t - a <= 720)] = 3.0
                ww[(y == 1) & (t < a)] = 2.0
            elif m["category"] == "play_listen":
                ww[y == 1] = 2.0
            w.append(ww)
        self.w = torch.cat(w)
        print(split, self.n, "clips", np.bincount(self.y.numpy(), minlength=3).tolist(), flush=True)

    def batch(self, ids: list[int]) -> tuple[torch.Tensor, ...]:
        T = max(self.spans[i][1] for i in ids)
        x, y, w = torch.zeros(len(ids), T, 2 * DIM), torch.full((len(ids), T), -1), torch.ones(len(ids), T)
        for k, i in enumerate(ids):
            o, n = self.spans[i]
            x[k, :n], y[k, :n], w[k, :n] = self.x[o : o + n].float(), self.y[o : o + n], self.w[o : o + n]
        return x.to(DEV), y.to(DEV), w.to(DEV)


@torch.no_grad()
def predict(models: list[nn.Module], data: Play) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for b in np.array_split(np.arange(data.n), max(1, data.n // 128)):
        x, _, _ = data.batch(b.tolist())
        lp = torch.stack([F.log_softmax(m.eval()(x), -1) for m in models]).mean(0).cpu().numpy()
        out += [lp[k, : data.spans[i][1]] for k, i in enumerate(b)]
    return out


def metrics(lps: list[np.ndarray], data: Play, bias: tuple[float, float]) -> dict[str, float]:
    b = np.array([bias[0], 0.0, bias[1]])
    ft = np.array([next(((i + 1) * TICK for i, a in enumerate((lp + b).argmax(-1)) if a == 2), -1.0) for lp in lps])
    fired, lat = ft > 0, np.maximum(0, ft - data.start)
    y, long = data.cat == "yield", (data.cat == "yield") & (data.end - data.start >= 1500)
    late = long & (~fired | (lat > LATE_MS))
    early = y & fired & (ft <= data.start)
    return {
        "recall": float(fired[y].mean()), "latency": float(np.median(lat[y & fired])), "late": float(late.sum() / long.sum()),
        "p90": float(np.percentile(np.where(fired, lat, 9999)[long], 90)), "early": float(early.sum() / y.sum()),
        "through": float(1 - fired[data.cat == "play_listen"].mean()), "idle": float(fired[data.cat == "idle"].mean()),
    }


def train_member(init: dict | None, hidden: int, train: Play, val: Play, seed: int, late_w: float, gamma: float, lr: float,
                 epochs: int) -> Member:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Member(hidden).to(DEV)
    if init is not None:
        model.load_state_dict(init)
    counts = torch.bincount(train.y, minlength=3).float()
    cw = ((counts.sum() / counts).sqrt() / (counts.sum() / counts).sqrt().mean()).to(DEV)
    weight = train.w.clone()
    for (o, n), c, a, b in zip(train.spans, train.cat, train.start, train.end):
        if c == "yield":  # the ticks where a held LISTEN is heard as "does not stop"
            t = (torch.arange(n) + 1) * TICK
            weight[o : o + n][(t - a > 480) & (t - a <= 2400) & (t <= b)] *= late_w
    keep_w, train.w = train.w, weight
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, keep = -1e9, None
    for _ in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(train.n), train.n // 64):
            x, y, w = train.batch(ids.tolist())
            ok = y >= 0
            lp = F.log_softmax(model(x)[ok], -1)
            nll = -lp.gather(1, y[ok][:, None])[:, 0]
            ww = w[ok] * cw[y[ok]] * (1 - torch.exp(-nll)).detach() ** gamma
            loss = (nll * ww).sum() / ww.sum().clamp(min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        _, r, score = calibrate(predict([model], val), val, coarse=True)
        if score > best:
            best, keep = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    train.w = keep_w
    model.load_state_dict(keep)
    return model


def calibrate(lps: list[np.ndarray], val: Play, coarse: bool = False) -> tuple[tuple[float, float], dict[str, float], float]:
    """Fewest late stops among the biases that keep backchannels and silence at least as safe as v0.9.0."""
    best = None
    step = 0.5 if coarse else 0.25
    for bi in np.arange(0.0, 3.01, step):
        for by in np.arange(-3.0, 2.01, step):
            r = metrics(lps, val, (float(bi), float(by)))
            short = max(0.0, REF["through"] - r["through"]) + max(0.0, r["idle"] - REF["idle"]) + max(0.0, r["early"] - REF["early"])
            score = -r["late"] - 10 * short - 0.1 * max(0.0, r["latency"] - REF["latency"]) / 240
            if best is None or score > best[2]:
                best = ((float(bi), float(by)), r, float(score))
    return best


REF: dict[str, float] = {}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    val, hold = Play("val"), Play("holdout")
    base = torch.load(BASE / "members.pt", map_location="cpu", weights_only=True)["play"]
    stock = []
    for m in base:
        stock.append(Member(int(m["cfg"]["hidden"])).to(DEV))
        stock[-1].load_state_dict(m["state"])
    lv, lh = predict(stock, val), predict(stock, hold)
    REF.update(metrics(lv, val, (1.5, -1.25)))
    log = {"v4": {"val": dict(REF), "holdout": metrics(lh, hold, (1.5, -1.25))}}
    print("v4", json.dumps(log["v4"]), flush=True)
    b, r, _ = calibrate(lv, val)
    print("v4 recalibrated", b, json.dumps(r), json.dumps(metrics(lh, hold, b)), flush=True)
    train = Play("train")
    for name, hidden, warm, late_w, gamma, lr, epochs in (
        ("warm_late2", 128, True, 2.0, 0.0, 3e-4, 12),
        ("warm_late3_focal", 128, True, 3.0, 1.0, 3e-4, 12),
        ("h256_late2", 256, False, 2.0, 0.0, 1e-3, 20),
    ):
        models = [train_member(m["state"] if warm else None, hidden, train, val, 200 + i, late_w, gamma, lr, epochs)
                  for i, m in enumerate(base[:3] if not warm else base)]
        bias, r, score = calibrate(predict(models, val), val)
        h = metrics(predict(models, hold), hold, bias)
        log[name] = {"bias": bias, "val": r, "holdout": h, "score": score}
        print(name, json.dumps(log[name]), flush=True)
        cfg = {"arch": "gru", "norm": "ln", "hidden": hidden}
        torch.save([{"cfg": cfg, "state": {k: v.cpu() for k, v in m.state_dict().items()}} for m in models], out / f"{name}.pt")
        (out / "results.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
