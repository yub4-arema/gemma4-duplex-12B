"""Re-train the LISTENING head so that it ends the user's turn by itself.

v0.9.0 leaned on a loudness guard: the head kept LISTEN after the user had finished and 2.4 s of silence
forced the reply. Without any such guard the head has to say SPEAK on its own, and IDLE on an empty room.
Features and labels are v0.9.0's (read-only). `val` chooses, the v4 holdout confirms; eval_v2 and the talk
logs are not read.

    python v091/train/listen_probe_train.py <out_dir>
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_probe_train import BASE, DEV, DIM, TICK, V09, Member, Play, predict, timing  # noqa: E402

ALPHA = 0.7  # v0.9.0's smoothing of the listening scores
WITHIN_MS = 1200.0
EARLY_MAX = 0.25


class Listen(Play):
    """LISTENING clips of one split; storage and batching are `Play`'s."""

    def __init__(self, split: str) -> None:
        files = [] if split == "holdout" else [V09 / f"option_c_v3/features_{split}.npz"]
        files += sorted(p for p in (V09 / "option_c_v4/shards" / split).glob("*.npz") if ".tmp" not in p.name)
        xs, ys, self.meta, spans, off = [], [], [], [], 0
        for path in files:
            with np.load(path, allow_pickle=False) as d:
                st, metas = d["state"], json.loads(str(d["clip_meta_json"]))
                metas = [m for m in metas if st[m["start_tick"]] == 0]
                if not metas:
                    continue
                ids = np.concatenate([np.arange(m["start_tick"], m["end_tick"]) for m in metas])
                part = []
                for key in ("mean6", "last1"):
                    arr = torch.from_numpy(d[key][ids])
                    part.append(torch.cat([F.layer_norm(a.float(), (DIM,)).half() for a in arr.split(4096)]))
                    del arr
                xs.append(torch.cat(part, 1))
                ys.append(torch.from_numpy(d["tick_label"][ids].astype(np.int64)))
            for m in metas:
                n = m["end_tick"] - m["start_tick"]
                spans.append((off, n))
                self.meta.append(m)
                off += n
        self.x, self.y, self.spans, self.n = torch.cat(xs), torch.cat(ys), spans, len(spans)
        self.cat = np.array(["speak" if m["category"] == "tofulive" else m["category"] for m in self.meta])
        self.start, self.end = np.array([timing(m) for m in self.meta]).T
        self.dur = np.array([n * TICK for _, n in spans])
        w = []
        for c, (o, n), end in zip(self.cat, spans, self.end):
            t, y, ww = (torch.arange(n) + 1) * TICK, self.y[o : o + n], torch.ones(n)
            if c == "listen":
                ww[t > end] = 3.0  # a pause that does not end the turn
            elif c == "speak":
                ww[(y == 1) & (t > end - 720)] = 2.0  # the last words before the end
                ww[(y == 2) & (t <= end + 720)] = 2.5
            w.append(ww)
        self.w = torch.cat(w)
        print(split, self.n, "clips", np.bincount(self.y.numpy(), minlength=3).tolist(), flush=True)


def metrics(lps: list[np.ndarray], data: Listen, bias: tuple[float, float]) -> dict[str, float]:
    """What the session does with these scores and nothing else: a SPEAK is a reply, heard speech or not."""
    b = np.array([bias[0], 0.0, bias[1]])
    ft, latch = np.full(data.n, -1.0), np.zeros(data.n, bool)
    for i, lp in enumerate(lps):
        z, heard = None, False
        for k, row in enumerate(lp):
            z = row if z is None else ALPHA * row + (1 - ALPHA) * z
            a = int((z + b).argmax())
            if a == 2:
                ft[i] = (k + 1) * TICK
                break
            if a == 1:
                heard = True
                latch[i] |= (k + 1) * TICK <= data.start[i] or data.cat[i] == "idle"
            elif a == 0 and not heard:
                z = None  # the session drops the span and the head starts over
    fired, sp = ft > 0, data.cat == "speak"
    room = sp & (data.dur - data.end >= WITHIN_MS)
    early = sp & fired & (ft < data.end)
    unasked = fired & (ft <= data.start) & (data.cat != "idle")
    in_time = fired & (ft - data.end <= WITHIN_MS)
    return {
        "recall": float(fired[sp].mean()), "in_time": float(in_time[room].mean()), "early": float(early.sum() / sp.sum()),
        "latency": float(np.median(np.maximum(0, ft - data.end)[sp & fired])) if (sp & fired).any() else 1e9,
        "mid": float(fired[data.cat == "listen"].mean()), "idle": float(fired[data.cat == "idle"].mean()),
        "unasked": float(unasked.mean()), "silence_latch": float(latch.mean()), "n_room": int(room.sum()),
    }


REF: dict[str, float] = {}


def calibrate(lps: list[np.ndarray], val: Listen, coarse: bool = False) -> tuple[tuple[float, float], dict[str, float], float]:
    """Most turns answered in time, cutting in no more often than v0.9.0 did (10 % mid-speech, 28 % early)."""
    best = None
    step = 0.75 if coarse else 0.25
    for bi in np.arange(0.5, 3.6, step):
        for bs in np.arange(-2.5, 1.6, step):
            r = metrics(lps, val, (float(bi), float(bs)))
            over = max(0.0, r["mid"] - 0.10) + max(0.0, r["early"] - EARLY_MAX) + 3 * (r["idle"] + r["unasked"]) + max(0.0, r["silence_latch"] - 0.02)
            score = (r["in_time"] + r["recall"]) / 2 - 5 * over
            if best is None or score > best[2]:
                best = ((float(bi), float(bs)), r, float(score))
    return best


def train_member(init: dict, hidden: int, train: Listen, val: Listen, seed: int, late_w: float, lr: float, epochs: int) -> Member:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Member(hidden).to(DEV)
    model.load_state_dict(init)
    counts = torch.bincount(train.y, minlength=3).float()
    cw = ((counts.sum() / counts).sqrt() / (counts.sum() / counts).sqrt().mean()).to(DEV)
    keep_w, weight = train.w, train.w.clone()
    for (o, n), c, end in zip(train.spans, train.cat, train.end):
        if c == "speak":  # the ticks where a held LISTEN is heard as "does not answer"
            t = (torch.arange(n) + 1) * TICK
            weight[o : o + n][(t - end > 240) & (t - end <= 2400)] *= late_w
    train.w = weight
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, keep = -1e9, None
    for _ in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(train.n), train.n // 64):
            x, y, w = train.batch(ids.tolist())
            ok = y >= 0
            ce = F.cross_entropy(model(x)[ok], y[ok], reduction="none")
            ww = w[ok] * cw[y[ok]]
            loss = (ce * ww).sum() / ww.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        score = calibrate(predict([model], val), val, coarse=True)[2]
        if score > best:
            best, keep = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    train.w = keep_w
    model.load_state_dict(keep)
    return model


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    val, hold = Listen("val"), Listen("holdout")
    log: dict[str, dict] = {}
    starts = {"v4": BASE / "members.pt", "v4A": V09 / "option_c_v4/candidates/A/members.pt"}
    inits = {}
    for name, path in starts.items():
        inits[name] = torch.load(path, map_location="cpu", weights_only=True)["listen"]
        models = []
        for m in inits[name]:
            models.append(Member(int(m["cfg"]["hidden"])).to(DEV))
            models[-1].load_state_dict(m["state"])
        lv, lh = predict(models, val), predict(models, hold)
        shipped = metrics(lv, val, (2.75, 0.0))
        b, r, s = calibrate(lv, val)
        log[name] = {"shipped_bias": shipped, "bias": b, "val": r, "holdout": metrics(lh, hold, b), "score": s}
        print(name, json.dumps(log[name]), flush=True)
    train = Listen("train")
    for name, start, late_w, lr, epochs in (("a_late2", "v4A", 2.0, 3e-4, 12), ("b_late2", "v4", 2.0, 3e-4, 12), ("a_late4", "v4A", 4.0, 3e-4, 12)):
        models = [train_member(m["state"], int(m["cfg"]["hidden"]), train, val, 300 + i, late_w, lr, epochs)
                  for i, m in enumerate(inits[start])]
        bias, r, score = calibrate(predict(models, val), val)
        log[name] = {"bias": bias, "val": r, "holdout": metrics(predict(models, hold), hold, bias), "score": score}
        print(name, json.dumps(log[name]), flush=True)
        torch.save([{"cfg": m["cfg"], "state": {k: v.cpu() for k, v in x.state_dict().items()}} for m, x in zip(inits[start], models)],
                   out / f"{name}.pt")
        (out / "results.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
