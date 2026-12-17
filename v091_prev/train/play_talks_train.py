"""Teach the PLAYING head on spoken statements, questions and long backchannels written by Gemini Task.

Starts from `warm_late2` (v091a). A variant is kept only if, on `val`, it stops no later and lets no fewer
backchannels through than v091a, on v0.9.0's clips and on the new ones alike.

    python v091/train/play_talks_train.py <out_dir> <play_probe_dir> <batch data dir>... [--test=<name>]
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
import play_probe_train as pp  # noqa: E402
from listen_talks_train import Joined  # noqa: E402
from play_probe_train import DEV, DIM, TICK, Member, predict  # noqa: E402


class Barge(pp.Play):
    """Interruptions (stop) and backchannels (keep talking) heard while the reply plays."""

    def __init__(self, dirs: list[Path], split: str) -> None:
        xs, ys, ws, self.meta, self.spans, off = [], [], [], [], [], 0
        for d in dirs:
            feats = {}
            for p in sorted(d.glob("feats_w*.npz")):
                with np.load(p) as z:
                    feats |= {k: z[k] for k in z.files}
            for line in open(d / "clips.jsonl", encoding="utf-8"):
                c = json.loads(line)
                if c["split"] != split or c["source"] != "interrupts":
                    continue
                x = torch.from_numpy(feats[c["id"]]).float()
                n, a = len(x), c["lead_ms"]
                t, b = (torch.arange(n) + 1) * TICK, a + c["speech_ms"]
                y, w = torch.where((t > a) & (t <= b + 480), 1, 0), torch.ones(n)
                if c["field"] == "barge_in":  # v0.9.0's labels: LISTEN for the first 200 ms, then YIELD
                    y[t - a > 200] = 2
                    w[(y == 2) & (t - a <= 2400)] = 2.0
                    w[(y == 2) & (t - a <= 720)] = 3.0
                else:
                    w[y == 1] = 2.0
                xs.append(torch.cat([F.layer_norm(x[:, :DIM], (DIM,)), F.layer_norm(x[:, DIM:], (DIM,))], 1).half())
                ys.append(y)
                ws.append(w)
                self.meta.append(c)
                self.spans.append((off, n))
                off += n
        self.x, self.y, self.w, self.n = torch.cat(xs), torch.cat(ys).long(), torch.cat(ws), len(self.spans)
        self.cat = np.array(["yield" if c["field"] == "barge_in" else "play_listen" for c in self.meta])
        self.start = np.array([c["lead_ms"] for c in self.meta])
        self.end = np.array([c["lead_ms"] + c["speech_ms"] for c in self.meta])
        print("batch", split, self.n, "clips", np.bincount(self.y.numpy(), minlength=3).tolist(), flush=True)


REF: dict[str, dict] = {}


def worse(r: dict, ref: dict) -> float:
    """How far a result falls below v091a, in the things a user would notice."""
    return (max(0.0, r["late"] - ref["late"]) + max(0.0, ref["through"] - r["through"]) + max(0.0, r["early"] - ref["early"])
            + max(0.0, ref["recall"] - r["recall"]) + max(0.0, r["latency"] - ref["latency"]) / 1000)


def calibrate(old, val, new, nval, coarse: bool = False):
    best, step = None, 0.5 if coarse else 0.25
    for bi in np.arange(0.0, 3.01, step):
        for by in np.arange(-3.5, 2.01, step):
            bias = (float(bi), float(by))
            r, q = pp.metrics(old, val, bias), pp.metrics(new, nval, bias)
            idle = max(0.0, r["idle"] - REF["old"]["idle"])
            score = (q["through"] - q["late"]) + 0.5 * (r["through"] - r["late"]) - 5 * (worse(r, REF["old"]) + worse(q, REF["new"]) + idle)
            if best is None or score > best[2]:
                best = (bias, {"old": r, "new": q}, float(score))
    return best


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out, play_dir, dirs = Path(args[0]), Path(args[1]), [Path(a) for a in args[2:]]
    out.mkdir(parents=True, exist_ok=True)
    start = torch.load(play_dir / "warm_late2.pt", map_location="cpu", weights_only=True)
    shipped = json.loads((play_dir / "results.json").read_text(encoding="utf-8"))["warm_late2"]["bias"]

    def load(ms: list[dict]) -> list[Member]:
        got = []
        for m in ms:
            got.append(Member(int(m["cfg"]["hidden"])).to(DEV))
            got[-1].load_state_dict(m["state"])
        return got

    final = next((a.split("=")[1] for a in sys.argv if a.startswith("--test=")), None)
    if final:
        test, log = Barge(dirs, "test"), json.loads((out / "results.json").read_text(encoding="utf-8"))
        print("TEST v091a", json.dumps(pp.metrics(predict(load(start), test), test, shipped)), flush=True)
        if final != "v091a":
            ms = load(torch.load(out / f"{final}.pt", map_location="cpu", weights_only=True))
            print("TEST", final, json.dumps(pp.metrics(predict(ms, test), test, log[final]["bias"])), flush=True)
        return
    val, hold, nval = pp.Play("val"), pp.Play("holdout"), Barge(dirs, "val")
    stock = load(start)
    REF.update(old=pp.metrics(predict(stock, val), val, shipped), new=pp.metrics(predict(stock, nval), nval, shipped))
    log = {"v091a": {"bias": shipped, "val": REF["old"], "batch_val": REF["new"], "holdout": pp.metrics(predict(stock, hold), hold, shipped)}}
    print("v091a", json.dumps(log["v091a"]), flush=True)
    old, new = pp.Play("train"), Barge(dirs, "train")
    for name, k, lr, epochs in (("barge_x1", 1, 3e-4, 8), ("barge_x3", 3, 3e-4, 8)):
        train, models = Joined(old, new, k), []
        c = train.count.float()
        cw = ((c.sum() / c).sqrt() / (c.sum() / c).sqrt().mean()).to(DEV)
        for i, m in enumerate(start):
            torch.manual_seed(700 + i)
            rng, model = np.random.default_rng(700 + i), load([m])[0]
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            best, keep = -1e9, None
            for _ in range(epochs):
                model.train()
                for ids in np.array_split(rng.permutation(train.n), train.n // 64):
                    x, y, w = train.batch(ids.tolist())
                    ok = y >= 0
                    ww = w[ok] * cw[y[ok]]
                    loss = (F.cross_entropy(model(x)[ok], y[ok], reduction="none") * ww).sum() / ww.sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                s = calibrate(predict([model], val), val, predict([model], nval), nval, coarse=True)[2]
                if s > best:
                    best, keep = s, {a: v.detach().clone() for a, v in model.state_dict().items()}
            model.load_state_dict(keep)
            models.append(model)
        bias, r, score = calibrate(predict(models, val), val, predict(models, nval), nval)
        log[name] = {"bias": bias, "score": score, "val": r["old"], "batch_val": r["new"], "holdout": pp.metrics(predict(models, hold), hold, bias)}
        print(name, json.dumps(log[name]), flush=True)
        torch.save([{"cfg": m["cfg"], "state": {a: v.cpu() for a, v in x.state_dict().items()}} for m, x in zip(start, models)], out / f"{name}.pt")
        (out / "results.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
