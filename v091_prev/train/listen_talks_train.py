"""Teach the LISTENING head that a finished sentence is not a finished turn.

Adds the Gemini Task batches (long talks, short turns) and quiet rooms (`backchannel/make_silence.py`) to v0.9.0's clips and starts from v0.9.0's candidate A.
The bar is in docs/logs/2026-12-16-long-talk-cut-in.md. The batches' `test` split is read only with --test, once, for the named result.

    python v091/train/listen_talks_train.py <out_dir> <batch data dir>... [--bar | --test=<name>]

--bar picks the result and its bias on `val`: the least cutting-in among those that meet every condition of the log.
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
import listen_probe_train as lp  # noqa: E402
from play_probe_train import DEV, DIM, TICK, V09, Member, predict  # noqa: E402

SHIPPED = (1.25, -0.25)


class Batch(lp.Listen):
    """Talks and short turns of the checked batches, in the same layout as `Listen`."""

    def __init__(self, dirs: list[Path], split: str) -> None:
        xs, ys, ws, self.meta, self.spans, off = [], [], [], [], [], 0
        for d in dirs:
            feats = {}
            for p in sorted(d.glob("feats_w*.npz")):
                with np.load(p) as z:
                    feats |= {k: z[k] for k in z.files}
            for line in open(d / "clips.jsonl", encoding="utf-8"):
                c = json.loads(line)
                if c["split"] != split or c["source"] == "interrupts":
                    continue
                x = torch.from_numpy(feats[c["id"]]).float()
                n = len(x)
                t, a = (torch.arange(n) + 1) * TICK, c["lead_ms"]
                b = a + c["speech_ms"]
                y = torch.where(t <= a, 0, 1)
                if c.get("expect") != "wait":
                    y[t >= b + 120] = 2
                w = torch.ones(n)
                w[(y == 1) & (t > b)] = 3.0
                w[y == 2] = 2.5
                xs.append(torch.cat([F.layer_norm(x[:, :DIM], (DIM,)), F.layer_norm(x[:, DIM:], (DIM,))], 1).half())
                ys.append(y)
                ws.append(w)
                self.meta.append(c)
                self.spans.append((off, n))
                off += n
        self.x, self.y, self.w, self.n = torch.cat(xs), torch.cat(ys).long(), torch.cat(ws), len(self.spans)
        self.cat = np.array(["talk" if c["source"] == "talks" else c["expect"] for c in self.meta])  # or "idle": a quiet room
        self.start = np.array([c["lead_ms"] for c in self.meta])
        self.end = np.array([c["lead_ms"] + c["speech_ms"] for c in self.meta])
        self.dur = np.array([n * TICK for _, n in self.spans])
        print("batch", split, self.n, "clips", np.bincount(self.y.numpy(), minlength=3).tolist(), flush=True)


class Joined:
    """Training view over both sources. `k` repeats the few new clips."""

    def __init__(self, a: lp.Listen, b: Batch, k: int) -> None:
        self.parts, self.n = (a, b), a.n + k * b.n
        self.where = [(0, i) for i in range(a.n)] + [(1, i) for _ in range(k) for i in range(b.n)]
        self.count = torch.bincount(a.y, minlength=3) + k * torch.bincount(b.y, minlength=3)

    def batch(self, ids: list[int]) -> tuple[torch.Tensor, ...]:
        got = [self.parts[s] for s, _ in (self.where[i] for i in ids)], [self.where[i][1] for i in ids]
        T = max(p.spans[i][1] for p, i in zip(*got))
        x, y, w = torch.zeros(len(ids), T, 2 * DIM), torch.full((len(ids), T), -1), torch.ones(len(ids), T)
        for k, (p, i) in enumerate(zip(*got)):
            o, n = p.spans[i]
            x[k, :n], y[k, :n], w[k, :n] = p.x[o : o + n].float(), p.y[o : o + n], p.w[o : o + n]
        return x.to(DEV), y.to(DEV), w.to(DEV)


def replies(lps: list[np.ndarray], data: Batch, bias: tuple[float, float]) -> dict[str, float]:
    b, ft = np.array([bias[0], 0.0, bias[1]]), np.full(data.n, -1.0)
    latch = np.zeros(data.n, bool)
    for i, rows in enumerate(lps):
        z, heard = None, False
        for k, row in enumerate(rows):
            z = row if z is None else lp.ALPHA * row + (1 - lp.ALPHA) * z
            a = int((z + b).argmax())
            if a == 2:
                ft[i] = (k + 1) * TICK
                break
            heard |= a == 1
            latch[i] |= heard and (k + 1) * TICK <= data.start[i]
            if a == 0 and not heard:
                z = None
    talk, cut = data.cat == "talk", (ft > 0) & (ft < data.end)
    return {"cut_in": float(cut[talk].mean()), "talk_done": float((ft >= data.end)[talk].mean()),
            "reply": float((ft >= data.end)[data.cat == "reply"].mean()), "reply_early": float(cut[data.cat == "reply"].mean()),
            "wait_broken": float((ft > 0)[data.cat == "wait"].mean()),
            "quiet_reply": float((ft > 0)[data.cat == "idle"].mean()), "quiet_latch": float(latch[data.cat == "idle"].mean()),
            "n": {c: int((data.cat == c).sum()) for c in ("talk", "reply", "wait", "idle")}}


def calibrate(old: list[np.ndarray], val: lp.Listen, new: list[np.ndarray], nval: Batch, coarse: bool = False):
    best, step = None, 0.75 if coarse else 0.25
    for bi in np.arange(0.5, 3.6, step):
        for bs in np.arange(-2.5, 1.6, step):
            bias = (float(bi), float(bs))
            r, q = lp.metrics(old, val, bias), replies(new, nval, bias)
            over = max(0.0, r["mid"] - 0.10) + max(0.0, r["early"] - lp.EARLY_MAX) + 3 * (r["idle"] + r["unasked"]) + max(0.0, r["silence_latch"] - 0.02)
            score = (r["in_time"] + r["recall"]) / 2 - 5 * over - 0.5 * q["cut_in"] + 0.25 * q["reply"] - 0.25 * q["wait_broken"] - 5 * q["quiet_reply"] - 0.25 * q["quiet_latch"]
            if best is None or score > best[2]:
                best = (bias, {**r, **q}, float(score))
    return best


def fit(m: dict, train: Joined, val: lp.Listen, nval: Batch, seed: int, lr: float, epochs: int) -> Member:
    torch.manual_seed(seed)
    rng, model = np.random.default_rng(seed), Member(int(m["cfg"]["hidden"])).to(DEV)
    model.load_state_dict(m["state"])
    c = train.count.float()
    cw = ((c.sum() / c).sqrt() / (c.sum() / c).sqrt().mean()).to(DEV)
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
            best, keep = s, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(keep)
    return model


def meets(r: dict, q: dict, ref: dict, qref: dict) -> bool:
    """The conditions of the log that `val` can decide, against v091a."""
    return (q["cut_in"] <= qref["cut_in"] / 2 and q["reply"] >= qref["reply"] - 0.05 and r["in_time"] >= ref["in_time"] - 0.03
            and r["mid"] <= ref["mid"] + 0.01 and r["idle"] <= ref["idle"] + 0.01 and r["unasked"] <= ref["unasked"] + 0.01
            and r["silence_latch"] <= ref["silence_latch"] and q["quiet_reply"] == 0 and q["quiet_latch"] <= qref["quiet_latch"])


def pick_within_bar(out: Path, val: lp.Listen, hold: lp.Listen, nval: Batch) -> None:
    log = json.loads((out / "results.json").read_text(encoding="utf-8"))
    ref, best = log["v091a"], None
    for name in [n for n in log if (out / f"{n}.pt").exists()]:
        models = []
        for m in torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True):
            models.append(Member(int(m["cfg"]["hidden"])).to(DEV))
            models[-1].load_state_dict(m["state"])
        o, n, h = predict(models, val), predict(models, nval), predict(models, hold)
        ok = []
        for bi in np.arange(0.5, 3.6, 0.125):
            for bs in np.arange(-2.5, 1.6, 0.125):
                bias = (float(bi), float(bs))
                q = replies(n, nval, bias)
                if q["cut_in"] <= ref["batch_val"]["cut_in"] / 2 and meets(r := lp.metrics(o, val, bias), q, ref["val"], ref["batch_val"]):
                    ok.append((q["cut_in"], -r["in_time"], bias, r, q))
        print(name, "biases that meet the bar:", len(ok), flush=True)
        if ok:
            cut, _, bias, r, q = min(ok, key=lambda t: t[:2])
            got = {"result": name, "bias": bias, "val": r, "holdout": lp.metrics(h, hold, bias), "batch_val": q}
            print(json.dumps(got), flush=True)
            if best is None or cut < best["batch_val"]["cut_in"]:
                best = got
    if best is None:
        print("nothing meets the bar", flush=True)
        return
    (out / "picked.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print("picked", best["result"], best["bias"], flush=True)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out, dirs = Path(args[0]), [Path(a) for a in args[1:]]
    final = next((a.split("=")[1] for a in sys.argv if a.startswith("--test=")), None)
    if final:
        test, picked = Batch(dirs, "test"), torch.load(out / f"{final}.pt", map_location="cpu", weights_only=True)
        models = []
        for m in picked:
            models.append(Member(int(m["cfg"]["hidden"])).to(DEV))
            models[-1].load_state_dict(m["state"])
        bias = json.loads((out / "picked.json").read_text(encoding="utf-8"))["bias"]
        print("TEST", final, json.dumps(replies(predict(models, test), test, bias)), flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    val, hold, nval = lp.Listen("val"), lp.Listen("holdout"), Batch(dirs, "val")
    if "--bar" in sys.argv:
        pick_within_bar(out, val, hold, nval)
        return
    start = torch.load(V09 / "option_c_v4/candidates/A/members.pt", map_location="cpu", weights_only=True)["listen"]
    log = {}

    def note(name: str, models: list[Member], bias: tuple[float, float] | None = None) -> None:
        o, q, h = predict(models, val), predict(models, nval), predict(models, hold)
        score = None
        if bias is None:
            bias, _, score = calibrate(o, val, q, nval)
        log[name] = {"bias": bias, "score": score, "val": lp.metrics(o, val, bias), "holdout": lp.metrics(h, hold, bias), "batch_val": replies(q, nval, bias)}
        print(name, json.dumps(log[name]), flush=True)
        (out / "results.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    stock = []
    for m in start:
        stock.append(Member(int(m["cfg"]["hidden"])).to(DEV))
        stock[-1].load_state_dict(m["state"])
    note("v091a", stock, SHIPPED)
    note("v091a_recalibrated", stock)
    old, new = lp.Listen("train"), Batch(dirs, "train")
    for name, k, lr, epochs in (("talks_x1", 1, 3e-4, 8), ("talks_x2", 2, 3e-4, 8), ("talks_x4", 4, 3e-4, 8)):
        train = Joined(old, new, k)
        models = [fit(m, train, val, nval, 500 + i, lr, epochs) for i, m in enumerate(start)]
        note(name, models)
        torch.save([{"cfg": m["cfg"], "state": {k2: v.cpu() for k2, v in x.state_dict().items()}} for m, x in zip(start, models)], out / f"{name}.pt")


if __name__ == "__main__":
    main()
