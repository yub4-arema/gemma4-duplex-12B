"""Train the nod head: when would a listener nod while the user is still talking.

Starts from v0.9.0's LISTENING members, so it only has to learn what is new. `val` picks the variant and the
threshold. `test` is read only with --test, once, against docs/logs/2026-12-16-backchannel-criteria.md.

    python train_nod.py <teacher: listener|moment|written> <listen_members.pt> <out_dir> <data_dir>... [--test]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIM, TICK, DEV = 3840, 0.24, torch.device("cuda")
UNSURE = {"listener": (0.3, 0.7), "moment": (0.27, 0.73), "written": (0.1, 0.5)}  # between these there is no clear opinion
VAL_FALSE_PER_MIN = 0.8  # the line is 1.0; the margin covers the step from val to test
VARIANTS = {"all": ("body", "gru", "out"), "gru": ("gru", "out"), "out": ("out",)}


class Nod(nn.Module):
    def __init__(self, member: dict, drop: float = 0.3) -> None:
        super().__init__()
        h, st = int(member["cfg"]["hidden"]), member["state"]
        self.body = nn.Sequential(nn.Linear(2 * DIM, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, 1)
        self.drop = nn.Dropout(drop)
        self.body.load_state_dict({k[5:]: v for k, v in st.items() if k.startswith("body.")})
        self.gru.load_state_dict({k[4:]: v for k, v in st.items() if k.startswith("gru.")})
        w, b = st["head.1.weight"], st["head.1.bias"]
        with torch.no_grad():  # SPEAK minus LISTEN: "this is a place to come in"
            self.out.weight.copy_((w[2] - w[1])[None])
            self.out.bias.copy_((b[2] - b[1])[None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.drop(self.gru(self.body(x))[0]))[..., 0]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def pauses(pcm: np.ndarray) -> np.ndarray:
    """Ticks that end in a pause between two stretches of speech. For the report and the loss weight only."""
    f = pcm[: pcm.size // 640 * 640].reshape(-1, 640).astype(np.float64)
    db = 10 * np.log10((f**2).mean(1) + 1e-9)
    loud = db > np.percentile(db, 95) - 25
    on = np.flatnonzero(loud)
    ends = np.arange(1, len(loud) // 6 + 1) * 6
    return np.array([not loud[e - 5 : e].any() and on[0] < e <= on[-1] for e in ends])


def load(dirs: list[Path], teacher: str, splits: tuple[str, ...]) -> list[dict]:
    lo, hi = UNSURE[teacher]
    out = []
    for d in dirs:
        feats = {}
        for p in sorted(d.glob("feats_w*.npz")):
            with np.load(p) as z:
                feats |= {k: z[k] for k in z.files}
        spoken = (d / "align.jsonl").exists()  # a folder of quiet rooms has no words
        labels = {r["id"]: dict(zip(r["positions"], r["p"])) for r in rows(d / f"labels_{teacher}.jsonl")} if spoken else {}
        ends = {r["key"]: {c["chars"]: c["end_s"] for c in r["word_cuts"]} for r in rows(d / "align.jsonl") if r.get("ok")} if spoken else {}
        for c in rows(d / "clips.jsonl"):
            if c["split"] not in splits or c["source"] == "interrupts" or (c["source"] == "talks" and c["id"] not in labels):
                continue
            n = c["n_chunks"]
            p, t = np.zeros(n, np.float32), (np.arange(n) + 1) * TICK
            near = np.zeros(n, bool)
            for pos, v in labels.get(c["id"], {}).items():
                at = c["lead_ms"] / 1000 + ends[c["id"]][pos]
                here = (t >= at) & (t < at + 2 * TICK)
                p[here] = np.maximum(p[here], v)
                if v >= lo:  # one tick early or two late is neither a hit nor a mistake
                    near |= (t >= at - TICK) & (t < at + 4 * TICK)
            x = torch.from_numpy(feats[c["id"]]).float()
            x = torch.cat([F.layer_norm(x[:, :DIM], (DIM,)), F.layer_norm(x[:, DIM:], (DIM,))], 1).to(DEV)
            y = np.where(p >= hi, 1, np.where((p < lo) & ~near, 0, -1))
            out.append({"id": c["id"], "split": c["split"], "source": c["source"], "kind": c.get("kind", "short"),
                        "x": x, "p": p, "y": y, "gap": pauses(np.load(d / c["audio"]))[:n]})
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.sort(neg)
    return float(((np.searchsorted(s, pos, "left") + np.searchsorted(s, pos, "right")) / 2).mean() / len(neg))


def fires(score: np.ndarray, tau: float) -> np.ndarray:
    """A nod starts where the score rises past the threshold. Why no minimum spacing: the head decides, not a timer."""
    up = score >= tau
    return np.flatnonzero(up & ~np.concatenate([[False], up[:-1]]))


def report(data: list[dict], scores: list[np.ndarray], tau: float) -> dict:
    false = hit = total = 0
    for d, s in zip(data, scores):
        at = fires(s, tau)
        false += int((d["y"][at] == 0).sum())
        edge = np.flatnonzero(np.diff(np.concatenate([[0], d["y"] == 1, [0]])))
        for a, b in edge.reshape(-1, 2):
            total += 1
            hit += bool(((at >= a) & (at < b)).any())
    y, s, g = (np.concatenate(v) for v in ([d["y"] for d in data], scores, [d["gap"] for d in data]))
    minutes = len(y) * TICK / 60
    return {"false_per_min": false / minutes, "hit": hit / max(1, total), "n_hit": hit, "n": total, "minutes": minutes,
            "auc": auc(s[y == 1], s[y == 0]), "auc_gap": auc(s[(y == 1) & g], s[(y == 0) & g]), "unsure": float((y < 0).mean())}


def threshold(data: list[dict], scores: list[np.ndarray]) -> float:
    grid = np.quantile(np.concatenate(scores), np.linspace(0.5, 1, 400))
    good = [t for t in grid if report(data, scores, t)["false_per_min"] <= VAL_FALSE_PER_MIN]
    return float(max(good, key=lambda t: report(data, scores, t)["hit"])) if good else float(grid[-1])


@torch.no_grad()
def predict(models: list[Nod], data: list[dict]) -> list[np.ndarray]:
    return [torch.stack([m.eval()(d["x"][None])[0] for m in models]).mean(0).cpu().numpy() for d in data]


def fit(member: dict, train: list[dict], val: list[dict], parts: tuple[str, ...], seed: int) -> Nod:
    torch.manual_seed(seed)
    rng, m = np.random.default_rng(seed), Nod(member).to(DEV)
    for name, p in m.named_parameters():
        p.requires_grad = name.split(".")[0] in parts
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4 if len(parts) > 1 else 3e-3, weight_decay=0.05)
    best, keep = -1.0, None
    for _ in range(30):
        m.train()
        for ids in np.array_split(rng.permutation(len(train)), max(1, len(train) // 16)):
            ds = [train[i] for i in ids]
            x = nn.utils.rnn.pad_sequence([d["x"] for d in ds], batch_first=True)
            p, w = torch.zeros(x.shape[:2], device=DEV), torch.zeros(x.shape[:2], device=DEV)
            for k, d in enumerate(ds):
                n = len(d["p"])
                p[k, :n] = torch.from_numpy(d["p"])
                w[k, :n] = torch.from_numpy(np.where(d["y"] < 0, 0.0, np.where((d["y"] == 0) & d["gap"], 2.0, 1.0)))
            loss = (F.binary_cross_entropy_with_logits(m(x), p, reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        r = report(val, predict([m], val), 1e9)
        if r["auc"] + r["auc_gap"] > best:
            best, keep = r["auc"] + r["auc_gap"], {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(keep)
    return m


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--test"]
    teacher, members, out, dirs = args[0], torch.load(args[1], map_location="cpu", weights_only=True), Path(args[2]), [Path(a) for a in args[3:]]
    members = members["listen"] if isinstance(members, dict) else members
    out.mkdir(parents=True, exist_ok=True)
    if "--test" in sys.argv:
        pick = torch.load(out / "nod.pt", map_location="cpu", weights_only=True)
        models = [Nod(m).to(DEV) for m in members]
        for m, st in zip(models, pick["states"]):
            m.load_state_dict(st)
        test = load(dirs, teacher, ("test",))
        r = report(test, predict(models, test), pick["tau"])
        ok = r["false_per_min"] <= 1.0 and r["hit"] >= 0.4 and r["auc_gap"] >= 0.75
        print("TEST", json.dumps(r), "PASS" if ok else "FAIL", flush=True)
        return
    data = load(dirs, teacher, ("train", "val"))
    train, val = ([d for d in data if d["split"] == s] for s in ("train", "val"))
    print("clips", len(train), len(val), "nod ticks", sum(int((d["y"] == 1).sum()) for d in train), flush=True)
    start = predict([Nod(m).to(DEV) for m in members], val)
    print("before training", json.dumps(report(val, start, threshold(val, start))), flush=True)
    best = None
    for name, parts in VARIANTS.items():
        models = [fit(m, train, val, parts, 10 + i) for i, m in enumerate(members)]
        s = predict(models, val)
        tau = threshold(val, s)
        r = report(val, s, tau)
        print(name, "tau %.3f" % tau, json.dumps(r), flush=True)
        if best is None or r["hit"] > best[0]:
            best = (r["hit"], name, tau, models)
    torch.save({"variant": best[1], "tau": best[2], "states": [{k: v.cpu() for k, v in m.state_dict().items()} for m in best[3]]}, out / "nod.pt")
    print("picked", best[1], flush=True)


if __name__ == "__main__":
    main()
