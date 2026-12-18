"""Train the heads of the integrated probe (listening / gap / playing) from feature tables, in two ways that write the same bundle.

    python fit_all.py --mode {unified,split} --out <bundle> --base <bundle> --table <manifest.jsonl>:<feats dir> [--table ...]

split:   one ensemble per state, each with its own trunk (the same as the single-head fits).
unified: one ensemble whose trunk (input linear + LayerNorm + GRU) is shared and trained on all three states at once, each state
         with its own output layer; when exported the trunk is copied into every state (`export_shared`), so the runtime reads
         both versions in the same way.
Labels come from `manifest_all.row_labels` (the script values and the synthesis timeline). Biases and hysteresis are chosen on
the validation rows by replaying the session's rule on the head's scores. torch is imported only when training.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

D, H = 3840, 128
TICK_MS = 240.0
USER_FALSE_MAX = 0.05  # silence in the gap may read as USER at most this often (the session leaves the gap on it)


def export_shared(body: dict, heads: dict) -> dict:
    """Weights of a bundle from a shared trunk: `body[i]` ({name: array}) is copied under every state, next to that state's own
    output layers `heads[state][i]`. Keys are `<state>.<member>.<name>`. Copies, never references."""
    out = {}
    for state, per_member in heads.items():
        for i, head in per_member.items():
            for name, arr in body[i].items():
                out[f"{state}.{i}.{name}"] = np.array(arr, copy=True)
            for name, arr in head.items():
                out[f"{state}.{i}.{name}"] = np.array(arr, copy=True)
    return out


# ------------------------------------------------------------------ training (torch from here on)
def build_net(states: list[str]):
    import torch.nn as nn
    import torch.nn.functional as F
    from tofu_duplex import probe as PR

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(nn.Linear(2 * D, H), nn.LayerNorm(H))
            self.gru = nn.GRU(H, H, batch_first=True)
            self.heads = nn.ModuleDict({s: nn.Sequential(nn.Dropout(0.1), nn.Linear(H, len(PR.HEAD_CLASSES[s]))) for s in states})

        def forward(self, x, state):
            b, t, _ = x.shape
            x = F.layer_norm(x.reshape(b, t, 2, D), (D,)).reshape(b, t, 2 * D)
            out, _ = self.gru(F.gelu(self.body(x)))
            return self.heads[state](out)

    return Net()


def net_arrays(net) -> tuple[dict, dict]:
    """(trunk arrays, {state: output-layer arrays}) with the names the runtime reads."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    trunk = {k: v for k, v in sd.items() if not k.startswith("heads.")}
    heads = {}
    for k, v in sd.items():
        if k.startswith("heads."):
            _, state, rest = k.split(".", 2)
            heads.setdefault(state, {})["head." + rest] = v
    return trunk, heads


def load_rows(tables: list[str], torch, shift_ticks: int = 1):
    import manifest_all as MA

    items = []
    for spec in tables:
        mpath, fdir = spec.rsplit(":", 1) if not Path(spec).exists() else (spec, "")
        rows = [json.loads(l) for l in Path(mpath).read_text(encoding="utf-8").splitlines() if l.strip()]
        store = {}
        for f in sorted(Path(fdir).glob("f_w*.npz")):
            with np.load(f) as z:
                for k in z.files:
                    store[k] = torch.from_numpy(z[k])
        for r in rows:
            if r["id"] not in store:
                continue
            if "head" not in r:
                r = {**r, "head": "playing" if "label_kind" in r else "listening"}
            x = store[r["id"]]
            r = {**r, "n_ticks": x.shape[0]}
            if r["head"] == "playing":
                r.setdefault("shift_ticks", shift_ticks)  # y1: the first YIELD tick is one tick after the one that holds the onset
            items.append((r, x, torch.tensor(MA.row_labels(r), dtype=torch.long)))
            if r["head"] == "listening":  # the gap head is read in the listening state too: the same features, all-WAIT labels
                items.append(({**r, "head": "gap", "gap_kind": None, "expect": "stay", "src_head": "listening"}, x,
                              torch.tensor(MA.gap_labels_for_row(r), dtype=torch.long)))
    return items


def run_batches(items, state, size, shuffle, rng):
    import torch

    sel = [it for it in items if it[0]["head"] == state]
    idx = list(range(len(sel)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        chunk = [sel[j] for j in idx[i : i + size]]
        t = max(c[1].shape[0] for c in chunk)
        x = torch.zeros(len(chunk), t, 2 * D, dtype=torch.float16)
        y = torch.full((len(chunk), t), -100, dtype=torch.long)
        for k, (_, xi, yi) in enumerate(chunk):
            x[k, : xi.shape[0]] = xi
            y[k, : yi.shape[0]] = yi
        yield state, x, y


def train_net(train, states, seed, epochs, dev, weights):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_net(states).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    boot = [train[i] for i in rng.integers(0, len(train), len(train))]
    per_epoch = sum(-(-sum(1 for it in boot if it[0]["head"] == s) // 16) for s in states)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=max(1, epochs * per_epoch))
    for _ in range(epochs):
        net.train()
        todo = [b for s in states for b in run_batches(boot, s, 16, True, rng)]
        for j in rng.permutation(len(todo)):  # the states take turns in a random order
            state, x, y = todo[j]
            x, y = x.to(dev).float(), y.to(dev)
            logits = net(x, state)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), weight=weights[state], ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
    return net.eval()


def ensemble_lp(nets, x, state, dev):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        return torch.stack([F.log_softmax(n(x[None].to(dev).float(), state)[0], dim=-1) for n in nets]).mean(0).cpu().numpy()


# ------------------------------------------------------------------ replay of the session's rule, per state
def decide(lp: np.ndarray, alpha: float, bias: np.ndarray, confirm: int = 1, base: int = 0) -> np.ndarray:
    """EMA of the scores plus the bias, argmax; a non-base decision needs `confirm` ticks in a row."""
    out, prev, run, last = [], None, 0, base
    for row in lp:
        prev = row if prev is None else alpha * row + (1 - alpha) * prev
        d = int(np.argmax(prev + bias))
        run = run + 1 if (d != base and d == last) else (1 if d != base else 0)
        last = d
        out.append(d if (d == base or run >= confirm) else base)
    return np.array(out)


def require_taught_outputs(state, counts):
    """Every output of a head needs positives in the table: an output that is never taught is still exported, and then it is noise."""
    from tofu_duplex import probe as PR

    classes = PR.HEAD_CLASSES[state]
    if len(counts) != len(classes):
        raise ValueError(f"{state}: {len(counts)} class counts for {len(classes)} outputs {classes}")
    missing = [c for c, n in zip(classes, counts) if n <= 0]
    if missing:
        raise ValueError(f"{state}: no positives for {', '.join(missing)} in the training table")


def replay_gap(val, lps, alpha, bias, confirm):
    """G5/G6 numbers: a speak scene is a hit if INITIATE/CONTINUE comes (first, after the natural moment minus 1 s); a stay scene is
    a false start if one comes at all."""
    hit = hit_n = false = false_n = early = 0
    u_n = u_hit = u_early = s_n = s_false = 0  # USER: rows where the user starts to talk / silence rows
    for (r, x, y), lp in zip(val, lps):
        d = decide(lp, alpha, bias, confirm)
        onset = r.get("user_onset_ms")
        if onset is None:
            s_n += 1
            s_false += bool((d == 3).any())
        else:
            u_n += 1
            at = next(n for n in range(len(d) + 1) if (n + 1) * TICK_MS >= onset)  # first tick that ends at or after the onset
            u_hit += bool((d[at:] == 3).any())
            u_early += bool((d[:at] == 3).any())
        which = 2 if r["gap_kind"] == "continuation" else 1  # a listening row (no gap_kind) is read for INITIATE only
        first = np.flatnonzero(d == which)
        if r["expect"] == "stay":
            false_n += 1
            false += bool(len(first))
        else:
            hit_n += 1
            hit += bool(len(first))
            early += bool(len(first) and (first[0] + 1) * TICK_MS < r["silence_from_ms"] + 1000.0 * (r.get("natural_after_s") or 0) - 1000.0)
    return {"hit": hit / max(1, hit_n), "false": false / max(1, false_n), "early": early / max(1, hit_n), "n": [hit_n, false_n],
            "user_hit": u_hit / max(1, u_n), "user_early": u_early / max(1, u_n), "user_false": s_false / max(1, s_n), "user_n": [u_n, s_n]}


def replay_listening4(val, lps, alpha, bias, bc_confirm):
    """G8 numbers with fit.replay, and G4's: share of talks with a backchannel, share of backchannels inside a window (the
    flagged point -240..+480 ms), and backchannels on short clips (where none is due)."""
    import fit as F8

    base = F8.replay(val, lps, alpha, bias)
    got = talks = hit = miss = on_short = short_n = 0
    for (r, x, y), lp in zip(val, lps):
        d = decide(lp, alpha, bias, 1)
        keep = np.array([n for n in np.flatnonzero(d == 3) if (d[max(0, n - bc_confirm + 1) : n + 1] == 3).all()], dtype=int)
        if r["kind"] == "talks":
            talks += 1
            got += bool(len(keep))
            for n in keep:
                inside = any(p - 240.0 <= (n + 1) * TICK_MS <= p + 480.0 for p in r.get("bc_ms") or [])
                hit += inside
                miss += not inside
        elif r["kind"] in ("short_reply", "short_wait"):
            short_n += 1
            on_short += bool(len(keep))
    return {**base, "bc_got": got / max(1, talks), "bc_in_zone": hit / max(1, hit + miss), "bc_on_short": on_short / max(1, short_n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unified", "split"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--table", action="append", required=True, help="<manifest.jsonl>:<feature dir> (repeatable)")
    ap.add_argument("--states", default="listening,gap,playing")
    ap.add_argument("--members", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bc-weight", type=float, default=3.0)
    ap.add_argument("--onset-shift-ticks", type=int, default=1)
    args = ap.parse_args()

    import torch
    import fit as F8
    from tofu_duplex import probe as PR

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    states = args.states.split(",")
    items = load_rows(args.table, torch, args.onset_shift_ticks)
    rng = np.random.default_rng(args.seed)
    val, train = [], []
    for it in items:
        (val if it[0].get("split") == "val" else train).append(it)
    for s in states:  # top the validation up to a tenth of the state's rows (the held-out ones are not trained on)
        mine = [it for it in train if it[0]["head"] == s]
        need = (len(mine) + sum(it[0]["head"] == s for it in val)) // 10 - sum(it[0]["head"] == s for it in val)
        if need > 0 and mine:
            held = {mine[i][0]["id"] for i in rng.choice(len(mine), need, replace=False)}
            val += [it for it in train if it[0]["id"] in held]
            train = [it for it in train if it[0]["id"] not in held]
    print({s: (sum(it[0]["head"] == s for it in train), sum(it[0]["head"] == s for it in val)) for s in states}, flush=True)
    weights = {}
    for s in states:
        k = len(PR.HEAD_CLASSES[s])
        c = torch.bincount(torch.cat([y[y >= 0] for r, _, y in train if r["head"] == s]), minlength=k).float()
        weights[s] = (c.sum() / (k * c.clamp(min=1))).clamp(max=5.0).to(dev)
        print(s, "class counts", c.tolist(), flush=True)
        require_taught_outputs(s, c.tolist())

    groups = [states] if args.mode == "unified" else [[s] for s in states]
    trained = {}  # state -> list of (net)
    shared = []
    for g in groups:
        nets = []
        for i in range(args.members):
            nets.append(train_net([it for it in train if it[0]["head"] in g], g, args.seed * 100 + i, args.epochs, dev, weights))
            print(g, "member", i, "done", flush=True)
        for s in g:
            trained[s] = nets
    # bias selection per state on the validation rows
    cfg = json.loads((args.base / "probe_config.json").read_text(encoding="utf-8"))
    with np.load(args.base / "probe_weights.npz") as z:
        weights_out = {k: z[k] for k in z.files}
    hyst = dict(cfg.get("hysteresis", {}))
    report = {}
    for s in states:
        vs = [it for it in val if it[0]["head"] == s]
        lps = [ensemble_lp(trained[s], x, s, dev) for _, x, _ in vs]
        best = None
        if s == "listening":
            alpha = 0.7
            for ib in (0.0, 1.0):
                for sb in (-4.0, -3.0, -2.0, -1.0, 0.0):
                    for bb in (-9.0, -7.0, -5.5, -4.0, -3.0, -2.0, -1.0, 0.0):
                        for bconf in (1, 2):
                            r = replay_listening4(vs, lps, alpha, np.array([ib, 0.0, sb, bb]), bconf)
                            score = r["mid"] + max(0.0, 0.9 - r["reply"]) + r["wait"] + max(0.0, (r["lat_ms"] or 1e4) - 400.0) / 1000.0 \
                                + args.bc_weight * (max(0.0, 0.75 - r["bc_got"]) + max(0.0, 0.85 - r["bc_in_zone"]) + r["bc_on_short"])
                            if best is None or score < best[0]:
                                best = (score, {"ACT_IDLE": ib, "ACT_LISTEN": 0.0, "ACT_SPEAK": sb, "ACT_BACKCHANNEL": bb}, {**r, "bc_confirm": bconf})
            cfg["listening_bias"], cfg["logit_ema_alpha_listening"] = best[1], alpha
            hyst["backchannel_confirm_ticks"] = best[2]["bc_confirm"]
        elif s == "gap":
            alpha = 0.7
            for ib in (-1.0, 0.0, 1.0):
                for cb in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0):
                    for ub in (-2.0, 0.0, 2.0):
                        for conf in (1, 2, 3):
                            r = replay_gap(vs, lps, alpha, np.array([0.0, ib, cb, ub]), conf)
                            score = (1.0 - r["hit"]) + 2.0 * r["false"] + r["early"] + 0.02 * conf \
                                + (1.0 - r["user_hit"]) + r["user_early"] + 20.0 * max(0.0, r["user_false"] - USER_FALSE_MAX)
                            if best is None or score < best[0]:
                                best = (score, {"ACT_WAIT": 0.0, "ACT_INITIATE": ib, "ACT_CONTINUE": cb, "ACT_USER": ub}, {**r, "confirm": conf})
            cfg["gap_bias"], cfg["logit_ema_alpha_gap"] = best[1], alpha
            hyst["initiate_confirm_ticks"] = hyst["continue_confirm_ticks"] = best[2]["confirm"]
        else:
            for ib in (0.0, 0.5, 1.0, 1.5, 2.0):
                for yb in (-12.0, -9.0, -7.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5):
                    r = F8.replay_playing(vs, lps, 1.0, np.array([ib, 0.0, yb]))
                    score = (r["lag_ms"] if r["lag_ms"] is not None else 1e4) / 1000.0 + args.bc_weight * max(0.0, r["bc_stop"] - 0.05) \
                        + 5.0 * r["ambient_stop"] + 3.0 * r["miss"] + 3.0 * r["early"]
                    if best is None or score < best[0]:
                        best = (score, {"ACT_IDLE": ib, "ACT_LISTEN": 0.0, "ACT_YIELD": yb}, r)
            cfg["playing_bias"], cfg["logit_ema_alpha_playing"] = best[1], 1.0
        print("chosen", s, best[1], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in best[2].items()}, flush=True)
        report[s] = {"bias": best[1], **{k: v for k, v in best[2].items()}, "val_rows": len(vs)}
    cfg["hysteresis"] = hyst

    # weights
    for s in states:
        for k in [k for k in weights_out if k.startswith(f"{s}.")]:
            del weights_out[k]
        cfg["heads"][s] = {"classes": list(PR.HEAD_CLASSES[s]), "members": [{"arch": "gru", "norm": "ln", "hidden": H} for _ in trained[s]]}
    if args.mode == "unified":
        parts = [net_arrays(n) for n in trained[states[0]]]
        weights_out.update(export_shared({i: p[0] for i, p in enumerate(parts)}, {s: {i: p[1][s] for i, p in enumerate(parts)} for s in states}))
    else:
        for s in states:
            parts = [net_arrays(n) for n in trained[s]]
            weights_out.update(export_shared({i: p[0] for i, p in enumerate(parts)}, {s: {i: p[1][s] for i, p in enumerate(parts)}}))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "probe_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(args.out / "probe_weights.npz", **weights_out)
    if (args.base / "calibration.json").exists():
        shutil.copy(args.base / "calibration.json", args.out / "calibration.json")
    (args.out / "fit_report.json").write_text(json.dumps({"mode": args.mode, "states": states, "report": report}, indent=1, default=float), encoding="utf-8")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
