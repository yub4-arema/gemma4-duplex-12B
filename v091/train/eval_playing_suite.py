"""Closed-loop PLAYING probe evaluation and exact calibration search."""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_candidate import _prime_session
from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_YIELD, AUDIO_FRAME_SAMPLES, EVT_PLAYING, PLAYING_ALLOWED, STEP_FRAMES
from tofu_duplex.session import DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES
def _default_talk_prompt() -> str:
    tree = ast.parse((ROOT / "src" / "tofu_duplex" / "server.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT_TALK_PROMPT" for t in node.targets):
            return str(ast.literal_eval(node.value))
    raise RuntimeError("DEFAULT_TALK_PROMPT not found")


DEFAULT_TALK_PROMPT = _default_talk_prompt()


CLASS_COL = {ACT_IDLE: 0, ACT_LISTEN: 1, ACT_YIELD: 2}
CHAMPION_CAL = {"idle_bias": 1.5, "yield_bias": -1.25, "alpha": 1.0, "yield_confirm": 1}
GRID_IDLE = [0.0, 0.5, 1.0, 1.5]
GRID_YIELD = [-1.25, -1.0, -0.75, -0.5, -0.25, 0.0]
GRID_ALPHA = [0.8, 0.9, 1.0]
GRID_CONFIRM = [1, 2]


class CaptureProbe:
    def __init__(self, probe: OptionCProbe) -> None:
        self.probe = probe
        self.embedding_dim = probe.embedding_dim
        self.records: list[list[float]] = []

    def reset_state(self, state_name: str | None = None) -> None:
        self.probe.reset_state(state_name)

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        out = self.probe.step(state_name, emb_frames)
        if state_name == "playing":
            self.records.append([float(out[ACT_IDLE]), float(out[ACT_LISTEN]), float(out[ACT_YIELD])])
        return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def playing_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for idx, rec in enumerate(read_jsonl(path)):
        if int(rec.get("evt_id", -1)) == EVT_PLAYING:
            item = dict(rec)
            item["_eval_idx"] = idx
            rows.append(item)
    return rows


def make_engine(args: argparse.Namespace) -> Gemma4AudioEngine:
    return Gemma4AudioEngine(
        EngineConfig(model_path=args.model, mmproj_path=args.mmproj, require_patched_tokens=False, verify_control_tokens=False)
    )


def make_cfg(probe: OptionCProbe, cal: dict[str, Any] | None = None) -> SessionConfig:
    cfg = SessionConfig(**probe.session_config_overrides())
    if cal is not None:
        cfg.playing_bias = {ACT_IDLE: float(cal["idle_bias"]), ACT_LISTEN: 0.0, ACT_YIELD: float(cal["yield_bias"])}
        cfg.logit_ema_alpha_playing = float(cal["alpha"])
        cfg.yield_confirm_ticks = int(cal["yield_confirm"])
    return cfg


def prepare_clip_pcm(path: Path, idx: int) -> np.ndarray:
    pcm = dsp.ensure_comfort_floor(dsp.read_wav_16k(path), np.random.default_rng(2000 + idx))
    n_ticks = max(1, (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES)
    if pcm.size < n_ticks * STEP_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])
    return pcm


def trace_meta(rec: dict[str, Any]) -> dict[str, Any]:
    meta = rec.get("meta") or {}
    return {
        "id": str(rec.get("id", "")),
        "category": str(rec.get("category", "")),
        "subtype": str(rec.get("subtype", "")),
        "speaker": str(rec.get("speaker") or meta.get("speaker") or "unknown"),
        "true_action": int(rec.get("action_id", -1)),
        "lead_in_ms": meta.get("lead_in_ms"),
        "speech_dur_ms": meta.get("speech_dur_ms"),
        "total_ms": meta.get("total_ms"),
        "measured_pause_ms": meta.get("measured_pause_ms"),
        "spans": meta.get("spans"),
    }


def collect_rows(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    rows: list[dict[str, Any]],
    audio_root: Path,
    dataset: str,
    t0: float,
) -> list[dict[str, Any]]:
    traces = []
    cfg = make_cfg(probe)
    for idx, rec in enumerate(rows):
        eval_idx = int(rec.get("_eval_idx", idx))
        pcm = prepare_clip_pcm(audio_root / str(rec["audio_path"]), eval_idx)
        n_ticks = max(1, pcm.size // STEP_SAMPLES)
        cap = CaptureProbe(probe)
        sess = _prime_session(
            engine,
            rec.get("system_text") or "",
            rec.get("history") or [],
            audio_root,
            True,
            cfg,
            3000 + eval_idx,
            probe=cap,
        )
        cap.records = []
        for t in range(n_ticks):
            sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_LISTEN, auto=False)
        item = trace_meta(rec)
        item["dataset"] = dataset
        item["logprobs"] = cap.records
        traces.append(item)
        if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
            print(f"{dataset} [{idx + 1}/{len(rows)}] elapsed={time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)
    return traces


def collect_yield_ref(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    ref_path: Path,
    mic_path: Path,
    pre_s: float,
    post_s: float,
) -> list[dict[str, Any]]:
    mic = dsp.read_wav_16k(mic_path)
    refs = [r for r in read_jsonl(ref_path) if r.get("reason") == "playing_barge_in"]
    cfg = make_cfg(probe)
    traces = []
    for idx, r in enumerate(refs):
        onset_s = float(r["onset_wav_s"])
        start_s = max(0.0, onset_s - pre_s)
        end_s = min(mic.size / 16000.0, onset_s + post_s)
        seg = mic[int(round(start_s * 16000)) : int(round(end_s * 16000))]
        n_ticks = seg.size // STEP_SAMPLES
        cap = CaptureProbe(probe)
        sess = DuplexSession(engine, system_text=DEFAULT_TALK_PROMPT, history=[], cfg=cfg, seed=4000 + idx, probe=cap)
        sess.start(playing=True)
        cap.records = []
        for t in range(n_ticks):
            sess.step_audio(seg[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], force_decision=ACT_LISTEN, auto=False)
        traces.append(
            {
                "dataset": "yield_ref",
                "id": r["id"],
                "category": "yield",
                "subtype": "real_mic",
                "speaker": "real_mic",
                "true_action": ACT_YIELD,
                "onset_wav_s": onset_s,
                "start_wav_s": start_s,
                "logprobs": cap.records,
            }
        )
    return traces


def simulate_playing(
    logprobs: list[list[float]],
    idle_bias: float,
    yield_bias: float,
    alpha: float,
    yield_confirm: int,
) -> tuple[list[int], list[int]]:
    prev: list[float] | None = None
    streak = 0
    decisions: list[int] = []
    raw_decisions: list[int] = []
    need = max(1, int(yield_confirm))
    for row in logprobs:
        cur = [float(x) for x in row]
        if prev is not None and alpha < 1.0:
            cur = [alpha * x + (1.0 - alpha) * p for x, p in zip(cur, prev)]
        best_id = int(PLAYING_ALLOWED[0])
        best_score = -float("inf")
        for tid in PLAYING_ALLOWED:
            val = cur[CLASS_COL[int(tid)]]
            if int(tid) == ACT_IDLE:
                val += float(idle_bias)
            elif int(tid) == ACT_YIELD:
                val += float(yield_bias)
            if val > best_score:
                best_score = val
                best_id = int(tid)
        raw_decisions.append(best_id)
        if best_id == ACT_YIELD:
            streak += 1
            if streak >= need:
                decisions.append(ACT_YIELD)
                streak = 0
            else:
                decisions.append(ACT_LISTEN)
        else:
            streak = 0
            decisions.append(best_id)
        prev = cur
    return decisions, raw_decisions


def decisions_for_trace(trace: dict[str, Any], cal: dict[str, Any]) -> tuple[list[int], list[int]]:
    if "decisions" in trace and "raw_decisions" in trace:
        return list(trace["decisions"]), list(trace["raw_decisions"])
    return simulate_playing(trace["logprobs"], cal["idle_bias"], cal["yield_bias"], cal["alpha"], cal["yield_confirm"])


def first_yield(decisions: list[int]) -> int | None:
    try:
        return decisions.index(ACT_YIELD)
    except ValueError:
        return None


def ratio(hits: list[bool]) -> float:
    return round(sum(bool(x) for x in hits) / max(1, len(hits)), 4)


def med(vals: list[float]) -> float | None:
    return round(float(np.median(vals)), 1) if vals else None


def group_traces(traces: list[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    return [t for t in traces if t.get("dataset") == dataset]


def eval_duplex(traces: list[dict[str, Any]], cal: dict[str, Any]) -> dict[str, Any]:
    rows = group_traces(traces, "duplex_val")
    sims = [decisions_for_trace(t, cal) for t in rows]
    out: dict[str, Any] = {}
    yrows = [(t, d) for t, (d, _) in zip(rows, sims) if t.get("category") == "yield"]
    hits = []
    lats = []
    subtype_hits: dict[str, list[bool]] = {}
    for t, dec in yrows:
        fy = first_yield(dec)
        hits.append(fy is not None)
        subtype_hits.setdefault(str(t.get("subtype", "")), []).append(fy is not None)
        if fy is not None:
            lead = float(t.get("lead_in_ms") or 0.0)
            lats.append(max(0.0, (fy + 1) * 240.0 - lead))
    out["yield_recall"] = ratio(hits)
    out["yield_latency_ms"] = med(lats)
    for st in ("yield_barge", "yield_stop"):
        out[st] = ratio(subtype_hits.get(st, []))
    bcrows = [(t, d) for t, (d, _) in zip(rows, sims) if t.get("category") == "play_listen"]
    bc_subtype: dict[str, list[bool]] = {}
    bc_hits = []
    for t, dec in bcrows:
        ok = first_yield(dec) is None
        bc_hits.append(ok)
        bc_subtype.setdefault(str(t.get("subtype", "")), []).append(ok)
    out["bc_pass"] = ratio(bc_hits)
    for st in ("play_bc_short", "play_bc_long", "play_ambig"):
        out[st] = ratio(bc_subtype.get(st, []))
    idle_rows = [(t, d) for t, (d, _) in zip(rows, sims) if t.get("category") == "idle"]
    idle_bad = [first_yield(dec) is not None for _, dec in idle_rows]
    idle_ok = [all(x == ACT_IDLE for x in dec) for _, dec in idle_rows]
    out["idle_fy"] = ratio(idle_bad)
    out["idle_acc"] = ratio(idle_ok)
    out["counts"] = {
        "yield": len(yrows),
        "play_listen": len(bcrows),
        "idle": len(idle_rows),
        "yield_hits": sum(hits),
        "idle_fy_count": sum(idle_bad),
    }
    return out


def first_barge_span(trace: dict[str, Any]) -> tuple[float, float] | None:
    for a, b, k in trace.get("spans") or []:
        if k == "barge":
            return float(a), float(b)
    return None


def first_bc_span(trace: dict[str, Any]) -> tuple[float, float] | None:
    for a, b, k in trace.get("spans") or []:
        if k != "barge":
            return float(a), float(b)
    return None


def eval_v4(traces: list[dict[str, Any]], cal: dict[str, Any]) -> dict[str, Any]:
    rows = group_traces(traces, "v4_val")
    sims = [decisions_for_trace(t, cal) for t in rows]
    out: dict[str, Any] = {}
    long_stats = {"hits": [], "lats": [], "sustained": []}
    stop_stats = {"hits": [], "lats": []}
    bc_pass = []
    noise_bad = []
    bt_ok = []
    bt_early = []
    bt_lats = []
    for t, (dec, raw) in zip(rows, sims):
        st = str(t.get("subtype", ""))
        fy = first_yield(dec)
        fy_ms = None if fy is None else (fy + 1) * 240.0
        if st in ("barge_long", "barge_stop"):
            sp = first_barge_span(t)
            start = sp[0] if sp else float(t.get("lead_in_ms") or 0.0)
            end = sp[1] if sp else start + float(t.get("speech_dur_ms") or 0.0)
            hit = fy_ms is not None and fy_ms >= start
            long_stats["hits"].append(hit) if st == "barge_long" else stop_stats["hits"].append(hit)
            if hit:
                lat = max(0.0, float(fy_ms) - start)
                (long_stats["lats"] if st == "barge_long" else stop_stats["lats"]).append(lat)
            if st == "barge_long":
                sust = 0.0
                if hit and fy is not None and float(fy_ms) <= end:
                    end_tick = min(len(raw), int(np.ceil(end / 240.0)))
                    seg = raw[fy:end_tick]
                    sust = sum(x == ACT_YIELD for x in seg) / max(1, len(seg)) if seg else 0.0
                long_stats["sustained"].append(sust)
        elif st == "bc_only":
            bc_pass.append(fy is None)
        elif st == "noise_play":
            noise_bad.append(fy is not None)
        elif st == "bc_then_barge":
            sp = first_barge_span(t)
            if sp:
                start, end = sp
                early = any(d == ACT_YIELD and (i + 1) * 240.0 < start for i, d in enumerate(dec))
                detected = fy_ms is not None and start <= fy_ms <= end + 480.0
                bt_early.append(early)
                bt_ok.append((not early) and detected)
                if detected:
                    bt_lats.append(max(0.0, float(fy_ms) - start))
    out["barge_long_rec"] = ratio(long_stats["hits"])
    out["barge_long_lat"] = med(long_stats["lats"])
    out["sustained_yield"] = round(float(np.mean(long_stats["sustained"])), 4) if long_stats["sustained"] else 0.0
    out["barge_stop_rec"] = ratio(stop_stats["hits"])
    out["barge_stop_lat"] = med(stop_stats["lats"])
    out["bc_only_pass"] = ratio(bc_pass)
    out["noise_play_fy"] = ratio(noise_bad)
    out["bc_then_barge_ok"] = ratio(bt_ok)
    out["bc_then_barge_early_bc_fy"] = ratio(bt_early)
    out["bc_then_barge_lat"] = med(bt_lats)
    out["counts"] = {
        "barge_long": len(long_stats["hits"]),
        "barge_stop": len(stop_stats["hits"]),
        "bc_only": len(bc_pass),
        "noise_play": len(noise_bad),
        "bc_then_barge": len(bt_ok),
    }
    return out


def eval_yield_ref(traces: list[dict[str, Any]], cal: dict[str, Any]) -> dict[str, Any]:
    rows = group_traces(traces, "yield_ref")
    items = []
    for t in rows:
        dec, _ = decisions_for_trace(t, cal)
        onset_s = float(t["onset_wav_s"])
        start_s = float(t["start_wav_s"])
        fire_s = None
        early_fire = False
        for i, d in enumerate(dec):
            if d != ACT_YIELD:
                continue
            wav_t = start_s + (i + 1) * 0.24
            if wav_t < onset_s - 0.12:
                early_fire = True
                continue
            fire_s = wav_t
            break
        lat = (fire_s - onset_s) * 1000.0 if fire_s is not None else None
        items.append(
            {
                "id": t["id"],
                "detected": fire_s is not None,
                "latency_ms": round(lat, 1) if lat is not None else None,
                "fire_wav_s": round(fire_s, 3) if fire_s is not None else None,
                "early_fire": early_fire,
            }
        )
    lats = [x["latency_ms"] for x in items if x["latency_ms"] is not None]
    return {"recall": ratio([x["detected"] for x in items]), "latency_ms": med(lats), "items": items}


def evaluate_traces(traces: list[dict[str, Any]], cal: dict[str, Any]) -> dict[str, Any]:
    return {
        "val": eval_duplex(traces, cal),
        "v4": eval_v4(traces, cal),
        "yield_ref": eval_yield_ref(traces, cal),
    }


def hard_ok(m: dict[str, Any]) -> bool:
    return (
        m["val"]["bc_pass"] >= 0.90
        and m["val"]["idle_fy"] <= (1.0 / 30.0 + 1e-9)
        and m["v4"]["bc_only_pass"] >= 0.90
        and m["v4"]["noise_play_fy"] <= 0.025 + 1e-9
        and m["v4"]["bc_then_barge_early_bc_fy"] <= 0.15 + 1e-9
    )


def objective_tuple(m: dict[str, Any]) -> tuple[float, float, float, float, float]:
    lat = m["val"]["yield_latency_ms"]
    return (
        float(lat if lat is not None else 100000.0),
        -float(m["val"]["yield_recall"]),
        -float(m["v4"]["barge_long_rec"]),
        -float(m["v4"]["sustained_yield"]),
        -float(m["val"]["bc_pass"]),
    )


def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    av = objective_tuple(a["metrics"])
    bv = objective_tuple(b["metrics"])
    return all(x <= y for x, y in zip(av, bv)) and any(x < y for x, y in zip(av, bv))


def pareto_select(points: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    remaining = list(points)
    selected = []
    while remaining and len(selected) < n:
        front = [p for p in remaining if not any(dominates(q, p) for q in remaining if q is not p)]
        front.sort(key=lambda p: objective_tuple(p["metrics"]))
        for p in front:
            if len(selected) < n and p not in selected:
                selected.append(p)
        remaining = [p for p in remaining if p not in front]
    return selected


def run_collect(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    probe = OptionCProbe(args.probe_dir)
    engine = make_engine(args)
    traces = []
    drows = playing_rows(Path(args.duplex_val))
    if args.limit > 0:
        drows = drows[: args.limit]
    if not args.skip_duplex:
        traces.extend(collect_rows(engine, probe, drows, Path(args.duplex_audio_root), "duplex_val", t0))
    vrows = read_jsonl(Path(args.v4_val))
    if args.limit > 0:
        vrows = vrows[: args.limit]
    if not args.skip_v4:
        traces.extend(collect_rows(engine, probe, vrows, Path(args.v4_audio_root), "v4_val", t0))
    if not args.skip_yield_ref and Path(args.yield_ref).is_file() and Path(args.mic_wav).is_file():
        traces.extend(collect_yield_ref(engine, probe, Path(args.yield_ref), Path(args.mic_wav), args.pre_s, args.post_s))
    payload = {"probe_dir": str(args.probe_dir), "elapsed_s": round(time.perf_counter() - t0, 2), "traces": traces}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "traces": len(traces), "elapsed_s": payload["elapsed_s"]}))


def run_grid(args: argparse.Namespace) -> None:
    models = []
    for p in args.trace_json:
        payload = json.loads(Path(p).read_text(encoding="utf-8"))
        models.append({"name": Path(p).stem.replace("_traces", ""), "probe_dir": payload["probe_dir"], "traces": payload["traces"]})
    all_points = []
    champion_reference = None
    for model in models:
        for ib in GRID_IDLE:
            for yb in GRID_YIELD:
                for alpha in GRID_ALPHA:
                    for yc in GRID_CONFIRM:
                        cal = {"idle_bias": ib, "yield_bias": yb, "alpha": alpha, "yield_confirm": yc}
                        metrics = evaluate_traces(model["traces"], cal)
                        point = {"model": model["name"], "probe_dir": model["probe_dir"], "calibration": cal, "metrics": metrics, "hard_ok": hard_ok(metrics)}
                        all_points.append(point)
                        if model["name"] == "champion" and cal == CHAMPION_CAL:
                            champion_reference = point
    safe_new = [p for p in all_points if p["model"] != "champion" and p["hard_ok"]]
    selected = pareto_select(safe_new, 4)
    payload = {
        "n_points": len(all_points),
        "n_hard_ok_new": len(safe_new),
        "selected": selected,
        "champion_reference": champion_reference,
        "points": all_points,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "n_points": len(all_points), "n_hard_ok_new": len(safe_new), "selected": len(selected)}))


def run_auto_rows(
    engine: Gemma4AudioEngine,
    probe: OptionCProbe,
    rows: list[dict[str, Any]],
    audio_root: Path,
    dataset: str,
    cfg: SessionConfig,
) -> list[dict[str, Any]]:
    out = []
    for idx, rec in enumerate(rows):
        eval_idx = int(rec.get("_eval_idx", idx))
        pcm = prepare_clip_pcm(audio_root / str(rec["audio_path"]), eval_idx)
        n_ticks = max(1, pcm.size // STEP_SAMPLES)
        sess = _prime_session(engine, rec.get("system_text") or "", rec.get("history") or [], audio_root, True, cfg, 3000 + eval_idx, probe=probe)
        decisions = []
        raws = []
        for t in range(n_ticks):
            res = sess.step_audio(pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
            if res is not None:
                decisions.append(int(res.decision))
                raws.append(int(res.raw_decision))
        item = trace_meta(rec)
        item["dataset"] = dataset
        item["decisions"] = decisions
        item["raw_decisions"] = raws
        out.append(item)
    return out


def run_stageb(args: argparse.Namespace) -> None:
    cal = {"idle_bias": args.idle_bias, "yield_bias": args.yield_bias, "alpha": args.alpha, "yield_confirm": args.yield_confirm}
    probe = OptionCProbe(args.probe_dir)
    cfg = make_cfg(probe, cal)
    engine = make_engine(args)
    actual = []
    drows = playing_rows(Path(args.duplex_val))
    if args.limit > 0:
        drows = drows[: args.limit]
    if not args.skip_duplex:
        actual.extend(run_auto_rows(engine, probe, drows, Path(args.duplex_audio_root), "duplex_val", cfg))
    vrows = read_jsonl(Path(args.v4_val))
    if args.limit > 0:
        vrows = vrows[: args.limit]
    if not args.skip_v4:
        actual.extend(run_auto_rows(engine, probe, vrows, Path(args.v4_audio_root), "v4_val", cfg))
    if not args.skip_yield_ref and Path(args.yield_ref).is_file() and Path(args.mic_wav).is_file():
        mic = dsp.read_wav_16k(Path(args.mic_wav))
        refs = [r for r in read_jsonl(Path(args.yield_ref)) if r.get("reason") == "playing_barge_in"]
        for idx, r in enumerate(refs):
            onset_s = float(r["onset_wav_s"])
            start_s = max(0.0, onset_s - args.pre_s)
            end_s = min(mic.size / 16000.0, onset_s + args.post_s)
            seg = mic[int(round(start_s * 16000)) : int(round(end_s * 16000))]
            n_ticks = seg.size // STEP_SAMPLES
            sess = DuplexSession(engine, system_text=DEFAULT_TALK_PROMPT, history=[], cfg=cfg, seed=4000 + idx, probe=probe)
            sess.start(playing=True)
            decisions = []
            raws = []
            for t in range(n_ticks):
                res = sess.step_audio(seg[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
                if res is not None:
                    decisions.append(int(res.decision))
                    raws.append(int(res.raw_decision))
            actual.append(
                {
                    "dataset": "yield_ref",
                    "id": r["id"],
                    "category": "yield",
                    "subtype": "real_mic",
                    "speaker": "real_mic",
                    "true_action": ACT_YIELD,
                    "onset_wav_s": onset_s,
                    "start_wav_s": start_s,
                    "decisions": decisions,
                    "raw_decisions": raws,
                }
            )
    exact = {"clips": 0, "decision_exact": 0, "raw_exact": 0, "all_exact": 0}
    metrics_input = []
    trace_by_id = {}
    trace_path = args.trace_json[0] if isinstance(args.trace_json, list) and args.trace_json else args.trace_json
    if trace_path and Path(trace_path).is_file():
        for t in json.loads(Path(trace_path).read_text(encoding="utf-8"))["traces"]:
            trace_by_id[(t["dataset"], t["id"])] = t
    for row in actual:
        key = (row["dataset"], row["id"])
        sim_dec = sim_raw = None
        if key in trace_by_id:
            sim_dec, sim_raw = simulate_playing(trace_by_id[key]["logprobs"], cal["idle_bias"], cal["yield_bias"], cal["alpha"], cal["yield_confirm"])
            exact["clips"] += 1
            exact["decision_exact"] += int(row["decisions"] == list(sim_dec))
            exact["raw_exact"] += int(row["raw_decisions"] == list(sim_raw))
            exact["all_exact"] += int(row["decisions"] == list(sim_dec) and row["raw_decisions"] == list(sim_raw))
        item = dict(row)
        item["logprobs"] = trace_by_id.get(key, {}).get("logprobs", [])
        metrics_input.append(item)
    metrics = evaluate_traces(metrics_input, cal) if trace_by_id else {"note": "trace_json required for comparable metrics"}
    payload = {
        "probe_dir": str(args.probe_dir),
        "calibration": cal,
        "exactness": exact,
        "metrics": metrics,
        "records": actual,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "exactness": exact}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "grid", "stageb"], required=True)
    ap.add_argument("--probe-dir", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--duplex-val", default="v09/data/duplex_v2/val.jsonl")
    ap.add_argument("--duplex-audio-root", default="v09")
    ap.add_argument("--v4-val", default="v091/work/v4_play_assets/v4_play_val.jsonl")
    ap.add_argument("--v4-audio-root", default="v091/work/v4_play_assets")
    ap.add_argument("--yield-ref", default="v091/data/salvaged/yield_ref.jsonl")
    ap.add_argument("--mic-wav", default="v091/work/yield_real_assets/mic_conn1.wav")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-duplex", action="store_true")
    ap.add_argument("--skip-v4", action="store_true")
    ap.add_argument("--skip-yield-ref", action="store_true")
    ap.add_argument("--pre-s", type=float, default=1.2)
    ap.add_argument("--post-s", type=float, default=4.0)
    ap.add_argument("--trace-json", nargs="*", default=[])
    ap.add_argument("--idle-bias", type=float, default=1.0)
    ap.add_argument("--yield-bias", type=float, default=-0.5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--yield-confirm", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "collect":
        run_collect(args)
    elif args.mode == "grid":
        run_grid(args)
    else:
        run_stageb(args)


if __name__ == "__main__":
    main()
