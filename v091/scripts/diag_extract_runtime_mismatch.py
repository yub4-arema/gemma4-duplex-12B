"""Quantify the mismatch between forced-LISTEN feature extraction and runtime IDLE-rewinding.

Measures on real Gemma 4 12B Q4_0 + OptionCProbe (option_c_v4):
  Exp 1: Real duplex_v2 val clips (speak + listen) under Mode A (extract: force ACT_LISTEN, no rewind)
         vs Mode B (runtime: auto=True, _drop_idle_span rewinds KV + resets GRU to last 480 ms).
  Exp 2: Controlled lead-in silence sweep (0.24, 0.48, 1.20, 2.40, 4.80 s) prepended to speak clips
         to isolate how pre-speech silence accumulation drifts hidden states & probe decisions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # v091/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    STEP_FRAMES,
)
from tofu_duplex.server import DEFAULT_TALK_PROMPT
from tofu_duplex.session import DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 = 240 ms


class SpyProbe:
    """Wraps OptionCProbe to record per-step embeddings and raw scores without touching session internals."""

    def __init__(self, inner: OptionCProbe) -> None:
        self._inner = inner
        self.embedding_dim = inner.embedding_dim
        self.last_emb: np.ndarray | None = None
        self.last_scores: dict[int, float] | None = None
        self.reset_count = 0

    def session_config_overrides(self) -> dict[str, Any]:
        return self._inner.session_config_overrides()

    def reset_state(self, state_name: str | None = None) -> None:
        self.reset_count += 1
        self._inner.reset_state(state_name)

    def step(self, state_name: str, emb_frames: np.ndarray) -> dict[int, float]:
        arr = np.asarray(emb_frames, dtype=np.float32)
        scores = self._inner.step(state_name, arr)
        self.last_emb = np.concatenate([arr.mean(0), arr[-1]]).astype(np.float32)
        self.last_scores = dict(scores)
        return scores


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(a - b) / denom)


def run_clip(
    engine: Gemma4AudioEngine,
    probe_dir: Path,
    pcm: np.ndarray,
    system_text: str,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Run one clip in 'extract' (forced LISTEN, no rewind) or 'runtime' (auto=True, IDLE rewind)."""
    spy = SpyProbe(OptionCProbe(probe_dir))
    cfg = SessionConfig(**spy.session_config_overrides())
    sess = DuplexSession(engine, system_text=system_text, history=[], cfg=cfg, seed=seed, probe=spy)
    sess.start(playing=False)

    n_ticks = len(pcm) // STEP_SAMPLES
    embs: list[np.ndarray] = []
    raw_scores: list[dict[int, float]] = []
    decs: list[int] = []
    raw_decs: list[int] = []
    dropped: list[bool] = []
    audio_toks: list[int] = []
    speak_tick: int | None = None

    for t in range(n_ticks):
        chunk = pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES]
        if mode == "extract":
            res = sess.step_audio(chunk, force_decision=ACT_LISTEN, auto=False)
        else:
            res = sess.step_audio(chunk, auto=True)
        assert res is not None and spy.last_emb is not None and spy.last_scores is not None
        embs.append(spy.last_emb.copy())
        raw_scores.append(dict(spy.last_scores))
        decs.append(int(res.decision))
        raw_decs.append(int(res.raw_decision))
        dropped.append(bool(res.dropped_idle))
        audio_toks.append(int(res.audio_tokens_in_turn))
        if mode == "runtime" and res.decision == ACT_SPEAK:
            speak_tick = t
            break

    if mode == "extract":
        for t, rd in enumerate(raw_decs):
            if rd == ACT_SPEAK:
                speak_tick = t
                break

    return {
        "n_ticks_run": len(embs),
        "n_ticks_total": n_ticks,
        "embs": embs,
        "raw_scores": raw_scores,
        "decs": decs,
        "raw_decs": raw_decs,
        "dropped": dropped,
        "audio_toks": audio_toks,
        "speak_tick": speak_tick,
        "reset_count": spy.reset_count,
    }


def summarize_pair(ext: dict[str, Any], run: dict[str, Any], onset_tick: int) -> dict[str, Any]:
    n = min(ext["n_ticks_run"], run["n_ticks_run"])
    cos_all, l2_all, logit_diff_all, agree_all = [], [], [], []
    buckets: dict[str, dict[str, list[float]]] = {
        "pre_onset": {"cos": [], "l2": [], "ldiff": [], "agree": []},
        "onset_0_480ms": {"cos": [], "l2": [], "ldiff": [], "agree": []},
        "mid_480_1200ms": {"cos": [], "l2": [], "ldiff": [], "agree": []},
        "late_gt_1200ms": {"cos": [], "l2": [], "ldiff": [], "agree": []},
    }
    for t in range(n):
        c = cosine_sim(ext["embs"][t], run["embs"][t])
        r = rel_l2(ext["embs"][t], run["embs"][t])
        ld = max(abs(ext["raw_scores"][t][k] - run["raw_scores"][t][k]) for k in (ACT_IDLE, ACT_LISTEN, ACT_SPEAK))
        ag = 1.0 if ext["raw_decs"][t] == run["raw_decs"][t] else 0.0
        cos_all.append(c)
        l2_all.append(r)
        logit_diff_all.append(ld)
        agree_all.append(ag)
        dt = t - onset_tick
        if dt < 0:
            b = "pre_onset"
        elif dt < 2:
            b = "onset_0_480ms"
        elif dt < 5:
            b = "mid_480_1200ms"
        else:
            b = "late_gt_1200ms"
        buckets[b]["cos"].append(c)
        buckets[b]["l2"].append(r)
        buckets[b]["ldiff"].append(ld)
        buckets[b]["agree"].append(ag)

    return {
        "compared_ticks": n,
        "dropped_idle_ticks": sum(run["dropped"]),
        "ext_speak_tick": ext["speak_tick"],
        "run_speak_tick": run["speak_tick"],
        "speak_both": ext["speak_tick"] is not None and run["speak_tick"] is not None,
        "speak_delta_ticks": (
            (run["speak_tick"] - ext["speak_tick"])
            if (ext["speak_tick"] is not None and run["speak_tick"] is not None)
            else None
        ),
        "cos_mean": float(np.mean(cos_all)) if cos_all else 1.0,
        "cos_min": float(np.min(cos_all)) if cos_all else 1.0,
        "l2_mean": float(np.mean(l2_all)) if l2_all else 0.0,
        "logit_diff_mean": float(np.mean(logit_diff_all)) if logit_diff_all else 0.0,
        "logit_diff_max": float(np.max(logit_diff_all)) if logit_diff_all else 0.0,
        "raw_dec_agree": float(np.mean(agree_all)) if agree_all else 1.0,
        "buckets": {
            k: {
                "n": len(v["cos"]),
                "cos": float(np.mean(v["cos"])) if v["cos"] else None,
                "l2": float(np.mean(v["l2"])) if v["l2"] else None,
                "ldiff": float(np.mean(v["ldiff"])) if v["ldiff"] else None,
                "agree": float(np.mean(v["agree"])) if v["agree"] else None,
            }
            for k, v in buckets.items()
        },
    }


def make_silence(seconds: float, seed: int) -> np.ndarray:
    n = int(round(seconds * 16000))
    rng = np.random.default_rng(seed)
    return dsp.ensure_comfort_floor(np.zeros(n, dtype=np.float32), rng)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"))
    ap.add_argument("--mmproj", default=str(Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"))
    ap.add_argument("--probe-dir", default=str(REPO / "v09" / "work" / "probe_bundles" / "option_c_v4"))
    ap.add_argument("--val-jsonl", default=str(REPO / "v09" / "data" / "duplex_v2" / "val.jsonl"))
    ap.add_argument("--n-speak", type=int, default=16)
    ap.add_argument("--n-listen", type=int, default=16)
    ap.add_argument("--n-sweep", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "work" / "diag_extract_runtime_mismatch.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("Loading Gemma 4 12B Q4_0 + mmproj...", flush=True)
    ecfg = EngineConfig(
        model_path=args.model,
        mmproj_path=args.mmproj,
        require_patched_tokens=False,
        verify_control_tokens=False,
    )
    engine = Gemma4AudioEngine(ecfg)
    probe_dir = Path(args.probe_dir)
    print(f"Engine loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    speak_rows = [r for r in rows if r["category"] == "speak"][: args.n_speak]
    listen_rows = [r for r in rows if r["category"] == "listen"][: args.n_listen]
    selected = speak_rows + listen_rows

    exp1_clips = []
    for idx, r in enumerate(selected):
        wav_path = REPO / "v09" / r["audio_path"]
        pcm = dsp.read_wav_16k(wav_path)
        lead_ms = float(r.get("meta", {}).get("lead_in_ms", 400.0))
        onset_tick = int(lead_ms // 240.0)
        sys_txt = r.get("system_text") or DEFAULT_TALK_PROMPT
        ext = run_clip(engine, probe_dir, pcm, sys_txt, "extract", seed=1000 + idx)
        run = run_clip(engine, probe_dir, pcm, sys_txt, "runtime", seed=1000 + idx)
        s = summarize_pair(ext, run, onset_tick)
        s.update({"id": r["id"], "category": r["category"], "subtype": r.get("subtype"), "lead_in_ms": lead_ms})
        exp1_clips.append(s)
        if (idx + 1) % 8 == 0 or idx + 1 == len(selected):
            print(
                f"[Exp1 {idx+1}/{len(selected)}] {r['id']} ({r['category']}) "
                f"dropped={s['dropped_idle_ticks']} cos={s['cos_mean']:.4f} "
                f"ldiff={s['logit_diff_mean']:.3f} agree={s['raw_dec_agree']:.2f} "
                f"speak={s['ext_speak_tick']}->{s['run_speak_tick']}",
                flush=True,
            )

    sweep_secs = [0.24, 0.48, 1.20, 2.40, 4.80]
    exp2_by_sec: dict[str, list[dict[str, Any]]] = {f"{sec:.2f}s": [] for sec in sweep_secs}
    sweep_rows = speak_rows[: args.n_sweep]
    for sec in sweep_secs:
        key = f"{sec:.2f}s"
        for idx, r in enumerate(sweep_rows):
            wav_path = REPO / "v09" / r["audio_path"]
            base_pcm = dsp.read_wav_16k(wav_path)
            orig_lead_ms = float(r.get("meta", {}).get("lead_in_ms", 400.0))
            trim_samp = min(int(orig_lead_ms * 16), max(0, len(base_pcm) - STEP_SAMPLES * 2))
            body = base_pcm[trim_samp:]
            sil = make_silence(sec, seed=5000 + idx)
            pcm = np.concatenate([sil, body])
            onset_tick = int(round(sec * 1000.0 / 240.0))
            sys_txt = r.get("system_text") or DEFAULT_TALK_PROMPT
            ext = run_clip(engine, probe_dir, pcm, sys_txt, "extract", seed=2000 + idx)
            run = run_clip(engine, probe_dir, pcm, sys_txt, "runtime", seed=2000 + idx)
            s = summarize_pair(ext, run, onset_tick)
            s.update({"id": r["id"], "prepend_s": sec, "onset_tick": onset_tick})
            exp2_by_sec[key].append(s)
        cs = exp2_by_sec[key]
        onset_cos = [x["buckets"]["onset_0_480ms"]["cos"] for x in cs if x["buckets"]["onset_0_480ms"]["cos"] is not None]
        onset_ld = [x["buckets"]["onset_0_480ms"]["ldiff"] for x in cs if x["buckets"]["onset_0_480ms"]["ldiff"] is not None]
        late_cos = [x["buckets"]["late_gt_1200ms"]["cos"] for x in cs if x["buckets"]["late_gt_1200ms"]["cos"] is not None]
        ext_sp = sum(x["ext_speak_tick"] is not None for x in cs)
        run_sp = sum(x["run_speak_tick"] is not None for x in cs)
        drops = [x["dropped_idle_ticks"] for x in cs]
        print(
            f"[Exp2 lead={key}] drops_mean={np.mean(drops):.1f} "
            f"onset_cos={np.mean(onset_cos):.4f} onset_ldiff={np.mean(onset_ld):.3f} "
            f"late_cos={np.mean(late_cos) if late_cos else float('nan'):.4f} "
            f"ext_speak={ext_sp}/{len(cs)} run_speak={run_sp}/{len(cs)}",
            flush=True,
        )

    def agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n": len(items),
            "clips_with_drop": sum(x["dropped_idle_ticks"] > 0 for x in items),
            "cos_mean": float(np.mean([x["cos_mean"] for x in items])),
            "l2_mean": float(np.mean([x["l2_mean"] for x in items])),
            "logit_diff_mean": float(np.mean([x["logit_diff_mean"] for x in items])),
            "logit_diff_max": float(np.max([x["logit_diff_max"] for x in items])),
            "raw_dec_agree": float(np.mean([x["raw_dec_agree"] for x in items])),
            "ext_speak_count": sum(x["ext_speak_tick"] is not None for x in items),
            "run_speak_count": sum(x["run_speak_tick"] is not None for x in items),
            "speak_flip_count": sum((x["ext_speak_tick"] is None) != (x["run_speak_tick"] is None) for x in items),
            "buckets": {},
        }
        for b in ("pre_onset", "onset_0_480ms", "mid_480_1200ms", "late_gt_1200ms"):
            vals_c = [x["buckets"][b]["cos"] for x in items if x["buckets"][b]["cos"] is not None]
            vals_l2 = [x["buckets"][b]["l2"] for x in items if x["buckets"][b]["l2"] is not None]
            vals_ld = [x["buckets"][b]["ldiff"] for x in items if x["buckets"][b]["ldiff"] is not None]
            vals_ag = [x["buckets"][b]["agree"] for x in items if x["buckets"][b]["agree"] is not None]
            out["buckets"][b] = {
                "n_clips": len(vals_c),
                "cos": float(np.mean(vals_c)) if vals_c else None,
                "l2": float(np.mean(vals_l2)) if vals_l2 else None,
                "ldiff": float(np.mean(vals_ld)) if vals_ld else None,
                "agree": float(np.mean(vals_ag)) if vals_ag else None,
            }
        return out

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "probe_dir": str(probe_dir),
        "exp1_summary": {
            "all": agg(exp1_clips),
            "speak": agg([x for x in exp1_clips if x["category"] == "speak"]),
            "listen": agg([x for x in exp1_clips if x["category"] == "listen"]),
            "dropped_only": agg([x for x in exp1_clips if x["dropped_idle_ticks"] > 0])
            if any(x["dropped_idle_ticks"] > 0 for x in exp1_clips)
            else None,
        },
        "exp2_summary": {k: agg(v) for k, v in exp2_by_sec.items()},
        "exp1_clips": exp1_clips,
        "exp2_clips": exp2_by_sec,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path} ({report['elapsed_s']}s)")
    print(json.dumps({"exp1": report["exp1_summary"], "exp2": report["exp2_summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
