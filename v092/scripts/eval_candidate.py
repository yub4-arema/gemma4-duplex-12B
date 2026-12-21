"""Runtime-consistent candidate evaluator for v0.9.1 with Bootstrap 95% CIs and railsearch metrics.

Runs any OptionCProbe bundle through real `DuplexSession(..., auto=True)` on `val.jsonl` (iter)
or `eval_v2.jsonl` (blind), compatible with v0.9.0 Gate 2.5 definitions while adding:
  - Clip-level and speaker-cluster Bootstrap 95% CIs
  - Paired Bootstrap comparison against a champion report JSON
  - Onset drop diagnostics (how often `_drop_idle_span` truncates speech onset)
  - Direct `score=` and `metric.<key>=<val>` stdout lines for `railsearch`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # v091/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_metrics as em
from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    EVT_LISTENING,
    EVT_PLAYING,
    STEP_FRAMES,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig

STEP_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 = 240 ms


def _confirmed_action(evt_id: int, ticks: list[int], latched: bool) -> int:
    if evt_id == EVT_PLAYING:
        if ACT_YIELD in ticks:
            return ACT_YIELD
        return ACT_LISTEN if latched else ACT_IDLE
    if ACT_SPEAK in ticks:
        return ACT_SPEAK
    return ACT_LISTEN if latched else ACT_IDLE


def _playback_speech_confirmed(ticks: list[int], confirm_ticks: int) -> bool:
    need = max(1, int(confirm_ticks))
    run = 0
    for d in ticks:
        if d in (ACT_LISTEN, ACT_YIELD):
            run += 1
            if run >= need:
                return True
        else:
            run = 0
    return False


def _prime_session(
    engine: Gemma4AudioEngine,
    system_text: str,
    history_raw: list[dict[str, Any]],
    audio_root: Path,
    playing: bool,
    cfg: SessionConfig,
    seed: int,
    probe: OptionCProbe,
) -> DuplexSession:
    turns = [
        HistoryTurn(
            user_text=h.get("user_text"),
            user_audio_n_tokens=h.get("user_audio_n_tokens"),
            user_audio_path=h.get("user_audio_path"),
            ai_text=h.get("ai_text") or "",
            evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
        )
        for h in history_raw
    ]
    live_from = next((i for i, t in enumerate(turns) if t.user_text is None), len(turns))
    if playing and turns:
        live_from = min(live_from, len(turns) - 1)
    sess = DuplexSession(engine, system_text=system_text, history=turns[:live_from], cfg=cfg, seed=seed, probe=probe)
    if live_from >= len(turns):
        sess.start(playing=playing)
        return sess
    sess.start(playing=False)
    for i in range(live_from, len(turns)):
        t = turns[i]
        if t.user_text is None and t.user_audio_path:
            pcm = dsp.read_wav_16k(audio_root / t.user_audio_path)
            rem = (-pcm.size) % AUDIO_FRAME_SAMPLES
            if rem:
                pcm = np.concatenate([pcm, np.zeros(rem, dtype=np.float32)])
            cut = max(AUDIO_FRAME_SAMPLES, pcm.size - (max(1, cfg.speak_confirm_ticks) - 1) * AUDIO_FRAME_SAMPLES)
            res = sess.step_audio(pcm[:cut], force_decision=ACT_SPEAK)
            tail = pcm[cut:]
            for off in range(0, tail.size, AUDIO_FRAME_SAMPLES):
                res = sess.step_audio(tail[off : off + AUDIO_FRAME_SAMPLES], force_decision=ACT_SPEAK)
            sess.enter_playing(None, res.audio_tokens_in_turn if res else None, t.ai_text)
        else:
            sil = dsp.ensure_comfort_floor(np.zeros(STEP_SAMPLES, dtype=np.float32), np.random.default_rng(1))
            sess.step_audio(sil, force_decision=ACT_SPEAK)
            sess.enter_playing(t.user_text, None, t.ai_text)
        if not (playing and i == len(turns) - 1):
            sess.transition_playing_to_listening(spoken_prefix=t.ai_text, triggered_by_yield=False)
    return sess


def _macro_f1(y_true: list[int], y_pred: list[int], classes: tuple[int, ...] = (ACT_IDLE, ACT_LISTEN, ACT_SPEAK, ACT_YIELD)) -> float:
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def aggregate_records(records: list[dict[str, Any]], champion_records: list[dict[str, Any]] | None = None, ambient_info: dict[str, Any] | None = None) -> dict[str, Any]:
    y_true = [r["true_action"] for r in records]
    y_pred = [r["pred_action"] for r in records]
    mf1 = _macro_f1(y_true, y_pred)

    listen_recs = [r for r in records if r["category"] == "listen" and r["evt_id"] == EVT_LISTENING]
    speak_recs = [r for r in records if r["true_action"] == ACT_SPEAK and r["evt_id"] == EVT_LISTENING]
    yield_recs = [r for r in records if r["true_action"] == ACT_YIELD and r["evt_id"] == EVT_PLAYING]
    bc_recs = [r for r in records if r["category"] == "play_listen" and r["evt_id"] == EVT_PLAYING]
    idle_recs = [r for r in records if r["category"] == "idle" and r["evt_id"] == EVT_LISTENING]

    mid_hits = [r["pred_action"] == ACT_SPEAK for r in listen_recs]
    speak_hits = [r["pred_action"] == ACT_SPEAK for r in speak_recs]
    speak_lats = [r["speak_latency_ms"] for r in speak_recs if r.get("speak_latency_ms") is not None]
    yield_hits = [r["pred_action"] == ACT_YIELD for r in yield_recs]
    yield_lats = [r["yield_latency_ms"] for r in yield_recs if r.get("yield_latency_ms") is not None]
    bc_hits = [r["pred_action"] != ACT_YIELD for r in bc_recs]
    idle_fp_hits = [r["pred_action"] == ACT_SPEAK for r in idle_recs]
    onset_drops = [r["onset_drops"] for r in speak_recs]

    metrics = {
        "macro_f1": round(mf1, 4),
        "mid_speech_interrupt": em.bootstrap_proportion(mid_hits, clusters=[r["speaker"] for r in listen_recs]).to_dict(),
        "speak_recall": em.bootstrap_proportion(speak_hits, clusters=[r["speaker"] for r in speak_recs]).to_dict(),
        "speak_latency_ms": em.bootstrap_stat(speak_lats, "median").to_dict(),
        "yield_recall": em.bootstrap_proportion(yield_hits, clusters=[r["speaker"] for r in yield_recs]).to_dict(),
        "yield_latency_ms": em.bootstrap_stat(yield_lats, "median").to_dict(),
        "backchannel_passthrough": em.bootstrap_proportion(bc_hits, clusters=[r["speaker"] for r in bc_recs]).to_dict(),
        "idle_false_speak": em.bootstrap_proportion(idle_fp_hits).to_dict(),
        "speak_onset_drops": em.bootstrap_stat(onset_drops, "mean").to_dict(),
    }

    if ambient_info is not None:
        metrics["ambient_per_min"] = ambient_info["rate_per_min"]
        metrics["ambient_false_fires"] = ambient_info["false_fires"]
        metrics["ambient_seconds"] = ambient_info["seconds"]
    gate25 = {
        "mid_speech_ok": metrics["mid_speech_interrupt"]["value"] <= 0.10 if listen_recs else True,
        "speak_lat_ok": metrics["speak_latency_ms"]["value"] <= 480.0 if speak_lats else False,
        "ambient_ok": (ambient_info["rate_per_min"] <= 0.20) if ambient_info is not None else True,
        "yield_rec_ok": metrics["yield_recall"]["value"] >= 0.85 if yield_recs else True,
        "yield_lat_ok": metrics["yield_latency_ms"]["value"] <= 600.0 if yield_lats else False,
        "bc_pass_ok": metrics["backchannel_passthrough"]["value"] >= 0.85 if bc_recs else True,
    }
    gate25["all_pass"] = all(gate25.values())

    vs_champion: dict[str, Any] | None = None
    if champion_records is not None:
        champ_by_id = {r["id"]: r for r in champion_records}
        vs_champion = {}
        for name, sub, fn, higher in (
            ("mid_speech_interrupt", listen_recs, lambda r: 1.0 if r["pred_action"] == ACT_SPEAK else 0.0, False),
            ("speak_recall", speak_recs, lambda r: 1.0 if r["pred_action"] == ACT_SPEAK else 0.0, True),
            ("yield_recall", yield_recs, lambda r: 1.0 if r["pred_action"] == ACT_YIELD else 0.0, True),
            ("backchannel_passthrough", bc_recs, lambda r: 1.0 if r["pred_action"] != ACT_YIELD else 0.0, True),
        ):
            paired = [(r, champ_by_id[r["id"]]) for r in sub if r["id"] in champ_by_id]
            if paired:
                vs_champion[name] = em.paired_bootstrap_delta(
                    [fn(a) for a, _ in paired],
                    [fn(b) for _, b in paired],
                    higher_is_better=higher,
                    clusters=[a["speaker"] for a, _ in paired],
                )

    return {"n_clips": len(records), "metrics": metrics, "gate25": gate25, "vs_champion": vs_champion}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default=os.environ.get("RAIL_ARTIFACT") or str(REPO / "v09" / "work" / "probe_bundles" / "option_c_v4"))
    ap.add_argument("--dataset", default=str(REPO / "v09" / "data" / "duplex_v2" / "val.jsonl"))
    ap.add_argument("--audio-root", default=str(REPO / "v09"))
    ap.add_argument("--model", default=str(Path.home() / "models" / "gemma-4-12b-it-qat-q4_0.gguf"))
    ap.add_argument("--mmproj", default=str(Path.home() / "models" / "mmproj-gemma-4-12B-it-BF16.gguf"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--champion-json", type=Path, default=None)
    ap.add_argument("--ambient-wav", type=Path, default=None, help="Optional 5-min ambient WAV for false-fire rate")
    ap.add_argument("--ambient-seconds", type=float, default=300.0)
    ap.add_argument("--rail-output", action="store_true", help="Print score= and metric.<k>=<v> for railsearch")
    args = ap.parse_args()

    t0 = time.perf_counter()
    probe = OptionCProbe(args.probe_dir)
    cfg = SessionConfig(**probe.session_config_overrides())
    ecfg = EngineConfig(
        model_path=args.model,
        mmproj_path=args.mmproj,
        require_patched_tokens=False,
        verify_control_tokens=False,
    )
    engine = Gemma4AudioEngine(ecfg)
    audio_root = Path(args.audio_root)

    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    records: list[dict[str, Any]] = []
    for idx, rec in enumerate(rows):
        evt_id = int(rec["evt_id"])
        true_act = int(rec["action_id"])
        category = str(rec.get("category", ""))
        subtype = str(rec.get("subtype", ""))
        speaker = str(rec.get("speaker") or (rec.get("meta") or {}).get("speaker") or "unknown")
        meta = rec.get("meta") or {}

        pcm = dsp.ensure_comfort_floor(dsp.read_wav_16k(audio_root / str(rec["audio_path"])), np.random.default_rng(2000 + idx))
        n_ticks = max(1, (pcm.size + STEP_SAMPLES - 1) // STEP_SAMPLES)
        if pcm.size < n_ticks * STEP_SAMPLES:
            pcm = np.concatenate([pcm, np.zeros(n_ticks * STEP_SAMPLES - pcm.size, dtype=np.float32)])
        lead_in = float(meta.get("lead_in_ms") or 0.0)
        onset_tick = int(lead_in // 240.0)

        sess = _prime_session(
            engine,
            rec.get("system_text") or "",
            rec.get("history") or [],
            audio_root,
            evt_id == EVT_PLAYING,
            cfg,
            3000 + idx,
            probe=probe,
        )
        ticks: list[int] = []
        drops = 0
        onset_drops = 0
        for t in range(n_ticks):
            chunk = pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES]
            res = sess.step_audio(chunk, auto=True)
            if res is None:
                continue
            ticks.append(res.decision)
            if res.dropped_idle:
                drops += 1
                if t >= onset_tick:
                    onset_drops += 1
            if evt_id == EVT_LISTENING and res.decision == ACT_SPEAK:
                break
            if evt_id == EVT_PLAYING and res.decision == ACT_YIELD:
                break

        latched = (
            _playback_speech_confirmed(ticks, cfg.speech_onset_confirm_ticks)
            if evt_id == EVT_PLAYING
            else sess.speech_seen_in_span
        )
        pred_act = _confirmed_action(evt_id, ticks, latched)

        speak_lat = None
        if true_act == ACT_SPEAK and evt_id == EVT_LISTENING and pred_act == ACT_SPEAK:
            fire_ms = (ticks.index(ACT_SPEAK) + 1) * 240.0
            sdur = float(meta.get("speech_dur_ms") or 0.0)
            if sdur > 0.0:
                speech_end_ms = lead_in + sdur
            else:
                total_ms = float(meta.get("total_ms") or (pcm.size / 16.0))
                speech_end_ms = max(0.0, total_ms - float(meta.get("measured_pause_ms") or 0.0))
            speak_lat = max(0.0, fire_ms - speech_end_ms)

        yield_lat = None
        if true_act == ACT_YIELD and evt_id == EVT_PLAYING and pred_act == ACT_YIELD:
            fire_ms = (ticks.index(ACT_YIELD) + 1) * 240.0
            yield_lat = max(0.0, fire_ms - lead_in)

        records.append(
            {
                "id": rec.get("id"),
                "category": category,
                "subtype": subtype,
                "speaker": speaker,
                "evt_id": evt_id,
                "true_action": true_act,
                "pred_action": pred_act,
                "n_ticks": len(ticks),
                "drops": drops,
                "onset_drops": onset_drops,
                "speak_latency_ms": speak_lat,
                "yield_latency_ms": yield_lat,
            }
        )
        if not args.rail_output and ((idx + 1) % 100 == 0 or idx + 1 == len(rows)):
            print(f"[{idx+1}/{len(rows)}] elapsed={time.perf_counter()-t0:.1f}s", file=sys.stderr, flush=True)

    champ_recs = None
    if args.champion_json and args.champion_json.is_file():
        champ_recs = json.loads(args.champion_json.read_text(encoding="utf-8")).get("records")

    ambient_info = None
    if args.ambient_wav and args.ambient_wav.is_file() and args.ambient_seconds > 0:
        amb_pcm = dsp.read_wav_16k(args.ambient_wav)
        target_ticks = int(round(args.ambient_seconds / 0.24))
        amb_pcm = np.resize(amb_pcm, target_ticks * STEP_SAMPLES)
        asess = DuplexSession(engine, system_text="環境音や無音には反応せず待機してください。", history=[], cfg=cfg, seed=9999, probe=probe)
        asess.start(playing=False)
        ff = 0
        for t in range(target_ticks):
            res = asess.step_audio(amb_pcm[t * STEP_SAMPLES : (t + 1) * STEP_SAMPLES], auto=True)
            if res is not None and res.decision == ACT_SPEAK:
                ff += 1
                asess.start(playing=False)
        secs = target_ticks * 0.24
        ambient_info = {"false_fires": ff, "seconds": round(secs, 2), "rate_per_min": round(ff / (secs / 60.0), 4)}
    summary = aggregate_records(records, champion_records=champ_recs, ambient_info=ambient_info)
    payload = {
        "probe_dir": str(args.probe_dir),
        "dataset": str(args.dataset),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **summary,
        "records": records,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    m = summary["metrics"]
    if args.rail_output:
        flat = {
            "mid_err": m["mid_speech_interrupt"]["value"],
            "speak_rec": m["speak_recall"]["value"],
            "speak_ms": m["speak_latency_ms"]["value"],
            "yield_rec": m["yield_recall"]["value"],
            "yield_ms": m["yield_latency_ms"]["value"],
            "bc_pass": m["backchannel_passthrough"]["value"],
            "onset_drops": m["speak_onset_drops"]["value"],
            **({"ambient_pm": m["ambient_per_min"]} if "ambient_per_min" in m else {}),
        }
        print(em.format_rail_output(m["macro_f1"], flat))
    else:
        print(json.dumps({k: v for k, v in payload.items() if k != "records"}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if summary["gate25"]["all_pass"] else 1)


if __name__ == "__main__":
    main()
