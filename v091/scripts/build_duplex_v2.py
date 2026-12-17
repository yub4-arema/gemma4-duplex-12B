"""Build the decision-only Option C dataset `v09/data/duplex_v2/{train,val,eval_v2}.jsonl`.

Stages: `synth` (Irodori-TTS v5 for the Gemini Task scripts), `align` (WSL forced alignment of the
`｜` cut points) and `build`. Every Japanese string in the output comes from a script file or from
`duplex_v1`; responses are left empty because Option C only learns turn-taking decisions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import zlib

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_ROOT = REPO_ROOT / "v09"
for _p in (V09_ROOT / "src", V09_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_dataset import extract_char_ngrams  # noqa: E402
from synth_v5_extras import (  # noqa: E402
    SPEECH_EXE,
    VAL_TRAIN_SPEAKERS,
    VOICES_DIR,
    _read_wav_bytes_to_16k,
)
from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    EVT_LISTENING,
    EVT_PLAYING,
)

SCRIPT_DIR = V09_ROOT / "work" / "v091_gemini_scripts"
V1_DIR = V09_ROOT / "data" / "duplex_v1"
OUT_DIR = V09_ROOT / "data" / "duplex_v2"
TTS_DIR = V09_ROOT / "work" / "duplex_v2_tts"
WAV_DIR = V09_ROOT / "work" / "duplex_v2_wavs"
ALIGN_JOBS_PATH = V09_ROOT / "work" / "duplex_v2_align_jobs.jsonl"
ALIGN_CACHE_PATH = V09_ROOT / "work" / "duplex_v2_align.jsonl"
AMBIENT_PATH = WAV_DIR / "eval_v2" / "ambient_5min.wav"

WSL_PYTHON = "/mnt/c/Users/tsuch/dev/tofu/tofu-llm/v08_1/.venv/bin/python"
TTS_MODEL = "irodori-tts-v5:q8_0"

SPLITS = ("train", "val", "eval_v2")
V1_SPLIT = {"train": "train", "val": "val", "eval_v2": "eval"}
# Fresh v09.1 rows win over reused ones, then the holdout wins over val, and val over train.
V1_DEDUP_ORDER = ("eval_v2", "val", "train")
# Only these reused subtypes enter the holdout; its other classes are freshly scripted.
EVAL_REUSE = frozenset(
    {
        "listen_mid_tts",
        "speak_tts",
        "idle_listening",
        "idle_playing",
        "play_bc_short",
        "play_bc_long",
        "yield_stop",
        "yield_barge",
    }
)
SHORT_IDLE_COUNT = {"train": 100, "val": 12, "eval_v2": 20}
TRUNCATED_HISTORY_SHARE = 0.40
EVAL_MIN_TRAILING_MS = 600.0
AMBIENT_SECONDS = 300.0
# The new scripts are mostly LISTEN clips. Left alone, that shifts each split's mix enough for the
# speaker x decision balance to fail, so a plentiful LISTEN subtype is thinned per speaker.
LISTEN_SHARE_CAP = 0.53
THINNED_SUBTYPE = {"train": "listen_mid_tts", "val": "listen_long20s"}
_SHARED_DOMAINS = frozenset({"tofulive", "ambient", "backchannel_stop", ""})

# A `listen_gap_*` prefix ending like a finished sentence cannot be heard as unfinished.
_SENTENCE_FINAL_RE = re.compile(
    r"(よ|ね|わ|な|ねん|かな|った|です|ます|ません|でした|ました|だ|いいの|るの|たの|なの)[。！？!?]?$"
)
_SENTENCE_END_CHARS = ("。", "？", "！", "?", "!")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _scripts(name: str) -> list[dict]:
    return _rows(SCRIPT_DIR / f"{name}.jsonl")


def _seed(*parts: str) -> int:
    return zlib.crc32("|".join(parts).encode("utf-8"))


def _voices() -> dict[str, list[str]]:
    names = sorted(p.stem.replace(".voice", "") for p in VOICES_DIR.glob("*.voice.gguf"))
    return {
        "train": [v for v in names if v.startswith("spk_tr_") and v not in VAL_TRAIN_SPEAKERS],
        "val": [v for v in names if v in VAL_TRAIN_SPEAKERS],
        "eval_v2": [v for v in names if v.startswith("spk_ev_")],
    }


# ---------------------------------------------------------------- jobs
def _utterances() -> list[dict]:
    """One entry per TTS clip, with split-disjoint voices rotated per (split, decision)."""
    voices = _voices()
    turn: Counter[tuple[str, str]] = Counter()
    out: list[dict] = []

    def voice_for(split: str, decision: str) -> str:
        vs = voices[split]
        v = vs[turn[(split, decision)] % len(vs)]
        turn[(split, decision)] += 1
        return v

    def add(kind: str, row: dict, ident: str, text: str, voice: str) -> None:
        key = hashlib.sha1(f"{kind}|{ident}|{voice}|{text}".encode("utf-8")).hexdigest()[:16]
        out.append(
            {
                "kind": kind,
                "key": key,
                "ident": ident,
                "split": row["split"],
                "voice": voice,
                "text": text,
                "row": row,
                "wav": TTS_DIR / kind / f"{key}.wav",
            }
        )

    for r in _scripts("listen_long20s"):
        add("long20s", r, r["script_id"], r["full_text"], voice_for(r["split"], "listen"))
    for r in _scripts("listen_gap_clean"):
        add("gap", r, r["script_id"], r["full_text"], voice_for(r["split"], "listen"))
    for r in _scripts("playing_contrastive"):
        voice = voice_for(r["split"], "pair")
        add("backchannel", r, r["pair_id"], r["backchannel_long"], voice)
        add("barge", r, r["pair_id"], r["barge_in"], voice)
    for r in _scripts("eval_v2_speak_and_tofu"):
        add("speak", r, r["script_id"], r["user_text"], voice_for(r["split"], "speak"))
    return out


# ---------------------------------------------------------------- synth
def _valid_wav(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return sf.info(str(path)).frames > 0
    except RuntimeError:
        return False


def _tts_quality(y: np.ndarray, text: str) -> str | None:
    if dsp.active_rms(y) < 1e-3:
        return "silent"
    speech = dsp.trim_to_speech(y, margin_ms=15.0, rel_db=-32.0)
    cps = len(text) / max(0.1, speech.size / dsp.SAMPLE_RATE)
    if not 2.0 <= cps <= 12.0:
        return f"chars_per_second={cps:.2f}"
    return None


def synth(port: int) -> int:
    import httpx

    jobs = _utterances()
    todo = [j for j in jobs if not _valid_wav(j["wav"])]
    print(f"TTS jobs: {len(jobs)} total, {len(todo)} to synthesize", flush=True)
    failures: list[str] = []
    if todo:
        TTS_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [str(SPEECH_EXE), "serve", TTS_MODEL, "--device", "gpu", "--port", str(port)]
        for name in sorted({j["voice"] for j in todo}):
            cmd += ["--add-voice", f"{name}={(VOICES_DIR / f'{name}.voice.gguf').relative_to(REPO_ROOT).as_posix()}"]
        log = (TTS_DIR / "speech_serve.log").open("w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=log)
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"speech serve exited with {proc.returncode}; see {log.name}")
                try:
                    if httpx.get(f"{base}/health", timeout=2.0).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("speech serve did not become healthy")
            model_id = httpx.get(f"{base}/v1/models", timeout=10.0).json()["data"][0]["id"]
            with httpx.Client(timeout=300.0) as client:
                for n, job in enumerate(todo, 1):
                    reason = "no_attempt"
                    for attempt in range(6):
                        resp = client.post(
                            f"{base}/v1/audio/speech",
                            json={
                                "model": model_id,
                                "input": job["text"],
                                "voice": job["voice"],
                                "seed": _seed(job["voice"], job["text"], str(attempt)) % 900_000 + 100,
                                "steps": 16,
                                "response_format": "wav",
                            },
                        )
                        if resp.status_code != 200:
                            reason = f"http_{resp.status_code}"
                            continue
                        y = _read_wav_bytes_to_16k(resp.content)
                        reason = _tts_quality(y, job["text"])
                        if reason is None:
                            dsp.save_wav_f32(job["wav"], y)
                            break
                    if reason is not None:
                        failures.append(f"{job['kind']}:{job['ident']}: {reason}")
                    if n % 50 == 0 or n == len(todo):
                        print(f"  {n}/{len(todo)} failed={len(failures)}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
    missing = [j["ident"] for j in jobs if not _valid_wav(j["wav"])]
    print(f"TTS done: failed={len(failures)} missing_or_empty={len(missing)}", flush=True)
    for line in failures:
        print("  " + line)
    return 1 if failures or missing else 0


# ---------------------------------------------------------------- align
def _cut_prefixes(job: dict) -> list[str]:
    row = job["row"]
    if job["kind"] == "gap":
        return [row["prefix_before_gap"]]
    if job["kind"] == "long20s":
        parts = row["text_with_pauses"].split("｜")
        return ["".join(parts[: i + 1]) for i in range(len(parts) - 1)]
    return []


def _wsl_path(path: Path) -> str:
    s = str(path.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def align() -> int:
    jobs = [
        {"key": f"{j['key']}#{i}", "wav_path": _wsl_path(j["wav"]), "text": j["text"], "bar_prefix": prefix}
        for j in _utterances()
        for i, prefix in enumerate(_cut_prefixes(j))
    ]
    ALIGN_JOBS_PATH.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    cmd = [
        "wsl", "-d", "Ubuntu-26.04", "--", WSL_PYTHON, _wsl_path(V09_ROOT / "scripts" / "align_cache.py"),
        "--jobs", _wsl_path(ALIGN_JOBS_PATH), "--out", _wsl_path(ALIGN_CACHE_PATH), "--resume",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr)
    return proc.returncode


# ---------------------------------------------------------------- audio pieces
def _speech_of(path: Path) -> np.ndarray:
    return dsp.trim_to_speech(dsp.read_wav_16k(path), margin_ms=15.0, rel_db=-32.0)


def _drop_next_onset(y: np.ndarray) -> np.ndarray:
    """Cut a slice back to its pause if the aligned end already caught the next word's first sound."""
    hop = dsp.SAMPLE_RATE // 100
    n = y.size // hop
    if n < 30:
        return y
    rms = np.sqrt(np.mean(y[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    loud = rms >= np.percentile(rms, 95) * (10.0 ** (-35.0 / 20.0))
    end = n
    while end > 0 and loud[end - 1]:
        end -= 1
    blip = n - end
    start = end
    while start > 0 and not loud[start - 1]:
        start -= 1
    if 0 < blip <= 9 and end - start >= 12:
        return y[: start * hop]
    return y


def _slice_prefix(path: Path, cut: dict) -> np.ndarray:
    y = dsp.read_wav_16k(path)
    head = _drop_next_onset(y[: int(round(float(cut["bar_cut_s"]) * dsp.SAMPLE_RATE))])
    return dsp.trim_to_speech(head, margin_ms=15.0, rel_db=-30.0)


def _usable_cut(cut: dict | None, prefix: str, text: str) -> bool:
    """Reject cuts the aligner could not anchor or that fall far from where the prefix should end."""
    if not (cut and cut.get("ok") and cut.get("bar_phone_match") and cut.get("bar_cut_s")):
        return False
    spoken = float(cut["speech_end_s"]) - float(cut["speech_start_s"])
    share = (float(cut["bar_cut_s"]) - float(cut["speech_start_s"])) / max(spoken, 0.1)
    return abs(share - len(prefix) / len(text)) <= 0.25


def _render(speech: np.ndarray, lead_ms: float, pause_ms: float, hard_gate: bool, seed: int) -> tuple[np.ndarray, dict]:
    return dsp.render_point_audio(speech, lead_ms, pause_ms, np.random.default_rng(seed), hard_gate=hard_gate)


def _tail_rms_db(y: np.ndarray, n: int = 1280) -> float:
    tail = y[-min(y.size, n) :].astype(np.float64)
    return round(float(20.0 * np.log10(max(float(np.sqrt(np.mean(tail**2))), 1e-9))), 2)


def _history(turns: list[dict]) -> list[dict]:
    """`[{role, text}, ...]` user/model pairs -> dataset history entries."""
    out = []
    for user, model in zip(turns[0::2], turns[1::2]):
        out.append(
            {"user_text": user["text"], "user_audio_n_tokens": None, "ai_text": model["text"], "evt_id": EVT_LISTENING}
        )
    return out


class _Writer:
    """Collects the rows of one split and writes their WAVs."""

    def __init__(self, split: str) -> None:
        self.split = split
        self.rows: list[dict] = []

    def add(
        self,
        ident: str,
        y: np.ndarray,
        meta: dict,
        *,
        category: str,
        subtype: str,
        action_id: int,
        speaker: str,
        domain: str,
        system_text: str,
        history: list[dict],
        speech_dur_ms: float,
        full_text: str,
        heard_text: str,
        evt_id: int,
        script_id: str | None,
    ) -> None:
        rec_id = f"v2_{self.split}_{subtype}_{ident}"
        rel = f"work/duplex_v2_wavs/{self.split}/{rec_id}.wav"
        dsp.save_wav_f32(V09_ROOT / rel, y)
        row = {
            "id": rec_id,
            "split": self.split,
            "category": category,
            "subtype": subtype,
            "speaker": speaker,
            "domain": domain,
            "system_text": system_text,
            "history": history,
            "evt_id": evt_id,
            "action_id": action_id,
            "audio_path": rel,
            "audio_n_tokens": int((y.size + dsp.FRAME_SAMPLES - 1) // dsp.FRAME_SAMPLES),
            "text_input": None,
            "full_text": full_text,
            "heard_text": heard_text,
            "response_text": "",
            "source": "v091_gemini",
            "meta": {**meta, "speech_dur_ms": round(float(speech_dur_ms), 1), "tail_rms_db": _tail_rms_db(y)},
        }
        if script_id is not None:
            row["script_id"] = script_id
        self.rows.append(row)


def _ms(y: np.ndarray) -> float:
    return y.size * 1000.0 / dsp.SAMPLE_RATE


# ---------------------------------------------------------------- new rows
def _new_rows(split: str, jobs: list[dict], cuts: dict[str, dict], dropped: Counter) -> list[dict]:
    writer = _Writer(split)
    prompts: dict[str, list[str]] = defaultdict(list)
    for r in _rows(V1_DIR / f"{V1_SPLIT[split]}.jsonl"):
        if r.get("audio_path"):
            prompts["tofu" if r["subtype"] == "tofu_audio_sft" else "generic"].append(r["system_text"])

    def prompt_for(pool: str, ident: str) -> str:
        return prompts[pool][_seed(split, pool, ident) % len(prompts[pool])]

    pairs: dict[str, dict[str, dict]] = defaultdict(dict)
    for job in jobs:
        if job["split"] != split:
            continue
        row, ident, kind = job["row"], job["ident"], job["kind"]
        rng = np.random.default_rng(_seed("render", split, ident))
        if kind in ("backchannel", "barge"):
            pairs[ident][kind] = job
            continue
        lead = float(rng.uniform(200.0, 600.0))
        gate = bool(rng.random() < 0.25)
        common = {"speaker": job["voice"], "evt_id": EVT_LISTENING, "script_id": row["script_id"]}
        if kind == "speak":
            speech = _speech_of(job["wav"])
            y, meta = _render(speech, lead, float(rng.uniform(600.0, 1000.0)), gate, _seed("noise", ident))
            tofu = row["subtype"] == "tofulive_audio"
            writer.add(
                ident, y, meta,
                category="tofulive" if tofu else "speak",
                subtype=row["subtype"],
                action_id=ACT_SPEAK,
                domain="tofulive" if tofu else ident,
                system_text=prompt_for("tofu" if tofu else "generic", ident),
                history=_history(row["history"]),
                speech_dur_ms=_ms(speech),
                full_text=job["text"],
                heard_text=job["text"],
                **common,
            )
            continue

        subtype = "listen_gap_clean" if kind == "gap" else "listen_long20s"
        listen = {
            "category": "listen",
            "subtype": subtype,
            "action_id": ACT_LISTEN,
            "domain": row["topic"],
            "system_text": prompt_for("generic", ident),
            "history": _history(row.get("history", [])),
            "full_text": job["text"],
            **common,
        }
        # The holdout keeps long monologues whole; training also sees them stopped at each pause.
        if not (kind == "long20s" and split == "eval_v2"):
            for i, prefix in enumerate(_cut_prefixes(job)):
                cut = cuts.get(f"{job['key']}#{i}")
                if not _usable_cut(cut, prefix, job["text"]):
                    dropped[f"{split}:{subtype}:unusable_cut"] += 1
                    continue
                speech = _slice_prefix(job["wav"], cut)
                sl_lead = float(rng.uniform(200.0, 600.0))
                y, meta = _render(
                    speech, sl_lead, float(rng.uniform(160.0, 600.0)), bool(rng.random() < 0.25),
                    _seed("noise", ident, str(i)),
                )
                writer.add(f"{ident}_cut{i}", y, meta, speech_dur_ms=_ms(speech), heard_text=prefix, **listen)
        if kind == "long20s":
            speech = _speech_of(job["wav"])
            y, meta = _render(speech, lead, 0.0, gate, _seed("noise", ident, "full"))
            writer.add(f"{ident}_full", y, meta, speech_dur_ms=_ms(speech), heard_text=job["text"], **listen)

    for ident, pair in sorted(pairs.items()):
        rng = np.random.default_rng(_seed("pair", split, ident))
        # Both halves share every acoustic draw so that only the wording separates LISTEN from YIELD.
        lead = float(rng.uniform(200.0, 600.0))
        pause = 0.0 if rng.random() < 0.65 else float(rng.uniform(160.0, 400.0))
        gate = bool(rng.random() < 0.25)
        row = pair["barge"]["row"]
        history = _history([{"text": row["topic"]}, {"text": row["ai_utterance_partial"]}])
        system_text = prompt_for("generic", ident)
        for kind, subtype, category, action in (
            ("backchannel", "play_bc_long", "play_listen", ACT_LISTEN),
            ("barge", "yield_barge", "yield", ACT_YIELD),
        ):
            job = pair[kind]
            speech = _speech_of(job["wav"])
            y, meta = _render(speech, lead, pause, gate, _seed("noise", ident))
            writer.add(
                ident, y, meta,
                category=category,
                subtype=subtype,
                action_id=action,
                speaker=job["voice"],
                domain=row["topic"],
                system_text=system_text,
                history=history,
                speech_dur_ms=_ms(speech),
                full_text=job["text"],
                heard_text=job["text"],
                evt_id=EVT_PLAYING,
                script_id=ident,
            )
    return writer.rows


def _idle_rows(split: str, v1_rows: list[dict]) -> list[dict]:
    """Short cold-start negatives heard right as playback starts."""
    writer = _Writer(split)
    prompts = [r["system_text"] for r in v1_rows if r["subtype"] == "idle_playing"]
    rng = np.random.default_rng(_seed("short_idle", split))
    for i in range(SHORT_IDLE_COUNT[split]):
        hard_gate = bool(rng.random() < 0.25)
        y, meta = dsp.render_idle_audio(
            float(rng.uniform(0.24, 0.72)), rng,
            hard_gate=hard_gate, transient_click=(not hard_gate) and bool(rng.random() < 0.15),
        )
        writer.add(
            f"short_{i:03d}", y, meta,
            category="idle",
            subtype="idle_playing",
            action_id=ACT_IDLE,
            speaker="ambient",
            domain="ambient",
            system_text=prompts[i % len(prompts)],
            history=[],
            speech_dur_ms=0.0,
            full_text="",
            heard_text="",
            evt_id=EVT_PLAYING,
            script_id=None,
        )
    return writer.rows


def _add_truncated_histories(split: str, rows: list[dict]) -> None:
    partials = [
        r for r in _scripts("playing_contrastive")
        if r["split"] == split and not r["ai_utterance_partial"].endswith(_SENTENCE_END_CHARS)
    ]
    idle = sorted((r for r in rows if r["subtype"] == "idle_playing"), key=lambda r: r["id"])
    rng = np.random.default_rng(_seed("truncated", split))
    chosen = rng.permutation(len(idle))[: int(np.ceil(TRUNCATED_HISTORY_SHARE * len(idle)))]
    for n, idx in enumerate(sorted(int(i) for i in chosen)):
        src = partials[n % len(partials)]
        idle[idx]["history"] = _history([{"text": src["topic"]}, {"text": src["ai_utterance_partial"]}])
        idle[idx]["meta"]["truncated_ai_history"] = True


def _pad_trailing(row: dict) -> dict:
    """Give a reused holdout SPEAK clip room for the decision after its last word."""
    meta = dict(row["meta"])
    trailing = float(meta["total_ms"]) - float(meta["lead_in_ms"]) - float(meta["speech_dur_ms"])
    if trailing >= EVAL_MIN_TRAILING_MS:
        return row
    y = dsp.read_wav_16k(V09_ROOT / row["audio_path"])
    n = int(np.ceil((EVAL_MIN_TRAILING_MS - trailing) * dsp.SAMPLE_RATE / 1000.0))
    rng = np.random.default_rng(_seed("pad", row["id"]))
    tail = np.zeros(n, dtype=np.float32)
    if not meta.get("hard_gate"):
        tail = dsp.generate_room_tone_bed(n, dsp.TARGET_RMS, float(meta["snr_db"]), float(meta["lp_hz"]), rng)
    y = np.concatenate([y, dsp.ensure_comfort_floor(tail, rng)])
    rel = f"work/duplex_v2_wavs/eval_v2/{row['id']}_pad.wav"
    dsp.save_wav_f32(V09_ROOT / rel, y)
    meta.update(
        total_ms=round(_ms(y), 1),
        measured_pause_ms=round(dsp.measure_trailing_silence_ms(y), 1),
        padded_trailing_ms=round(n * 1000.0 / dsp.SAMPLE_RATE, 1),
        tail_rms_db=_tail_rms_db(y),
    )
    return {
        **row,
        "audio_path": rel,
        "audio_n_tokens": int((y.size + dsp.FRAME_SAMPLES - 1) // dsp.FRAME_SAMPLES),
        "meta": meta,
    }


# ---------------------------------------------------------------- reused rows
def _reused_rows(split: str, dropped: Counter) -> list[dict]:
    out = []
    for r in _rows(V1_DIR / f"{V1_SPLIT[split]}.jsonl"):
        sub = r["subtype"]
        if not r.get("audio_path") or r.get("evt_id") is None:
            dropped[f"{split}:text_only"] += 1
            continue
        if sub.endswith("_long20s"):
            dropped[f"{split}:concatenated_long20s"] += 1
            continue
        if split == "eval_v2" and sub not in EVAL_REUSE:
            dropped[f"{split}:not_reused:{sub}"] += 1
            continue
        heard = str(r.get("heard_text") or "")
        if sub in ("listen_gap_v5", "listen_gap_slice") and _SENTENCE_FINAL_RE.search(heard):
            dropped[f"{split}:sentence_final_gap"] += 1
            continue
        history = [{k: v for k, v in h.items()} for h in r.get("history") or []]
        row = {**r, "split": split, "response_text": "", "history": history, "source": "duplex_v1"}
        row["meta"] = dict(r["meta"])
        out.append(row)
    return out


def _grams(rows: list[dict]) -> set[str]:
    out: set[str] = set()
    for r in rows:
        for field in ("full_text", "heard_text", "text_input"):
            out |= extract_char_ngrams(r.get(field) or "", n=8)
    return out


def _domains(rows: list[dict]) -> set[str]:
    return {r["domain"] for r in rows} - _SHARED_DOMAINS


def _cap_listen_share(split: str, rows: list[dict], dropped: Counter) -> list[dict]:
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["speaker"].startswith("spk_"):
            by_speaker[r["speaker"]].append(r)
    victims: set[str] = set()
    for mine in by_speaker.values():
        total = len(mine)
        listens = sum(r["action_id"] == ACT_LISTEN for r in mine)
        # Whole monologues stay; only their pause slices are thinned.
        spare = sorted(
            (
                r["id"] for r in mine
                if r["subtype"] == THINNED_SUBTYPE[split] and not r["id"].endswith("_full")
            ),
            key=lambda ident: _seed("thin", ident),
        )
        while spare and listens / total > LISTEN_SHARE_CAP:
            victims.add(spare.pop())
            listens -= 1
            total -= 1
    dropped[f"{split}:listen_share_cap:{THINNED_SUBTYPE[split]}"] += len(victims)
    return [r for r in rows if r["id"] not in victims]


# ---------------------------------------------------------------- ambient
def _write_ambient() -> None:
    rng = np.random.default_rng(_seed("ambient", "eval_v2"))
    pieces: list[np.ndarray] = []
    total = 0
    while total < AMBIENT_SECONDS * dsp.SAMPLE_RATE:
        hard_gate = bool(rng.random() < 0.25)
        y, _ = dsp.render_idle_audio(
            float(rng.uniform(2.0, 8.0)), rng,
            hard_gate=hard_gate, transient_click=(not hard_gate) and bool(rng.random() < 0.20),
        )
        pieces.append(y)
        total += y.size
    dsp.save_wav_f32(AMBIENT_PATH, np.concatenate(pieces)[: int(AMBIENT_SECONDS * dsp.SAMPLE_RATE)])


def build() -> int:
    jobs = _utterances()
    missing = [j["ident"] for j in jobs if not _valid_wav(j["wav"])]
    if missing:
        raise RuntimeError(f"{len(missing)} TTS clips are missing; run --stage synth first")
    cuts = {r["key"]: r for r in _rows(ALIGN_CACHE_PATH)}

    dropped: Counter[str] = Counter()
    reused = {sp: _reused_rows(sp, dropped) for sp in SPLITS}
    new = {sp: _new_rows(sp, jobs, cuts, dropped) for sp in SPLITS}

    new_grams = {sp: _grams(new[sp]) for sp in SPLITS}
    kept_grams: dict[str, set[str]] = {}
    for sp in V1_DEDUP_ORDER:
        blocked: set[str] = set()
        for other in SPLITS:
            if other != sp:
                blocked |= new_grams[other] | kept_grams.get(other, set())
        clean = [r for r in reused[sp] if not (_grams([r]) & blocked)]
        dropped[f"{sp}:shares_8gram"] += len(reused[sp]) - len(clean)
        reused[sp] = clean
        kept_grams[sp] = _grams(clean)

    reused["eval_v2"] = [_pad_trailing(r) if r["subtype"] == "speak_tts" else r for r in reused["eval_v2"]]

    # Topics are split-exclusive too, with the same priority as the text overlap above.
    taken: set[str] = set()
    for sp in V1_DEDUP_ORDER:
        for bucket in (reused, new):
            kept = [r for r in bucket[sp] if r["domain"] not in taken]
            dropped[f"{sp}:shares_topic"] += len(bucket[sp]) - len(kept)
            bucket[sp] = kept
        taken |= _domains(reused[sp] + new[sp])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for sp in SPLITS:
        rows = reused[sp] + new[sp] + _idle_rows(sp, reused[sp])
        if sp in THINNED_SUBTYPE:
            rows = _cap_listen_share(sp, rows, dropped)
        _add_truncated_histories(sp, rows)
        np.random.default_rng(_seed("order", sp)).shuffle(rows)
        (OUT_DIR / f"{sp}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        idle_play = [r for r in rows if r["subtype"] == "idle_playing"]
        summary[sp] = {
            "rows": len(rows),
            "by_subtype": dict(sorted(Counter(r["subtype"] for r in rows).items())),
            "by_source": dict(Counter(r["source"] for r in rows)),
            "idle_playing_truncated_share": round(sum(bool(r["history"]) for r in idle_play) / len(idle_play), 3),
        }
    _write_ambient()
    print(json.dumps({"summary": summary, "dropped": dict(sorted(dropped.items()))}, ensure_ascii=False, indent=2))
    (OUT_DIR / "build_summary.json").write_text(
        json.dumps({"summary": summary, "dropped": dict(sorted(dropped.items()))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the v09.1 duplex_v2 dataset.")
    ap.add_argument("--stage", choices=("synth", "align", "build", "all"), default="all")
    ap.add_argument("--port", type=int, default=18110)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for name, run in (("synth", lambda: synth(args.port)), ("align", align), ("build", build)):
        if args.stage in (name, "all"):
            code = run()
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
