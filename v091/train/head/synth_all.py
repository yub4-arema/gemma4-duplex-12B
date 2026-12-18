"""Speak the Gemini Task scripts of G4-G8 (7 files) with the training voices and write table rows for `manifest_all.row_labels`.

    python v091/train/head/synth_all.py <script dir> <out dir> [--limit N] [--only g4_talks,...]

Audio goes to <out>/wav/*.wav (out of git), rows to <out>/rows.jsonl. Voices are `spk_tr_*` minus every speaker rail/data uses.
The functions at the top are the synthesis timeline (where each part starts and ends): the labels are made from them and from the
script values only (manifest_all). TTS is speech.cpp (`speech.exe serve irodori-tts-v5:q8_0`), started and stopped here.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCENE_SILENCE_MS = 7000.0  # the silence after a training scene (the eval plays 10 s; the later ticks hold the same label)
CHARS_PER_S = 4.2  # the estimate of how long the AI has been talking (the same one rail_run plays a reply for)
ONSET_LO_MS, ONSET_HI_MS = 300.0, 6000.0


def concat_timeline(seg_ms: list[float], lead_ms: float) -> tuple[list[float], list[float]]:
    """Start and end of back-to-back segments that begin after `lead_ms`."""
    if not seg_ms:
        raise ValueError("no segments")
    starts, ends, t = [], [], float(lead_ms)
    for d in seg_ms:
        starts.append(t)
        t += float(d)
        ends.append(t)
    return starts, ends


def scene_timeline(last_role: str, lead_ms: float, speech_ms: float, silence_ms: float = 10000.0) -> tuple[float, float]:
    """(where the scene's silence starts, total length): the user's last words, then the silence; the model last: all silence."""
    if last_role == "user":
        start = float(lead_ms) + float(speech_ms)
        return start, start + float(silence_ms)
    if last_role == "model":
        return 0.0, float(silence_ms)
    raise ValueError(f"last_role must be 'user' or 'model', got {last_role!r}")


def ai_seg_starts_ms(ai_segments: list[str], chars_per_s: float = CHARS_PER_S) -> list[float]:
    """When each segment of the AI's line would start playing (characters / speed)."""
    out, chars = [], 0
    for s in ai_segments:
        out.append(1000.0 * chars / chars_per_s)
        chars += len(s)
    return out


def barge_onset_ms(ai_segments: list[str], onset_seg: int, chars_per_s: float = CHARS_PER_S, lo_ms: float = ONSET_LO_MS, hi_ms: float = ONSET_HI_MS) -> float:
    """Where in the clip the user starts: the AI's playing time before segment `onset_seg`, kept inside [lo, hi]."""
    if not 1 <= onset_seg <= len(ai_segments) - 2:
        raise ValueError(f"onset_seg {onset_seg} is outside 1..{len(ai_segments) - 2}")
    return min(hi_ms, max(lo_ms, ai_seg_starts_ms(ai_segments, chars_per_s)[onset_seg]))


VOICES = ROOT / "v08_1" / "work" / "voices"  # read only
PORT = 18098
SPEECH_EXE = Path.home() / "AppData/Local/Programs/speech.cpp/current/speech.exe"
VAL_SHARE = 0.06


def _val(key: str) -> bool:
    return (zlib.crc32(("val|" + key).encode()) % 1000) / 1000.0 < VAL_SHARE


def _pairs(history: list[dict]) -> list[list[str]]:
    """role/text turns -> (user, model) pairs, the form extract.py takes."""
    out, user = [], None
    for h in history:
        if h["role"] == "user":
            user = h["text"]
        else:
            out.append([user or "", h["text"]])
            user = None
    return out


def main() -> None:
    import httpx
    import numpy as np
    import soundfile as sf

    sys.path.insert(0, str(ROOT / "v091" / "src"))
    sys.path.insert(0, str(ROOT / "v091" / "scripts"))
    sys.path.insert(0, str(HERE))
    from tofu_duplex import audio_dsp as dsp
    import manifest as M
    import synth_dsp
    from synth import speak  # one TTS call with the retry on a wrong speaking rate

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, out = Path(args[0]).resolve(), Path(args[1]).resolve()
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    more = "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "more"  # the follow-up scripts (m5, m4, m7): the same shapes as g5, g4, g7
    n_g4, n_scenes, n_g7 = (("m4_talks_eval_style",), (("m5_stay_think", "initiative"), ("m5_speak_wait", "initiative")), (("m7_barge", "yield"), ("m7_backchannel", "backchannel"))) if more else (("g4_talks",), (("g5_scenes", "initiative"), ("g6_scenes", "continuation")), (("g7_barge", "yield"), ("g7_backchannel", "backchannel")))
    (out / "wav").mkdir(parents=True, exist_ok=True)
    skip_spk, _, _ = M.excluded()
    names = sorted(p.name.removesuffix(".voice.gguf") for p in VOICES.glob("spk_tr_*.voice.gguf"))
    names = [n for n in names if n not in skip_spk]
    assert names and not any(n.startswith(("spk_ev", "ai_")) for n in names)
    cmd = [str(SPEECH_EXE), "serve", "irodori-tts-v5:q8_0", "--device", "gpu", "--port", str(PORT)]
    for v in names:
        cmd += ["--add-voice", f"{v}={(VOICES / f'{v}.voice.gguf').relative_to(ROOT).as_posix()}"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=(out / "speech.log").open("w"))
    base, t0 = f"http://127.0.0.1:{PORT}", time.time()
    rows: list[dict] = []
    failed: list[str] = []
    skipped: list[str] = []

    def save(rid: str, y: np.ndarray) -> tuple[Path, str]:
        p = out / "wav" / f"{rid}.wav"
        dsp.save_wav_pcm16(p, y)
        return p, hashlib.sha256(p.read_bytes()).hexdigest()

    def base_row(rid: str, p: Path, sha: str, voice: str, text: str, y: np.ndarray) -> dict:
        return {"id": rid, "src": "gemini_all", "audio": p.relative_to(ROOT).as_posix(), "split": "val" if _val(rid) else "train",
                "speaker": voice, "text": text, "n_ticks": -(-int(y.size) // 3840), "system": None, "history": [], "audio_sha256": sha}

    try:
        for _ in range(600):
            try:
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        client = httpx.Client(timeout=300)
        model = httpx.get(f"{base}/v1/models", timeout=10).json()["data"][0]["id"]

        def say(rid: str, text: str, voice_key: str | None = None):
            return speak(client, base, model, names, voice_key or rid, text)

        def items(name: str) -> list[dict]:
            if only and name not in only:
                return []
            return [json.loads(l) for l in (src / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()][:limit]

        for name, kind, reply in (() if more else (("g8_decl", "short_reply", True), ("g8_wait", "short_wait", False))):
            for it in items(name):
                rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
                try:
                    speech, voice = say(it["id"], it["text"])
                except RuntimeError:
                    failed.append(it["id"]); continue
                lead, tail = float(rng.uniform(300, 900)), float(rng.uniform(700, 1600))
                y, meta = synth_dsp.render_point_audio(speech, lead, tail, rng)
                p, sha = save(it["id"], y)
                lead_in = float(meta.get("lead_in_ms", lead))
                rows.append({**base_row(it["id"], p, sha, voice, it["text"], y), "head": "listening", "kind": kind, "lead_ms": lead_in,
                             "end_ms": lead_in + speech.size / 16.0, "reply": reply, "bc_ms": []})
            print(name, len(rows), f"{time.time() - t0:.0f}s", flush=True)

        for it in [x for n in n_g4 for x in items(n)]:
            import manifest_all as MA

            rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
            voice, parts, seg_ms = None, [], []
            try:
                for k, seg in enumerate(it["segments"]):
                    speech, voice = say(f"{it['id']}#{k}", seg["text"], voice_key=it["id"])  # one voice for the whole talk
                    pause = np.zeros(int(16 * float(rng.uniform(120, 420 if seg["text"].endswith("、") else 520))), dtype=np.float32)
                    parts.append(np.concatenate([speech, pause]))
                    seg_ms.append(parts[-1].size / 16.0)
            except RuntimeError:
                failed.append(it["id"]); continue
            lead, tail = float(rng.uniform(300, 900)), float(rng.uniform(700, 1600))
            speech = np.concatenate(parts)
            y, meta = synth_dsp.render_point_audio(speech, lead, tail, rng)
            lead_in = float(meta.get("lead_in_ms", lead))
            starts, ends = concat_timeline(seg_ms, lead_in)
            p, sha = save(it["id"], y)
            text = "".join(s["text"] for s in it["segments"])
            rows.append({**base_row(it["id"], p, sha, voice, text, y), "head": "listening", "kind": "talks", "lead_ms": lead_in,
                         "end_ms": ends[-1] - float(pause.size) / 16.0, "reply": True, "bc_ms": MA.bc_points_ms(it["segments"], ends)})
        print("g4", len(rows), f"{time.time() - t0:.0f}s", flush=True)

        for name, gap_kind in n_scenes:
            for it in items(name):
                rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
                last_role = "model" if name == "g6_scenes" else it["last_role"]
                text = it.get("user_final") or "" if last_role == "user" else ""
                try:
                    if text:
                        speech, voice = say(it["id"], text)
                    else:
                        speech, voice = np.zeros(0, dtype=np.float32), names[zlib.crc32(it["id"].encode()) % len(names)]
                except RuntimeError:
                    failed.append(it["id"]); continue
                lead = float(rng.uniform(300, 900)) if text else 0.0
                if text:
                    y, meta = synth_dsp.render_point_audio(speech, lead, 0.0, rng)
                    lead = float(meta.get("lead_in_ms", lead))
                    speech_ms = speech.size / 16.0
                    y = np.concatenate([y, np.zeros(int(16 * SCENE_SILENCE_MS), dtype=np.float32)])
                else:
                    speech_ms = 0.0
                    y = dsp.ensure_comfort_floor(np.zeros(int(16 * SCENE_SILENCE_MS), dtype=np.float32), rng)
                silence_from, total = scene_timeline(last_role, lead, speech_ms, SCENE_SILENCE_MS)
                p, sha = save(it["id"], y)
                hist = it["history"]
                rows.append({**base_row(it["id"], p, sha, voice, text, y), "head": "gap", "kind": name, "gap_kind": gap_kind, "expect": it["expect"],
                             "natural_after_s": it.get("natural_after_s"), "last_role": last_role, "silence_from_ms": silence_from,
                             "history": _pairs(hist), "cut": it.get("cut")})
            print(name, len(rows), f"{time.time() - t0:.0f}s", flush=True)

        for name, label_kind in n_g7:
            for it in items(name):
                segs = it["ai_segments"]
                if not 1 <= it["onset_seg"] <= len(segs) - 2:
                    skipped.append(it["id"]); continue  # the test's rule: the last segment is not an onset
                rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
                text = it["user_text"] if label_kind == "yield" else it["bc_text"]
                try:
                    speech, voice = say(it["id"], text)
                except RuntimeError:
                    failed.append(it["id"]); continue
                lead = barge_onset_ms(segs, it["onset_seg"])
                tail = float(rng.uniform(300, 700))
                y, meta = synth_dsp.render_point_audio(speech, lead, tail, rng)
                p, sha = save(it["id"], y)
                rows.append({**base_row(it["id"], p, sha, voice, text, y), "head": "playing", "kind": name, "label_kind": label_kind,
                             "lead_ms": float(meta.get("lead_in_ms", lead)), "end_ms": float(meta.get("lead_in_ms", lead)) + speech.size / 16.0,
                             "reply": False, "state": "playing", "history": [{"user_text": "", "ai_text": "".join(segs), "evt_id": 10}]})
            print(name, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    finally:
        proc.terminate()
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print("done", len(rows), "failed", failed, "skipped(last-segment onset)", len(skipped), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
