"""Gate 0.3 TTS safety verification: check speech.cpp (and optionally Irodori-TTS v5) for gibberish collapse.

Tests the exact failing v0.6 interview phrases across speed / seed / steps / clause-splitting
configurations, runs automated Japanese ASR via `speech.exe asr qwen3-asr-1.7b:q6_k`,
and computes character error rate (CER) + duration/RMS sanity checks.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave

import httpx
import numpy as np

from tofu_llm.eval.real_mic_gate import char_error_rate

SPEECH_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp" / "current" / "speech.exe"
VOICE_GGUF = Path(r"C:\Users\tsuch\dev\tofu\voice\tofu-a-sidon.voice.gguf")
IRODORI_V5_PY = Path(r"C:\Users\tsuch\dev\tofu\Irodori-TTS\.venv\Scripts\python.exe")
IRODORI_V5_SERVER = Path(r"C:\Users\tsuch\dev\tofu\Tofu\scripts\irodori_server.py")
IRODORI_V5_VOICE = Path(r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.speaker.safetensors")

FAILING_PHRASES = [
    "サーバーの住所が載っている免許証で、誰が運転しているか証明するのは難しいですね。",
    "大学では、AIが運転する車の交通ルールを研究したいので、ぜひご意見を。",
    "トウフは、AIが判断した瞬間のログを全て保存して、事故の「原因」と「責任」を切り分ける仕組みが必要だと思います。",
]


def cut_clauses_safe(text: str, first_comma_min_index: int = 11, max_clause_chars: int = 38) -> list[str]:
    """Split text using Tofulive SentenceCutter rules plus max_clause_chars bound."""
    end_punct = frozenset("。！？!?\n")
    exclaim_q = frozenset("！？!?")
    pending = text
    first = True
    clauses: list[str] = []

    while pending:
        punct = -1
        for i, ch in enumerate(pending):
            if ch in end_punct:
                punct = i
                break
        comma = pending.find("、", first_comma_min_index)
        early = first and comma >= first_comma_min_index and (punct < 0 or comma < punct)
        end = comma if early else punct
        if end < 0 or end >= max_clause_chars:
            if len(pending) > max_clause_chars:
                # Prefer cutting at last comma within max_clause_chars
                sub = pending[:max_clause_chars]
                c_pos = sub.rfind("、")
                if c_pos >= 8:
                    end = c_pos
                else:
                    # Cut at last non-combining boundary or max_clause_chars - 1
                    end = max_clause_chars - 1
            elif end < 0:
                break
        if not early and end < len(pending) and pending[end] in exclaim_q:
            while end + 1 < len(pending) and pending[end + 1] in exclaim_q:
                end += 1
        clause = pending[: end + 1].strip()
        pending = pending[end + 1 :].strip()
        if clause:
            clauses.append(clause)
            first = False
    if pending.strip():
        clauses.append(pending.strip())
    return clauses


def wav_stats(wav_bytes: bytes) -> tuple[float, float]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(pcm) / max(1, sr)
    rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12)) if pcm.size else 0.0
    return dur, rms


def concat_wavs(wav_list: list[bytes], gap_s: float = 0.08) -> bytes:
    arrays: list[np.ndarray] = []
    sr_out = 48000
    for idx, wb in enumerate(wav_list):
        with wave.open(io.BytesIO(wb), "rb") as wf:
            sr_out = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        arrays.append(pcm)
        if idx + 1 < len(wav_list):
            arrays.append(np.zeros(int(sr_out * gap_s), dtype=np.int16))
    joined = np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr_out)
        wf.writeframes(joined.tobytes())
    return buf.getvalue()


def wait_server(url: str, timeout_s: float = 90.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                if r.status < 500:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"TTS server at {url} did not become ready in {timeout_s}s")


def wait_tcp_or_post(url: str, timeout_s: float = 90.0, proc: subprocess.Popen | None = None) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Irodori v5 server exited prematurely with code {proc.returncode}")
        try:
            resp = httpx.post(f"{url}/v1/audio/speech", json={"input": "テスト"}, timeout=30.0)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Irodori v5 server at {url} did not become ready in {timeout_s}s")


def run_asr_batch(wav_paths: list[Path]) -> dict[str, str]:
    cmd = [
        str(SPEECH_EXE),
        "asr",
        "qwen3-asr-1.7b:q6_k",
        "--language",
        "ja",
        "--format",
        "json",
        *[str(p) for p in wav_paths],
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    out: dict[str, str] = {}
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out[Path(obj["file"]).name] = str(obj.get("text") or "").strip()
    return out


def normalize_for_cer(s: str) -> str:
    # Normalize AI / エーアイ for fair spoken round-trip CER
    s = re.sub(r"AI", "エーアイ", s, flags=re.IGNORECASE)
    return s


def test_speechcpp_configs(out_dir: Path, port: int) -> list[dict]:
    env = os.environ.copy()
    env["GGML_VK_DISABLE_COOPMAT2"] = "1"
    log_fh = (out_dir / "speechcpp_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(SPEECH_EXE),
            "serve",
            "irodori-tts:q8_0",
            "--device",
            "gpu",
            "--port",
            str(port),
            "--add-voice",
            f"tofu={VOICE_GGUF}",
            "--voice",
            "tofu",
            "--steps",
            "16",
        ],
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    records: list[dict] = []
    try:
        wait_server(url, timeout_s=60.0)
        configs = [
            {"name": "speechcpp_v06_baseline_spd1.2_full", "speed": 1.2, "seed": None, "steps": 16, "split": False},
            {"name": "speechcpp_spd1.0_seed1_st16_full", "speed": 1.0, "seed": 1, "steps": 16, "split": False},
            {"name": "speechcpp_spd1.0_seed1_st24_full", "speed": 1.0, "seed": 1, "steps": 24, "split": False},
            {"name": "speechcpp_spd1.0_seed1_st16_split38", "speed": 1.0, "seed": 1, "steps": 16, "split": True},
            {"name": "speechcpp_spd1.0_seed1_st24_split38", "speed": 1.0, "seed": 1, "steps": 24, "split": True},
            {"name": "speechcpp_spd1.1_seed1_st16_split38", "speed": 1.1, "seed": 1, "steps": 16, "split": True},
        ]
        with httpx.Client(timeout=60.0) as client:
            for cfg in configs:
                for p_idx, phrase in enumerate(FAILING_PHRASES):
                    parts = cut_clauses_safe(phrase, max_clause_chars=38) if cfg["split"] else [phrase]
                    wavs: list[bytes] = []
                    t0 = time.perf_counter()
                    for part in parts:
                        payload: dict = {
                            "input": part,
                            "voice": "tofu",
                            "speed": cfg["speed"],
                            "steps": cfg["steps"],
                            "response_format": "wav",
                        }
                        if cfg["seed"] is not None:
                            payload["seed"] = cfg["seed"]
                        resp = client.post(f"{url}/v1/audio/speech", json=payload)
                        resp.raise_for_status()
                        wavs.append(resp.content)
                    synth_ms = (time.perf_counter() - t0) * 1000.0
                    joined = concat_wavs(wavs) if len(wavs) > 1 else wavs[0]
                    dur_s, rms = wav_stats(joined)
                    wav_path = out_dir / f"{cfg['name']}_p{p_idx}.wav"
                    wav_path.write_bytes(joined)
                    records.append(
                        {
                            "config": cfg["name"],
                            "phrase_idx": p_idx,
                            "parts": parts,
                            "wav_file": wav_path.name,
                            "wav_path": wav_path,
                            "dur_s": round(dur_s, 2),
                            "rms": round(rms, 4),
                            "synth_ms": round(synth_ms, 1),
                            "ref": phrase,
                        }
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
    return records


def test_irodori_v5(out_dir: Path, port: int) -> list[dict]:
    if not IRODORI_V5_PY.exists() or not IRODORI_V5_SERVER.exists() or not IRODORI_V5_VOICE.exists():
        print("Skipping Irodori-TTS v5 test (files missing)", file=sys.stderr)
        return []
    irodori_repo = IRODORI_V5_PY.parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(irodori_repo)
    log_fh = (out_dir / "irodori_v5_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(IRODORI_V5_PY),
            str(IRODORI_V5_SERVER),
            "--voice",
            str(IRODORI_V5_VOICE),
            "--port",
            str(port),
            "--steps",
            "16",
        ],
        cwd=str(irodori_repo),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    records: list[dict] = []
    try:
        wait_tcp_or_post(url, timeout_s=120.0, proc=proc)
        configs = [
            {"name": "irodoriv5_spd1.0_seed1_st16_full", "speed": 1.0, "seed": 1, "steps": 16, "split": False},
            {"name": "irodoriv5_spd1.0_seed1_st16_split38", "speed": 1.0, "seed": 1, "steps": 16, "split": True},
        ]
        with httpx.Client(timeout=60.0) as client:
            for cfg in configs:
                for p_idx, phrase in enumerate(FAILING_PHRASES):
                    parts = cut_clauses_safe(phrase, max_clause_chars=38) if cfg["split"] else [phrase]
                    wavs: list[bytes] = []
                    t0 = time.perf_counter()
                    for part in parts:
                        payload = {
                            "input": part,
                            "speed": cfg["speed"],
                            "seed": cfg["seed"],
                            "steps": cfg["steps"],
                        }
                        resp = client.post(f"{url}/v1/audio/speech", json=payload)
                        resp.raise_for_status()
                        wavs.append(resp.content)
                    synth_ms = (time.perf_counter() - t0) * 1000.0
                    joined = concat_wavs(wavs) if len(wavs) > 1 else wavs[0]
                    dur_s, rms = wav_stats(joined)
                    wav_path = out_dir / f"{cfg['name']}_p{p_idx}.wav"
                    wav_path.write_bytes(joined)
                    records.append(
                        {
                            "config": cfg["name"],
                            "phrase_idx": p_idx,
                            "parts": parts,
                            "wav_file": wav_path.name,
                            "wav_path": wav_path,
                            "dur_s": round(dur_s, 2),
                            "rms": round(rms, 4),
                            "synth_ms": round(synth_ms, 1),
                            "ref": phrase,
                        }
                    )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/tts_safety_check"))
    ap.add_argument("--include-v5", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = test_speechcpp_configs(args.out_dir, port=18090)
    if args.include_v5:
        records.extend(test_irodori_v5(args.out_dir, port=18092))

    asr_map = run_asr_batch([r["wav_path"] for r in records])

    summary: dict[str, list[dict]] = {}
    for r in records:
        hyp = asr_map.get(r["wav_file"], "")
        cer = char_error_rate(normalize_for_cer(r["ref"]), normalize_for_cer(hyp))
        r["hyp"] = hyp
        r["cer"] = round(cer, 4)
        del r["wav_path"]
        summary.setdefault(r["config"], []).append(r)

    report: dict[str, dict] = {}
    print("\n=== TTS SAFETY VERIFICATION SUMMARY ===")
    for cfg_name, rows in summary.items():
        avg_cer = sum(x["cer"] for x in rows) / len(rows)
        max_cer = max(x["cer"] for x in rows)
        avg_ms = sum(x["synth_ms"] for x in rows) / len(rows)
        passed = max_cer <= 0.15
        report[cfg_name] = {
            "passed": passed,
            "avg_cer": round(avg_cer, 4),
            "max_cer": round(max_cer, 4),
            "avg_synth_ms": round(avg_ms, 1),
            "cases": rows,
        }
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {cfg_name:40s} avg_cer={avg_cer:.4f} max_cer={max_cer:.4f} avg_synth={avg_ms:.0f}ms")
        for x in rows:
            print(f"    p{x['phrase_idx']} dur={x['dur_s']}s cer={x['cer']:.4f} hyp={x['hyp']!r}")

    out_json = args.out_dir / "tts_safety_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
