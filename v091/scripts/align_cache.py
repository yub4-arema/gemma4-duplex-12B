"""Forced alignment and Japanese bunsetsu/morpheme cut-point cache builder.

Runs inside WSL (`v08_1/.venv/bin/python`) where `pyopenjtalk` and `pydomino` are installed,
reading only raw WAVs and `v08_1/models/phoneme_transition_model.onnx`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pydomino
import pyopenjtalk

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_SRC = REPO_ROOT / "v091" / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex.audio_dsp import read_wav_16k  # noqa: E402

DEFAULT_ONNX = REPO_ROOT / "v08_1" / "models" / "phoneme_transition_model.onnx"
_PUNCT_CHARS = frozenset("、。？！…,.?!・")


def norm_phones(text: str) -> list[str]:
    """Convert Japanese text to pydomino-compatible phoneme list with leading/trailing `pau`."""
    raw = pyopenjtalk.g2p(text, kana=False).split(" ")
    # Map devoiced U/I to u/i because pydomino's transition table omits some U/I transitions.
    mapped = [p.lower() if p in ("U", "I") else p for p in raw if p and p != "pau"]
    return ["pau"] + mapped + ["pau"]


def _real_phones(text: str) -> list[str]:
    return [p for p in norm_phones(text) if p != "pau"]


def compute_word_cuts(text: str, real_segs: list[tuple[float, float, str]], full_phones: list[str]) -> list[dict]:
    """Compute forced-aligned end timestamps at Japanese morpheme / bunsetsu boundaries."""
    fe = pyopenjtalk.run_frontend(text)
    if not fe or not real_segs:
        return []

    speech_start = float(real_segs[0][0])
    cuts: list[dict] = []
    prefix = ""
    mora_cum = 0

    for idx, tok in enumerate(fe):
        surf = tok.get("string", "")
        if not surf:
            continue
        prefix += surf
        mora_cum += int(tok.get("mora_size", 0))
        if tok.get("pos") == "記号" and all(ch in _PUNCT_CHARS for ch in surf):
            # Attach punctuation timing to the preceding token rather than emitting a punctuation-only step.
            if cuts:
                cuts[-1]["text"] = prefix
                cuts[-1]["chars"] = len(prefix)
                cuts[-1]["is_punct"] = True
                cuts[-1]["is_bunsetsu"] = True
            continue

        nxt = fe[idx + 1] if idx + 1 < len(fe) else None
        nxt_is_punct = bool(
            nxt and nxt.get("pos") == "記号" and all(ch in _PUNCT_CHARS for ch in nxt.get("string", ""))
        )
        # Keep multi-token numbers and counters together (e.g. 六十 + 五 + 万).
        both_numeric = bool(
            nxt
            and tok.get("pos_group1") == "数"
            and nxt.get("pos_group1") in ("数", "接尾")
        )
        is_bunsetsu = (not both_numeric) and (
            (nxt is None) or nxt_is_punct or (int(nxt.get("chain_flag", 0)) != 1)
        )

        p_pref = _real_phones(prefix)
        k = min(len(p_pref), len(real_segs))
        if k <= 0:
            continue
        end_s = float(real_segs[k - 1][1])
        phone_ok = full_phones[:k] == p_pref[:k]
        cuts.append(
            {
                "chars": len(prefix),
                "text": prefix,
                "end_s": round(end_s, 4),
                "dur_s": round(max(0.0, end_s - speech_start), 4),
                "mora": mora_cum,
                "is_punct": False,
                "is_bunsetsu": is_bunsetsu,
                "phone_match": phone_ok,
            }
        )
    return cuts


def align_one(aligner: pydomino.Aligner, wav_path: Path, text: str, bar_prefix: str | None) -> dict:
    y16 = read_wav_16k(wav_path)
    ph = norm_phones(text)
    full_real = [p for p in ph if p != "pau"]
    if not full_real or y16.size < 320:
        return {"ok": False, "error": "empty_phones_or_audio"}

    segs = aligner.align(y16.astype(np.float32), " ".join(ph), 3)
    real_segs = [(float(s), float(e), p) for s, e, p in segs if p != "pau"]
    if not real_segs:
        return {"ok": False, "error": "no_aligned_phones"}

    speech_start = real_segs[0][0]
    speech_end = real_segs[-1][1]
    out: dict = {
        "ok": True,
        "speech_start_s": round(speech_start, 4),
        "speech_end_s": round(speech_end, 4),
        "speech_dur_s": round(max(0.0, speech_end - speech_start), 4),
        "phones_count": len(real_segs),
        "word_cuts": compute_word_cuts(text, real_segs, full_real),
    }

    if bar_prefix:
        bp = _real_phones(bar_prefix)
        if 1 <= len(bp) <= len(real_segs):
            k = len(bp)
            out["bar_cut_s"] = round(real_segs[k - 1][1], 4)
            out["bar_next_s"] = round(real_segs[k][0], 4) if k < len(real_segs) else None
            out["bar_dur_s"] = round(max(0.0, real_segs[k - 1][1] - speech_start), 4)
            out["bar_phone_match"] = full_real[:k] == bp
        else:
            out["bar_cut_s"] = None
            out["bar_next_s"] = None
            out["bar_phone_match"] = False
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build forced-alignment & bunsetsu cut cache.")
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    done: set[str] = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])

    aligner = pydomino.Aligner(str(args.onnx))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (args.resume and args.out.exists()) else "w"
    processed = 0
    failed = 0

    with args.jobs.open("r", encoding="utf-8") as fin, args.out.open(mode, encoding="utf-8", newline="\n") as fout:
        for raw in fin:
            if not raw.strip():
                continue
            job = json.loads(raw)
            key = job["key"]
            if key in done:
                continue
            try:
                res = align_one(aligner, Path(job["wav_path"]), job["text"], job.get("bar_prefix"))
            except Exception as exc:
                res = {"ok": False, "error": repr(exc)}
            res["key"] = key
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            processed += 1
            if not res.get("ok"):
                failed += 1

    print(json.dumps({"processed": processed, "failed": failed, "skipped": len(done)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
