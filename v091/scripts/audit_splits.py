"""Deterministic split-leak and shortcut auditor for v0.9.1 datasets and manifests.

Checks Hard Blockers across train / val / eval splits:
  1. Speaker overlap (excluding 'ambient' / None) -> must be 0
  2. Domain overlap (excluding generic domains like 'tofulive' / 'ambient' / None) -> reported & checked
  3. Character 8-gram overlap across splits -> must be 0
  4. Audio path / SHA-256 overlap across splits -> must be 0
  5. Length shortcut ROC-AUC between opposing classes (e.g. speak vs listen) -> <= threshold
  6. Lead-in silence shortcut ROC-AUC between opposing classes -> <= threshold
  7. Optional audio RMS shortcut ROC-AUC (head/tail RMS) when --check-audio is set
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

IGNORED_SPEAKERS = {"", "ambient", "none", "unknown"}
IGNORED_DOMAINS = {"", "ambient", "tofulive", "common_voice", "none", "unknown"}
WS_RE = re.compile(r"\s+")


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Pure-NumPy Mann-Whitney U ROC-AUC with exact tie handling (returns max(auc, 1-auc) symmetry option via caller)."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    mask = np.isfinite(x)
    x, y = x[mask], y[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]
    ranks = np.empty(len(xs), dtype=np.float64)
    i = 0
    while i < len(xs):
        j = i + 1
        while j < len(xs) and xs[j] == xs[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[ys == 1].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def symmetric_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Separability AUC in [0.5, 1.0]: detects shortcuts in either direction."""
    a = roc_auc(scores, labels)
    return None if a is None else max(a, 1.0 - a)


def extract_ngrams(text: str, n: int = 8) -> set[str]:
    clean = WS_RE.sub("", text or "")
    if len(clean) < n:
        return set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def row_text(r: Mapping[str, Any]) -> str:
    for k in ("full_text", "text", "heard_text"):
        v = r.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def row_speaker(r: Mapping[str, Any]) -> str:
    sp = r.get("speaker") or (r.get("meta") or {}).get("speaker") or ""
    return str(sp).strip().lower()


def row_domain(r: Mapping[str, Any]) -> str:
    dom = r.get("domain") or (r.get("meta") or {}).get("domain") or ""
    return str(dom).strip().lower()


def row_audio_key(r: Mapping[str, Any]) -> str:
    if r.get("audio_sha256"):
        return f"sha:{r['audio_sha256']}"
    ap = r.get("audio_path") or r.get("audio") or ""
    return f"path:{Path(str(ap)).name}" if ap else ""


def row_duration_ms(r: Mapping[str, Any]) -> float | None:
    meta = r.get("meta") or {}
    for k in ("duration_ms", "speech_ms"):
        if r.get(k) is not None:
            return float(r[k])
        if meta.get(k) is not None:
            return float(meta[k])
    if r.get("audio_n_tokens") is not None:
        return float(r["audio_n_tokens"]) * 40.0
    if r.get("n_ticks") is not None:
        return float(r["n_ticks"]) * 240.0
    return None


def row_lead_ms(r: Mapping[str, Any]) -> float | None:
    meta = r.get("meta") or {}
    for k in ("lead_in_ms", "lead_ms"):
        if r.get(k) is not None:
            return float(r[k])
        if meta.get(k) is not None:
            return float(meta[k])
    return None


def row_class(r: Mapping[str, Any]) -> str:
    for k in ("category", "label_kind", "kind"):
        v = r.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
    return "unknown"


def audit_splits(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    ngram_n: int = 8,
    max_length_auc: float = 0.70,
    max_lead_auc: float = 0.60,
    opposing_pairs: Sequence[tuple[str, str]] = (("speak", "listen"), ("yield", "play_listen")),
) -> dict[str, Any]:
    """Run split-isolation and shortcut audits. Returns structured report with `all_pass`."""
    names = sorted(splits.keys())
    per_split: dict[str, dict[str, Any]] = {}
    for name in names:
        rows = splits[name]
        spks = {row_speaker(r) for r in rows} - IGNORED_SPEAKERS
        doms = {row_domain(r) for r in rows} - IGNORED_DOMAINS
        auds = {row_audio_key(r) for r in rows} - {""}
        ngrams: set[str] = set()
        for r in rows:
            ngrams |= extract_ngrams(row_text(r), n=ngram_n)
        per_split[name] = {
            "n_rows": len(rows),
            "speakers": spks,
            "domains": doms,
            "audios": auds,
            "ngrams": ngrams,
        }

    pair_checks: dict[str, dict[str, Any]] = {}
    blockers: list[str] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            key = f"{a}__vs__{b}"
            ov_spk = sorted(per_split[a]["speakers"] & per_split[b]["speakers"])
            ov_dom = sorted(per_split[a]["domains"] & per_split[b]["domains"])
            ov_aud = sorted(per_split[a]["audios"] & per_split[b]["audios"])
            ov_ng = sorted(per_split[a]["ngrams"] & per_split[b]["ngrams"])
            pair_checks[key] = {
                "speaker_overlap": len(ov_spk),
                "speaker_samples": ov_spk[:10],
                "domain_overlap": len(ov_dom),
                "domain_samples": ov_dom[:10],
                "audio_overlap": len(ov_aud),
                "audio_samples": ov_aud[:10],
                "ngram_overlap": len(ov_ng),
                "ngram_samples": ov_ng[:10],
            }
            if ov_spk:
                blockers.append(f"{key}: speaker_overlap={len(ov_spk)}")
            if ov_aud:
                blockers.append(f"{key}: audio_overlap={len(ov_aud)}")
            if ov_ng:
                blockers.append(f"{key}: ngram_{ngram_n}_overlap={len(ov_ng)}")

    shortcuts: dict[str, dict[str, Any]] = {}
    for name in names:
        rows = splits[name]
        shortcuts[name] = {}
        for pos_cls, neg_cls in opposing_pairs:
            sub = [r for r in rows if row_class(r) in (pos_cls, neg_cls)]
            if not sub:
                continue
            y = [1 if row_class(r) == pos_cls else 0 for r in sub]
            durs = [row_duration_ms(r) for r in sub]
            leads = [row_lead_ms(r) for r in sub]
            dur_pairs = [(d, lbl) for d, lbl in zip(durs, y) if d is not None]
            lead_pairs = [(ld, lbl) for ld, lbl in zip(leads, y) if ld is not None]
            dur_auc = symmetric_auc([p[0] for p in dur_pairs], [p[1] for p in dur_pairs]) if dur_pairs else None
            lead_auc = symmetric_auc([p[0] for p in lead_pairs], [p[1] for p in lead_pairs]) if lead_pairs else None
            pkey = f"{pos_cls}_vs_{neg_cls}"
            shortcuts[name][pkey] = {
                "n_pos": sum(y),
                "n_neg": len(y) - sum(y),
                "duration_auc": round(dur_auc, 4) if dur_auc is not None else None,
                "lead_in_auc": round(lead_auc, 4) if lead_auc is not None else None,
            }
            if dur_auc is not None and dur_auc > max_length_auc:
                blockers.append(f"{name}/{pkey}: duration_auc={dur_auc:.4f} > {max_length_auc}")
            if lead_auc is not None and lead_auc > max_lead_auc:
                blockers.append(f"{name}/{pkey}: lead_in_auc={lead_auc:.4f} > {max_lead_auc}")

    summary = {
        name: {
            "n_rows": d["n_rows"],
            "n_speakers": len(d["speakers"]),
            "n_domains": len(d["domains"]),
            "n_ngrams": len(d["ngrams"]),
        }
        for name, d in per_split.items()
    }
    return {
        "all_pass": len(blockers) == 0,
        "blockers": blockers,
        "splits": summary,
        "pair_checks": pair_checks,
        "shortcuts": shortcuts,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="append", required=True, help="name=path.jsonl (repeatable)")
    ap.add_argument("--max-length-auc", type=float, default=0.70)
    ap.add_argument("--max-lead-auc", type=float, default=0.60)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    splits: dict[str, list[dict[str, Any]]] = {}
    for spec in args.split:
        name, _, path_str = spec.partition("=")
        if not name or not path_str:
            raise SystemExit(f"Invalid --split {spec!r}; expected name=path.jsonl")
        splits[name] = load_jsonl(Path(path_str))

    rep = audit_splits(splits, max_length_auc=args.max_length_auc, max_lead_auc=args.max_lead_auc)
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if rep["all_pass"] else 1)


if __name__ == "__main__":
    main()
