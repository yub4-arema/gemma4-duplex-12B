"""Tofu-LLM v0.8 Phase 0 Frozen L15 Prosody Linear Probe (UEC gpu01 Pre-Training Gate).

Runs in a few minutes on UEC gpu01 before launching full BF16 LoRA training.
Extracts hidden states from Gemma 4's frozen audio encoder + target decoder layer(s)
(default: L15; optionally compare multiple layers such as 8,12,15) on ACT_SPEAK vs
ACT_LISTEN turns within the matched silence/pause overlap band (80-280ms, prioritizing
Minimal Pairs).

Fits an L2-regularized Logistic Regression linear probe with speaker-grouped K-fold CV
and measures ROC-AUC to quantitatively decide whether L0..15 can remain frozen or if the
freeze boundary must be lowered (e.g., to L12 or L8 / embed_audio).

Strictly isolated from v0.7 codebases. Zero Shadow VAD.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Sequence
import wave

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from protocol import AUDIO_TOKEN, EVT_LISTENING_TOKEN
from schema import (
    ACT_LISTEN_OVERLAP_MAX_MS,
    ACT_SPEAK_MIN_MS,
    ActionType,
    DialogueSession,
    read_sessions_jsonl,
)

SR = 16000

# Quantitative Go/No-Go ROC-AUC thresholds for freeze boundary decision
AUC_KEEP_L15_THRESHOLD = 0.80
AUC_UNFREEZE_L12_THRESHOLD = 0.68


@dataclass(frozen=True)
class ProbeSample:
    session_id: str
    turn_index: int
    speaker_id: str
    label: int  # 1 = ACT_SPEAK, 0 = ACT_LISTEN
    silence_ms: float
    audio_path: Path
    is_minimal_pair: bool
    pair_id: str | None


def decide_freeze_boundary(roc_auc: float) -> dict[str, Any]:
    """Quantitatively map frozen L15 prosody probe ROC-AUC to a freeze boundary decision."""
    if roc_auc >= AUC_KEEP_L15_THRESHOLD:
        return {
            "decision": "KEEP_FREEZE_L0_15",
            "recommended_freeze_layer": 15,
            "recommended_exclude_modules": (
                r".*(?:embed_vision|vision_tower|embed_audio|audio_tower|language_model\.layers\.(?:[0-9]|1[0-5])\.).*"
            ),
            "rationale": (
                f"Frozen L15 prosody probe ROC-AUC={roc_auc:.4f} >= {AUC_KEEP_L15_THRESHOLD:.2f}: "
                "Japanese prosody cues are linearly separable at L15; keep L0..15 frozen."
            ),
        }
    if roc_auc >= AUC_UNFREEZE_L12_THRESHOLD:
        return {
            "decision": "UNFREEZE_TO_L12",
            "recommended_freeze_layer": 11,
            "recommended_exclude_modules": (
                r".*(?:embed_vision|vision_tower|embed_audio|audio_tower|language_model\.layers\.(?:[0-9]|1[0-1])\.).*"
            ),
            "rationale": (
                f"Frozen L15 prosody probe ROC-AUC={roc_auc:.4f} in [{AUC_UNFREEZE_L12_THRESHOLD:.2f}, "
                f"{AUC_KEEP_L15_THRESHOLD:.2f}): moderate prosodic separability; unfreeze L12..15 "
                "(freeze L0..11) in v08/configs/uec_gpu01_v08.yaml."
            ),
        }
    return {
        "decision": "UNFREEZE_TO_L8_OR_AUDIO_PROJ",
        "recommended_freeze_layer": 7,
        "recommended_exclude_modules": (
            r".*(?:embed_vision|vision_tower|audio_tower|language_model\.layers\.[0-7]\.).*"
        ),
        "rationale": (
            f"Frozen L15 prosody probe ROC-AUC={roc_auc:.4f} < {AUC_UNFREEZE_L12_THRESHOLD:.2f}: "
            "frozen acoustic/early layers lose critical Japanese prosody; unfreeze L8..15 and "
            "consider unfreezing embed_audio projector."
        ),
    }


def select_overlap_minimal_pairs(
    sessions: Sequence[DialogueSession],
    audio_root: Path,
    min_ms: float = ACT_SPEAK_MIN_MS,
    max_ms: float = ACT_LISTEN_OVERLAP_MAX_MS,
    minimal_pairs_only: bool = False,
    max_samples: int = 400,
) -> list[ProbeSample]:
    """Select ACT_SPEAK (1) vs ACT_LISTEN (0) samples inside the matched silence overlap band."""
    mp_samples: list[ProbeSample] = []
    other_samples: list[ProbeSample] = []

    for sess in sessions:
        for turn in sess.turns:
            if turn.action not in (ActionType.ACT_SPEAK, ActionType.ACT_LISTEN):
                continue
            if not turn.audio_path:
                continue

            sil_ms = (
                turn.timing.decision_offset_ms
                if turn.action == ActionType.ACT_SPEAK
                else turn.timing.pause_ms
            )
            if sil_ms is None or not (min_ms <= float(sil_ms) <= max_ms):
                continue

            wav_path = Path(turn.audio_path)
            if not wav_path.is_absolute():
                wav_path = audio_root / wav_path

            sample = ProbeSample(
                session_id=sess.session_id,
                turn_index=turn.turn_index,
                speaker_id=sess.speaker_id,
                label=1 if turn.action == ActionType.ACT_SPEAK else 0,
                silence_ms=float(sil_ms),
                audio_path=wav_path,
                is_minimal_pair=bool(turn.is_minimal_pair),
                pair_id=turn.pair_id,
            )
            if sample.is_minimal_pair:
                mp_samples.append(sample)
            elif not minimal_pairs_only:
                other_samples.append(sample)

    selected = mp_samples + other_samples
    if max_samples > 0 and len(selected) > max_samples:
        # Keep class balance when truncating
        pos = [s for s in selected if s.label == 1][: max_samples // 2]
        neg = [s for s in selected if s.label == 0][: max_samples - len(pos)]
        selected = pos + neg
    return selected


def _load_wav_float32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != SR:
            raise ValueError(f"Expected {SR}Hz WAV, got {wf.getframerate()}Hz: {path}")
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    return (pcm.astype(np.float32) / 32767.0).astype(np.float32)


def evaluate_prosody_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
    c_reg: float = 1.0,
) -> dict[str, Any]:
    """Fit L2 Logistic Regression linear probe with speaker-grouped or stratified CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2 or int(counts.min()) < 2:
        raise ValueError(
            f"Need at least 2 samples per class for linear probe (got class counts={dict(zip(unique.tolist(), counts.tolist()))})"
        )

    eff_splits = min(n_splits, int(counts.min()))
    use_group = False
    if groups is not None and len(groups) == len(y):
        n_groups = len(set(groups))
        if n_groups >= eff_splits and eff_splits >= 2:
            use_group = True

    if use_group:
        splitter = StratifiedGroupKFold(n_splits=eff_splits)
        split_iter = list(splitter.split(X, y, groups=np.asarray(groups)))
        cv_mode = "StratifiedGroupKFold(speaker_id)"
    else:
        splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
        split_iter = list(splitter.split(X, y))
        cv_mode = "StratifiedKFold"

    oof_probs = np.zeros(len(y), dtype=np.float64)
    oof_preds = np.zeros(len(y), dtype=np.int32)
    fold_aucs: list[float] = []

    for tr_idx, va_idx in split_iter:
        if len(np.unique(y[va_idx])) < 2 or len(np.unique(y[tr_idx])) < 2:
            continue
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_reg,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X[va_idx])[:, 1]
        preds = (probs >= 0.5).astype(np.int32)
        oof_probs[va_idx] = probs
        oof_preds[va_idx] = preds
        fold_aucs.append(float(roc_auc_score(y[va_idx], probs)))

    if not fold_aucs:
        raise ValueError("No valid CV folds contained both ACT_SPEAK and ACT_LISTEN classes.")

    mean_auc = float(np.mean(fold_aucs))
    overall_auc = float(roc_auc_score(y, oof_probs))
    overall_acc = float(accuracy_score(y, oof_preds))

    # Bootstrap 95% CI on out-of-fold probabilities
    rng = np.random.default_rng(seed)
    boot_aucs: list[float] = []
    n = len(y)
    for _ in range(500):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(y[idx], oof_probs[idx])))
    ci_low = float(np.percentile(boot_aucs, 2.5)) if boot_aucs else overall_auc
    ci_high = float(np.percentile(boot_aucs, 97.5)) if boot_aucs else overall_auc

    recommendation = decide_freeze_boundary(overall_auc)
    return {
        "cv_mode": cv_mode,
        "n_samples": int(len(y)),
        "n_speak": int(np.sum(y == 1)),
        "n_listen": int(np.sum(y == 0)),
        "n_valid_folds": len(fold_aucs),
        "fold_aucs": [round(a, 4) for a in fold_aucs],
        "mean_fold_auc": round(mean_auc, 4),
        "roc_auc": round(overall_auc, 4),
        "roc_auc_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "accuracy": round(overall_acc, 4),
        "recommendation": recommendation,
    }


def extract_gemma4_layer_features(
    samples: Sequence[ProbeSample],
    model_id: str,
    layer_indices: Sequence[int],
    pooling: str = "last_and_mean",
    device_map: str = "auto",
) -> dict[int, np.ndarray]:
    """Run frozen Gemma 4 forward passes and extract decoder hidden states at target layer(s)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Text-first <|audio|> probe prompt (Protocol v3)
    probe_prompt = f"{EVT_LISTENING_TOKEN}\n{AUDIO_TOKEN}"
    feats_by_layer: dict[int, list[np.ndarray]] = {idx: [] for idx in layer_indices}

    with torch.inference_mode():
        for sample in samples:
            wav = _load_wav_float32(sample.audio_path)
            inputs = processor(
                text=probe_prompt,
                audio=wav,
                sampling_rate=SR,
                return_tensors="pt",
            )
            target_device = next(model.parameters()).device
            inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states  # tuple: (embed, L0, L1, ..., L47)

            for layer_idx in layer_indices:
                # hidden_states[layer_idx + 1] corresponds to output of decoder layer `layer_idx`
                hs = hidden_states[layer_idx + 1][0].float()  # (seq_len, hidden_dim)
                if pooling == "last":
                    vec = hs[-1].cpu().numpy()
                elif pooling == "mean":
                    vec = hs.mean(dim=0).cpu().numpy()
                else:
                    # Concatenate final-frame state (boundary prosody) + sequence mean
                    vec = torch.cat([hs[-1], hs.mean(dim=0)], dim=-1).cpu().numpy()
                feats_by_layer[layer_idx].append(vec)

    return {idx: np.stack(vecs, axis=0) for idx, vecs in feats_by_layer.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 0 Frozen L15 Prosody Linear Probe for Tofu-LLM v0.8 on UEC gpu01."
    )
    p.add_argument("--input-jsonl", type=Path, default=None, help="Audited v0.8 JSONL with Minimal Pairs.")
    p.add_argument("--audio-root", type=Path, default=_V08_ROOT, help="Root directory for relative WAV paths.")
    p.add_argument("--model-id", type=str, default="google/gemma-4-12B-it", help="Frozen Gemma 4 model ID/path.")
    p.add_argument(
        "--layers",
        type=str,
        default="15",
        help="Comma-separated decoder layer indices to probe (e.g., '15' or '8,12,15').",
    )
    p.add_argument(
        "--pooling",
        choices=("last", "mean", "last_and_mean"),
        default="last_and_mean",
        help="Hidden-state pooling strategy over the audio+prompt sequence.",
    )
    p.add_argument("--minimal-pairs-only", action="store_true", help="Restrict strictly to is_minimal_pair==True.")
    p.add_argument("--max-samples", type=int, default=400, help="Maximum probe samples to extract.")
    p.add_argument("--cv-folds", type=int, default=5, help="Number of CV folds.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--report-json", type=Path, default=None, help="Optional JSON output path.")
    p.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Run CPU sanity check with synthetic features without loading Gemma 4 weights.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    layer_indices = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    if args.dry_run_synthetic:
        rng = np.random.default_rng(args.seed)
        n = 120
        y = np.array([1] * (n // 2) + [0] * (n // 2), dtype=np.int32)
        groups = [f"spk_{i % 12:02d}" for i in range(n)]
        X = rng.standard_normal((n, 64)).astype(np.float32)
        X[y == 1, 0] += 1.6
        res = evaluate_prosody_probe(X, y, groups=groups, n_splits=args.cv_folds, seed=args.seed)
        report = {"mode": "dry_run_synthetic", "layers": {str(layer_indices[0]): res}}
    else:
        if args.input_jsonl is None:
            print("[phase0_prosody_probe] ERROR: --input-jsonl is required unless --dry-run-synthetic is set.", file=sys.stderr)
            return 1
        sessions = read_sessions_jsonl(args.input_jsonl, validate=False)
        samples = select_overlap_minimal_pairs(
            sessions=sessions,
            audio_root=args.audio_root,
            minimal_pairs_only=args.minimal_pairs_only,
            max_samples=args.max_samples,
        )
        missing = [str(s.audio_path) for s in samples if not s.audio_path.exists()]
        if missing:
            print(f"[phase0_prosody_probe] ERROR: {len(missing)} WAV files missing (first: {missing[0]})", file=sys.stderr)
            return 1
        if len(samples) < 10:
            print(f"[phase0_prosody_probe] ERROR: Only {len(samples)} eligible overlap samples found.", file=sys.stderr)
            return 1

        feats_by_layer = extract_gemma4_layer_features(
            samples=samples,
            model_id=args.model_id,
            layer_indices=layer_indices,
            pooling=args.pooling,
        )
        y = np.array([s.label for s in samples], dtype=np.int32)
        groups = [s.speaker_id for s in samples]
        sil_vals = [s.silence_ms for s in samples]

        layer_results: dict[str, Any] = {}
        for l_idx in layer_indices:
            layer_results[f"L{l_idx}"] = evaluate_prosody_probe(
                feats_by_layer[l_idx],
                y,
                groups=groups,
                n_splits=args.cv_folds,
                seed=args.seed,
            )

        report = {
            "mode": "gemma4_frozen_probe",
            "model_id": args.model_id,
            "pooling": args.pooling,
            "n_samples": len(samples),
            "n_minimal_pairs": sum(1 for s in samples if s.is_minimal_pair),
            "silence_ms_range": [round(min(sil_vals), 1), round(max(sil_vals), 1)],
            "layers": layer_results,
        }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
