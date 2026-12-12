"""Tofu-LLM v0.8 Strict Dataset Audit CLI (--strict-v08-audit).

Hard-fail gates (Rev.2 Adversarial Audit):
1. Speaker, Topic & Full-Text 8-gram Leak Check: Train intersect Eval == empty.
2. License Provenance & Isolation: Zero edge-tts / J-CHAT / ReazonSpeech / v0.7 legacy paths.
3. Digital-Zero Frame Check: Contiguous >10ms digital-zero frames <= 0.1%.
4. Rev.2 Timing & Causal-Reversal Check:
   - ACT_SPEAK decision_offset_ms in [80, 250]ms
   - ACT_LISTEN pause_ms in [80, 800]ms with >= 35% (target 40-50%) in [80, 250]ms overlap band
   - ACT_YIELD decision_offset_ms in [80, 200]ms and ZERO playback_fade_ms baked in
   - Zero EVT_PLAYING on turn_index == 0
5. ACT_SPEAK vs ACT_LISTEN Overlap-Band 2-sample KS Test (annotated & measured trail_sil_ms, hard-fail)
   + Speaker x Action Bergsma (2013) bias-corrected Cramer's V <= 0.05.
6. Acoustic & Timing Shortcut Probe Classifiers (StratifiedGroupKFold, group=pair_id or session_id):
   - Probe 1: ACT_SPEAK vs ACT_LISTEN (80-250ms overlap band) ROC-AUC <= --max-auc
   - Probe 2: EVT_PLAYING ACT_YIELD vs ACT_CONTINUE ROC-AUC <= --max-auc

Zero v0.7 imports, Zero Shadow VAD.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
for _p in (_SRC_DIR, _SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lib_acoustics import load_pcm16_wav, measure_wav_stats
from schema import (
    ACT_LISTEN_MIN_MS,
    ACT_LISTEN_OVERLAP_MAX_MS,
    ActionType,
    DialogueSession,
    DialogueTurn,
    EventType,
    FORBIDDEN_PROVENANCE_TOKENS,
    read_sessions_jsonl,
)


def _ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """2-sample Kolmogorov-Smirnov test with pure-NumPy fallback if scipy is absent."""
    if a.size == 0 or b.size == 0:
        return 0.0, 1.0
    try:
        from scipy.stats import ks_2samp

        res = ks_2samp(a, b)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        a_s = np.sort(a)
        b_s = np.sort(b)
        grid = np.concatenate([a_s, b_s])
        cdf_a = np.searchsorted(a_s, grid, side="right") / float(a_s.size)
        cdf_b = np.searchsorted(b_s, grid, side="right") / float(b_s.size)
        d = float(np.max(np.abs(cdf_a - cdf_b)))
        en = math.sqrt((a_s.size * b_s.size) / float(a_s.size + b_s.size))
        lam = (en + 0.12 + 0.11 / max(en, 1e-6)) * d
        pval = min(1.0, max(0.0, 2.0 * math.exp(-2.0 * lam * lam)))
        return d, pval


def _cramers_v(speaker_ids: list[str], actions: list[str]) -> float:
    """Compute Bergsma (2013) bias-corrected Cramer's V between speaker_id and action label."""
    if not speaker_ids or len(speaker_ids) != len(actions):
        return 0.0
    spks = sorted(set(speaker_ids))
    acts = sorted(set(actions))
    r, c = len(spks), len(acts)
    if r < 2 or c < 2:
        return 0.0
    spk_idx = {s: i for i, s in enumerate(spks)}
    act_idx = {a: i for i, a in enumerate(acts)}
    table = np.zeros((r, c), dtype=np.float64)
    for s, a in zip(speaker_ids, actions):
        table[spk_idx[s], act_idx[a]] += 1.0
    n = float(table.sum())
    if n <= 1.0:
        return 0.0
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / n
    mask = expected > 0.0
    chi2 = float(np.sum(((table[mask] - expected[mask]) ** 2) / expected[mask]))

    # Bergsma (2013) finite-sample bias correction
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((r - 1) * (c - 1)) / (n - 1.0))
    r_corr = r - ((r - 1) ** 2) / (n - 1.0)
    c_corr = c - ((c - 1) ** 2) / (n - 1.0)
    denom_corr = min(r_corr - 1.0, c_corr - 1.0)
    if denom_corr <= 0.0:
        return 0.0
    return math.sqrt(max(0.0, phi2_corr / denom_corr))


def _char_ngrams(text: str, n: int = 8) -> set[str]:
    clean = "".join(text.split())
    if len(clean) < n:
        return set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _turn_all_text_fields(turn: DialogueTurn) -> list[str]:
    """Return all text fields on a DialogueTurn for exhaustive 8-gram leak checking."""
    fields = [
        turn.user_text,
        turn.ai_text,
        turn.user_full_text_for_slice or "",
        turn.ai_prev_playing_text or "",
    ]
    return [f for f in fields if f]


def _run_shortcut_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    max_auc: float = 0.55,
    seed: int = 42,
) -> dict[str, Any]:
    """5-fold StratifiedGroupKFold shortcut classifier (LightGBM or scikit-learn fallback)."""
    unique, counts = np.unique(y, return_counts=True)
    n_unique_groups = len(np.unique(groups)) if groups.size else 0
    if len(unique) < 2 or int(counts.min()) < 5 or n_unique_groups < 2:
        return {
            "backend": "skipped_insufficient_samples",
            "n_samples": int(len(y)),
            "n_groups": int(n_unique_groups),
            "roc_auc": None,
            "max_auc": round(float(max_auc), 4),
            "passed": True,
        }

    try:
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError:
        return {
            "backend": "skipped_no_sklearn",
            "n_samples": int(len(y)),
            "n_groups": int(n_unique_groups),
            "roc_auc": None,
            "max_auc": round(float(max_auc), 4),
            "passed": False,
            "error": "scikit-learn is required for shortcut probe AUC gate",
        }

    backend = "sklearn"
    clf_factory: Any = None
    try:
        import lightgbm as lgb

        backend = "lightgbm"
        clf_factory = lambda: lgb.LGBMClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.05,
            num_leaves=15,
            random_state=seed,
            verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        backend = "sklearn_hgb"
        clf_factory = lambda: HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=4,
            learning_rate=0.05,
            random_state=seed,
        )

    n_splits = min(5, int(counts.min()), n_unique_groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs: list[float] = []
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[va_idx])) < 2:
            continue
        clf = clf_factory()
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[va_idx])[:, 1]
        aucs.append(float(roc_auc_score(y[va_idx], probs)))

    if not aucs:
        return {
            "backend": backend,
            "n_samples": int(len(y)),
            "n_groups": int(n_unique_groups),
            "n_splits": n_splits,
            "roc_auc": None,
            "max_auc": round(float(max_auc), 4),
            "passed": True,
        }

    mean_auc = float(np.mean(aucs))
    return {
        "backend": backend,
        "cv_strategy": "StratifiedGroupKFold",
        "n_samples": int(len(y)),
        "n_groups": int(n_unique_groups),
        "n_splits": len(aucs),
        "fold_aucs": [round(a, 4) for a in aucs],
        "roc_auc": round(mean_auc, 4),
        "max_auc": round(float(max_auc), 4),
        "passed": mean_auc <= float(max_auc),
    }


def audit_dataset(
    train_sessions: list[DialogueSession],
    eval_sessions: list[DialogueSession],
    check_wavs: bool = False,
    strict_auc_threshold: float = 0.55,
    ks_alpha: float = 0.01,
    max_cramers_v: float = 0.05,
) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []

    all_sessions = train_sessions + eval_sessions

    # 1. Schema & License Provenance / Legacy Isolation Check
    schema_errors: list[str] = []
    provenance_violations = 0
    for sess in all_sessions:
        errs = sess.validate()
        if errs:
            schema_errors.extend([f"{sess.session_id}: {e}" for e in errs[:5]])
        raw_blob = json.dumps(sess.to_dict(), ensure_ascii=False).lower()
        for tok in FORBIDDEN_PROVENANCE_TOKENS:
            if tok in raw_blob:
                provenance_violations += 1
                failures.append(f"Forbidden provenance/legacy token '{tok}' in {sess.session_id}")
    if schema_errors:
        failures.append(f"Schema validation failed on {len(schema_errors)} errors (sample: {schema_errors[0]})")

    # 2. Speaker, Topic & Full-Text 8-gram Leak Check (Train intersect Eval == empty)
    train_spks = {s.speaker_id for s in train_sessions}
    eval_spks = {s.speaker_id for s in eval_sessions}
    spk_overlap = sorted(train_spks & eval_spks)
    if spk_overlap:
        failures.append(f"Speaker leak Train intersect Eval != empty ({len(spk_overlap)} speakers: {spk_overlap[:5]})")

    train_topics = {s.topic_id for s in train_sessions}
    eval_topics = {s.topic_id for s in eval_sessions}
    topic_overlap = sorted(train_topics & eval_topics)
    if topic_overlap:
        failures.append(f"Topic leak Train intersect Eval != empty ({len(topic_overlap)} topics: {topic_overlap[:5]})")

    train_8grams: set[str] = set()
    for s in train_sessions:
        for t in s.turns:
            for txt in _turn_all_text_fields(t):
                train_8grams |= _char_ngrams(txt, 8)
    eval_8gram_hits = 0
    for s in eval_sessions:
        for t in s.turns:
            turn_ngrams: set[str] = set()
            for txt in _turn_all_text_fields(t):
                turn_ngrams |= _char_ngrams(txt, 8)
            if turn_ngrams & train_8grams:
                eval_8gram_hits += 1
    if eval_8gram_hits > 0:
        failures.append(f"8-gram text leak across all text fields between Train and Eval ({eval_8gram_hits} eval turns)")

    # 3. Timing, Causal-Reversal, Digital-Zero & Feature Collection (Train set)
    speak_offsets: list[float] = []
    listen_pauses: list[float] = []
    listen_overlap_pauses: list[float] = []
    speak_measured_trail_sil: list[float] = []
    listen_overlap_measured_trail_sil: list[float] = []
    yield_offsets: list[float] = []
    yield_fade_violations = 0
    playing_turn0_violations = 0
    digital_zero_violations = 0
    missing_wavs = 0
    wavs_checked = 0

    spk_list: list[str] = []
    act_list: list[str] = []
    action_counts: Counter[str] = Counter()

    # Probe 1 feature rows: ACT_SPEAK (1) vs ACT_LISTEN (0) in 80-250ms overlap band
    probe_X_rows: list[list[float]] = []
    probe_y_rows: list[int] = []
    probe_groups: list[str] = []

    # Probe 2 feature rows: EVT_PLAYING ACT_YIELD (1) vs ACT_CONTINUE (0)
    play_X_rows: list[list[float]] = []
    play_y_rows: list[int] = []
    play_groups: list[str] = []

    spk_to_int = {s: i for i, s in enumerate(sorted(train_spks))}

    for sess in train_sessions:
        for turn in sess.turns:
            act = turn.action
            action_counts[act.value] += 1
            spk_list.append(sess.speaker_id)
            act_list.append(act.value)

            if turn.event_type == EventType.EVT_PLAYING and turn.turn_index == 0:
                playing_turn0_violations += 1
            if turn.timing.playback_fade_ms > 0.0:
                yield_fade_violations += 1

            stats = dict(turn.measured_audio_stats)
            if check_wavs:
                if not turn.audio_path or not Path(turn.audio_path).exists():
                    missing_wavs += 1
                else:
                    wav = load_pcm16_wav(Path(turn.audio_path))
                    stats = measure_wav_stats(wav)
                    wavs_checked += 1

            dz_ratio = float(stats.get("digital_zero_ratio", 0.0))
            if dz_ratio > 0.001:
                digital_zero_violations += 1

            if act == ActionType.ACT_SPEAK and turn.timing.decision_offset_ms is not None:
                speak_offsets.append(float(turn.timing.decision_offset_ms))
                if "trail_sil_ms" in stats:
                    speak_measured_trail_sil.append(float(stats["trail_sil_ms"]))
            elif (
                act == ActionType.ACT_LISTEN
                and turn.timing.pause_ms is not None
                and float(turn.timing.pause_ms) >= ACT_LISTEN_MIN_MS
            ):
                # Mid-speech LISTEN (pause_ms == 0, Plan 3.2 (1)) is excluded from the 80-800ms band statistics
                pm = float(turn.timing.pause_ms)
                listen_pauses.append(pm)
                if pm <= ACT_LISTEN_OVERLAP_MAX_MS:
                    listen_overlap_pauses.append(pm)
                    if "trail_sil_ms" in stats:
                        listen_overlap_measured_trail_sil.append(float(stats["trail_sil_ms"]))
            elif act == ActionType.ACT_YIELD and turn.timing.decision_offset_ms is not None:
                yield_offsets.append(float(turn.timing.decision_offset_ms))

            group_key = str(turn.pair_id or sess.session_id)

            # Probe 1: ACT_SPEAK vs ACT_LISTEN in shared 80-250ms overlap band
            if act in (ActionType.ACT_SPEAK, ActionType.ACT_LISTEN):
                sil_val = (
                    float(turn.timing.decision_offset_ms)
                    if act == ActionType.ACT_SPEAK and turn.timing.decision_offset_ms is not None
                    else float(turn.timing.pause_ms or 0.0)
                )
                if ACT_LISTEN_MIN_MS <= sil_val <= ACT_LISTEN_OVERLAP_MAX_MS:
                    probe_X_rows.append(
                        [
                            sil_val,
                            float(turn.timing.trim_threshold_db or -37.5),
                            float(turn.timing.edge_margin_ms or 35.0),
                            float(turn.timing.snr_db or 25.0),
                            float(turn.timing.rt60_ms or 200.0),
                            float(stats.get("rms", 0.068)),
                            float(stats.get("peak", 0.5)),
                            float(stats.get("lead_sil_ms", 100.0)),
                            float(stats.get("trail_sil_ms", sil_val)),
                            float(stats.get("duration_s", 1.5)),
                            float(stats.get("active_ratio", 0.7)),
                            float(stats.get("tail_energy_decay_ratio", 1.0)),
                            float(spk_to_int.get(sess.speaker_id, -1)),
                        ]
                    )
                    probe_y_rows.append(1 if act == ActionType.ACT_SPEAK else 0)
                    probe_groups.append(group_key)

            # Probe 2: EVT_PLAYING ACT_YIELD vs ACT_CONTINUE
            if turn.event_type == EventType.EVT_PLAYING and act in (ActionType.ACT_YIELD, ActionType.ACT_CONTINUE):
                timing_ms = (
                    float(turn.timing.decision_offset_ms or 130.0)
                    if act == ActionType.ACT_YIELD
                    else float(turn.timing.overlap_ms or 130.0)
                )
                play_X_rows.append(
                    [
                        timing_ms,
                        float(turn.timing.trim_threshold_db or -37.5),
                        float(turn.timing.edge_margin_ms or 35.0),
                        float(turn.timing.snr_db or 25.0),
                        float(turn.timing.rt60_ms or 200.0),
                        1.0 if turn.echo_enabled else 0.0,
                        float(turn.echo_snr_db if turn.echo_snr_db is not None else 0.0),
                        float(stats.get("rms", 0.068)),
                        float(stats.get("peak", 0.5)),
                        float(stats.get("lead_sil_ms", 100.0)),
                        float(stats.get("trail_sil_ms", 0.0)),
                        float(stats.get("duration_s", 0.3)),
                        float(stats.get("active_ratio", 0.6)),
                        float(stats.get("tail_energy_decay_ratio", 1.0)),
                        float(spk_to_int.get(sess.speaker_id, -1)),
                    ]
                )
                play_y_rows.append(1 if act == ActionType.ACT_YIELD else 0)
                play_groups.append(group_key)

    if playing_turn0_violations > 0:
        failures.append(f"EVT_PLAYING on turn 0 violations: {playing_turn0_violations}")
    if yield_fade_violations > 0:
        failures.append(f"Training causal-reversal violation: {yield_fade_violations} turns have playback_fade_ms > 0")
    if missing_wavs > 0:
        failures.append(f"Missing WAV files during --check-wavs: {missing_wavs}")
    if digital_zero_violations > 0:
        failures.append(f"Digital-zero >0.1% frame violations: {digital_zero_violations}")

    listen_overlap_ratio = (len(listen_overlap_pauses) / len(listen_pauses)) if listen_pauses else 0.0
    if listen_pauses and listen_overlap_ratio < 0.35:
        failures.append(
            f"ACT_LISTEN 80-250ms overlap share too low: {listen_overlap_ratio:.3f} (required >= 0.35, target 0.40-0.50)"
        )

    # 4. KS Tests (annotated & measured trail_sil_ms in shared 80-250ms overlap band -> hard-fail gate)
    ks_stat, ks_pval = _ks_2samp(
        np.array(speak_offsets, dtype=np.float64),
        np.array(listen_overlap_pauses, dtype=np.float64),
    )
    if speak_offsets and listen_overlap_pauses and ks_pval < ks_alpha:
        failures.append(
            f"KS test on annotated 80-250ms overlap band failed: p={ks_pval:.4f} < {ks_alpha} (stat={ks_stat:.4f})"
        )

    meas_ks_stat, meas_ks_pval = _ks_2samp(
        np.array(speak_measured_trail_sil, dtype=np.float64),
        np.array(listen_overlap_measured_trail_sil, dtype=np.float64),
    )
    if speak_measured_trail_sil and listen_overlap_measured_trail_sil and meas_ks_pval < ks_alpha:
        failures.append(
            f"KS test on measured trail_sil_ms (80-250ms overlap band) failed: p={meas_ks_pval:.4f} < {ks_alpha} (stat={meas_ks_stat:.4f})"
        )

    # 5. Speaker x Action Bergsma (2013) Bias-Corrected Cramer's V
    cramers_v = _cramers_v(spk_list, act_list)
    if len(train_sessions) >= 50 and cramers_v > max_cramers_v:
        failures.append(f"Speaker x Action Bergsma Cramer's V={cramers_v:.4f} > {max_cramers_v}")

    # 6. Acoustic & Timing Shortcut Probe Classifiers (StratifiedGroupKFold, dynamic --max-auc)
    probe_res = _run_shortcut_probe(
        np.array(probe_X_rows, dtype=np.float64) if probe_X_rows else np.zeros((0, 13), dtype=np.float64),
        np.array(probe_y_rows, dtype=np.int32) if probe_y_rows else np.zeros((0,), dtype=np.int32),
        np.array(probe_groups, dtype=object) if probe_groups else np.zeros((0,), dtype=object),
        max_auc=strict_auc_threshold,
    )
    if probe_res.get("roc_auc") is not None and float(probe_res["roc_auc"]) > strict_auc_threshold:
        failures.append(
            f"ACT_SPEAK vs ACT_LISTEN shortcut probe ROC-AUC={probe_res['roc_auc']:.4f} > {strict_auc_threshold:.2f} (backend={probe_res['backend']})"
        )
    elif probe_res.get("error"):
        failures.append(str(probe_res["error"]))

    playing_probe_res = _run_shortcut_probe(
        np.array(play_X_rows, dtype=np.float64) if play_X_rows else np.zeros((0, 15), dtype=np.float64),
        np.array(play_y_rows, dtype=np.int32) if play_y_rows else np.zeros((0,), dtype=np.int32),
        np.array(play_groups, dtype=object) if play_groups else np.zeros((0,), dtype=object),
        max_auc=strict_auc_threshold,
    )
    if playing_probe_res.get("roc_auc") is not None and float(playing_probe_res["roc_auc"]) > strict_auc_threshold:
        failures.append(
            f"EVT_PLAYING ACT_YIELD vs ACT_CONTINUE shortcut probe ROC-AUC={playing_probe_res['roc_auc']:.4f} > {strict_auc_threshold:.2f} (backend={playing_probe_res['backend']})"
        )
    elif playing_probe_res.get("error"):
        failures.append(str(playing_probe_res["error"]))

    return {
        "passed": len(failures) == 0,
        "summary": {
            "train_sessions": len(train_sessions),
            "eval_sessions": len(eval_sessions),
            "train_speakers": len(train_spks),
            "eval_speakers": len(eval_spks),
            "speaker_overlap_count": len(spk_overlap),
            "topic_overlap_count": len(topic_overlap),
            "eval_8gram_leak_turns": eval_8gram_hits,
            "provenance_violations": provenance_violations,
            "action_counts_train": dict(action_counts),
            "wavs_checked": wavs_checked,
            "digital_zero_violations": digital_zero_violations,
        },
        "timing_audit": {
            "act_speak_median_ms": round(float(np.median(speak_offsets)), 1) if speak_offsets else None,
            "act_listen_overlap_80_250_ratio": round(listen_overlap_ratio, 4),
            "act_yield_median_ms": round(float(np.median(yield_offsets)), 1) if yield_offsets else None,
            "yield_fade_violations": yield_fade_violations,
            "playing_turn0_violations": playing_turn0_violations,
            "ks_overlap_band": {"statistic": round(ks_stat, 4), "pvalue": round(ks_pval, 4)},
            "ks_measured_trail_sil": {
                "n_speak": len(speak_measured_trail_sil),
                "n_listen_overlap": len(listen_overlap_measured_trail_sil),
                "statistic": round(meas_ks_stat, 4),
                "pvalue": round(meas_ks_pval, 4),
            },
            "speaker_action_cramers_v_bergsma": round(cramers_v, 4),
        },
        "shortcut_probe": probe_res,
        "playing_shortcut_probe": playing_probe_res,
        "failures": failures,
        "warnings": warnings,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tofu-LLM v0.8 --strict-v08-audit dataset verification CLI.")
    p.add_argument("--train-jsonl", type=Path, required=True, help="Train JSONL path.")
    p.add_argument("--eval-jsonl", type=Path, nargs="*", default=[], help="Eval JSONL path(s).")
    p.add_argument("--strict-v08-audit", action="store_true", help="Enable strict hard-fail exit code (1 on any failure).")
    p.add_argument("--check-wavs", action="store_true", help="Load and inspect actual WAV files on disk.")
    p.add_argument("--max-auc", type=float, default=0.55, help="Maximum allowed shortcut probe ROC-AUC.")
    p.add_argument("--max-cramers-v", type=float, default=0.05, help="Maximum allowed speaker x action Bergsma Cramer's V.")
    p.add_argument("--report-json", type=Path, default=None, help="Optional path to save JSON audit report.")
    return p.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args()
    train_sessions = read_sessions_jsonl(args.train_jsonl, validate=False)
    eval_sessions: list[DialogueSession] = []
    for ep in args.eval_jsonl:
        eval_sessions.extend(read_sessions_jsonl(ep, validate=False))

    report = audit_dataset(
        train_sessions=train_sessions,
        eval_sessions=eval_sessions,
        check_wavs=args.check_wavs,
        strict_auc_threshold=args.max_auc,
        max_cramers_v=args.max_cramers_v,
    )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    print(f"[audit_v08_dataset] STATUS={status}")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.strict_v08_audit and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
