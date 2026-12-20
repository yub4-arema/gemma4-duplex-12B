"""Benchmark zero-shot 1-token Gemma 4 12B IT log-prob gating for Phase 2c (continuation & initiative)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.protocol import BOS_ID, PromptBuilder, TURN_END, TURN_START


CONTINUATION_SYSTEM = (
    "あなたは音声対話のターン管理判定器です。"
    "直前のAI発話が「話し途中で切られた・前置きや説明の途中で止まっており、続けて話すのが自然」なら YES、"
    "「内容が一区切りついて完結しており、このまま黙って相手を待つべき」なら NO の1語だけを出力してください。"
)

INITIATIVE_SYSTEM = (
    "あなたは音声対話のターン管理判定器です。"
    "直前の会話のあと数秒の沈黙が流れました。"
    "「相手が困っていたり、AIからの問いかけや話題提示に続く沈黙で、AIから軽く声をかけたりヒントを出すのが自然」なら YES、"
    "「相手が自分で考え込んでいる・作業や計算に集中している・一区切りついて黙って待つべき」なら NO の1語だけを出力してください。"
)


def format_history_block(history: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for turn in history:
        role = "ユーザー" if turn.get("role") == "user" else "AI"
        lines.append(f"{role}: {turn.get('text', '')}")
    return "\n".join(lines)


def build_continuation_prompt(row: dict[str, Any]) -> str:
    hist = format_history_block(row["history"])
    return (
        f"【直前の会話】\n{hist}\n\n"
        "AIの発話直後に短い沈黙があります。AIは続きを話し直すべきですか？\n"
        "YES または NO の1語だけで答えてください。"
    )


def build_initiative_prompt(row: dict[str, Any]) -> str:
    hist = format_history_block(row["history"])
    sil = row.get("silence_from_ms")
    note = f"（直後に約 {float(sil) / 1000:.1f} 秒経過後、数秒の沈黙）" if sil and float(sil) > 0 else "（直後に数秒の沈黙）"
    return (
        f"【直前の会話】\n{hist}\n{note}\n\n"
        "この沈黙でAIから自発的に声をかけるべきですか？それとも相手を邪魔せず黙って待つべきですか？\n"
        "声をかけるべきなら YES、黙って待つべきなら NO の1語だけで答えてください。"
    )


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def score_task(
    eng: Gemma4AudioEngine,
    pb: PromptBuilder,
    rows: list[dict[str, Any]],
    system_text: str,
    prompt_fn,
    pos_label: str,
    yes_id: int,
    no_id: int,
) -> dict[str, Any]:
    sys_ids = [
        BOS_ID,
        TURN_START,
        *pb.system_nl_ids,
        *pb.tokenize_plain(system_text),
        TURN_END,
        *pb.nl_ids,
    ]
    eng.reset()
    eng.decode_tokens(sys_ids, compute_last_logits=False)
    sys_pos = eng.checkpoint()

    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for row in rows:
        t0 = time.perf_counter()
        eng.rollback(sys_pos)
        user_text = prompt_fn(row)
        ids = pb.build_text_turn_open_ids(user_text)
        eng.decode_tokens(ids, compute_last_logits=True)
        logits = eng.get_last_logits()
        ly = float(logits[yes_id])
        ln = float(logits[no_id])
        diff = ly - ln
        prob_yes = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, diff))))
        top_id = int(np.argmax(logits))
        top_tok = eng.token_to_piece(top_id)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        y = 1 if row["expect"] == pos_label else 0
        records.append(
            {
                "id": row["id"],
                "y": y,
                "expect": row["expect"],
                "cut": row.get("cut"),
                "last_role": row.get("last_role"),
                "prob_yes": round(prob_yes, 6),
                "logit_diff": round(diff, 4),
                "top_tok": top_tok,
                "latency_ms": round(dt_ms, 2),
                "last_text": row["history"][-1]["text"][:80],
            }
        )

    labels = [r["y"] for r in records]
    scores = [r["prob_yes"] for r in records]
    auc = roc_auc(labels, scores)

    def summarize(sub: list[dict[str, Any]], thr: float = 0.5) -> dict[str, Any]:
        ys = [r["y"] for r in sub]
        ps = [r["prob_yes"] for r in sub]
        tp = sum(1 for y, p in zip(ys, ps) if y == 1 and p >= thr)
        fn = sum(1 for y, p in zip(ys, ps) if y == 1 and p < thr)
        fp = sum(1 for y, p in zip(ys, ps) if y == 0 and p >= thr)
        tn = sum(1 for y, p in zip(ys, ps) if y == 0 and p < thr)
        n = len(sub)
        acc = (tp + tn) / n if n else 0.0
        tpr = tp / (tp + fn) if (tp + fn) else None
        fpr = fp / (fp + tn) if (fp + tn) else None
        return {
            "n": n,
            "auc": round(roc_auc(ys, ps), 4) if (tp + fn) and (fp + tn) else None,
            "acc": round(acc, 4),
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "tpr": round(tpr, 4) if tpr is not None else None,
            "fpr": round(fpr, 4) if fpr is not None else None,
        }

    thresholds = {str(thr): summarize(records, thr) for thr in (0.3, 0.5, 0.7, 0.85, 0.9, 0.95)}
    return {
        "n": len(records),
        "auc": round(auc, 4),
        "median_latency_ms": round(float(np.median(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "at_0_5": summarize(records, 0.5),
        "thresholds": thresholds,
        "records": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--continuation", default="v091/data/salvaged/continuation.jsonl")
    ap.add_argument("--initiative", default="v091/data/salvaged/initiative.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    eng = Gemma4AudioEngine(
        EngineConfig(
            model_path=args.model,
            mmproj_path=args.mmproj,
            n_ctx=8192,
            n_gpu_layers=99,
            require_patched_tokens=False,
        )
    )
    pb = PromptBuilder(eng.tokenize)
    yes_ids = eng.tokenize("YES", add_special=False, parse_special=False)
    no_ids = eng.tokenize("NO", add_special=False, parse_special=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1, f"Unexpected YES/NO tokenization: {yes_ids} / {no_ids}"
    yes_id, no_id = yes_ids[0], no_ids[0]

    cont_rows = [json.loads(l) for l in Path(args.continuation).read_text(encoding="utf-8").splitlines() if l.strip()]
    init_rows = [json.loads(l) for l in Path(args.initiative).read_text(encoding="utf-8").splitlines() if l.strip()]

    cont_res = score_task(eng, pb, cont_rows, CONTINUATION_SYSTEM, build_continuation_prompt, "continue", yes_id, no_id)
    init_res = score_task(eng, pb, init_rows, INITIATIVE_SYSTEM, build_initiative_prompt, "speak", yes_id, no_id)

    cont_mid = [r for r in cont_res["records"] if r["cut"] == "mid"]
    cont_end_pos = [r for r in cont_res["records"] if r["cut"] == "end" and r["y"] == 1]
    cont_end_neg = [r for r in cont_res["records"] if r["cut"] == "end" and r["y"] == 0]
    init_model = [r for r in init_res["records"] if r["last_role"] == "model"]
    init_user = [r for r in init_res["records"] if r["last_role"] == "user"]

    summary = {
        "yes_id": yes_id,
        "no_id": no_id,
        "continuation": {
            "auc": cont_res["auc"],
            "median_latency_ms": cont_res["median_latency_ms"],
            "p95_latency_ms": cont_res["p95_latency_ms"],
            "at_0_5": cont_res["at_0_5"],
            "thresholds": cont_res["thresholds"],
            "cut_mid_recall_0_5": round(sum(r["prob_yes"] >= 0.5 for r in cont_mid) / len(cont_mid), 4),
            "cut_end_pos_recall_0_5": round(sum(r["prob_yes"] >= 0.5 for r in cont_end_pos) / len(cont_end_pos), 4),
            "cut_end_neg_fpr_0_5": round(sum(r["prob_yes"] >= 0.5 for r in cont_end_neg) / len(cont_end_neg), 4),
            "cut_end_only_auc": round(
                roc_auc(
                    [r["y"] for r in cont_end_pos + cont_end_neg],
                    [r["prob_yes"] for r in cont_end_pos + cont_end_neg],
                ),
                4,
            ),
        },
        "initiative": {
            "auc": init_res["auc"],
            "median_latency_ms": init_res["median_latency_ms"],
            "p95_latency_ms": init_res["p95_latency_ms"],
            "at_0_5": init_res["at_0_5"],
            "thresholds": init_res["thresholds"],
            "last_role_model_auc": round(
                roc_auc([r["y"] for r in init_model], [r["prob_yes"] for r in init_model]), 4
            ),
            "last_role_user_auc": round(
                roc_auc([r["y"] for r in init_user], [r["prob_yes"] for r in init_user]), 4
            ),
        },
        "continuation_records": cont_res["records"],
        "initiative_records": init_res["records"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_records")}, ensure_ascii=False, indent=2))
    eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
