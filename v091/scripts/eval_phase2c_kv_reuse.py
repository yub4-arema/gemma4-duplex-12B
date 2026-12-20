"""Verify in-session KV-reuse 1-token judge (appended after real conversation history and rolled back)
plus sample continuation/initiative response quality on Gemma 4 12B IT."""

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
from tofu_duplex.protocol import HistoryTurn, PromptBuilder, TURN_END
DEFAULT_SYSTEM_TEXT = "あなたは「トウフ」というAIアシスタントです。相手と日本語の音声で会話しています。自然な話し言葉で簡潔に答えてください。"


CONT_JUDGE_TURN = (
    "[システム判定] 直前のあなたの発話のあとに短い沈黙があります。"
    "直前の発話が文の途中で切れている、または前置き・手順の途中でまだ本題を言い終えていないなら YES、"
    "内容が一区切りついて完結しているなら NO の1語だけで答えてください。"
)

INIT_JUDGE_TURN = (
    "[システム判定] 直前の会話のあと数秒の沈黙が流れました。"
    "相手が相談・質問・雑談の続きで声をかけられるのを待っていそうなら YES、"
    "相手が自分で考え込んでいる・計算や作業に集中している・静かに待つべき場面なら NO の1語だけで答えてください。"
)

CONT_GEN_TURN = (
    "[システム指示] 直前のあなたの発話が途中で止まったあと、相手は静かに続きを待っています。"
    "直前の言葉の続きを、重複せず自然な話し言葉で簡潔に続けてください。"
)

INIT_GEN_TURN = (
    "[システム指示] 直前の会話のあと数秒の沈黙が流れました。"
    "相手の負担にならないよう、自然な話し言葉で短く一言だけ声をかけるかヒントを出してください。"
)


def to_history_turns(raw_hist: list[dict[str, Any]]) -> list[HistoryTurn]:
    turns: list[HistoryTurn] = []
    i = 0
    while i < len(raw_hist):
        item = raw_hist[i]
        if item.get("role") == "user":
            ai_text = ""
            if i + 1 < len(raw_hist) and raw_hist[i + 1].get("role") != "user":
                ai_text = str(raw_hist[i + 1].get("text", ""))
                i += 2
            else:
                i += 1
            turns.append(HistoryTurn(user_text=str(item.get("text", "")), ai_text=ai_text))
        else:
            turns.append(HistoryTurn(user_text="（会話開始）", ai_text=str(item.get("text", ""))))
            i += 1
    return turns


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def eval_kv_reuse(
    eng: Gemma4AudioEngine,
    pb: PromptBuilder,
    rows: list[dict[str, Any]],
    judge_turn: str,
    pos_label: str,
    yes_id: int,
    no_id: int,
) -> dict[str, Any]:
    judge_ids = pb.build_text_turn_open_ids(judge_turn)
    records = []
    judge_ms = []
    for row in rows:
        hist = to_history_turns(row["history"])
        prefix_ids = pb.build_prefix_ids(DEFAULT_SYSTEM_TEXT, hist)
        eng.reset()
        eng.decode_tokens(prefix_ids, compute_last_logits=False)
        cp = eng.checkpoint()

        t0 = time.perf_counter()
        eng.decode_tokens(judge_ids, compute_last_logits=True)
        logits = eng.get_last_logits()
        diff = float(logits[yes_id]) - float(logits[no_id])
        prob_yes = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, diff))))
        eng.rollback(cp)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        judge_ms.append(dt_ms)
        records.append(
            {
                "id": row["id"],
                "y": 1 if row["expect"] == pos_label else 0,
                "cut": row.get("cut"),
                "last_role": row.get("last_role"),
                "prob_yes": round(prob_yes, 6),
                "logit_diff": round(diff, 4),
                "judge_ms": round(dt_ms, 2),
            }
        )

    def sweep(sub):
        out = {}
        for thr in (0.1, 0.2, 0.3, 0.5, 0.7):
            tp = sum(r["y"] == 1 and r["prob_yes"] >= thr for r in sub)
            fn = sum(r["y"] == 1 and r["prob_yes"] < thr for r in sub)
            fp = sum(r["y"] == 0 and r["prob_yes"] >= thr for r in sub)
            tn = sum(r["y"] == 0 and r["prob_yes"] < thr for r in sub)
            out[str(thr)] = {"acc": round((tp + tn) / len(sub), 4), "tp": tp, "fn": fn, "fp": fp, "tn": tn}
        return out

    return {
        "auc": round(roc_auc([r["y"] for r in records], [r["prob_yes"] for r in records]), 4),
        "median_judge_ms": round(float(np.median(judge_ms)), 2),
        "p95_judge_ms": round(float(np.percentile(judge_ms, 95)), 2),
        "sweep": sweep(records),
        "records": records,
    }


def sample_gen(eng: Gemma4AudioEngine, pb: PromptBuilder, row: dict[str, Any], gen_turn: str, max_toks: int = 80) -> str:
    hist = to_history_turns(row["history"])
    prefix_ids = pb.build_prefix_ids(DEFAULT_SYSTEM_TEXT, hist)
    eng.reset()
    eng.decode_tokens(prefix_ids, compute_last_logits=False)
    eng.decode_tokens(pb.build_text_turn_open_ids(gen_turn), compute_last_logits=True)
    pieces = []
    for _ in range(max_toks):
        tok = int(np.argmax(eng.get_last_logits()))
        if tok == TURN_END:
            break
        pieces.append(eng.token_to_piece(tok))
        eng.decode_tokens([tok], compute_last_logits=True)
    return "".join(pieces).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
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
    yes_id = eng.tokenize("YES", add_special=False, parse_special=False)[0]
    no_id = eng.tokenize("NO", add_special=False, parse_special=False)[0]

    cont_rows = [json.loads(l) for l in Path("v091/data/salvaged/continuation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    init_rows = [json.loads(l) for l in Path("v091/data/salvaged/initiative.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    cont = eval_kv_reuse(eng, pb, cont_rows, CONT_JUDGE_TURN, "continue", yes_id, no_id)
    init = eval_kv_reuse(eng, pb, init_rows, INIT_JUDGE_TURN, "speak", yes_id, no_id)

    im = [r for r in init["records"] if r["last_role"] == "model"]
    iu = [r for r in init["records"] if r["last_role"] == "user"]
    ce = [r for r in cont["records"] if r["cut"] == "end"]

    samples = {
        "continuation": [
            {"id": cont_rows[i]["id"], "prev": cont_rows[i]["history"][-1]["text"], "gen": sample_gen(eng, pb, cont_rows[i], CONT_GEN_TURN)}
            for i in (0, 1, 18)
        ],
        "initiative": [
            {"id": init_rows[i]["id"], "prev": init_rows[i]["history"][-1]["text"], "gen": sample_gen(eng, pb, init_rows[i], INIT_GEN_TURN)}
            for i in (15, 16, 18)
        ],
    }
    summary = {
        "continuation": {
            "auc": cont["auc"],
            "cut_end_auc": round(roc_auc([r["y"] for r in ce], [r["prob_yes"] for r in ce]), 4),
            "median_judge_ms": cont["median_judge_ms"],
            "p95_judge_ms": cont["p95_judge_ms"],
            "sweep": cont["sweep"],
        },
        "initiative": {
            "auc": init["auc"],
            "last_role_model_auc": round(roc_auc([r["y"] for r in im], [r["prob_yes"] for r in im]), 4),
            "last_role_user_auc": round(roc_auc([r["y"] for r in iu], [r["prob_yes"] for r in iu]), 4),
            "median_judge_ms": init["median_judge_ms"],
            "p95_judge_ms": init["p95_judge_ms"],
            "sweep_all": init["sweep"],
            "sweep_model": {
                str(thr): {
                    "tp": sum(r["y"] == 1 and r["prob_yes"] >= thr for r in im),
                    "fp": sum(r["y"] == 0 and r["prob_yes"] >= thr for r in im),
                }
                for thr in (0.1, 0.2, 0.3, 0.5, 0.7)
            },
        },
        "samples": samples,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
