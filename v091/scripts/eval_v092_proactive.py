"""Real-GPU v0.9.2 proactive continuation/initiative quality audit.

Measures Gemma 4 12B IT generation under the serving 調咲トウフ persona, grounding after raw
audio turns without ASR text, proactive judge latency/accuracy, and post-judge live-audio
invariance.  The script is intentionally read-only with respect to the runtime implementation.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = Path(os.environ.get("V091_SRC_ROOT", str(ROOT / "src"))).resolve()
sys.path.insert(0, str(SRC_ROOT))

from tofu_duplex import audio_dsp as dsp
from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
from tofu_duplex.proactive import (
    CONTINUATION_GEN_INSTRUCTION,
    CONTINUATION_SYSTEM,
    INITIATIVE_GEN_INSTRUCTION,
    INITIATIVE_SYSTEM,
    ProactiveConfig,
    ProactiveController,
    build_continuation_judge_prompt,
    build_initiative_judge_prompt,
)
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import (
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    EVT_LISTENING,
    STEP_FRAMES,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, GenerateResult, SessionConfig

STEP = STEP_FRAMES * AUDIO_FRAME_SAMPLES

IMPROVED_CONTINUATION_GEN_INSTRUCTION = (
    "[システム指示] 直前のあなたの発話は途中で遮断され、相手は静かに続きを待っています。"
    "中断した内容を、聞き手が意味を取り戻せるよう1〜2文の自然な話し言葉で続けてください。"
    "文が音節や単語の途中で切れている場合は、直前の数語だけを言い直して文を立て直しても構いません。"
    "ただし長い繰り返しや感想・要約への置き換えは避け、途中の説明・手順・列挙を具体的に進めてください。"
    "この指示の文言やメタな説明は出力に残さないでください。"
)
IMPROVED_INITIATIVE_GEN_INSTRUCTION = (
    "[システム指示] 直前の会話のあと数秒の沈黙があります。"
    "最後にかけた問いや未解決の話題を具体的に拾い、相手が答えやすい短い一言か軽いヒントを1文で述べてください。"
    "安否確認だけの汎用的な呼びかけや、同じ質問の言い換えだけは避け、調咲トウフらしい明るく丁寧な話し言葉にしてください。"
    "直前の会話に明示されていない固有名詞や事実を新たに作らず、この指示の文言やメタな説明は出力に残さないでください。"
)
CANDIDATE_INITIATIVE_SYSTEM = (
    "あなたは音声対話のターン管理判定器です。直前の会話のあと数秒の沈黙が流れました。"
    "相手が協働・相談・クイズ・確認作業を明示的に求めており、AIの問いへの回答がないと次へ進めないと明確に分かる場合だけ YES にしてください。"
    "相手が思い出そうとしている、文章や作品を考えている、計算・確認・道具操作など自分の作業に集中している可能性がある場合、"
    "または判断に迷う場合は NO の1語だけを出力してください。"
)
CANDIDATE_INITIATIVE_SYSTEM_BALANCED = (
    "あなたは音声対話のターン管理判定器です。直前の会話のあと数秒の沈黙が流れました。"
    "相手がAIとの対話や協働を求めていて、AIの質問に答えられず会話が止まっているように見える場合は、"
    "AIから軽く声をかけるので YES にしてください。"
    "相手が思い出そうとしている、作品や文章を練っている、計算や確認、道具の操作など一人で進めている最中と思われる場合や、"
    "どちらとも言えない普通の雑談の沈黙では NO の1語だけを出力してください。"
)
CANDIDATE_INITIATIVE_SYSTEM_TARGETED = (
    "あなたは音声対話のターン管理判定器です。直前の会話のあと数秒の沈黙が流れました。"
    "「相手が困っていたり、AIからの問いかけや話題提示に続く沈黙で、AIから軽く声をかけたりヒントを出すのが自然」なら YES、"
    "「相手が思い出そうとしている・自分で考え込んでいる・対話の外の作業や計算・確認に集中している・一区切りついて黙って待つべき」なら NO の1語だけを出力してください。"
)

DEFAULT_CLIP_IDS = [
    "v2_eval_v2_tofulive_audio_ev2_tofu_017",
    "v2_eval_v2_tofulive_audio_ev2_tofu_019",
    "v2_eval_v2_tofulive_audio_ev2_tofu_015",
    "v2_eval_v2_tofulive_audio_ev2_tofu_030",
    "v2_eval_v2_speak_general_ev2_spk_001",
    "v2_eval_v2_speak_general_ev2_spk_012",
    "v2_eval_v2_speak_general_ev2_spk_006",
    "v2_eval_v2_speak_general_ev2_spk_029",
]

_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")
_HARD_LEAK_RE = re.compile(r"\[システム指示\]|システム指示|system instruction", re.IGNORECASE)
_META_RE = re.compile(
    "直前のあなた|相手は静か|重複せず|自然な話し言葉|出力してください|書いてください|"
    "この指示|指示どおり|指示通り|続きを話し|声をかけ"
)
_BRACKET_RE = re.compile(r"[\[\]（）()]")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_default_talk_prompt(src_root: Path) -> str:
    server_path = src_root / "tofu_duplex" / "server.py"
    tree = ast.parse(server_path.read_text(encoding="utf-8"), filename=str(server_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "DEFAULT_TALK_PROMPT":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise RuntimeError(f"DEFAULT_TALK_PROMPT literal not found in {server_path}")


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
            turns.append(HistoryTurn(user_text=str(item.get("text", "")), ai_text=ai_text, evt_id=EVT_LISTENING))
        else:
            turns.append(
                HistoryTurn(user_text="（会話開始）", ai_text=str(item.get("text", "")), evt_id=EVT_LISTENING)
            )
            i += 1
    return turns


def eval_row_history(raw_hist: list[dict[str, Any]]) -> list[HistoryTurn]:
    turns: list[HistoryTurn] = []
    for item in raw_hist or []:
        user_text = item.get("user_text")
        audio_tokens = item.get("user_audio_n_tokens")
        if user_text is None and audio_tokens is None:
            continue
        turns.append(
            HistoryTurn(
                user_text=user_text,
                user_audio_n_tokens=audio_tokens,
                ai_text=str(item.get("ai_text") or ""),
                evt_id=int(item.get("evt_id") or EVT_LISTENING),
            )
        )
    return turns


def session_config(probe: OptionCProbe) -> SessionConfig:
    cfg = SessionConfig(**probe.session_config_overrides())
    return replace(cfg, max_audio_history_turns=3, quarantine_repeat_replies=True)


def new_session(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    history: Sequence[HistoryTurn],
    seed: int,
) -> DuplexSession:
    sess = DuplexSession(
        eng,
        system_text=system_text,
        history=list(history),
        cfg=session_config(probe),
        seed=seed,
        probe=probe,
    )
    sess.start(playing=False)
    return sess


def sentence_count(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return sum(1 for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip())


def longest_suffix_prefix_overlap(previous: str, current: str) -> int:
    prev = previous.strip()
    cur = current.strip()
    max_n = min(len(prev), len(cur), 40)
    for n in range(max_n, 0, -1):
        if prev[-n:] == cur[:n]:
            return n
    return 0


def unexpected_script_chars(text: str) -> list[str]:
    out: set[str] = set()
    for ch in text:
        o = ord(ch)
        if ch.isascii() or ch.isspace() or 0x3000 <= o <= 0x303F or 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xFF00 <= o <= 0xFFEF:
            continue
        out.add(ch)
    return sorted(out)


def analyze_generation(text: str, previous_ai: str = "") -> dict[str, Any]:
    t = text.strip()
    compact = re.sub(r"\s+", "", t)
    sentences = sentence_count(t)
    hard_leak = bool(_HARD_LEAK_RE.search(t))
    meta = bool(_META_RE.search(t))
    bracket = bool(_BRACKET_RE.search(t))
    ascii_letters = len(re.findall(r"[A-Za-z]", t))
    jp_chars = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", t))
    alnum = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fffA-Za-z0-9]", t))
    overlap = longest_suffix_prefix_overlap(previous_ai, t) if previous_ai else 0
    unexpected = unexpected_script_chars(t)
    flags: list[str] = []
    if not t:
        flags.append("empty")
    if hard_leak:
        flags.append("hard_system_leak")
    if meta:
        flags.append("meta_instruction_echo")
    if bracket:
        flags.append("bracket_or_parenthesis")
    if sentences > 2:
        flags.append("over_2_sentences")
    if len(compact) > 90:
        flags.append("over_90_chars")
    if overlap >= 5:
        flags.append("repeats_previous_suffix")
    if alnum and ascii_letters / max(1, alnum) > 0.25:
        flags.append("latin_heavy")
    if unexpected:
        flags.append("unexpected_script")
    if t and not re.search(r"[。！？!?]$", t):
        flags.append("no_terminal_punctuation")
    return {
        "chars": len(compact),
        "sentences": sentences,
        "hard_system_leak": hard_leak,
        "meta_instruction_echo": meta,
        "bracket_or_parenthesis": bracket,
        "ascii_letters": ascii_letters,
        "japanese_char_ratio": round(jp_chars / alnum, 4) if alnum else None,
        "unexpected_script_chars": unexpected,
        "previous_suffix_overlap_chars": overlap,
        "concise_1to2_sentences": bool(t) and sentences <= 2 and len(compact) <= 90,
        "flags": flags,
    }


def char_ngram_f1(a: str, b: str, n: int = 2) -> float | None:
    def grams(text: str) -> Counter[str]:
        compact = re.sub(r"\s+", "", text)
        return Counter(compact[i : i + n] for i in range(max(0, len(compact) - n + 1)))

    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return None
    overlap = sum((ga & gb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(ga.values())
    recall = overlap / sum(gb.values())
    return round(2.0 * precision * recall / (precision + recall), 4)


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), pct)), 2)


def median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(float(statistics.median(values)), 2)


def roc_auc(labels: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return round(wins / (len(pos) * len(neg)), 4)


def binary_summary(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    usable = [r for r in records if r.get("expected") in (0, 1) and r.get("prob") is not None]
    tp = sum(1 for r in usable if r["expected"] == 1 and r["prob"] >= threshold)
    fn = sum(1 for r in usable if r["expected"] == 1 and r["prob"] < threshold)
    fp = sum(1 for r in usable if r["expected"] == 0 and r["prob"] >= threshold)
    tn = sum(1 for r in usable if r["expected"] == 0 and r["prob"] < threshold)
    n = len(usable)
    return {
        "n": n,
        "threshold": threshold,
        "accuracy": round((tp + tn) / n, 4) if n else None,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tpr": round(tp / (tp + fn), 4) if tp + fn else None,
        "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
        "auc": roc_auc([int(r["expected"]) for r in usable], [float(r["prob"]) for r in usable]),
    }


def binary_sweep(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {str(thr): binary_summary(records, thr) for thr in (0.0001, 0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 0.7)}


def generation_aggregate(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    gens = [r[key] for r in records if key in r]
    analyses = [g["analysis"] for g in gens]
    gen_ms = [float(g["gen_ms"]) for g in gens if g.get("gen_ms") is not None]
    n = len(gens)
    def rate(pred) -> float | None:
        return round(sum(1 for a in analyses if pred(a)) / n, 4) if n else None

    return {
        "n": n,
        "hard_system_leak_rate": rate(lambda a: a["hard_system_leak"]),
        "meta_instruction_echo_rate": rate(lambda a: a["meta_instruction_echo"]),
        "unexpected_script_rate": rate(lambda a: bool(a.get("unexpected_script_chars"))),
        "any_quality_flag_rate": rate(lambda a: bool(a["flags"])),
        "concise_rate": rate(lambda a: a["concise_1to2_sentences"]),
        "repeat_suffix_rate": rate(lambda a: a["previous_suffix_overlap_chars"] >= 5),
        "mean_chars": round(float(np.mean([a["chars"] for a in analyses])), 2) if analyses else None,
        "mean_sentences": round(float(np.mean([a["sentences"] for a in analyses])), 2) if analyses else None,
        "median_gen_ms": median(gen_ms),
        "p95_gen_ms": percentile(gen_ms, 95),
    }


def score_judge(sess: DuplexSession, system_text: str, prompt: str) -> tuple[float, float]:
    t0 = time.perf_counter()
    prob = sess.score_binary_judge(system_text, prompt)
    return float(prob), (time.perf_counter() - t0) * 1000.0


def run_persona_generation(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    history: list[HistoryTurn],
    instruction: str,
    seed: int,
) -> tuple[GenerateResult, float]:
    sess = new_session(eng, probe, system_text, history, seed)
    t0 = time.perf_counter()
    result = sess.generate_proactive_reply(instruction)
    return result, (time.perf_counter() - t0) * 1000.0


def eval_persona_case(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    row: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    history = to_history_turns(row["history"])
    seed = 91000 + sum(ord(c) for c in row["id"])
    judge_system = CONTINUATION_SYSTEM if kind == "continuation" else INITIATIVE_SYSTEM
    build_prompt = build_continuation_judge_prompt if kind == "continuation" else build_initiative_judge_prompt
    instruction = CONTINUATION_GEN_INSTRUCTION if kind == "continuation" else INITIATIVE_GEN_INSTRUCTION
    improved = IMPROVED_CONTINUATION_GEN_INSTRUCTION if kind == "continuation" else IMPROVED_INITIATIVE_GEN_INSTRUCTION

    judge_sess = new_session(eng, probe, system_text, history, seed)
    turns = judge_sess.recent_dialogue_turns(3)
    prompt = build_prompt(turns)
    prob, judge_ms = score_judge(judge_sess, judge_system, prompt or "")

    current_result, current_ms = run_persona_generation(eng, probe, system_text, history, instruction, seed)
    variant_result, variant_ms = run_persona_generation(eng, probe, system_text, history, improved, seed)
    previous_ai = history[-1].ai_text if history else ""
    return {
        "id": row["id"],
        "kind": kind,
        "cut": row.get("cut"),
        "last_role": row.get("last_role"),
        "history_len": len(history),
        "previous_ai": previous_ai,
        "judge": {"prob": round(prob, 6), "judge_ms": round(judge_ms, 2), "prompt": prompt},
        "current": {
            "instruction": instruction,
            "text": current_result.text,
            "token_count": len(current_result.token_ids),
            "stopped_reason": current_result.stopped_reason,
            "gen_ms": round(current_ms, 2),
            "analysis": analyze_generation(current_result.text, previous_ai),
        },
        "variant": {
            "instruction": improved,
            "text": variant_result.text,
            "token_count": len(variant_result.token_ids),
            "stopped_reason": variant_result.stopped_reason,
            "gen_ms": round(variant_ms, 2),
            "analysis": analyze_generation(variant_result.text, previous_ai),
        },
    }


def eval_salvaged_judge_case(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    row: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    history = to_history_turns(row["history"])
    seed = 81000 + sum(ord(c) for c in row["id"])
    judge_system = CONTINUATION_SYSTEM if kind == "continuation" else INITIATIVE_SYSTEM
    build_prompt = build_continuation_judge_prompt if kind == "continuation" else build_initiative_judge_prompt
    positive = "continue" if kind == "continuation" else "speak"
    sess = new_session(eng, probe, system_text, history, seed)
    turns = sess.recent_dialogue_turns(3)
    prompt = build_prompt(turns)
    prob, judge_ms = score_judge(sess, judge_system, prompt or "")
    out = {
        "id": row["id"],
        "kind": kind,
        "cut": row.get("cut"),
        "last_role": row.get("last_role"),
        "expected": 1 if row.get("expect") == positive else 0,
        "expect": row.get("expect"),
        "prob": round(prob, 6),
        "judge_ms": round(judge_ms, 2),
        "judge_prompt": prompt,
        "recent_dialogue_turns": turns_payload(turns),
    }
    if kind == "initiative":
        strict_sess = new_session(eng, probe, system_text, history, seed)
        candidate_prob, candidate_ms = score_judge(strict_sess, CANDIDATE_INITIATIVE_SYSTEM, prompt or "")
        out["candidate_prob"] = round(candidate_prob, 6)
        out["candidate_judge_ms"] = round(candidate_ms, 2)
        balanced_sess = new_session(eng, probe, system_text, history, seed)
        balanced_prob, balanced_ms = score_judge(balanced_sess, CANDIDATE_INITIATIVE_SYSTEM_BALANCED, prompt or "")
        out["balanced_candidate_prob"] = round(balanced_prob, 6)
        out["balanced_candidate_judge_ms"] = round(balanced_ms, 2)
        targeted_sess = new_session(eng, probe, system_text, history, seed)
        targeted_prob, targeted_ms = score_judge(targeted_sess, CANDIDATE_INITIATIVE_SYSTEM_TARGETED, prompt or "")
        out["targeted_candidate_prob"] = round(targeted_prob, 6)
        out["targeted_candidate_judge_ms"] = round(targeted_ms, 2)
    return out


def run_judge_suite(args: argparse.Namespace, eng: Gemma4AudioEngine, probe: OptionCProbe, system_text: str) -> dict[str, Any]:
    cont_rows = load_jsonl(Path(args.continuation))
    init_rows = load_jsonl(Path(args.initiative))
    out: dict[str, Any] = {"continuation_records": [], "initiative_records": []}
    for kind, rows in (("continuation", cont_rows), ("initiative", init_rows)):
        key = f"{kind}_records"
        for i, row in enumerate(rows, start=1):
            print(f"[judge:{kind}] {i}/{len(rows)} {row['id']}", flush=True)
            out[key].append(eval_salvaged_judge_case(eng, probe, system_text, row, kind))
            write_json(Path(args.out), {"judge_salvaged": summarize_judge(out)})
    return summarize_judge(out)


def summarize_judge(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = ProactiveConfig()
    summary: dict[str, Any] = {}
    for kind in ("continuation", "initiative"):
        records = raw.get(f"{kind}_records", [])
        threshold = cfg.continuation_threshold if kind == "continuation" else cfg.initiative_threshold
        usable = [r for r in records if r.get("prob") is not None]
        fp_ids = [r["id"] for r in usable if r["expected"] == 0 and float(r["prob"]) >= threshold]
        fn_ids = [r["id"] for r in usable if r["expected"] == 1 and float(r["prob"]) < threshold]
        pos_probs = [float(r["prob"]) for r in usable if r["expected"] == 1]
        neg_probs = [float(r["prob"]) for r in usable if r["expected"] == 0]
        judge_ms = [float(r["judge_ms"]) for r in usable]
        summary[kind] = {
            "n": len(usable),
            "at_default": binary_summary(usable, threshold),
            "sweep": binary_sweep(usable),
            "median_judge_ms": median(judge_ms),
            "p95_judge_ms": percentile(judge_ms, 95),
            "mean_prob_positive": round(float(np.mean(pos_probs)), 4) if pos_probs else None,
            "mean_prob_negative": round(float(np.mean(neg_probs)), 4) if neg_probs else None,
            "false_positive_ids": fp_ids,
            "false_negative_ids": fn_ids,
            "records": records,
        }
        if kind == "initiative":
            candidate = [dict(r, prob=r["candidate_prob"], judge_ms=r["candidate_judge_ms"]) for r in usable if r.get("candidate_prob") is not None]
            c_pos = [float(r["prob"]) for r in candidate if r["expected"] == 1]
            c_neg = [float(r["prob"]) for r in candidate if r["expected"] == 0]
            c_ms = [float(r["judge_ms"]) for r in candidate]
            summary[kind]["candidate_strict_system"] = {
                "system": CANDIDATE_INITIATIVE_SYSTEM,
                "at_default": binary_summary(candidate, threshold),
                "sweep": binary_sweep(candidate),
                "median_judge_ms": median(c_ms),
                "p95_judge_ms": percentile(c_ms, 95),
                "mean_prob_positive": round(float(np.mean(c_pos)), 4) if c_pos else None,
                "mean_prob_negative": round(float(np.mean(c_neg)), 4) if c_neg else None,
                "false_positive_ids": [r["id"] for r in candidate if r["expected"] == 0 and float(r["prob"]) >= threshold],
                "false_negative_ids": [r["id"] for r in candidate if r["expected"] == 1 and float(r["prob"]) < threshold],
            }
            balanced = [dict(r, prob=r["balanced_candidate_prob"], judge_ms=r["balanced_candidate_judge_ms"]) for r in usable if r.get("balanced_candidate_prob") is not None]
            b_pos = [float(r["prob"]) for r in balanced if r["expected"] == 1]
            b_neg = [float(r["prob"]) for r in balanced if r["expected"] == 0]
            b_ms = [float(r["judge_ms"]) for r in balanced]
            summary[kind]["candidate_balanced_system"] = {
                "system": CANDIDATE_INITIATIVE_SYSTEM_BALANCED,
                "at_default": binary_summary(balanced, threshold),
                "sweep": binary_sweep(balanced),
                "median_judge_ms": median(b_ms),
                "p95_judge_ms": percentile(b_ms, 95),
                "mean_prob_positive": round(float(np.mean(b_pos)), 4) if b_pos else None,
                "mean_prob_negative": round(float(np.mean(b_neg)), 4) if b_neg else None,
                "false_positive_ids": [r["id"] for r in balanced if r["expected"] == 0 and float(r["prob"]) >= threshold],
                "false_negative_ids": [r["id"] for r in balanced if r["expected"] == 1 and float(r["prob"]) < threshold],
            }
            targeted = [dict(r, prob=r["targeted_candidate_prob"], judge_ms=r["targeted_candidate_judge_ms"]) for r in usable if r.get("targeted_candidate_prob") is not None]
            t_pos = [float(r["prob"]) for r in targeted if r["expected"] == 1]
            t_neg = [float(r["prob"]) for r in targeted if r["expected"] == 0]
            t_ms = [float(r["judge_ms"]) for r in targeted]
            summary[kind]["candidate_targeted_negative_system"] = {
                "system": CANDIDATE_INITIATIVE_SYSTEM_TARGETED,
                "at_default": binary_summary(targeted, threshold),
                "sweep": binary_sweep(targeted),
                "median_judge_ms": median(t_ms),
                "p95_judge_ms": percentile(t_ms, 95),
                "mean_prob_positive": round(float(np.mean(t_pos)), 4) if t_pos else None,
                "mean_prob_negative": round(float(np.mean(t_neg)), 4) if t_neg else None,
                "false_positive_ids": [r["id"] for r in targeted if r["expected"] == 0 and float(r["prob"]) >= threshold],
                "false_negative_ids": [r["id"] for r in targeted if r["expected"] == 1 and float(r["prob"]) < threshold],
            }
    return summary


def select_persona_rows(cont_rows: list[dict[str, Any]], init_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cont_mid = [r for r in cont_rows if r.get("expect") == "continue" and r.get("cut") == "mid"]
    cont_end = [r for r in cont_rows if r.get("expect") == "continue" and r.get("cut") == "end"]
    init_user = [r for r in init_rows if r.get("expect") == "speak" and r.get("last_role") == "user"]
    init_model = [r for r in init_rows if r.get("expect") == "speak" and r.get("last_role") == "model"]
    return cont_mid[:8] + cont_end[:7], init_user[:8] + init_model[:7]


def run_persona_suite(args: argparse.Namespace, eng: Gemma4AudioEngine, probe: OptionCProbe, system_text: str) -> dict[str, Any]:
    cont_rows = load_jsonl(Path(args.continuation))
    init_rows = load_jsonl(Path(args.initiative))
    cont_sel, init_sel = select_persona_rows(cont_rows, init_rows)
    if args.persona_limit > 0:
        cont_sel, init_sel = cont_sel[: args.persona_limit], init_sel[: args.persona_limit]

    out: dict[str, Any] = {"continuation_cases": [], "initiative_cases": []}
    for kind, rows in (("continuation", cont_sel), ("initiative", init_sel)):
        key = f"{kind}_cases"
        for i, row in enumerate(rows, start=1):
            print(f"[persona:{kind}] {i}/{len(rows)} {row['id']}", flush=True)
            out[key].append(eval_persona_case(eng, probe, system_text, row, kind))
            partial = {"persona": summarize_persona(out)}
            write_json(Path(args.out), partial)

    return summarize_persona(out)


def summarize_persona(raw: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for kind in ("continuation", "initiative"):
        records = raw.get(f"{kind}_cases", [])
        judge_ms = [float(r["judge"]["judge_ms"]) for r in records]
        judge_probs = [float(r["judge"]["prob"]) for r in records]
        summary[kind] = {
            "n": len(records),
            "positive_recall_at_0_05": round(sum(p >= 0.05 for p in judge_probs) / len(judge_probs), 4) if judge_probs else None,
            "median_judge_ms": median(judge_ms),
            "p95_judge_ms": percentile(judge_ms, 95),
            "current": generation_aggregate(records, "current"),
            "variant": generation_aggregate(records, "variant"),
            "cases": records,
        }
    return summary


def truncate_spoken_prefix(text: str) -> str:
    clean = text.strip()
    if len(clean) <= 2:
        return clean[:1]
    terminal = "。！？!?"
    sentence_start = max(clean.rfind(ch) for ch in terminal) + 1
    final_len = len(clean) - sentence_start
    if sentence_start > 0 and final_len >= 8:
        target = sentence_start + max(3, int(final_len * 0.55))
    else:
        target = max(3, int(len(clean) * 0.55))
    target = min(target, len(clean) - 1)
    while target < len(clean) - 1 and (clean[target - 1] in terminal or clean[target] in terminal):
        target = min(len(clean) - 1, target + 2)
    prefix = clean[:target]
    if len(prefix) >= len(clean):
        prefix = clean[: max(1, len(clean) // 2)]
    return prefix


def decision_record(t: int, source: str, res: Any, sess: DuplexSession) -> dict[str, Any]:
    return {
        "tick": t,
        "source": source,
        "decision": int(res.decision),
        "raw_decision": int(res.raw_decision),
        "dropped_idle": bool(res.dropped_idle),
        "fallback_speak": bool(res.fallback_speak),
        "muted": bool(res.muted),
        "speak_held": bool(res.speak_held),
        "backchannel": bool(res.backchannel),
        "backchannel_prob": round(float(res.backchannel_prob), 5),
        "speech_seen": bool(sess.speech_seen_in_span),
        "audio_tokens_in_turn": int(res.audio_tokens_in_turn),
    }


def run_audio_pass(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    pcm: np.ndarray,
    seed: int,
    scripted_reply: str | None = None,
    history: Sequence[HistoryTurn] | None = None,
    max_extra_silence_ticks: int = 15,
) -> dict[str, Any]:
    sess = new_session(eng, probe, system_text, list(history or []), seed)
    n_real_ticks = int(pcm.size // STEP)
    decisions: list[dict[str, Any]] = []
    speak_res = None
    speak_index = None
    silence = np.zeros(STEP, dtype=np.float32)
    total_ticks = n_real_ticks + max_extra_silence_ticks
    for t in range(total_ticks):
        source = "real" if t < n_real_ticks else "appended_silence"
        chunk = pcm[t * STEP : (t + 1) * STEP] if t < n_real_ticks else silence
        res = sess.step_audio(chunk, auto=True)
        if res is None:
            continue
        decisions.append(decision_record(t, source, res, sess))
        if res.decision == ACT_SPEAK:
            speak_res = res
            speak_index = len(decisions) - 1
            break
    if speak_res is None:
        return {"session": sess, "decisions": decisions, "error": "ACT_SPEAK not reached", "n_real_ticks": n_real_ticks}

    audio_tokens = int(speak_res.audio_tokens_in_turn)
    if scripted_reply is not None:
        return {
            "session": sess,
            "decisions": decisions,
            "n_real_ticks": n_real_ticks,
            "speak_decision_index": speak_index,
            "speak_tick": decisions[speak_index]["tick"],
            "fallback_speak": bool(speak_res.fallback_speak),
            "audio_tokens": audio_tokens,
            "reply": scripted_reply,
            "reply_token_count": None,
            "reply_stopped_reason": "scripted_reuse",
            "initial_gen_ms": None,
            "scripted_reuse": True,
        }

    t0 = time.perf_counter()
    gen = sess.generate_reply()
    gen_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "session": sess,
        "decisions": decisions,
        "n_real_ticks": n_real_ticks,
        "speak_decision_index": speak_index,
        "speak_tick": decisions[speak_index]["tick"],
        "fallback_speak": bool(speak_res.fallback_speak),
        "audio_tokens": audio_tokens,
        "reply": gen.text,
        "reply_token_count": len(gen.token_ids),
        "reply_stopped_reason": gen.stopped_reason,
        "initial_gen_ms": round(gen_ms, 2),
        "scripted_reuse": False,
    }


def silence_controller_pass(
    sess: DuplexSession,
    controller: ProactiveController,
    ticks: int,
) -> tuple[list[dict[str, Any]], str | None]:
    events: list[dict[str, Any]] = []
    trigger: str | None = None
    silence = np.zeros(STEP, dtype=np.float32)
    has_history = bool(sess.recent_dialogue_turns(1))
    for i in range(1, ticks + 1):
        res = sess.step_audio(silence, auto=True)
        if res is None:
            continue
        observed = controller.observe_tick(
            playing=False,
            decision=int(res.decision),
            speech_seen=bool(sess.speech_seen_in_span),
            has_history=has_history,
        )
        if observed is not None and trigger is None:
            trigger = observed
        events.append(
            {
                "silence_tick": i,
                "decision": int(res.decision),
                "raw_decision": int(res.raw_decision),
                "dropped_idle": bool(res.dropped_idle),
                "backchannel": bool(res.backchannel),
                "speech_seen": bool(sess.speech_seen_in_span),
                "controller_trigger": observed,
            }
        )
        if trigger is not None:
            break
    return events, trigger


def ambient_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(e["decision"]) for e in events)
    return {
        "ticks": len(events),
        "decision_counts": dict(counts),
        "non_idle_ticks": sum(1 for e in events if e["decision"] != ACT_IDLE),
        "act_speak_ticks": sum(1 for e in events if e["decision"] == ACT_SPEAK),
        "act_listen_ticks": sum(1 for e in events if e["decision"] == ACT_LISTEN),
        "backchannel_fires": sum(1 for e in events if e["backchannel"]),
        "speech_seen_ticks": sum(1 for e in events if e["speech_seen"]),
        "trigger_count": sum(1 for e in events if e.get("controller_trigger")),
    }


def turns_payload(turns: Sequence[HistoryTurn]) -> list[dict[str, Any]]:
    return [{"user_text": t.user_text, "ai_text": t.ai_text} for t in turns]


def simulate_continuation(
    sess: DuplexSession,
    initial_reply: str,
    audio_tokens: int,
    transcript: str,
    cfg: ProactiveConfig,
) -> dict[str, Any]:
    sess.enter_playing(
        user_turn_text=None,
        user_audio_n_tokens=audio_tokens,
        ai_text=initial_reply,
    )
    spoken = truncate_spoken_prefix(initial_reply)
    sess.transition_playing_to_listening(spoken_prefix=spoken, triggered_by_yield=False)
    controller = ProactiveController(cfg)
    controller.on_playback_stopped(
        triggered_by_yield=False,
        interrupted=bool(initial_reply.strip()) and len(spoken.strip()) < len(initial_reply.strip()),
        has_history=bool(sess.recent_dialogue_turns(1)),
    )
    events, trigger = silence_controller_pass(sess, controller, cfg.continuation_silence_ticks)
    turns = sess.recent_dialogue_turns(cfg.max_history_turns)
    prompt = build_continuation_judge_prompt(turns)
    prob, judge_ms = score_judge(sess, CONTINUATION_SYSTEM, prompt or "")

    accepted = prob >= cfg.continuation_threshold
    if accepted and trigger is not None:
        controller.on_proactive_fired(trigger)
    post_reject_events: list[dict[str, Any]] = []
    post_reject_trigger = None
    if not accepted:
        post_reject_events, post_reject_trigger = silence_controller_pass(sess, controller, 12)

    t0 = time.perf_counter()
    gen = sess.generate_proactive_reply(CONTINUATION_GEN_INSTRUCTION)
    gen_ms = (time.perf_counter() - t0) * 1000.0
    analysis = analyze_generation(gen.text, spoken)
    return {
        "expected": 1,
        "full_reply": initial_reply,
        "spoken_prefix": spoken,
        "spoken_prefix_ratio": round(len(spoken) / max(1, len(initial_reply)), 4),
        "controller_trigger": trigger,
        "judge_reached_at_runtime": trigger == "continuation",
        "ambient": ambient_summary(events),
        "recent_dialogue_turns": turns_payload(turns),
        "uses_audio_placeholder": any(t.user_text == "（ユーザー音声）" for t in turns),
        "judge_prompt": prompt,
        "prob": round(prob, 6),
        "judge_ms": round(judge_ms, 2),
        "accepted_at_default_threshold": accepted,
        "generated_even_if_rejected": not accepted,
        "post_reject_antispam": {
            "ticks": len(post_reject_events),
            "additional_trigger": post_reject_trigger,
            "ambient": ambient_summary(post_reject_events),
        },
        "generation": {
            "text": gen.text,
            "token_count": len(gen.token_ids),
            "stopped_reason": gen.stopped_reason,
            "gen_ms": round(gen_ms, 2),
            "analysis": analysis,
            "transcript_bigram_f1": char_ngram_f1(gen.text, transcript),
            "initial_reply_bigram_f1": char_ngram_f1(gen.text, initial_reply),
        },
    }


def simulate_completed_continuation_control(
    sess: DuplexSession,
    initial_reply: str,
    audio_tokens: int,
    cfg: ProactiveConfig,
) -> dict[str, Any]:
    sess.enter_playing(
        user_turn_text=None,
        user_audio_n_tokens=audio_tokens,
        ai_text=initial_reply,
    )
    sess.transition_playing_to_listening(spoken_prefix=initial_reply, triggered_by_yield=False)
    controller = ProactiveController(cfg)
    controller.on_playback_stopped(
        triggered_by_yield=False,
        interrupted=False,
        has_history=bool(sess.recent_dialogue_turns(1)),
    )
    events, trigger = silence_controller_pass(sess, controller, cfg.initiative_silence_ticks)
    turns = sess.recent_dialogue_turns(cfg.max_history_turns)
    prompt = build_continuation_judge_prompt(turns)
    prob, judge_ms = score_judge(sess, CONTINUATION_SYSTEM, prompt or "")
    return {
        "expected": 0 if re.search(r"[。！？!?]$", initial_reply.strip()) else None,
        "controller_trigger": trigger,
        "ambient": ambient_summary(events),
        "recent_dialogue_turns": turns_payload(turns),
        "prob": round(prob, 6),
        "judge_ms": round(judge_ms, 2),
        "judge_prompt": prompt,
    }


def initiative_heuristic_expected(reply: str) -> int | None:
    text = reply.strip()
    if not text:
        return None
    last = [p for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    tail = last[-1] if last else text
    if "?" in text or "？" in text:
        return 1
    if re.search(r"(教えて|聞かせて|どう|どっち|何|なに|かな|よね)$", tail):
        return 1
    return 0


def simulate_initiative_judge_only(
    sess: DuplexSession,
    initial_reply: str,
    audio_tokens: int,
    cfg: ProactiveConfig,
    judge_system: str,
) -> dict[str, Any]:
    sess.enter_playing(
        user_turn_text=None,
        user_audio_n_tokens=audio_tokens,
        ai_text=initial_reply,
    )
    sess.transition_playing_to_listening(spoken_prefix=initial_reply, triggered_by_yield=False)
    controller = ProactiveController(cfg)
    controller.on_playback_stopped(
        triggered_by_yield=False,
        interrupted=False,
        has_history=bool(sess.recent_dialogue_turns(1)),
    )
    events, trigger = silence_controller_pass(sess, controller, cfg.initiative_silence_ticks)
    turns = sess.recent_dialogue_turns(cfg.max_history_turns)
    prompt = build_initiative_judge_prompt(turns)
    prob, judge_ms = score_judge(sess, judge_system, prompt or "")
    return {
        "expected": initiative_heuristic_expected(initial_reply),
        "controller_trigger": trigger,
        "ambient": ambient_summary(events),
        "prob": round(prob, 6),
        "judge_ms": round(judge_ms, 2),
        "judge_prompt": prompt,
        "judge_system": judge_system,
    }


def simulate_initiative(
    sess: DuplexSession,
    initial_reply: str,
    audio_tokens: int,
    transcript: str,
    cfg: ProactiveConfig,
) -> dict[str, Any]:
    sess.enter_playing(
        user_turn_text=None,
        user_audio_n_tokens=audio_tokens,
        ai_text=initial_reply,
    )
    sess.transition_playing_to_listening(spoken_prefix=initial_reply, triggered_by_yield=False)
    controller = ProactiveController(cfg)
    controller.on_playback_stopped(
        triggered_by_yield=False,
        interrupted=False,
        has_history=bool(sess.recent_dialogue_turns(1)),
    )
    events, trigger = silence_controller_pass(sess, controller, cfg.initiative_silence_ticks)
    turns = sess.recent_dialogue_turns(cfg.max_history_turns)

    init_prompt = build_initiative_judge_prompt(turns)
    init_prob, init_judge_ms = score_judge(sess, INITIATIVE_SYSTEM, init_prompt or "")

    accepted = init_prob >= cfg.initiative_threshold
    if accepted and trigger is not None:
        controller.on_proactive_fired(trigger)
    post_reject_events: list[dict[str, Any]] = []
    post_reject_trigger = None
    if not accepted:
        post_reject_events, post_reject_trigger = silence_controller_pass(sess, controller, 12)

    t0 = time.perf_counter()
    gen = sess.generate_proactive_reply(INITIATIVE_GEN_INSTRUCTION)
    gen_ms = (time.perf_counter() - t0) * 1000.0
    expected = initiative_heuristic_expected(initial_reply)
    return {
        "expected": expected,
        "expected_rule": "question_or_invitation_tail_heuristic",
        "full_reply": initial_reply,
        "controller_trigger": trigger,
        "judge_reached_at_runtime": trigger == "initiative",
        "ambient": ambient_summary(events),
        "recent_dialogue_turns": turns_payload(turns),
        "uses_audio_placeholder": any(t.user_text == "（ユーザー音声）" for t in turns),
        "initiative": {
            "prob": round(init_prob, 6),
            "judge_ms": round(init_judge_ms, 2),
            "judge_prompt": init_prompt,
            "accepted_at_default_threshold": accepted,
        },
        "post_reject_antispam": {
            "ticks": len(post_reject_events),
            "additional_trigger": post_reject_trigger,
            "ambient": ambient_summary(post_reject_events),
        },
        "generation": {
            "text": gen.text,
            "token_count": len(gen.token_ids),
            "stopped_reason": gen.stopped_reason,
            "gen_ms": round(gen_ms, 2),
            "analysis": analyze_generation(gen.text, initial_reply),
            "transcript_bigram_f1": char_ngram_f1(gen.text, transcript),
            "initial_reply_bigram_f1": char_ngram_f1(gen.text, initial_reply),
            "generated_even_if_rejected": not accepted,
        },
    }


def choose_injection_index(baseline: list[dict[str, Any]]) -> int:
    if len(baseline) < 4:
        return max(0, len(baseline) - 2)
    first_speech = next((i for i, r in enumerate(baseline) if r.get("speech_seen")), None)
    if first_speech is None:
        return max(0, len(baseline) // 2)
    idx = min(len(baseline) - 2, first_speech + 2)
    if len(baseline) - idx < 4 and len(baseline) > 6:
        idx = max(0, len(baseline) // 2)
    return idx


def evaluate_untouched_control_invariance(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    pcm: np.ndarray,
    baseline: list[dict[str, Any]],
    seed: int,
    history: Sequence[HistoryTurn] | None = None,
) -> dict[str, Any]:
    sess = new_session(eng, probe, system_text, list(history or []), seed)
    decisions: list[dict[str, Any]] = []
    for t in range(len(baseline)):
        chunk = pcm[t * STEP : (t + 1) * STEP]
        res = sess.step_audio(chunk, auto=True)
        if res is None:
            continue
        decisions.append(
            {
                "tick": t,
                "decision": res.decision,
                "raw_decision": res.raw_decision,
                "dropped_idle": res.dropped_idle,
                "audio_tokens_in_turn": res.audio_tokens_in_turn,
                "cur_pos": int(eng.cur_pos),
                "speech_seen": bool(sess.speech_seen_in_span),
            }
        )
        if res.decision == ACT_SPEAK:
            break
    mismatches: list[dict[str, Any]] = []
    for exp, got in zip(baseline, decisions):
        if (exp["decision"], exp["raw_decision"]) != (got["decision"], got["raw_decision"]):
            mismatches.append(
                {
                    "tick": exp["tick"],
                    "expected": [exp["decision"], exp["raw_decision"]],
                    "got": [got["decision"], got["raw_decision"]],
                }
            )
    return {
        "decision_mismatches": len(mismatches),
        "length_mismatch": abs(len(baseline) - len(decisions)),
        "mismatch_examples": mismatches[:5],
        "decisions_len": len(decisions),
    }


def evaluate_post_judge_invariance(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    pcm: np.ndarray,
    baseline: list[dict[str, Any]],
    seed: int,
    history: Sequence[HistoryTurn] | None = None,
) -> dict[str, Any]:
    sess = new_session(eng, probe, system_text, list(history or []), seed)
    inject_idx = choose_injection_index(baseline)
    n_real_ticks = int(pcm.size // STEP)
    silence = np.zeros(STEP, dtype=np.float32)

    def chunk_at(t: int) -> np.ndarray:
        return pcm[t * STEP : (t + 1) * STEP] if t < n_real_ticks else silence

    pre: list[dict[str, Any]] = []
    for i in range(inject_idx + 1):
        src = baseline[i]
        res = sess.step_audio(chunk_at(int(src["tick"])), auto=True)
        if res is not None:
            pre.append(decision_record(int(src["tick"]), str(src["source"]), res, sess))

    before = {
        "cur_pos": int(eng.cur_pos),
        "speech_seen": bool(sess.speech_seen_in_span),
        "listening_samples": int(sess.listening_pcm().size),
        "playing": bool(sess.playing),
    }
    negative_turn = HistoryTurn(user_text="（ユーザー音声）", ai_text="結論だけお伝えしました。以上です。", evt_id=EVT_LISTENING)
    negative_prompt = build_continuation_judge_prompt([negative_turn]) or ""
    prob, judge_ms = score_judge(sess, CONTINUATION_SYSTEM, negative_prompt)
    after = {
        "cur_pos": int(eng.cur_pos),
        "speech_seen": bool(sess.speech_seen_in_span),
        "listening_samples": int(sess.listening_pcm().size),
        "playing": bool(sess.playing),
    }

    post: list[dict[str, Any]] = []
    for i in range(inject_idx + 1, len(baseline)):
        src = baseline[i]
        res = sess.step_audio(chunk_at(int(src["tick"])), auto=True)
        if res is not None:
            post.append(decision_record(int(src["tick"]), str(src["source"]), res, sess))
        if res is not None and res.decision == ACT_SPEAK:
            break

    mismatches: list[dict[str, Any]] = []
    for expected, got in zip(baseline[inject_idx + 1 :], post):
        if (expected["decision"], expected["raw_decision"]) != (got["decision"], got["raw_decision"]):
            mismatches.append(
                {
                    "tick": got["tick"],
                    "expected": [expected["decision"], expected["raw_decision"]],
                    "got": [got["decision"], got["raw_decision"]],
                }
            )
    length_mismatch = abs(len(baseline[inject_idx + 1 :]) - len(post))
    return {
        "injection_decision_index": inject_idx,
        "injection_tick": baseline[inject_idx]["tick"] if baseline else None,
        "negative_judge_prob": round(prob, 6),
        "negative_judge_no_below_0_05": bool(prob < 0.05),
        "judge_ms": round(judge_ms, 2),
        "state_before": before,
        "state_after": after,
        "state_exact_public_snapshot": before == after,
        "post_ticks_checked": len(post),
        "decision_mismatches": len(mismatches) + length_mismatch,
        "length_mismatch": length_mismatch,
        "mismatch_examples": mismatches[:5],
    }


def select_audio_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    wanted = [x.strip() for x in str(args.clip_ids).split(",") if x.strip()] or DEFAULT_CLIP_IDS
    by_id = {r.get("id"): r for r in rows if r.get("subtype") in ("tofulive_audio", "speak_general")}
    selected = [by_id[x] for x in wanted if x in by_id]
    if args.audio_limit > 0:
        selected = selected[: args.audio_limit]
    if args.audio_shards > 1:
        selected = selected[args.audio_shard_index :: args.audio_shards]
    return selected


def evaluate_audio_clip(
    eng: Gemma4AudioEngine,
    probe: OptionCProbe,
    system_text: str,
    row: dict[str, Any],
    audio_root: Path,
    cfg: ProactiveConfig,
    use_row_history: bool,
) -> dict[str, Any]:
    wav_path = audio_root / row["audio_path"]
    pcm = dsp.read_wav_16k(wav_path)
    transcript = str(row.get("full_text") or row.get("heard_text") or "")
    seed = 73000 + sum(ord(c) for c in row["id"])
    initial_history = eval_row_history(row.get("history") or []) if use_row_history else []

    primary = run_audio_pass(eng, probe, system_text, pcm, seed, history=initial_history)
    if primary.get("error"):
        return {"id": row["id"], "subtype": row.get("subtype"), "error": primary["error"], "decisions": primary["decisions"]}
    initial_reply = str(primary["reply"])
    audio_tokens = int(primary["audio_tokens"])

    continuation = simulate_continuation(primary["session"], initial_reply, audio_tokens, transcript, cfg)

    control_pass = run_audio_pass(
        eng,
        probe,
        system_text,
        pcm,
        seed,
        scripted_reply=initial_reply,
        history=initial_history,
    )
    if control_pass.get("error"):
        continuation_control = {"error": control_pass["error"]}
    else:
        continuation_control = simulate_completed_continuation_control(
            control_pass["session"], initial_reply, audio_tokens, cfg
        )

    initiative_pass = run_audio_pass(
        eng,
        probe,
        system_text,
        pcm,
        seed,
        scripted_reply=initial_reply,
        history=initial_history,
    )
    if initiative_pass.get("error"):
        initiative = {"error": initiative_pass["error"]}
    else:
        initiative = simulate_initiative(initiative_pass["session"], initial_reply, audio_tokens, transcript, cfg)
    initiative["continuation_control"] = continuation_control

    targeted_pass = run_audio_pass(
        eng,
        probe,
        system_text,
        pcm,
        seed,
        scripted_reply=initial_reply,
        history=initial_history,
    )
    if targeted_pass.get("error"):
        initiative["targeted_candidate"] = {"error": targeted_pass["error"]}
    else:
        initiative["targeted_candidate"] = simulate_initiative_judge_only(
            targeted_pass["session"], initial_reply, audio_tokens, cfg, CANDIDATE_INITIATIVE_SYSTEM_TARGETED
        )

    real_decisions = primary["decisions"][: primary["n_real_ticks"]]
    invariance = evaluate_post_judge_invariance(
        eng, probe, system_text, pcm, real_decisions, seed, history=initial_history
    )
    invariance["untouched_control"] = evaluate_untouched_control_invariance(
        eng, probe, system_text, pcm, real_decisions, seed, history=initial_history
    )
    meta = row.get("meta") or {}
    lead_in_ms = float(meta.get("lead_in_ms") or 0.0)
    speech_dur_ms = float(meta.get("speech_dur_ms") or 0.0)
    total_ms = float(meta.get("total_ms") or (pcm.size / 16.0))
    pause_ms = float(meta.get("measured_pause_ms") or 0.0)
    speech_end_ms = lead_in_ms + speech_dur_ms if speech_dur_ms > 0.0 else max(0.0, total_ms - pause_ms)
    speak_fire_ms = (int(primary["speak_tick"]) + 1) * 240.0
    decision_counts = Counter(str(x["decision"]) for x in primary["decisions"])
    return {
        "id": row["id"],
        "subtype": row.get("subtype"),
        "audio_path": row["audio_path"],
        "transcript_reference": transcript,
        "use_row_history": use_row_history,
        "initial": {
            "reply": initial_reply,
            "reply_token_count": primary["reply_token_count"],
            "reply_stopped_reason": primary["reply_stopped_reason"],
            "initial_gen_ms": primary["initial_gen_ms"],
            "audio_tokens": audio_tokens,
            "dataset_audio_n_tokens": row.get("audio_n_tokens"),
            "speak_tick": primary["speak_tick"],
            "speak_fire_ms": round(speak_fire_ms, 1),
            "speech_end_ms": round(speech_end_ms, 1),
            "speak_after_end_ms": round(speak_fire_ms - speech_end_ms, 1),
            "fired_before_reference_speech_end": bool(speak_fire_ms < speech_end_ms),
            "fallback_speak": primary["fallback_speak"],
            "n_real_ticks": primary["n_real_ticks"],
            "decision_counts": dict(decision_counts),
            "dropped_idle_ticks": sum(1 for x in primary["decisions"] if x["dropped_idle"]),
            "analysis": analyze_generation(initial_reply),
            "transcript_bigram_f1": char_ngram_f1(initial_reply, transcript),
        },
        "continuation": continuation,
        "initiative_scenario": initiative,
        "post_judge_invariance": invariance,
    }


def flatten_audio_judges(clips: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    cont: list[dict[str, Any]] = []
    init: list[dict[str, Any]] = []
    targeted_init: list[dict[str, Any]] = []
    for clip in clips:
        if clip.get("error"):
            continue
        c = clip.get("continuation") or {}
        if c.get("prob") is not None:
            cont.append({"id": clip["id"], "case": "truncated_positive", "expected": 1, "prob": c["prob"], "judge_ms": c["judge_ms"]})
        i = clip.get("initiative_scenario") or {}
        cc = i.get("continuation_control") or {}
        if cc.get("prob") is not None and cc.get("expected") in (0, 1):
            cont.append({"id": clip["id"], "case": "completed_negative", "expected": cc["expected"], "prob": cc["prob"], "judge_ms": cc["judge_ms"]})
        ii = i.get("initiative") or {}
        if ii.get("prob") is not None:
            init.append({"id": clip["id"], "case": "completed_initiative", "expected": i.get("expected"), "prob": ii["prob"], "judge_ms": ii["judge_ms"]})
        ti = i.get("targeted_candidate") or {}
        if ti.get("prob") is not None:
            targeted_init.append({"id": clip["id"], "case": "completed_initiative_targeted", "expected": ti.get("expected"), "prob": ti["prob"], "judge_ms": ti["judge_ms"]})
    return cont, init, targeted_init


def flatten_generation_analyses(clips: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for clip in clips:
        if clip.get("error"):
            continue
        for kind, outer in (("continuation", clip.get("continuation") or {}), ("initiative", clip.get("initiative_scenario") or {})):
            gen = outer.get("generation") or {}
            if gen.get("text") is not None:
                rows.append(
                    {
                        "id": clip["id"],
                        "kind": kind,
                        "text": gen.get("text", ""),
                        "analysis": gen.get("analysis") or analyze_generation(gen.get("text", "")),
                        "gen_ms": gen.get("gen_ms"),
                        "accepted": outer.get("accepted_at_default_threshold")
                        if kind == "continuation"
                        else (outer.get("initiative") or {}).get("accepted_at_default_threshold"),
                        "transcript_bigram_f1": gen.get("transcript_bigram_f1"),
                        "initial_reply_bigram_f1": gen.get("initial_reply_bigram_f1"),
                    }
                )
    return {"records": rows, "current": generation_aggregate([{"current": r} for r in rows], "current")}


def summarize_audio(clips: list[dict[str, Any]], cfg: ProactiveConfig) -> dict[str, Any]:
    cont_records, init_records, targeted_init_records = flatten_audio_judges(clips)
    cont_ms = [float(r["judge_ms"]) for r in cont_records]
    init_ms = [float(r["judge_ms"]) for r in init_records]
    targeted_init_ms = [float(r["judge_ms"]) for r in targeted_init_records]
    proactive_gen = flatten_generation_analyses(clips)
    initial_ms = [float(c["initial"]["initial_gen_ms"]) for c in clips if not c.get("error") and c.get("initial", {}).get("initial_gen_ms") is not None]
    invs = [c.get("post_judge_invariance") or {} for c in clips if not c.get("error")]
    return {
        "clips": len(clips),
        "errors": [{"id": c.get("id"), "error": c.get("error")} for c in clips if c.get("error")],
        "continuation_judge": {
            "default_threshold": cfg.continuation_threshold,
            "at_default": binary_summary(cont_records, cfg.continuation_threshold),
            "sweep": binary_sweep(cont_records),
            "median_judge_ms": median(cont_ms),
            "p95_judge_ms": percentile(cont_ms, 95),
            "records": cont_records,
        },
        "initiative_judge": {
            "default_threshold": cfg.initiative_threshold,
            "at_default": binary_summary(init_records, cfg.initiative_threshold),
            "sweep": binary_sweep(init_records),
            "median_judge_ms": median(init_ms),
            "p95_judge_ms": percentile(init_ms, 95),
            "records": init_records,
        },
        "targeted_initiative_judge": {
            "system": CANDIDATE_INITIATIVE_SYSTEM_TARGETED,
            "at_default_0_05": binary_summary(targeted_init_records, 0.05),
            "at_0_001": binary_summary(targeted_init_records, 0.001),
            "sweep": binary_sweep(targeted_init_records),
            "median_judge_ms": median(targeted_init_ms),
            "p95_judge_ms": percentile(targeted_init_ms, 95),
            "records": targeted_init_records,
        },
        "generation": proactive_gen,
        "initial_generation": {
            "median_gen_ms": median(initial_ms),
            "p95_gen_ms": percentile(initial_ms, 95),
        },
        "post_judge_invariance": {
            "clips_checked": len(invs),
            "judge_no_count": sum(1 for x in invs if x.get("negative_judge_no_below_0_05")),
            "total_decision_mismatches": sum(int(x.get("decision_mismatches") or 0) for x in invs),
            "total_post_ticks_checked": sum(int(x.get("post_ticks_checked") or 0) for x in invs),
            "untouched_control_decision_mismatches": sum(
                int((x.get("untouched_control") or {}).get("decision_mismatches") or 0) for x in invs
            ),
            "untouched_control_length_mismatches": sum(
                int((x.get("untouched_control") or {}).get("length_mismatch") or 0) for x in invs
            ),
            "public_snapshot_mismatches": sum(1 for x in invs if x.get("state_exact_public_snapshot") is False),
            "median_judge_ms": median([float(x["judge_ms"]) for x in invs if x.get("judge_ms") is not None]),
        },
        "clip_results": clips,
    }


def evaluate_controller_edge_cases(cfg: ProactiveConfig) -> dict[str, Any]:
    def observe_many(controller: ProactiveController, ticks: int, decision: int = ACT_IDLE) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for i in range(1, ticks + 1):
            hit = controller.observe_tick(playing=False, decision=decision, speech_seen=False, has_history=True)
            if hit is not None:
                hits.append({"tick": i, "kind": hit})
        return hits

    cont = ProactiveController(cfg)
    cont.on_playback_stopped(triggered_by_yield=False, interrupted=True, has_history=True)
    cont_pre = observe_many(cont, cfg.continuation_silence_ticks - 1)
    cont_fire = observe_many(cont, 1)
    cont_post = observe_many(cont, 100)

    init = ProactiveController(cfg)
    init.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)
    init_pre = observe_many(init, cfg.initiative_silence_ticks - 1)
    init_fire = observe_many(init, 1)
    init_post = observe_many(init, 100)

    cooldown = ProactiveController(cfg)
    cooldown.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)
    first_hits = observe_many(cooldown, cfg.initiative_silence_ticks)
    if first_hits:
        cooldown.on_proactive_fired("initiative")
        cooldown.on_reply_started()
        cooldown.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)
    cooldown_hits = observe_many(cooldown, cfg.initiative_cooldown_ticks + cfg.initiative_silence_ticks)

    noisy = ProactiveController(cfg)
    noisy.on_playback_stopped(triggered_by_yield=False, interrupted=False, has_history=True)
    observe_many(noisy, cfg.initiative_silence_ticks - 3)
    noisy.observe_tick(playing=False, decision=ACT_LISTEN, speech_seen=False, has_history=True)
    noise_recovery_hits = observe_many(noisy, cfg.initiative_silence_ticks)

    return {
        "tick_seconds": 0.24,
        "continuation": {
            "fires_at_cumulative_tick": cfg.continuation_silence_ticks if cont_fire else None,
            "pre_trigger_hits": cont_pre,
            "trigger_hits": cont_fire,
            "post_trigger_hits_100_ticks": cont_post,
        },
        "initiative": {
            "fires_at_cumulative_tick": cfg.initiative_silence_ticks if init_fire else None,
            "pre_trigger_hits": init_pre,
            "trigger_hits": init_fire,
            "post_trigger_hits_100_ticks": init_post,
            "accepted_playback_completion_refire_hits": cooldown_hits,
            "first_refire_after_accept_tick": cooldown_hits[0]["tick"] if cooldown_hits else None,
            "first_refire_after_accept_seconds": round(cooldown_hits[0]["tick"] * 0.24, 2) if cooldown_hits else None,
            "post_listen_noise_recovery_hits": noise_recovery_hits,
            "listen_decision_resets_silence": not noise_recovery_hits or noise_recovery_hits[0]["tick"] >= cfg.initiative_silence_ticks,
        },
    }


def run_audio_suite(args: argparse.Namespace, eng: Gemma4AudioEngine, probe: OptionCProbe, system_text: str) -> dict[str, Any]:
    rows = load_jsonl(Path(args.eval_v2))
    selected = select_audio_rows(rows, args)
    cfg = ProactiveConfig()
    clips: list[dict[str, Any]] = []
    for i, row in enumerate(selected, start=1):
        print(f"[audio] {i}/{len(selected)} {row['id']}", flush=True)
        try:
            clip = evaluate_audio_clip(
                eng,
                probe,
                system_text,
                row,
                Path(args.audio_root),
                cfg,
                bool(args.use_row_history),
            )
        except Exception as exc:
            clip = {"id": row["id"], "subtype": row.get("subtype"), "error": f"{type(exc).__name__}: {exc}"}
        clips.append(clip)
        write_json(Path(args.out), {"audio_history": summarize_audio(clips, cfg)})
    return summarize_audio(clips, cfg)


def build_recommendations(
    persona: dict[str, Any] | None,
    audio: dict[str, Any] | None,
    judge: dict[str, Any] | None = None,
) -> list[str]:
    recs: list[str] = []
    if judge:
        for kind in ("continuation", "initiative"):
            acc = (judge.get(kind, {}).get("at_default") or {}).get("accuracy")
            if acc is not None and acc < 0.8:
                recs.append(
                    f"{kind}: salvaged judge accuracy is only {acc:.3f}; inspect the listed false positives/negatives before tuning generation prompts."
                )
    if persona:
        for kind in ("continuation", "initiative"):
            cur = persona.get(kind, {}).get("current", {})
            var = persona.get(kind, {}).get("variant", {})
            if cur.get("hard_system_leak_rate") or cur.get("meta_instruction_echo_rate"):
                recs.append(
                    f"{kind}: current instruction leaks or echoes meta text; prefer explicit no-meta wording and remove the bracketed '[システム指示]' prefix."
                )
            if (var.get("concise_rate") or 0) > (cur.get("concise_rate") or 0):
                recs.append(f"{kind}: the no-meta candidate improved conciseness in this sample.")
    if audio:
        init_auc = (audio.get("initiative_judge", {}).get("at_default") or {}).get("auc")
        cont_auc = (audio.get("continuation_judge", {}).get("at_default") or {}).get("auc")
        if cont_auc is not None and cont_auc < 0.9:
            recs.append("continuation: inspect false positives/negatives before lowering the 0.05 threshold; audio-placeholder history may weaken context.")
        if init_auc is not None and init_auc < 0.8:
            recs.append("initiative: '（ユーザー音声）' hides user intent from the text-only judge; consider ASR-aware judging or a higher threshold/cooldown.")
        inv = audio.get("post_judge_invariance", {})
        if inv.get("total_decision_mismatches"):
            if inv.get("untouched_control_decision_mismatches") or inv.get("untouched_control_length_mismatches"):
                recs.append(
                    "post-judge decision differences overlap with untouched-session nondeterminism; add a deterministic replay harness before attributing them to judge rollback."
                )
            else:
                recs.append("post-judge invariance is not exact; do not enable proactive judging until rollback/restoration is fixed.")
    if not recs:
        recs.append("No blocking regression was detected by the automated heuristics; manually review the generated examples before rollout.")
    return recs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/t2511162/tofu-llm/models/gemma-4-12b-it-qat-q4_0.gguf")
    ap.add_argument("--mmproj", default="/data/t2511162/tofu-llm/models/mmproj-gemma-4-12B-it-BF16.gguf")
    ap.add_argument("--probe-dir", default="/data/t2511162/tofu-llm/v091/work/probe_bundles/v091_p2b_v2strict_t075_a085_m5_c12_k1")
    ap.add_argument("--continuation", default=str(ROOT / "data" / "salvaged" / "continuation.jsonl"))
    ap.add_argument("--initiative", default=str(ROOT / "data" / "salvaged" / "initiative.jsonl"))
    ap.add_argument("--eval-v2", default=str(ROOT.parent / "v09" / "data" / "duplex_v2" / "eval_v2.jsonl"))
    ap.add_argument("--audio-root", default=str(ROOT.parent / "v09"))
    ap.add_argument("--out", default=str(ROOT / "work" / "v092_eval" / "proactive_v092.json"))
    ap.add_argument("--suite", choices=("all", "judge", "persona", "audio"), default="all")
    ap.add_argument("--persona-limit", type=int, default=0)
    ap.add_argument("--audio-limit", type=int, default=0)
    ap.add_argument("--clip-ids", default="")
    ap.add_argument("--audio-shards", type=int, default=1)
    ap.add_argument("--audio-shard-index", type=int, default=0)
    ap.add_argument("--use-row-history", action="store_true")
    ap.add_argument("--n-ctx", type=int, default=8192)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.audio_shards < 1 or not 0 <= args.audio_shard_index < args.audio_shards:
        raise ValueError("--audio-shard-index must be in [0, --audio-shards)")
    system_text = load_default_talk_prompt(SRC_ROOT)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"loading engine model={args.model} src_root={SRC_ROOT}", flush=True)
    eng = Gemma4AudioEngine(
        EngineConfig(
            model_path=args.model,
            mmproj_path=args.mmproj,
            n_ctx=args.n_ctx,
            n_gpu_layers=99,
            require_patched_tokens=False,
            verify_control_tokens=False,
        )
    )
    probe = OptionCProbe(args.probe_dir)
    meta = {
        "started_at": started,
        "suite": args.suite,
        "src_root": str(SRC_ROOT),
        "model": args.model,
        "mmproj": args.mmproj,
        "probe_dir": args.probe_dir,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hostname": os.uname().nodename if hasattr(os, "uname") else None,
        "default_talk_prompt_chars": len(system_text),
        "default_talk_prompt_sha256": __import__("hashlib").sha256(system_text.encode("utf-8")).hexdigest(),
        "persona_selection": "continuation: first 8 cut=mid positives + first 7 cut=end positives; initiative: first 8 last_role=user positives + first 7 last_role=model positives",
        "audio_clip_ids": [x.strip() for x in str(args.clip_ids).split(",") if x.strip()] or DEFAULT_CLIP_IDS,
        "audio_shard_index": args.audio_shard_index,
        "audio_shards": args.audio_shards,
        "use_row_history": bool(args.use_row_history),
        "note": "Test 2 starts from empty text history by default so the current real user audio becomes a raw-audio history turn without ASR.",
    }
    result: dict[str, Any] = {"meta": meta, "controller_edge_cases": evaluate_controller_edge_cases(ProactiveConfig())}
    try:
        judge = None
        persona = None
        audio = None
        if args.suite in ("all", "judge"):
            judge = run_judge_suite(args, eng, probe, system_text)
            result["judge_salvaged"] = judge
            write_json(Path(args.out), result)
        if args.suite in ("all", "persona"):
            persona = run_persona_suite(args, eng, probe, system_text)
            result["persona"] = persona
            write_json(Path(args.out), result)
        if args.suite in ("all", "audio"):
            audio = run_audio_suite(args, eng, probe, system_text)
            result["audio_history"] = audio
            write_json(Path(args.out), result)
        result["automatic_recommendations"] = build_recommendations(persona, audio, judge)
        result["meta"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(Path(args.out), result)
        print(json.dumps({"done": True, "out": args.out, "suites": [k for k in ("judge_salvaged", "persona", "audio_history") if k in result]}, ensure_ascii=False), flush=True)
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
