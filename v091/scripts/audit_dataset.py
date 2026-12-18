"""Automated quality & anti-leakage audit gate (`v09/docs/02-dataset-policy.md` §7).

Pure NumPy implementation (zero dependency on `scipy` or `sklearn`):
- WAV existence, 16 kHz / float32 format, and strict 0.0% digital zero check
- Train / Val / Eval speaker, domain, and 8-gram zero-overlap check
- Two-sample Kolmogorov-Smirnov test (`SPEAK` vs `LISTEN_gap`, `p >= 0.05`)
- 5-fold speaker-grouped L2 logistic CV ROC-AUC for acoustic & duration shortcuts
- Speaker x Action Cramér's V balance check (`<= 0.08`)
- Exact Gemma 4 tokenizer length (`<= 3,800`) & protocol token integrity check
- Anti-template Hard Blockers T1-T6 (responses), T10 (long monologue provenance) and
  T11 (static scan of the dataset builder); `--text-only` runs just these without WAVs or GGUF
- Random 20-per-category review pack (`review.html` + `*_for_gemini.zip`) generation
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import html
import json
import math
from pathlib import Path
import re
import shutil
import sys
import zipfile

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_ROOT = REPO_ROOT / "v09"
V09_SRC = REPO_ROOT / "v091" / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.llama_engine import Gemma4Tokenizer  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    ALLOWED_DECISION_IDS,
    ALLOWED_EVENT_IDS,
    BOA_ID,
    CONTROL_NAMES,
    EOA_ID,
    EVT_LISTENING,
    EVT_PLAYING,
    TURN_END,
    TURN_START,
    HistoryTurn,
    PromptBuilder,
)

DATA_DIR = V09_ROOT / "data" / "duplex_v1"
AUDIT_JSON_PATH = REPO_ROOT / "v091" / "work" / "duplex_v1_audit.json"
AUDIT_MD_PATH = REPO_ROOT / "v091" / "work" / "duplex_v1_audit.md"
REVIEW_DIR = REPO_ROOT / "v091" / "work" / "duplex_v1_review"
REVIEW_ZIP_PATH = REPO_ROOT / "v091" / "work" / "duplex_v1_review_for_gemini.zip"
MODEL_PATH = Path(r"C:\Users\tsuch\models\gemma-4-12b-it-qat-q4_0.gguf")
BUILDER_PATH = V09_ROOT / "scripts" / "build_duplex_dataset.py"

# Fallback strings the v09 builder wrote whenever it had no real reply.
KNOWN_DUMMY_RESPONSES = (
    "なるほど、そうなんですね。",
    "なるほど、まとめて聞けましたよ。",
    "はい、続けてどうぞ。",
)

_STRIP_TAG_RE = re.compile(r"\[[^\]]+\]|</?(?:slow|fast|soft|whisper|emphasis|forceful)>")
_BANNED_INJECTION_IDS = frozenset({ACT_IDLE, EVT_LISTENING, EVT_PLAYING, ACT_SPEAK, ACT_LISTEN, ACT_YIELD, TURN_START, TURN_END, BOA_ID, EOA_ID})


def ks_2samp_pvalue(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return `(D, two_sided_p)` for two 1-D samples via Stephens asymptotic approximation."""
    x = np.sort(np.asarray(a, dtype=np.float64))
    y = np.sort(np.asarray(b, dtype=np.float64))
    n1, n2 = x.size, y.size
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    pooled = np.concatenate([x, y])
    cdf1 = np.searchsorted(x, pooled, side="right") / float(n1)
    cdf2 = np.searchsorted(y, pooled, side="right") / float(n2)
    d = float(np.max(np.abs(cdf1 - cdf2)))
    if d <= 0.0:
        return 0.0, 1.0
    en = math.sqrt((n1 * n2) / float(n1 + n2))
    z = (en + 0.12 + 0.11 / max(en, 1e-9)) * d
    # Rapidly convergent alternating Kolmogorov series
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * (k * k) * (z * z))
        total += term if (k % 2 == 1) else -term
        if term < 1e-12:
            break
    p = min(1.0, max(0.0, 2.0 * total))
    return round(d, 6), round(p, 6)


def roc_auc_score_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC with average rank handling for ties."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < sorted_s.size:
        j = i + 1
        while j < sorted_s.size and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[y == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 30) -> np.ndarray:
    """Fit L2-regularized logistic regression via damped Newton-Raphson."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.full(d + 1, l2, dtype=np.float64)
    reg[-1] = 1e-6

    for _ in range(max_iter):
        z = np.clip(Xb @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xb.T @ (p - y) + reg * theta
        w = np.maximum(p * (1.0 - p), 1e-8)
        hess = (Xb.T * w) @ Xb + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return theta


def grouped_cv_auc(
    X: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    n_splits: int = 5,
    l2: float = 1.0,
) -> float:
    """Two-sided `max(AUC, 1-AUC)` under speaker-grouped k-fold L2 logistic CV."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if X_arr.shape[0] < 10 or len(np.unique(y_arr)) < 2:
        return 0.5

    uniq_groups = sorted(set(groups))
    k = min(n_splits, len(uniq_groups))
    if k < 2:
        return 0.5
    group_to_fold = {g: idx % k for idx, g in enumerate(uniq_groups)}
    fold_ids = np.asarray([group_to_fold[g] for g in groups], dtype=np.int64)

    oof_scores = np.zeros(y_arr.size, dtype=np.float64)
    valid_mask = np.zeros(y_arr.size, dtype=bool)
    for f in range(k):
        te = fold_ids == f
        tr = ~te
        if not np.any(te) or len(np.unique(y_arr[tr])) < 2:
            continue
        mu = np.mean(X_arr[tr], axis=0)
        sd = np.std(X_arr[tr], axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        X_tr = (X_arr[tr] - mu) / sd
        X_te = (X_arr[te] - mu) / sd
        theta = _fit_logistic_l2(X_tr, y_arr[tr].astype(np.float64), l2=l2)
        logits = np.hstack([X_te, np.ones((X_te.shape[0], 1), dtype=np.float64)]) @ theta
        oof_scores[te] = logits
        valid_mask[te] = True

    if not np.any(valid_mask) or len(np.unique(y_arr[valid_mask])) < 2:
        return 0.5
    auc = roc_auc_score_np(y_arr[valid_mask], oof_scores[valid_mask])
    return round(max(auc, 1.0 - auc), 5)


def cramers_v(speakers: list[str], labels: list[int | str]) -> float:
    """Compute Cramér's V between categorical speaker IDs and labels."""
    if len(speakers) != len(labels) or not speakers:
        return 0.0
    uniq_r = sorted(set(speakers))
    uniq_c = sorted(set(labels))
    if len(uniq_r) <= 1 or len(uniq_c) <= 1:
        return 0.0
    r_idx = {r: i for i, r in enumerate(uniq_r)}
    c_idx = {c: j for j, c in enumerate(uniq_c)}
    obs = np.zeros((len(uniq_r), len(uniq_c)), dtype=np.float64)
    for r, c in zip(speakers, labels):
        obs[r_idx[r], c_idx[c]] += 1.0
    n = float(np.sum(obs))
    if n <= 0.0:
        return 0.0
    row_sum = np.sum(obs, axis=1, keepdims=True)
    col_sum = np.sum(obs, axis=0, keepdims=True)
    exp = (row_sum @ col_sum) / n
    mask = exp > 0.0
    chi2 = float(np.sum(((obs[mask] - exp[mask]) ** 2) / exp[mask]))
    denom = n * float(min(len(uniq_r) - 1, len(uniq_c) - 1))
    return round(math.sqrt(max(0.0, chi2 / denom)), 5) if denom > 0.0 else 0.0


def extract_char_ngrams(text: str, n: int = 8) -> set[str]:
    """Normalize text (stripping tags & whitespace) and extract character `n`-grams."""
    cleaned = _STRIP_TAG_RE.sub("", text or "")
    cleaned = re.sub(r"\s+", "", cleaned).replace("｜", "")
    if len(cleaned) < max(n, 13):
        # Short shared backchannels / stop words (<=12 chars, e.g. なるほどなるほど) are canonical phrases.
        return set()
    return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}


# ---------------------------------------------------------------------------
# Anti-template Hard Blockers (T1-T6, T10): any hit stops training
# ---------------------------------------------------------------------------

_SENTENCE_END_RE = re.compile(r"[。！？!?\n]+")
_QUOTED_RE = re.compile(r"「[^」]*」|『[^』]*』")
_KATAKANA_RE = re.compile(r"[ァ-ヺー]{2,}")
_NUMBER_RE = re.compile(r"[0-9０-９]+(?:[.,．，][0-9０-９]+)*")
_CONTENT_CHAR_RE = re.compile(r"[㐀-鿿ァ-ヺA-Za-z0-9０-９]")
_SKELETON_PUNCT_RE = re.compile(r"[、。！？!?…・「」『』\s]")
_JOIN_SEAM_RE = re.compile(r"(?<=[^\x00-\x7f])[ \t\u3000\n]+(?=[^\x00-\x7f])")
_SLOT = "\x00"


def _plain(text: str) -> str:
    """Drop voice/motion tags so decoration cannot disguise a repeated sentence."""
    return _STRIP_TAG_RE.sub("", text or "").strip()


def _responses(rows: list[dict]) -> list[tuple[dict, str]]:
    out = []
    for r in rows:
        text = str(r.get("response_text") or "").strip()
        if text and not text.startswith("[skip]"):
            out.append((r, text))
    return out


def _check_exact_duplicates(texts: list[str]) -> dict:
    counts = Counter(texts)
    ratio = len(counts) / len(texts) if texts else 1.0
    worst = max(counts.values(), default=0)
    return {
        "pass": worst <= 2 and ratio >= 0.98,
        "n_responses": len(texts),
        "unique_ratio": round(ratio, 4),
        "max_count": worst,
        "examples": [[t, c] for t, c in counts.most_common(5) if c > 2],
    }


def _check_dummy_strings(rows: list[dict]) -> dict:
    dummies = [d.rstrip("。") for d in KNOWN_DUMMY_RESPONSES]

    def _hit(text: str) -> bool:
        compact = re.sub(r"\s+", "", _plain(text))
        return any(d in compact for d in dummies)

    response_ids = [r.get("id") for r, t in _responses(rows) if _hit(t)]
    history_ids = [
        r.get("id") for r in rows if any(_hit(str(h.get("ai_text") or "")) for h in r.get("history") or [])
    ]
    return {
        "pass": not response_ids and not history_ids,
        "response_hits": len(response_ids),
        "history_hits": len(history_ids),
        "examples": (response_ids + history_ids)[:5],
    }


def _check_sentence_reuse(texts: list[str]) -> dict:
    counts: Counter[str] = Counter()
    for t in texts:
        parts = (p.strip() for p in _SENTENCE_END_RE.split(_plain(t)))
        counts.update({p for p in parts if len(p) >= 6})
    offenders = [(s, c) for s, c in counts.most_common() if c >= 3]
    return {"pass": not offenders, "n_reused_sentences": len(offenders), "examples": [list(o) for o in offenders[:5]]}


def _mask_shared_input(text: str, source: str) -> str:
    """Replace content-bearing substrings copied from the input (the filled slot)."""
    out: list[str] = []
    i = 0
    while i < len(text):
        j = i + 1
        while j <= len(text) and text[i:j] in source:
            j += 1
        piece = text[i : j - 1]
        if len(piece) >= 2 and _CONTENT_CHAR_RE.search(piece):
            out.append(_SLOT)
            i = j - 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def response_skeleton(response: str, source: str) -> str:
    """Return the fixed frame of a response with quotes, numbers, katakana and copied words masked."""
    text = _QUOTED_RE.sub(_SLOT, _plain(response))
    text = _mask_shared_input(text, source)
    text = _NUMBER_RE.sub(_SLOT, _KATAKANA_RE.sub(_SLOT, text))
    return re.sub(f"{_SLOT}+", _SLOT, text).replace(_SLOT, "<S>")


def _check_skeletons(rows: list[dict]) -> dict:
    counts: Counter[str] = Counter()
    for r, text in _responses(rows):
        source = " ".join(str(r.get(k) or "") for k in ("text_input", "heard_text", "full_text"))
        skeleton = response_skeleton(text, source)
        # Skeletons with almost no literal text ("<S>ですね！") carry no template evidence.
        if len(_SKELETON_PUNCT_RE.sub("", skeleton.replace("<S>", ""))) >= 8:
            counts[skeleton] += 1
    offenders = [(s, c) for s, c in counts.most_common() if c > 2]
    return {"pass": not offenders, "n_repeated_skeletons": len(offenders), "examples": [list(o) for o in offenders[:5]]}


def _check_near_duplicates(texts: list[str], n: int = 5, threshold: float = 0.7) -> dict:
    """Exact character n-gram Jaccard over all pairs (inverted index, no sampling)."""
    postings: dict[str, list[int]] = defaultdict(list)
    sizes: list[int] = []
    dup_pairs = 0
    for i, text in enumerate(texts):
        compact = re.sub(r"\s+", "", _plain(text))
        grams = {compact[k : k + n] for k in range(max(1, len(compact) - n + 1))}
        shared: Counter[int] = Counter()
        for g in grams:
            shared.update(postings[g])
            postings[g].append(i)
        sizes.append(len(grams))
        dup_pairs += sum(1 for j, c in shared.items() if c / (len(grams) + sizes[j] - c) >= threshold)
    total = len(texts) * (len(texts) - 1) // 2
    ratio = dup_pairs / total if total else 0.0
    return {"pass": ratio <= 0.005, "dup_pairs": dup_pairs, "pair_ratio": round(ratio, 6)}


def _check_affix_boilerplate(texts: list[str]) -> dict:
    report: dict = {"pass": True, "n_responses": len(texts)}
    plain = [_plain(t) for t in texts]
    for name, part in (("prefix10", slice(0, 10)), ("suffix10", slice(-10, None))):
        counts = Counter(t[part] for t in plain if len(t) >= 10)
        affix, top = counts.most_common(1)[0] if counts else ("", 0)
        share = top / len(texts) if texts else 0.0
        report[name] = {"text": affix, "count": top, "share": round(share, 4)}
        # Two occurrences are always tolerated so small splits are not failed by chance.
        if top > 2 and share > 0.02:
            report["pass"] = False
    return report


def _check_long_monologues(rows: list[dict]) -> dict:
    """T10: every `*_long20s` clip must come from exactly one script, with no join seams."""
    bad: list[list[str]] = []
    n_long = 0
    for r in rows:
        if not str(r.get("subtype", "")).endswith("_long20s"):
            continue
        n_long += 1
        meta = r.get("meta") or {}
        ids = r.get("script_ids") or meta.get("script_ids") or []
        single = r.get("script_id") or meta.get("script_id")
        ids = set(ids) | ({single} if single else set())
        if len(ids) > 1:
            bad.append([str(r.get("id")), "multiple script ids"])
        elif _JOIN_SEAM_RE.search(str(r.get("full_text") or "").strip()):
            bad.append([str(r.get("id")), "joined utterances in full_text"])
        elif not ids:
            bad.append([str(r.get("id")), "no script_id (single script unverifiable)"])
    return {"pass": not bad, "n_long20s": n_long, "n_violations": len(bad), "examples": bad[:5]}


def audit_anti_template(rows: list[dict]) -> dict:
    """Run T1-T6 and T10 over dataset records pooled across splits."""
    texts = [t for _, t in _responses(rows)]
    return {
        "T1_exact_duplicates": _check_exact_duplicates(texts),
        "T2_dummy_strings": _check_dummy_strings(rows),
        "T3_sentence_reuse": _check_sentence_reuse(texts),
        "T4_slot_skeletons": _check_skeletons(rows),
        "T5_near_duplicates": _check_near_duplicates(texts),
        "T6_affix_boilerplate": _check_affix_boilerplate(texts),
        "T10_long20s_single_script": _check_long_monologues(rows),
    }


# ---------------------------------------------------------------------------
# T11: static scan for response text synthesised inside a dataset builder
# ---------------------------------------------------------------------------

_JA_CHAR_RE = re.compile(r"[ぁ-ヿ㐀-鿿ｦ-ﾟ]")
_TEXT_SINKS = frozenset({"response_text", "text_input", "ai_text", "ai_reply"})
# Japanese literals under these keys (system prompts, labels) are not responses.
_NEUTRAL_KEYS = frozenset({"system_text", "system_prompt", "subtype", "category", "domain", "split", "speaker", "id"})
# Calls whose result still contains their arguments' text. Other calls (file loads, LLM clients)
# return new data, so a Japanese prompt passed to a generator is not reported.
_PASSTHROUGH_CALLS = frozenset(
    "str list tuple sorted reversed dict set next iter choice choices sample cycle join format copy "
    "items values keys strip lstrip rstrip replace lower upper".split()
)


class _TemplateTaint:
    """Forward taint analysis: does hardcoded Japanese reach a response field?

    Statements are interpreted in order, so reusing a loop variable name does not carry taint
    from an earlier loop. Branches and loop bodies are unioned.
    """

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        # Function summaries keep helpers call-site sensitive: `intrinsic` functions return
        # hardcoded text on their own, `passes` functions only when an argument carries it.
        self.intrinsic: set[str] = set()
        self.passes: set[str] = set()
        self.tainted_params: set[tuple[str, str]] = set()
        self.module_env: set[str] = set()
        self.found: dict[tuple[int, str], str] = {}
        self._returned = False

    # -- expressions -------------------------------------------------------
    def expr(self, node: ast.AST | None, env: set[str]) -> bool:
        if node is None:
            return False
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str) and bool(_JA_CHAR_RE.search(node.value))
        if isinstance(node, ast.Name):
            return node.id in env or node.id in self.module_env
        if isinstance(node, (ast.Subscript, ast.Attribute, ast.Starred, ast.FormattedValue, ast.Await, ast.NamedExpr)):
            return self.expr(node.value, env)
        if isinstance(node, ast.JoinedStr):
            return any(self.expr(v, env) for v in node.values)
        if isinstance(node, ast.BinOp):
            return self.expr(node.left, env) or self.expr(node.right, env)
        if isinstance(node, ast.BoolOp):
            return any(self.expr(v, env) for v in node.values)
        if isinstance(node, ast.IfExp):
            return self.expr(node.body, env) or self.expr(node.orelse, env)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return any(self.expr(v, env) for v in node.elts)
        if isinstance(node, ast.Dict):
            return any(
                self.expr(v, env)
                for k, v in zip(node.keys, node.values)
                if not (isinstance(k, ast.Constant) and k.value in _NEUTRAL_KEYS)
            )
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = set(env)
            for gen in node.generators:
                self.bind(gen.target, gen.iter, inner, iterating=True)
            self._scan_sinks([node.value if isinstance(node, ast.DictComp) else node.elt], inner)
            return self.expr(node.value if isinstance(node, ast.DictComp) else node.elt, inner)
        if isinstance(node, ast.Call):
            return self.call(node, env)
        return False

    def call(self, node: ast.Call, env: set[str]) -> bool:
        func = node.func
        if isinstance(func, ast.Name) and func.id in self.functions:
            args = list(node.args) + [k.value for k in node.keywords]
            return func.id in self.intrinsic or (func.id in self.passes and any(self.expr(a, env) for a in args))
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        owner = func.value if isinstance(func, ast.Attribute) else None
        if name in ("get", "pop", "setdefault"):
            return self.expr(owner, env) or any(self.expr(a, env) for a in node.args[1:])
        if name not in _PASSTHROUGH_CALLS:
            return False
        args = [] if name in ("replace", "strip", "lstrip", "rstrip") else node.args
        return self.expr(owner, env) or any(self.expr(a, env) for a in args)

    # -- bindings ----------------------------------------------------------
    def _mark(self, target: ast.AST, env: set[str]) -> None:
        while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
            target = target.value
        if isinstance(target, ast.Name):
            env.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                self._mark(el, env)

    def _clear(self, target: ast.AST, env: set[str]) -> None:
        if isinstance(target, ast.Name):
            env.discard(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                self._clear(el, env)

    def bind(self, target: ast.AST, value: ast.AST, env: set[str], iterating: bool = False) -> None:
        """Assign taint of `value` to `target`, pairing tuples / zip / enumerate by position."""
        if isinstance(target, (ast.Tuple, ast.List)):
            callee = getattr(value.func, "id", None) if isinstance(value, ast.Call) else None
            if iterating and callee == "zip" and len(value.args) == len(target.elts):
                for t, v in zip(target.elts, value.args):
                    self.bind(t, v, env, iterating=True)
                return
            if iterating and callee == "enumerate" and len(target.elts) == 2:
                self._clear(target.elts[0], env)
                self.bind(target.elts[1], value.args[0], env, iterating=True)
                return
            if not iterating and isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts):
                    self.bind(t, v, env)
                return
        if self.expr(value, env):
            self._mark(target, env)
        else:
            self._clear(target, env)

    # -- sinks -------------------------------------------------------------
    def _report(self, value: ast.AST, sink: str, env: set[str]) -> None:
        # `response_text=r.get("response_text")` moves a record; its origin is reported where written.
        key = None
        if isinstance(value, ast.Call) and getattr(value.func, "attr", "") == "get" and value.args:
            key = value.args[0]
        elif isinstance(value, ast.Subscript):
            key = value.slice
        if isinstance(key, ast.Constant) and key.value == sink:
            return
        if self.expr(value, env):
            synth = any(isinstance(n, (ast.JoinedStr, ast.BinOp)) for n in ast.walk(value))
            self.found[(value.lineno, sink)] = "string synthesis" if synth else "hardcoded Japanese text"

    def _scan_sinks(self, roots: list[ast.AST], env: set[str]) -> None:
        for root in roots:
            for node in ast.walk(root):
                if isinstance(node, ast.keyword) and node.arg in _TEXT_SINKS:
                    self._report(node.value, node.arg, env)
                elif isinstance(node, ast.Dict):
                    for k, v in zip(node.keys, node.values):
                        if isinstance(k, ast.Constant) and k.value in _TEXT_SINKS:
                            self._report(v, k.value, env)
                elif isinstance(node, ast.Call):
                    self._record_call(node, env)

    def _record_call(self, node: ast.Call, env: set[str]) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("append", "extend", "add", "insert"):
            if any(self.expr(a, env) for a in node.args):
                self._mark(func.value, env)
        elif isinstance(func, ast.Name) and func.id in self.functions:
            params = self.functions[func.id].args
            names = [a.arg for a in params.posonlyargs + params.args]
            for param, arg in list(zip(names, node.args)) + [(k.arg, k.value) for k in node.keywords if k.arg]:
                if self.expr(arg, env):
                    self.tainted_params.add((func.id, param))

    # -- statements --------------------------------------------------------
    def block(self, stmts: list[ast.stmt], env: set[str]) -> set[str]:
        for st in stmts:
            env = self.statement(st, env)
        return env

    def _loop(self, body: list[ast.stmt], env: set[str], enter) -> set[str]:
        while True:
            inner = set(env)
            enter(inner)
            merged = env | self.block(body, inner)
            if merged == env:
                return env
            env = merged

    def statement(self, st: ast.stmt, env: set[str]) -> set[str]:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return env
        if isinstance(st, (ast.For, ast.AsyncFor)):
            self._scan_sinks([st.iter], env)
            env = self._loop(st.body, env, lambda e: self.bind(st.target, st.iter, e, iterating=True))
            return self.block(st.orelse, env)
        if isinstance(st, ast.While):
            return self.block(st.orelse, self._loop(st.body, env, lambda _e: None))
        if isinstance(st, ast.If):
            self._scan_sinks([st.test], env)
            return self.block(st.body, set(env)) | self.block(st.orelse, set(env))
        if isinstance(st, ast.Try):
            out = self.block(st.body, set(env))
            for handler in st.handlers:
                out |= self.block(handler.body, set(env | out))
            return self.block(st.finalbody, self.block(st.orelse, out))
        if isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                self._scan_sinks([item.context_expr], env)
                if item.optional_vars is not None:
                    self.bind(item.optional_vars, item.context_expr, env)
            return self.block(st.body, env)
        if isinstance(st, ast.Match):
            out = set(env)
            for case in st.cases:
                out |= self.block(case.body, set(env))
            return out

        value = getattr(st, "value", None)
        if value is not None:
            self.expr(value, env)  # visits comprehensions before sink scanning
        self._scan_sinks([st], env)
        if isinstance(st, (ast.Assign, ast.AnnAssign)) and value is not None:
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            for target in targets:
                key = getattr(target, "id", None)
                if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                    key = target.slice.value
                if key in _TEXT_SINKS:
                    self._report(value, key, env)
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    # Writing one element cannot make the rest of the container clean.
                    if self.expr(value, env):
                        self._mark(target, env)
                else:
                    self.bind(target, value, env)
        elif isinstance(st, ast.AugAssign) and self.expr(value, env):
            self._mark(st.target, env)
        elif isinstance(st, ast.Return) and self.expr(value, env):
            self._returned = True
        return env

    def _returns_taint(self, name: str, params_tainted: bool) -> bool:
        f = self.functions[name]
        args = f.args.posonlyargs + f.args.args + f.args.kwonlyargs
        env = {a.arg for a in args if params_tainted or (name, a.arg) in self.tainted_params}
        self._returned = False
        self.block(f.body, env)
        return self._returned

    def solve(self) -> None:
        self.module_env = self.block(self.tree.body, set())
        before = None
        while before != (len(self.intrinsic), len(self.passes)):
            before = (len(self.intrinsic), len(self.passes))
            for name in self.functions:
                saved, self.tainted_params = self.tainted_params, set()
                if self._returns_taint(name, params_tainted=False):
                    self.intrinsic.add(name)
                elif self._returns_taint(name, params_tainted=True):
                    self.passes.add(name)
                self.tainted_params = saved
        # Summaries are stable; now follow real call sites and keep only their findings.
        self.found, self.tainted_params = {}, set()
        before_params = -1
        while before_params != len(self.tainted_params):
            before_params = len(self.tainted_params)
            self.module_env = self.block(self.tree.body, set())
            for name in self.functions:
                self._returns_taint(name, params_tainted=False)

    def sinks(self) -> list[dict]:
        return [{"line": line, "sink": sink, "reason": why} for (line, sink), why in sorted(self.found.items())]


def scan_builder_source(source: str, filename: str = "<builder>") -> list[dict]:
    """T11: list places where a builder writes hardcoded or template-built Japanese into a response."""
    taint = _TemplateTaint(ast.parse(source, filename=filename))
    taint.solve()
    return taint.sinks()


def audit_builder(path: Path = BUILDER_PATH) -> dict:
    """T11 as a blocker; a builder that cannot be read fails closed."""
    if not path.exists():
        return {"pass": False, "error": f"builder not found: {path}", "violations": []}
    violations = scan_builder_source(path.read_text(encoding="utf-8"), str(path))
    return {"pass": not violations, "path": str(path), "n_violations": len(violations), "violations": violations}


def _load_split(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_review_pack(all_rows: list[dict], seed: int = 20261213) -> tuple[int, float]:
    if REVIEW_DIR.exists():
        shutil.rmtree(REVIEW_DIR)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        if r.get("audio_path"):
            by_group[f"{r['category']}_{r.get('subtype', 'base')}"].append(r)

    picked: list[dict] = []
    for grp in sorted(by_group):
        items = by_group[grp]
        idx = rng.choice(len(items), size=min(20, len(items)), replace=False)
        for k, i in enumerate(sorted(idx)):
            r = dict(items[int(i)])
            clip_id = f"{grp}_{k:02d}"
            src_wav = V09_ROOT / r["audio_path"]
            y, sr = sf.read(src_wav, dtype="float32")
            rel_listen = f"wavs_listen/{grp}/{clip_id}.wav"
            dsp.save_wav_pcm16(REVIEW_DIR / rel_listen, np.asarray(y, dtype=np.float32))
            r["review_id"] = clip_id
            r["wav_listen"] = rel_listen
            picked.append(r)

    (REVIEW_DIR / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in picked) + "\n",
        encoding="utf-8",
    )

    tr_rows_html = []
    for r in picked:
        m = r.get("meta") or {}
        act = CONTROL_NAMES.get(int(r["action_id"]), str(r["action_id"]))
        info = f"sp={m.get('speech_dur_ms', 0)}ms / lead={m.get('lead_in_ms', 0)}ms / tail={m.get('measured_pause_ms', 0)}ms"
        txt = html.escape(r.get("heard_text") or r.get("text_input") or "")
        resp = html.escape(r.get("response_text") or "")
        tr_rows_html.append(
            f'<tr data-id="{html.escape(r["review_id"])}">'
            f'<td><code>{html.escape(r["review_id"])}</code><div style="font-size:11px;color:#666">{html.escape(r["split"])} / {html.escape(r["speaker"])}</div></td>'
            f'<td><strong>{html.escape(act)}</strong></td>'
            f'<td style="font-size:12px">{html.escape(info)}</td>'
            f'<td><audio controls preload="none" src="{html.escape(r["wav_listen"])}"></audio></td>'
            f'<td><div>{txt}</div><div style="font-size:11px;color:#444">{resp}</div></td>'
            f'</tr>'
        )
    html_doc = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>v09 duplex_v1 監査レビューパック</title>
<style>body{{font-family:sans-serif;margin:20px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:6px;text-align:left}}audio{{width:240px}}</style>
</head><body><h2>v09 duplex_v1 監査レビュー（各サブタイプ最大20本 / 計{len(picked)}本）</h2>
<table><thead><tr><th>ID</th><th>判定</th><th>波形指標</th><th>音声</th><th>発話 / 応答</th></tr></thead>
<tbody>{"".join(tr_rows_html)}</tbody></table></body></html>"""
    (REVIEW_DIR / "review.html").write_text(html_doc, encoding="utf-8")

    summary_lines = [
        f"# duplex_v1 抜き取りレビューパック（計 {len(picked)} 本）",
        "",
        "各カテゴリ・サブタイプから最大 20 本ずつ無作為抽出した 16 kHz PCM16 WAV です。",
    ]
    (REVIEW_DIR / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (REVIEW_DIR / "REVIEW_PROMPT.md").write_text(
        f"# Web Gemini Task 検品依頼\n\n`manifest.jsonl` と `wavs_listen/` 全 {len(picked)} 本を確認し、"
        "「3文字ぶつ切りYIELD」「完結文なのにLISTEN」「再生中声漏れ明瞭」「音割れ/途切れ」が無いか報告してください。\n",
        encoding="utf-8",
    )

    files = [
        REVIEW_DIR / "REVIEW_PROMPT.md",
        REVIEW_DIR / "summary.md",
        REVIEW_DIR / "manifest.jsonl",
        REVIEW_DIR / "review.html",
    ]
    files.extend(sorted((REVIEW_DIR / "wavs_listen").rglob("*.wav")))
    REVIEW_ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(REVIEW_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            zf.write(f, arcname=str(f.relative_to(REVIEW_DIR)).replace("\\", "/"))
    return len(files), REVIEW_ZIP_PATH.stat().st_size / (1024.0 * 1024.0)


def run_text_audit(data_dir: Path = DATA_DIR, builder: Path = BUILDER_PATH) -> tuple[dict, bool]:
    """Run only the anti-template blockers (no WAVs, no tokenizer)."""
    rows = [r for sp in ("train", "val", "eval") for r in _load_split(data_dir / f"{sp}.jsonl")]
    if not rows:
        raise RuntimeError(f"No dataset records found under {data_dir}")
    checks = {**audit_anti_template(rows), "T11_builder_static_scan": audit_builder(builder)}
    ok = all(c["pass"] for c in checks.values())
    return {"n_records": len(rows), "all_pass": ok, "anti_template": checks}, ok


# ---------------------------------------------------------------------------
# Head-training manifest (`v091/train/head/manifest.py` -> manifest.jsonl)
# ---------------------------------------------------------------------------

RAIL_DATA_DIR = REPO_ROOT / "v091" / "rail" / "data"
V09_EVAL_V2_PATH = V09_ROOT / "data" / "duplex_v2" / "eval_v2.jsonl"
PREV_BACKCHANNEL_DIR = REPO_ROOT / "v091_prev" / "work" / "backchannel"
MANIFEST_REQUIRED_KEYS = frozenset(
    {"id", "src", "kind", "audio", "split", "speaker", "text", "lead_ms", "end_ms", "reply", "n_ticks", "history"}
)
_TICK_MS = 240.0
_SPEAK_DELAY_MS = 240.0


# Why a closed list and not a morphological analyser: none is installed in the venv (fugashi / janome / sudachi are
# absent). An 8-gram is "ending only" when it is hiragana and punctuation alone and tiles completely into these
# particles, auxiliaries and inflection endings. Anything else (kanji, katakana, Latin, digits, or a hiragana
# stem such as `おけ` or `ありがとう`) counts as content, so the check can only err towards failing.
_FUNCTION_MORPHEMES = (
    "しまいました", "ちゃった", "ちゃって", "ちゃう", "ちゃっ", "しまい", "しまっ", "しまう", "しまった", "ました", "ません",
    "ている", "ていた", "ており", "ですよ", "ですね", "んだよ", "んです", "ませ", "でし", "だっ", "だろ", "かも", "かな",
    "けれど", "けど", "から", "まで", "より", "だけ", "しか", "ので", "のに", "たい", "たく", "たり", "たら", "って", "ちゃ",
    "ます", "です", "いる", "てる", "てた", "とく", "とい", "ない", "なかっ", "かっ", "れる", "せる", "よう",
    "て", "た", "だ", "で", "ん", "の", "は", "が", "を", "に", "へ", "と", "も", "や", "か", "ね", "よ", "な", "さ", "わ", "ぞ",
    "ぜ", "し", "ま", "す", "い", "る", "れ", "ら", "せ", "ず", "ぬ", "っ", "う", "く", "ば",
)
_FUNCTION_SORTED = sorted(_FUNCTION_MORPHEMES, key=len, reverse=True)
_GRAM_IGNORED_RE = re.compile(r"[、。，．！？!?…・「」『』（）()\s~〜ー]+")
_HIRAGANA_ONLY_RE = re.compile(r"^[ぁ-ゖ]*$")


def is_ending_only_gram(gram: str) -> bool:
    """Whether an n-gram is made only of particles, auxiliaries and endings (no content word)."""
    body = _GRAM_IGNORED_RE.sub("", gram)
    if not _HIRAGANA_ONLY_RE.match(body):
        return False
    tiled = [False] * (len(body) + 1)
    tiled[0] = True
    for i in range(len(body)):
        if tiled[i]:
            for m in _FUNCTION_SORTED:
                if body.startswith(m, i):
                    tiled[i + len(m)] = True
    return tiled[len(body)]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _walk_values(obj, key: str):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from _walk_values(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_values(v, key)


def rail_eval_index(
    rail_dir: Path = RAIL_DATA_DIR,
    v09_eval: Path = V09_EVAL_V2_PATH,
    prev_dir: Path = PREV_BACKCHANNEL_DIR,
) -> dict:
    """Speakers, sentences and audio SHA-256 of everything under `rail/data` (the evaluation side)."""
    hashes: set[str] = set()
    texts: set[str] = set()
    speakers: set[str] = set()
    ids: dict[str, set[str]] = {}
    for f in sorted(rail_dir.glob("*.jsonl")):
        rows = _read_jsonl(f)
        ids[f.stem] = {str(r.get("id")) for r in rows}
        for r in rows:
            for key in ("audio_sha256", "mic_sha256"):
                hashes.update(_walk_values(r, key))
            for key in ("text", "ai_text"):
                texts.update(t for t in _walk_values(r, key) if t.strip())
    unresolved = 0
    if prev_dir.is_dir():  # talks_test: speaker and sentence live in the clip tables of the raw data
        test_ids = ids.get("talks_test", set())
        for clips in prev_dir.glob("*/clips.jsonl"):
            for r in _read_jsonl(clips):
                if r["id"] in test_ids:
                    speakers.add(r["speaker"])
                    texts.add(r["audio_text"])
    if v09_eval.is_file():
        want = ids.get("eval_v2", set())
        seen = set()
        for r in _read_jsonl(v09_eval):
            if r["id"] in want:
                seen.add(r["id"])
                if r.get("speaker") != "ambient":
                    speakers.add(r["speaker"])
                if r.get("full_text"):
                    texts.add(r["full_text"])
                for h in r.get("history") or []:
                    texts.update(t for t in (h.get("user_text"), h.get("ai_text")) if t)
        unresolved = len(want - seen)
    return {"hashes": hashes, "texts": texts, "speakers": speakers, "unresolved_eval_ids": unresolved}


def _manifest_responses(rows: list[dict]) -> list[dict]:
    """Replies in the manifest histories, once per distinct (user, reply) pair (windows overlap between clips)."""
    seen: set[tuple[str, str]] = set()
    out = []
    for r in rows:
        for i, (user, ai) in enumerate(r.get("history") or []):
            if (user, ai) not in seen:
                seen.add((user, ai))
                out.append({"id": f"{r['id']}#h{i}", "response_text": ai, "text_input": user})
    return out


def _check_manifest_schema(rows: list[dict], root: Path) -> dict:
    bad, missing_files = [], []
    ids = [r.get("id") for r in rows]
    for r in rows:
        if MANIFEST_REQUIRED_KEYS - r.keys():
            bad.append(r.get("id"))
        elif not (root / r["audio"]).is_file():
            missing_files.append(r["id"])
    dup_ids = len(ids) - len(set(ids))
    return {
        "pass": bool(rows) and not bad and not missing_files and not dup_ids,
        "n_rows": len(rows),
        "bad_rows": bad[:5],
        "missing_audio": missing_files[:5],
        "n_missing_audio": len(missing_files),
        "duplicate_ids": dup_ids,
    }


def _check_label_reachability(rows: list[dict]) -> dict:
    """A reply-worthy clip must have room for at least one SPEAK tick (speech end + delay inside the clip)."""
    bad = [
        r["id"]
        for r in rows
        if r["reply"] and r["end_ms"] is not None and (r["n_ticks"]) * _TICK_MS < r["end_ms"] + _SPEAK_DELAY_MS
    ]
    return {"pass": not bad, "n_reply_clips_without_speak_tick": len(bad), "examples": bad[:5]}


def _check_manifest_leakage(rows: list[dict], root: Path, ev: dict) -> dict:
    spk = sorted({r["speaker"] for r in rows if r["speaker"] in ev["speakers"]})
    txt = sorted({r["text"] for r in rows if r["text"] and r["text"] in ev["texts"]})
    ev_grams: set[str] = set()
    for t in ev["texts"]:
        ev_grams |= extract_char_ngrams(t)
    gram_hits, ending_only = set(), 0
    for r in rows:
        shared = extract_char_ngrams(r["text"]) & ev_grams if r["text"] else set()
        content = {g for g in shared if not is_ending_only_gram(g)}
        ending_only += len(shared) - len(content)
        if content:
            gram_hits.add(r["id"])
    gram_hits = sorted(gram_hits)
    import hashlib

    hit_audio = []
    for r in rows:
        p = root / r["audio"]
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() in ev["hashes"]:
            hit_audio.append(r["id"])
    return {
        "pass": not (spk or txt or gram_hits or hit_audio),
        "speaker_overlap": len(spk),
        "sentence_overlap": len(txt),
        "ngram8_overlap_clips": len(gram_hits),
        "ngram8_ending_only_ignored": ending_only,
        "audio_sha256_overlap": len(hit_audio),
        "examples": {"speakers": spk[:5], "texts": txt[:3], "ngram_ids": gram_hits[:5], "audio_ids": hit_audio[:5]},
        "n_eval_speakers": len(ev["speakers"]),
        "n_eval_texts": len(ev["texts"]),
        "n_eval_hashes": len(ev["hashes"]),
        "unresolved_eval_ids": ev["unresolved_eval_ids"],
    }


def manifest_meaning_sample(rows: list[dict], n: int = 20, seed: int = 20261213) -> list[dict]:
    """Seeded sample for a human / Gemini check that the text fits the clip (not a pass/fail check)."""
    import random

    rng = random.Random(seed)
    out = []
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[f"{r['src']}/{r['kind']}"].append(r)
    kinds = sorted(by_kind)
    for i in range(n):
        pool = by_kind[kinds[i % len(kinds)]]
        r = pool[rng.randrange(len(pool))]
        hist = r.get("history") or []
        out.append({
            "id": r["id"], "kind": f"{r['src']}/{r['kind']}", "reply": r["reply"], "audio": r["audio"],
            "text": r["text"][:80], "last_history": hist[-1] if hist else None,
        })
    return out


def audit_manifest(
    rows: list[dict],
    root: Path = REPO_ROOT,
    ev: dict | None = None,
    sample: int = 20,
) -> tuple[dict, bool]:
    """Anti-template blockers (same thresholds as T1-T6), leakage and label checks over a head manifest."""
    ev = ev if ev is not None else rail_eval_index()
    checks: dict[str, dict] = {"M0_schema": _check_manifest_schema(rows, root)}
    if not checks["M0_schema"]["pass"] and any(MANIFEST_REQUIRED_KEYS - r.keys() for r in rows):
        return {"n_records": len(rows), "all_pass": False, "checks": checks}, False
    utterances = [
        {"id": r["id"], "response_text": r["text"], "text_input": ""} for r in rows if r["text"].strip()
    ]
    for name, pool in (("U", utterances), ("R", _manifest_responses(rows))):
        if pool:
            checks.update({f"{name}_{k}": v for k, v in audit_anti_template(pool).items()})
    checks["M1_label_reachability"] = _check_label_reachability(rows)
    checks["M2_no_overlap_with_rail_data"] = _check_manifest_leakage(rows, root, ev)
    ok = all(c["pass"] for c in checks.values())
    return {
        "n_records": len(rows), "all_pass": ok, "n_utterances": len(utterances),
        "n_responses": len(_manifest_responses(rows)), "checks": checks,
        "meaning_sample": manifest_meaning_sample(rows, sample) if rows and sample else [],
    }, ok


def run_manifest_audit(path: Path, root: Path = REPO_ROOT, sample: int = 20) -> tuple[dict, bool]:
    return audit_manifest(_read_jsonl(path), root=root, sample=sample)


# ---------------------------------------------------------------------------
# Gemini Task scripts (G4-G8): the 7 jsonl files of `train/gemini_task/PROMPT_all.md`
# ---------------------------------------------------------------------------

SCRIPT_SETS = {
    "all": ("g8_decl", "g8_wait", "g4_talks", "g5_scenes", "g6_scenes", "g7_barge", "g7_backchannel"),
    "more": ("m5_stay_think", "m5_speak_wait", "m4_talks_eval_style", "m7_barge", "m7_backchannel"),
}
SCRIPT_FILES = SCRIPT_SETS["all"]
_TALK_FILES = ("g4_talks", "m4_talks_eval_style")
_SCENE_FILES = ("g5_scenes", "m5_stay_think", "m5_speak_wait")
_BARGE_FILES = ("g7_barge", "m7_barge")
_BC_FILES = ("g7_backchannel", "m7_backchannel")


def _script_rows(folder: Path, name: str) -> list[dict]:
    p = folder / f"{name}.jsonl"
    return _read_jsonl(p) if p.is_file() else []


def _script_pools(folder: Path) -> dict[str, list[dict]]:
    """Spoken texts per file and role, as rows the T1-T6 checks read (`response_text`)."""
    def pool(items: list[tuple[str, str]]) -> list[dict]:
        return [{"id": i, "response_text": t, "text_input": ""} for i, t in items if t and t.strip()]

    pools: dict[str, list[dict]] = {}
    for n in ("g8_decl", "g8_wait"):
        pools[n] = pool([(r["id"], r.get("text", "")) for r in _script_rows(folder, n)])
    for n in _TALK_FILES:
        pools[n] = pool([(r["id"], "".join(x.get("text", "") for x in r.get("segments", []))) for r in _script_rows(folder, n)])
    for n in _SCENE_FILES:
        rows = _script_rows(folder, n)
        for exp in ("speak", "stay"):
            pools[f"{n}_{exp}"] = pool([
                (f"{r['id']}#{i}", h.get("text", "")) for r in rows if r.get("expect") == exp
                for i, h in enumerate(r.get("history", []))
            ] + [(f"{r['id']}#f", r.get("user_final", "")) for r in rows if r.get("expect") == exp])
    rows = _script_rows(folder, "g6_scenes")
    for exp in ("continue", "stay"):
        pools[f"g6_{exp}"] = pool([
            (f"{r['id']}#{i}", h.get("text", "")) for r in rows if r.get("expect") == exp
            for i, h in enumerate(r.get("history", []))
        ])
    for n in _BARGE_FILES:
        rows = _script_rows(folder, n)
        pools[f"{n}_ai"] = pool([(r["id"], "".join(r.get("ai_segments", []))) for r in rows])
        pools[f"{n}_user"] = pool([(r["id"], r.get("user_text", "")) for r in rows])
    for n in _BC_FILES:
        pools[f"{n}_ai"] = pool([(r["id"], "".join(r.get("ai_segments", []))) for r in _script_rows(folder, n)])
    return {k: v for k, v in pools.items() if v}


def _check_script_leakage(pools: dict[str, list[dict]], ev: dict) -> dict:
    """Sentences and content 8-grams shared with `rail/data` (the evaluation side)."""
    ev_grams: set[str] = set()
    for t in ev["texts"]:
        ev_grams |= extract_char_ngrams(t)
    sent, gram_hits, ending_only = [], [], 0
    for name, rows in pools.items():
        for r in rows:
            t = r["response_text"]
            if t in ev["texts"]:
                sent.append(r["id"])
            shared = extract_char_ngrams(t) & ev_grams
            content = {g for g in shared if not is_ending_only_gram(g)}
            ending_only += len(shared) - len(content)
            if content:
                gram_hits.append(r["id"])
    return {
        "pass": not (sent or gram_hits),
        "sentence_overlap": len(sent),
        "ngram8_overlap_texts": len(gram_hits),
        "ngram8_ending_only_ignored": ending_only,
        "examples": {"sentences": sent[:5], "ngram_ids": gram_hits[:5]},
        "n_eval_texts": len(ev["texts"]),
    }


def _check_script_cross(folder: Path) -> dict:
    """The same sentence must not serve two roles (g7/m7 barge vs backchannel AI text; g8 decl vs wait)."""
    def ai(names) -> set[str]:
        return {"".join(r.get("ai_segments", [])) for n in names for r in _script_rows(folder, n)}

    def txt(n: str) -> set[str]:
        return {r.get("text", "") for r in _script_rows(folder, n)}

    barge, bc = ai(_BARGE_FILES), ai(_BC_FILES)
    decl, wait = txt("g8_decl"), txt("g8_wait")
    stem = {d.rstrip("。！") for d in decl}
    stem_hits = [w for w in wait if w.rstrip("、") in stem]
    return {
        "pass": not (barge & bc or decl & wait or stem_hits),
        "g7_shared_ai_texts": len(barge & bc),
        "g8_shared_texts": len(decl & wait),
        "g8_wait_is_decl_minus_ending": len(stem_hits),
    }


def _check_script_prior(pools: dict[str, list[dict]], prior: list[Path], n: int = 12) -> dict:
    """Sentences and content n-grams (default 12) that already appear in earlier received scripts."""
    def grams(text: str) -> set[str]:
        t = re.sub(r"[、。！？\s]", "", text)
        return {t[i : i + n] for i in range(len(t) - n + 1)}

    seen_texts: set[str] = set()
    seen: set[str] = set()
    for pr in prior:
        for rows in _script_pools(pr).values():
            for r in rows:
                seen_texts.add(r["response_text"])
                seen |= {g for g in grams(r["response_text"]) if not is_ending_only_gram(g)}
    hits = sorted({
        r["id"].split("#")[0] for rows in pools.values() for r in rows
        if r["response_text"] in seen_texts or any(g in seen for g in grams(r["response_text"]) if not is_ending_only_gram(g))
    })
    return {"pass": not hits, "n_rows": len(hits), "ids": hits[:200]}


def audit_scripts(folder: Path, ev: dict | None = None, prior: list[Path] | None = None) -> tuple[dict, bool]:
    """Anti-template blockers (T1-T6 per file and role), evaluation overlap and cross-file reuse.

    `prior`: folders of earlier received scripts. A sentence or a 12-gram (punctuation ignored, not only endings)
    copied from them fails S3. The bar is 12, not 8: the same collocations recur across scripts of one domain.
    """
    ev = dict(ev if ev is not None else rail_eval_index())
    pools = _script_pools(folder)
    in_use = [ns for ns in SCRIPT_SETS.values() if any((folder / f"{n}.jsonl").is_file() for n in ns)] or [SCRIPT_FILES]
    missing = [n for ns in in_use for n in ns if not (folder / f"{n}.jsonl").is_file()]
    checks: dict[str, dict] = {"S0_files": {"pass": not missing, "missing": missing}}
    for name, rows in pools.items():
        if rows:
            checks[name] = {"n": len(rows), **{k: v for k, v in audit_anti_template(rows).items()}}
    checks["S1_no_overlap_with_rail_data"] = _check_script_leakage(pools, ev)
    checks["S2_cross_file_reuse"] = _check_script_cross(folder)
    if prior:
        checks["S3_no_copy_of_prior_scripts"] = _check_script_prior(pools, prior)
    ok = all(
        c["pass"] if "pass" in c else all(v["pass"] for k, v in c.items() if isinstance(v, dict) and "pass" in v)
        for c in checks.values()
    )
    return {"folder": str(folder), "all_pass": ok, "checks": checks}, ok


def run_audit(
    data_dir: Path = DATA_DIR, export_review: bool = True, builder: Path = BUILDER_PATH
) -> tuple[dict, bool]:
    """Run every §7 Hard Blocker & Diagnostic check across `train`, `val`, and `eval`."""
    splits = {sp: _load_split(data_dir / f"{sp}.jsonl") for sp in ("train", "val", "eval")}
    all_rows = [r for sp in ("train", "val", "eval") for r in splits[sp]]
    if not all_rows:
        raise RuntimeError(f"No dataset records found under {data_dir}")

    # 1. WAV integrity & digital zero check (main clip + async_asr history clips)
    missing_wavs = 0
    bad_format = 0
    zero_violators = 0
    max_zero_ratio = 0.0
    for r in all_rows:
        ap = r.get("audio_path")
        if ap:
            wp = V09_ROOT / ap
            if not wp.exists():
                missing_wavs += 1
            else:
                info = sf.info(wp)
                if info.samplerate != dsp.SAMPLE_RATE or info.channels != 1 or info.frames == 0:
                    bad_format += 1
                y, _ = sf.read(wp, dtype="float32")
                zr = dsp.digital_zero_ratio(y)
                max_zero_ratio = max(max_zero_ratio, zr)
                if zr > 0.0:
                    zero_violators += 1
        for h in r.get("history") or []:
            h_toks = h.get("user_audio_n_tokens")
            if h_toks is None:
                continue
            hap = h.get("user_audio_path")
            if not hap:
                missing_wavs += 1
                continue
            hwp = V09_ROOT / hap
            if not hwp.exists():
                missing_wavs += 1
                continue
            hinfo = sf.info(hwp)
            if (
                hinfo.samplerate != dsp.SAMPLE_RATE
                or hinfo.channels != 1
                or hinfo.frames == 0
                or ((hinfo.frames + dsp.FRAME_SAMPLES - 1) // dsp.FRAME_SAMPLES) != int(h_toks)
            ):
                bad_format += 1
            hy, _ = sf.read(hwp, dtype="float32")
            hzr = dsp.digital_zero_ratio(hy)
            max_zero_ratio = max(max_zero_ratio, hzr)
            if hzr > 0.0:
                zero_violators += 1

    # 2. Split isolation: speakers, domains, 8-grams
    sp_speakers = {
        sp: {r["speaker"] for r in splits[sp] if r.get("speaker") not in ("ambient", "text_chat", "", None)}
        for sp in splits
    }
    spk_overlap = (
        len(sp_speakers["train"] & sp_speakers["val"])
        + len(sp_speakers["train"] & sp_speakers["eval"])
        + len(sp_speakers["val"] & sp_speakers["eval"])
    )

    ignored_domains = {"tofulive", "ambient", "backchannel_stop", "", None}
    sp_domains = {
        sp: {r["domain"] for r in splits[sp] if r.get("domain") not in ignored_domains}
        for sp in splits
    }
    dom_overlap = (
        len(sp_domains["train"] & sp_domains["val"])
        + len(sp_domains["train"] & sp_domains["eval"])
        + len(sp_domains["val"] & sp_domains["eval"])
    )

    sp_grams: dict[str, set[str]] = {}
    for sp, rows in splits.items():
        grams: set[str] = set()
        for r in rows:
            fields = ("full_text", "heard_text", "text_input", "response_text") if r.get("category") == "tofulive" else ("full_text", "heard_text", "text_input")
            for field in fields:
                val = r.get(field) or ""
                if val:
                    grams |= extract_char_ngrams(val, n=8)
        sp_grams[sp] = grams
    gram_overlap = (
        len(sp_grams["train"] & sp_grams["val"])
        + len(sp_grams["train"] & sp_grams["eval"])
        + len(sp_grams["val"] & sp_grams["eval"])
    )

    # 3. SPEAK vs LISTEN_gap 160-600ms KS test
    train_speak_160_600 = np.asarray(
        [
            r["meta"]["measured_pause_ms"]
            for r in splits["train"]
            if r["action_id"] == ACT_SPEAK
            and r.get("evt_id") == EVT_LISTENING
            and r.get("audio_path")
            and 160.0 <= float((r.get("meta") or {}).get("target_pause_ms", -1.0)) <= 600.0
        ],
        dtype=np.float64,
    )
    train_gap = np.asarray(
        [
            r["meta"]["measured_pause_ms"]
            for r in splits["train"]
            if r.get("subtype") in ("listen_gap_v5", "listen_gap_slice")
        ],
        dtype=np.float64,
    )
    ks_d, ks_p = ks_2samp_pvalue(train_speak_160_600, train_gap)

    # 4. Acoustic shortcut AUC (lead_in_ms, snr_db, tail_rms_db)
    def _ac_features(sub_a: list[dict], sub_b: list[dict]) -> float:
        rows = sub_a + sub_b
        y = np.asarray([1] * len(sub_a) + [0] * len(sub_b), dtype=np.int64)
        X = np.asarray(
            [
                [
                    float(r["meta"]["lead_in_ms"]),
                    float(r["meta"]["snr_db"]),
                    float(r["meta"]["tail_rms_db"]),
                ]
                for r in rows
            ],
            dtype=np.float64,
        )
        grps = [str(r["speaker"]) for r in rows]
        return grouped_cv_auc(X, y, grps, n_splits=5)

    speak_rows = [r for r in splits["train"] if r["action_id"] == ACT_SPEAK and r.get("evt_id") == EVT_LISTENING and r.get("audio_path")]
    gap_rows = [r for r in splits["train"] if r.get("subtype") in ("listen_gap_v5", "listen_gap_slice")]
    ac_auc_speak_gap = _ac_features(speak_rows, gap_rows)

    yield_rows = [r for r in splits["train"] if r.get("evt_id") == EVT_PLAYING and r["action_id"] == ACT_YIELD]
    play_listen_rows = [r for r in splits["train"] if r.get("evt_id") == EVT_PLAYING and r["action_id"] == ACT_LISTEN]
    ac_auc_yield_play = _ac_features(yield_rows, play_listen_rows)

    # 5. YIELD vs PLAYING-LISTEN duration shortcut CV AUC (speech_dur_ms, total_ms)
    y_dur = np.asarray([1] * len(yield_rows) + [0] * len(play_listen_rows), dtype=np.int64)
    X_dur = np.asarray(
        [[float(r["meta"]["speech_dur_ms"]), float(r["meta"]["total_ms"])] for r in (yield_rows + play_listen_rows)],
        dtype=np.float64,
    )
    grps_dur = [str(r["speaker"]) for r in (yield_rows + play_listen_rows)]
    dur_auc_yield_play = grouped_cv_auc(X_dur, y_dur, grps_dur, n_splits=5)

    # 6. Speaker x Label Cramér's V (real human speech samples only; excludes ambient & text_chat)
    _non_human = {"ambient", "text_chat", "", None}
    human_train = [
        r
        for r in splits["train"]
        if r.get("audio_path") and r.get("evt_id") is not None and r.get("speaker") not in _non_human
    ]
    cv_train = cramers_v([r["speaker"] for r in human_train], [int(r["action_id"]) for r in human_train])
    human_all = [
        r
        for r in all_rows
        if r.get("audio_path") and r.get("evt_id") is not None and r.get("speaker") not in _non_human
    ]
    cv_all = cramers_v([r["speaker"] for r in human_all], [int(r["action_id"]) for r in human_all])

    # 7. Token length <= 3800 & protocol token integrity
    over_len = 0
    max_tok_len = 0
    bad_ctrl_ids = 0
    injection_leaks = 0
    with Gemma4Tokenizer(MODEL_PATH, require_patched=False) as tok:
        pb = PromptBuilder(tok.tokenize)
        for r in all_rows:
            if int(r["action_id"]) not in ALLOWED_DECISION_IDS:
                bad_ctrl_ids += 1
            if r.get("evt_id") is not None and int(r["evt_id"]) not in ALLOWED_EVENT_IDS:
                bad_ctrl_ids += 1
            hist = [
                HistoryTurn(
                    user_text=h.get("user_text"),
                    user_audio_n_tokens=h.get("user_audio_n_tokens"),
                    ai_text=h.get("ai_text", ""),
                    evt_id=int(h.get("evt_id", EVT_LISTENING)),
                )
                for h in r.get("history", [])
            ]
            if r.get("evt_id") is not None:
                seq, _, _ = pb.build_training_sequence_ids(
                    system_text=r["system_text"],
                    history=hist,
                    evt_id=int(r["evt_id"]),
                    audio_n_tokens=int(r["audio_n_tokens"]),
                    action_id=int(r["action_id"]),
                    response_text=r.get("response_text", ""),
                )
            else:
                seq, _, _ = pb.build_text_sft_sequence_ids(
                    system_text=r["system_text"],
                    history=hist,
                    user_text=r["text_input"],
                    response_text=r.get("response_text", ""),
                )
            tlen = len(seq)
            max_tok_len = max(max_tok_len, tlen)
            if tlen > 3800:
                over_len += 1
            for field in ("system_text", "text_input", "response_text"):
                val = r.get(field) or ""
                if val and not _BANNED_INJECTION_IDS.isdisjoint(pb.tokenize_plain(val)):
                    injection_leaks += 1

    # Diagnostics
    diag_by_sub: dict[str, dict] = {}
    by_sub: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_sub[r.get("subtype", r["category"])].append(r)
    for sub in sorted(by_sub):
        rs = by_sub[sub]
        metas = [r["meta"] for r in rs if r.get("meta")]
        diag_by_sub[sub] = {
            "count": len(rs),
            "speech_ms_med": round(float(np.median([m["speech_dur_ms"] for m in metas])), 1) if metas else 0.0,
            "pause_ms_med": round(float(np.median([m["measured_pause_ms"] for m in metas])), 1) if metas else 0.0,
            "snr_med": round(float(np.median([m["snr_db"] for m in metas])), 1) if metas else 0.0,
        }

    review_info = {"n_files": 0, "zip_mb": 0.0}
    if export_review:
        n_files, zip_mb = _write_review_pack(all_rows)
        review_info = {"n_files": n_files, "zip_mb": round(zip_mb, 2)}

    anti_template = {**audit_anti_template(all_rows), "T11_builder_static_scan": audit_builder(builder)}

    blockers = {
        **{name: check["pass"] for name, check in anti_template.items()},
        "wav_integrity": (missing_wavs == 0 and bad_format == 0 and zero_violators == 0),
        "split_isolation": (spk_overlap == 0 and dom_overlap == 0 and gram_overlap == 0),
        "ks_speak_vs_listen_gap": (ks_p >= 0.05),
        "ac_shortcut_auc": (ac_auc_speak_gap <= 0.55 and ac_auc_yield_play <= 0.55),
        "duration_shortcut_auc": (dur_auc_yield_play <= 0.62),
        "cramers_v": (cv_train <= 0.08 and cv_all <= 0.08),
        "token_len_and_protocol": (over_len == 0 and bad_ctrl_ids == 0 and injection_leaks == 0),
    }
    all_pass = all(blockers.values())

    report = {
        "counts": {sp: len(rows) for sp, rows in splits.items()},
        "blockers": blockers,
        "all_pass": all_pass,
        "metrics": {
            "missing_wavs": missing_wavs,
            "bad_format": bad_format,
            "zero_violators": zero_violators,
            "max_digital_zero_ratio": round(max_zero_ratio, 8),
            "speaker_overlap": spk_overlap,
            "domain_overlap": dom_overlap,
            "ngram8_overlap": gram_overlap,
            "ks_speak_vs_gap": {"d": ks_d, "p": ks_p, "n_speak": int(train_speak_160_600.size), "n_gap": int(train_gap.size)},
            "ac_auc_speak_vs_gap": ac_auc_speak_gap,
            "ac_auc_yield_vs_play_listen": ac_auc_yield_play,
            "duration_auc_yield_vs_play_listen": dur_auc_yield_play,
            "cramers_v_train": cv_train,
            "cramers_v_all": cv_all,
            "max_token_len": max_tok_len,
            "over_3800_len": over_len,
            "bad_ctrl_ids": bad_ctrl_ids,
            "injection_leaks": injection_leaks,
        },
        "anti_template": anti_template,
        "diagnostics": diag_by_sub,
        "review_pack": review_info,
    }
    return report, all_pass


def _write_markdown(report: dict, out_path: Path) -> None:
    m = report["metrics"]
    b = report["blockers"]
    lines = [
        "# v09 duplex_v1 自動監査ゲート結果",
        "",
        f"- **総合判定**: **{'PASS' if report['all_pass'] else 'FAIL'}**",
        f"- 件数: `train={report['counts']['train']}` / `val={report['counts']['val']}` / `eval={report['counts']['eval']}`",
        "",
        "## Hard Blockers",
        "",
        "| 項目 | 判定 | 実測値 | 基準 |",
        "| --- | :---: | --- | --- |",
        f"| WAV 整合・デジタルゼロ | {'PASS' if b['wav_integrity'] else 'FAIL'} | missing={m['missing_wavs']}, bad={m['bad_format']}, zeros={m['zero_violators']} (max={m['max_digital_zero_ratio']}) | すべて `0` |",
        f"| Train/Val/Eval 分離 | {'PASS' if b['split_isolation'] else 'FAIL'} | spk={m['speaker_overlap']}, dom={m['domain_overlap']}, 8gram={m['ngram8_overlap']} | すべて `0` |",
        f"| SPEAK vs LISTEN_gap KS検定 | {'PASS' if b['ks_speak_vs_listen_gap'] else 'FAIL'} | D={m['ks_speak_vs_gap']['d']}, p={m['ks_speak_vs_gap']['p']} | `p >= 0.05` |",
        f"| 音響リーク AUC (5-fold CV) | {'PASS' if b['ac_shortcut_auc'] else 'FAIL'} | speak/gap={m['ac_auc_speak_vs_gap']}, yield/play={m['ac_auc_yield_vs_play_listen']} | `<= 0.55` |",
        f"| 長さリーク AUC (YIELD vs PLAY) | {'PASS' if b['duration_shortcut_auc'] else 'FAIL'} | {m['duration_auc_yield_vs_play_listen']} | `<= 0.62` |",
        f"| 話者×ラベル Cramér's V | {'PASS' if b['cramers_v'] else 'FAIL'} | train={m['cramers_v_train']}, all={m['cramers_v_all']} | `<= 0.08` |",
        f"| トークン長・制御ID整合 | {'PASS' if b['token_len_and_protocol'] else 'FAIL'} | max_len={m['max_token_len']}, over={m['over_3800_len']}, bad_ctrl={m['bad_ctrl_ids']}, inj={m['injection_leaks']} | `<= 3800`, 異常 `0` |",
        "",
        "## 反テンプレ Hard Blockers",
        "",
        "| 項目 | 判定 | 実測値 |",
        "| --- | :---: | --- |",
        *(
            f"| `{name}` | {'PASS' if check['pass'] else 'FAIL'} | "
            + ", ".join(f"{k}={v}" for k, v in check.items() if k not in ("pass", "examples", "violations", "path"))
            + " |"
            for name, check in report.get("anti_template", {}).items()
        ),
        "",
        "## サブタイプ別診断",
        "",
        "| Subtype | Count | Speech ms (med) | Pause ms (med) | SNR dB (med) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for sub, d in report["diagnostics"].items():
        lines.append(f"| `{sub}` | {d['count']} | {d['speech_ms_med']} | {d['pause_ms_med']} | {d['snr_med']} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Hard Blocker audit on v09 duplex_v1 dataset.")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--no-review", action="store_true")
    ap.add_argument("--builder", type=Path, default=BUILDER_PATH)
    ap.add_argument("--text-only", action="store_true", help="Run only T1-T6, T10, T11 and print JSON")
    ap.add_argument("--manifest", type=Path, default=None, help="Audit a head-training manifest.jsonl instead")
    ap.add_argument("--sample", type=int, default=20, help="Rows of the meaning-check sample (manifest)")
    ap.add_argument("--scripts", type=Path, default=None, help="Audit a Gemini Task script folder (g8/g4/g5/g6/g7 or m5/m4/m7 jsonl)")
    ap.add_argument("--prior", type=Path, action="append", default=[], help="Earlier script folder to check overlap against (repeatable)")
    args = ap.parse_args()

    if args.scripts is not None:
        report, ok = audit_scripts(args.scripts, prior=args.prior)
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if args.manifest is not None:
        report, ok = run_manifest_audit(args.manifest, sample=args.sample)
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if args.text_only:
        report, ok = run_text_audit(data_dir=args.data_dir, builder=args.builder)
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    report, ok = run_audit(data_dir=args.data_dir, export_review=not args.no_review, builder=args.builder)
    AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, AUDIT_MD_PATH)
    print(AUDIT_MD_PATH.read_text(encoding="utf-8"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
