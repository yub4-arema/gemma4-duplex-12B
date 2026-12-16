"""Static check of `v091/AGENTS.md` rule 4: no loudness, silence or elapsed time may decide the dialogue.

The model alone decides to speak, wait, stop or listen. Loudness (rms / dBFS / "silent" / "voiced" /
"quiet") and tick counts that only measure elapsed quiet (`silence_ticks`, `post_speech_idle_fallback_ticks`)
must not reach anything that forces, vetoes, delays or drops a decision. Calling it a safety net does not
change that.

How: every function of `v091/src/tofu_duplex/*.py` is parsed and a taint analysis runs on it.

* Sources: identifiers whose underscore-separated words name loudness or silence (`rms`, `dbfs`, `vad`,
  `energy`, `silent`, `silence`, `voiced`, `quiet`, `veto`), counters of idle ticks used as clocks
  (`*_idle_*ticks`, `silence_ticks`, `*fallback*ticks`), and `np.square`.
* Flow: assignments inside a function, attributes assigned from a tainted value (`self.heard = ...`), and
  functions whose return value is tainted, across all files, until nothing changes.
* Sinks: a tainted value passed as `force_decision`, `veto_*` or `probe_gate`; a tainted condition that
  controls (also through an early return, which makes the code after it conditional) an assignment to a
  decision, a returned `ACT_*` / `ProbeResult`, or a call that rewinds, seals, answers or ends a span; a
  tainted conditional expression choosing between `ACT_*` values; parameters, config fields and CLI flags
  that exist to override a decision (`veto_*`, `force_decision`, `probe_gate`, and the sources above).

Not sinks, hence allowed without a list: logging a level, normalising audio before the model hears it,
and caps on context or generation length. `ALLOW` holds the rest, one reason per line.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "tofu_duplex"

# (file name, qualified function or class prefix, rule) -> reason, one line each.
ALLOW: dict[tuple[str, str, str], str] = {
    ("llama_engine.py", "EngineConfig", "API"): "`quiet` is llama.cpp's log verbosity switch; it never touches audio or decisions",
}

_ENERGY = {"rms", "dbfs", "vad", "energy", "loudness", "veto", "voiced", "quiet"}
_CLOCK_WITH_TICKS = {"idle", "silence", "silent", "fallback", "quiet"}
_DECISION_NAMES = {"dec", "decision", "force", "forced"}
_DECISION_ATTRS = {"speech_seen_in_span", "_speak_held", "speak_held"}
_DECISION_CALLS = {
    "_drop_idle_span",
    "_rollback",
    "rollback",
    "_seal_span_for_reply",
    "_close_span_with_tail",
    "_resume_span_after_probe",
    "generate_reply",
    "enter_playing",
    "transition_playing_to_listening",
    "_reply",
}
_GATE_KWARGS = ("force_decision", "probe_gate")
_FORCE_HOME = "session.py"  # the one file that may declare `force_decision` and forward it to itself
_NOT_PROPAGATING_CALLS = {"_log", "debug", "info", "warning", "error", "log", "print", "exception"}


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[_\-]+", name.lower()) if t]


def _kind_of_name(name: str) -> str | None:
    """'VAD' for loudness / silence names, 'TIME' for idle-tick clocks, else None."""
    toks = _tokens(name)
    if any(t in _ENERGY or t.startswith("silen") for t in toks):
        return "VAD"
    if any(t in ("ticks", "tick") for t in toks) and any(t in _CLOCK_WITH_TICKS for t in toks):
        return "TIME"
    if "fallback" in toks and "speak" in toks:
        return "TIME"
    return None


@dataclass(frozen=True)
class Violation:
    file: str
    line: int
    rule: str  # VAD | TIME | API
    where: str
    detail: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line} [{self.rule}] {self.where}: {self.detail}"


def _is_terminal(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Continue, ast.Break, ast.Raise))


def _called_name(call: ast.Call) -> str:
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


class _Analyzer:
    def __init__(self, sources: dict[str, str]) -> None:
        self.trees = {name: ast.parse(text, filename=name) for name, text in sources.items()}
        # Why only judgements cross function and attribute borders: a waveform that went through a
        # loudness helper (comfort floor, normalisation) is audio for the model, not a verdict about it.
        self.tainted_attrs: set[str] = set()
        self.tainted_funcs: set[str] = set()
        self.jenv: set[str] = set()
        self.violations: dict[tuple[str, int, str], Violation] = {}
        self._changed = False
        self._final = False
        self._file = ""

    # -- expression taint: the kinds that reach the value
    def kinds(self, node: ast.AST | None, env: dict[str, str]) -> set[str]:
        out: set[str] = set()
        if node is None:
            return out

        def visit(n: ast.AST) -> None:
            if isinstance(n, ast.Name):
                k = env.get(n.id) or _kind_of_name(n.id)
                if k:
                    out.add(k)
            elif isinstance(n, ast.Attribute):
                k = _kind_of_name(n.attr) or ("VAD" if n.attr in self.tainted_attrs else None)
                if k:
                    out.add(k)
            elif isinstance(n, ast.keyword) and n.arg:
                k = _kind_of_name(n.arg)
                if k and not isinstance(n.value, ast.Constant):
                    out.add(k)
            elif isinstance(n, ast.Call):
                name = _called_name(n)
                if name in _NOT_PROPAGATING_CALLS:
                    return
                if name == "square" or name in self.tainted_funcs or _kind_of_name(name):
                    out.add("VAD" if name not in self.tainted_funcs or _kind_of_name(name) != "TIME" else "TIME")
            for child in ast.iter_child_nodes(n):
                visit(child)

        visit(node)
        return out

    def judgement(self, n: ast.AST | None, env: dict[str, str]) -> bool:
        """Whether the expression is a verdict (a flag, comparison or choice) that carries loudness or clock."""
        if n is None:
            return False
        if isinstance(n, ast.Name):
            return n.id in self.jenv or _kind_of_name(n.id) is not None
        if isinstance(n, ast.Attribute):
            return _kind_of_name(n.attr) is not None or n.attr in self.tainted_attrs
        if isinstance(n, ast.Call):
            return _called_name(n) in self.tainted_funcs
        if isinstance(n, (ast.Tuple, ast.List)):
            return any(self.judgement(e, env) for e in n.elts)
        if isinstance(n, (ast.Compare, ast.BoolOp, ast.IfExp)):
            return bool(self.kinds(n, env))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return self.judgement(n.operand, env) or bool(self.kinds(n.operand, env))
        return False

    # -- statements
    def run(self) -> list[Violation]:
        for _ in range(8):
            self._changed = False
            self._pass()
            if not self._changed:
                break
        self._final = True
        self._pass()
        return sorted(self.violations.values(), key=lambda v: (v.file, v.line, v.rule))

    def _pass(self) -> None:
        for name, tree in self.trees.items():
            self._file = name
            self._scope(tree.body, [], {})

    def _add(self, line: int, rule: str, where: str, detail: str) -> None:
        if self._final:
            self.violations.setdefault((self._file, line, rule), Violation(self._file, line, rule, where, detail))

    def _taint_attr(self, name: str) -> None:
        if name not in self.tainted_attrs:
            self.tainted_attrs.add(name)
            self._changed = True

    def _scope(self, body: list[ast.stmt], path: list[str], env: dict[str, str]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                where = ".".join([*path, stmt.name])
                for item in stmt.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        k = _kind_of_name(item.target.id)
                        if k:
                            self._add(item.lineno, "API", where, f"config field `{item.target.id}` exists to steer a decision by {k.lower()}")
                self._scope(stmt.body, [*path, stmt.name], env)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._function(stmt, path, env)

    def _function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, path: list[str], outer: dict[str, str]) -> None:
        where = ".".join([*path, fn.name])
        env = dict(outer)
        for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]:
            # `force_decision` is the evaluation hook of `DuplexSession` only (see `_FORCE_HOME`); no src code
            # may pass it, which `_sinks_in_expr` checks. Declaring it anywhere else would be a new override door.
            door = a.arg in _GATE_KWARGS and not (a.arg == "force_decision" and self._file == _FORCE_HOME)
            if a.arg.startswith("veto_") or door:
                self._add(fn.lineno, "API", where, f"parameter `{a.arg}` lets a caller override the model's decision")
        self._returns_verdict = False
        for _ in range(6):
            before = dict(env)
            self._returns_verdict = False
            self._block(fn.body, [], env, where, fn)
            if env == before:
                break
        if self._returns_verdict and fn.name not in self.tainted_funcs:
            self.tainted_funcs.add(fn.name)
            self._changed = True

    def _effects(self, stmt: ast.stmt, env: dict[str, str]) -> list[tuple[int, str]]:
        """Decision effects of one simple statement (nested defs and nested compound bodies excluded)."""
        out: list[tuple[int, str]] = []

        def target_is_decision(t: ast.AST) -> str | None:
            if isinstance(t, ast.Name) and t.id in _DECISION_NAMES:
                return t.id
            if isinstance(t, ast.Attribute) and t.attr in _DECISION_ATTRS:
                return t.attr
            if isinstance(t, ast.Tuple):
                for e in t.elts:
                    r = target_is_decision(e)
                    if r:
                        return r
            return None

        def acts(n: ast.AST) -> bool:
            return any(
                (isinstance(x, ast.Name) and x.id.startswith("ACT_"))
                or (isinstance(x, ast.Call) and _called_name(x) == "ProbeResult")
                or (isinstance(x, ast.keyword) and x.arg == "fallback_speak")
                for x in ast.walk(n)
            )

        if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for t in targets:
                r = target_is_decision(t)
                if r:
                    out.append((stmt.lineno, f"assigns decision `{r}`"))
        if isinstance(stmt, ast.Return) and stmt.value is not None and acts(stmt.value):
            out.append((stmt.lineno, "returns a decision"))
        for n in ast.walk(stmt):
            if isinstance(n, ast.Call) and _called_name(n) in _DECISION_CALLS:
                out.append((n.lineno, f"calls `{_called_name(n)}`"))
        return out

    def _block(
        self,
        body: list[ast.stmt],
        ctrl: list[tuple[int, set[str]]],
        env: dict[str, str],
        where: str,
        fn: ast.AST,
    ) -> set[str]:
        """Walk statements; returns the kinds that reach the function's return values."""
        returned: set[str] = set()
        ctrl = list(ctrl)
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._function(stmt, where.split("."), env)
                continue
            if isinstance(stmt, ast.ClassDef):
                continue
            if isinstance(stmt, (ast.If, ast.While)):
                k = self.kinds(stmt.test, env)
                self._sinks_in_expr(stmt.test, env, where)
                inner = ctrl + ([(stmt.lineno, k)] if k else [])
                returned |= self._block(stmt.body, inner, env, where, fn)
                returned |= self._block(stmt.orelse, inner, env, where, fn)
                if k and (_is_terminal(stmt.body) or _is_terminal(stmt.orelse)):
                    ctrl.append((stmt.lineno, k))  # what follows runs only on one side of the test
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                k = self.kinds(stmt.iter, env)
                for t in ast.walk(stmt.target):
                    if isinstance(t, ast.Name) and k:
                        env[t.id] = sorted(k)[0]
                returned |= self._block(stmt.body + stmt.orelse, ctrl, env, where, fn)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                returned |= self._block(stmt.body, ctrl, env, where, fn)
                continue
            if isinstance(stmt, ast.Try):
                for part in (stmt.body, stmt.orelse, stmt.finalbody, *[h.body for h in stmt.handlers]):
                    returned |= self._block(part, ctrl, env, where, fn)
                continue
            # simple statement
            value = getattr(stmt, "value", None)
            vk = self.kinds(value, env) if value is not None else set()
            self._sinks_in_expr(stmt, env, where)
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and vk:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            env[n.id] = sorted(vk)[0]
                            if self.judgement(value, env):
                                self.jenv.add(n.id)
                        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                            if self.judgement(value, env):
                                self._taint_attr(n.attr)
            if isinstance(stmt, ast.Return) and vk and self.judgement(value, env):
                self._returns_verdict = True
                returned |= vk
            effects = self._effects(stmt, env)
            if effects:
                reasons = [c for c in ctrl]
                if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and vk:
                    reasons.append((stmt.lineno, vk))
                for line, what in effects:
                    for cline, kk in reasons:
                        rule = "VAD" if "VAD" in kk else "TIME"
                        self._add(line, rule, where, f"{what} under a {rule.lower()}-derived condition (line {cline})")
                        break
        return returned

    def _sinks_in_expr(self, node: ast.AST, env: dict[str, str], where: str) -> None:
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                for kw in n.keywords:
                    if kw.arg == "force_decision" and not (
                        self._file == _FORCE_HOME and isinstance(kw.value, ast.Name) and kw.value.id == "force_decision"
                    ):
                        # Why only a bare forward: the hook exists for eval/tests, so no src path may decide to use it.
                        self._add(kw.value.lineno, "API", where, "src passes `force_decision=` itself instead of leaving it to eval/tests")
                    if kw.arg and (kw.arg.startswith("veto_") or kw.arg in _GATE_KWARGS):
                        k = self.kinds(kw.value, env) or {"VAD"} if kw.arg.startswith("veto_") else self.kinds(kw.value, env)
                        if k:
                            rule = "VAD" if "VAD" in k else "TIME"
                            self._add(kw.value.lineno, rule, where, f"`{kw.arg}=` is fed by a {rule.lower()}-derived value")
                if _called_name(n) == "add_argument" and n.args and isinstance(n.args[0], ast.Constant):
                    flag = str(n.args[0].value)
                    k = _kind_of_name(flag)
                    if k:
                        self._add(n.lineno, "API", where, f"CLI flag `{flag}` configures a {k.lower()} decision")
            if isinstance(n, ast.IfExp):
                k = self.kinds(n.test, env)
                if k and any(isinstance(x, ast.Name) and x.id.startswith("ACT_") for x in ast.walk(n)):
                    rule = "VAD" if "VAD" in k else "TIME"
                    self._add(n.lineno, rule, where, "chooses an `ACT_*` decision by a " + rule.lower() + "-derived test")


def scan_sources(sources: dict[str, str]) -> list[Violation]:
    return _Analyzer(sources).run()


def _allowed(v: Violation) -> bool:
    return any(v.file == f and v.where.startswith(q) and v.rule == r for (f, q, r) in ALLOW)


# --------------------------------------------------------------------------- the real source
def _load() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(SRC.glob("*.py"))}


def test_no_loudness_silence_or_clock_decides_the_dialogue() -> None:
    found = [v for v in scan_sources(_load()) if not _allowed(v)]
    assert not found, "rule 4 (no VAD) violated:\n" + "\n".join(f"  {v}" for v in found)


def test_every_allow_entry_has_a_reason_and_still_matches_something() -> None:
    live = scan_sources(_load())
    for key, reason in ALLOW.items():
        assert reason.strip(), key
        assert any(v.file == key[0] and v.where.startswith(key[1]) and v.rule == key[2] for v in live), f"stale: {key}"


# --------------------------------------------------------------------------- the detector itself
VIOLATING = {
    "src_passes_force_decision": """
def run(session, chunk):
    return session.step_audio(chunk, force_decision=2)
""",
    "rms_forces_idle": """
def step(self, chunk):
    rms = float(np.sqrt(np.mean(chunk * chunk)))
    if rms < 0.01:
        dec = ACT_IDLE
    return dec
""",
    "forced_decision_from_a_level_function": """
def level_guard(chunk):
    return ACT_IDLE if np.mean(np.square(chunk)) < 1e-4 else None

def tick(session, chunk):
    force = level_guard(chunk)
    return session.step_audio(chunk, force_decision=force)
""",
    "level_flows_through_two_variables_into_a_dropped_span": """
def tick(self, x):
    level = 20.0 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)
    quiet = level < -48.0
    flag = not quiet
    if quiet:
        self._drop_idle_span(1)
""",
    "elapsed_idle_ticks_start_a_reply": """
def tick(self):
    self.post_speech_idle_ticks += 1
    if self.post_speech_idle_ticks >= self.cfg.post_speech_idle_fallback_ticks:
        return ProbeResult(ACT_SPEAK, 0, {}, fallback_speak=True)
    return ProbeResult(ACT_LISTEN, 0, {})
""",
    "a_veto_parameter_exists": """
def step_audio(self, pcm, veto_speak=False):
    return None
""",
    "attribute_taint_across_methods": """
class G:
    def observe(self, chunk):
        self.heard = self.voiced_ticks >= 2
    def decide(self, speech_seen):
        return ACT_SPEAK if speech_seen and self.heard else ACT_IDLE
""",
    "probe_gate_lambda_fed_by_a_voiced_flag": """
def reply(session, in_gen_voiced):
    return session.generate_reply(probe_gate=lambda pcm: in_gen_voiced)
""",
    "early_return_on_silence_makes_the_rest_conditional": """
def decide(self, silent, seen):
    if silent:
        return None, None
    return ACT_SPEAK, "x"
""",
    "silence_config_field_and_cli_flag": """
class GuardConfig:
    silence_ticks: int = 10

def main(p):
    p.add_argument("--silence-ticks", type=int)
""",
    "muted_latch_cleared_by_a_veto": """
def tick(self, veto_listen_if_unheard):
    muted = self.dec == ACT_LISTEN and veto_listen_if_unheard
    if muted:
        self.speech_seen_in_span = False
""",
}

HARMLESS = {
    "logging_a_level": """
def log_tick(chunk, _log):
    rms = float(np.sqrt(np.mean(np.square(chunk))))
    _log("decision", rms_dbfs=round(20 * np.log10(rms + 1e-12), 1))
""",
    "audio_normalisation_before_the_model": """
def normalize_rms(wav, target_rms):
    cur = float(np.sqrt(np.mean(wav * wav)))
    if cur < 1e-8:
        return wav
    return wav * (target_rms / cur)
""",
    "context_cap_trims_history": """
def trim(self):
    if self.engine.cur_pos > self.cfg.ctx_soft_limit:
        self._rollback(0)
""",
    "model_decides": """
def tick(self, logits):
    dec = pick_decision(logits)
    if dec == ACT_IDLE:
        self._drop_idle_span(1)
        return ProbeResult(dec, dec, {}, dropped_idle=True)
    return ProbeResult(ACT_LISTEN, dec, {})
""",
    "generation_length_cap": """
def generate(self, tokens):
    if len(tokens) >= self.cfg.max_voice_tokens:
        return ProbeResult(ACT_SPEAK, 0, {})
    return None
""",
    "model_score_ema_with_normalisation": """
def step(self, feats):
    norms = np.linalg.norm(feats, axis=-1)
    return feats / np.maximum(norms, 1e-12)
""",
}


@pytest.mark.parametrize("name", sorted(VIOLATING))
def test_the_detector_flags_known_violations(name: str) -> None:
    assert scan_sources({"snippet.py": VIOLATING[name]}), f"{name} slipped through"


@pytest.mark.parametrize("name", sorted(HARMLESS))
def test_the_detector_does_not_flag_harmless_code(name: str) -> None:
    found = scan_sources({"snippet.py": HARMLESS[name]})
    assert not found, [str(v) for v in found]


def test_the_detector_follows_calls_across_files() -> None:
    found = scan_sources(
        {
            "a.py": "def is_quiet(x):\n    return np.mean(np.square(x)) < 1e-4\n",
            "b.py": "def tick(self, x):\n    if is_quiet(x):\n        self.rollback(0)\n",
        }
    )
    assert [v.file for v in found] == ["b.py"]


def test_force_decision_may_only_be_declared_and_forwarded_inside_the_session() -> None:
    forward = "def step(self, force_decision=None):\n    return self.probe(force_decision=force_decision)\n"
    assert scan_sources({"session.py": forward}) == []
    assert scan_sources({"server.py": forward}), "another module declaring the hook is a new override door"
    assert scan_sources({"session.py": "def go(s):\n    return s.step_audio(c, force_decision=1)\n"})
    assert scan_sources({"server.py": "def go(s):\n    return s.step_audio(c, force_decision=s.x)\n"})
