"""Machine check that the tests really exercise `session.py`, `server.py`, `protocol.py` and `probe.py`.

Rule 6 of `v091/AGENTS.md`: the code is guarded by deterministic tests, and that the guard exists is checked
mechanically. Three parts:

1. Inventory (static): every function and lambda, every conditional jump (each direction on its own, so each
   operand of `and` / `or` counts) and every `except` arm of the four files.
2. Reach (dynamic, full run only): the whole `v091/tests` suite runs once under `sys.monitoring`
   (standard library, Python 3.12+). What ran is written to `test_guard_map.json` together with the test
   files that reached each function.
3. Verdict: no function may be unreached; a branch or arm that no test reaches fails unless
   `test_guard_allow.json` lists it with a reason that says why no test can run it (needs the real
   engine, CLI start-up). "No test yet" is never a reason: write the test.

`--quick` skips the run: it re-reads the sources, compares them with the recorded map and the allow-list
(a function or branch the map has not seen, a recorded gap that is not allowed, a stale allow entry fail).
A full run also mutates decision lines in memory (comparison operators, boundaries, True/False, negated
conditions, `and`/`or`) and reports every mutant the tests did not kill. Survivors are listed, not failed:
each is either an equivalent mutant or a missing assertion.

Usage (repository root):
    .venv\\Scripts\\python.exe v091/scripts/check_test_guard.py --quick
    .venv\\Scripts\\python.exe v091/scripts/check_test_guard.py [--mutants 60|all] [--workers N] [--seed 0] [--no-mutate]
"""

from __future__ import annotations

import argparse
import ast
import dis
import inspect
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "v091" / "src" / "tofu_duplex"
TESTS = ROOT / "v091" / "tests"
MAP_PATH = Path(__file__).resolve().with_name("test_guard_map.json")
ALLOW_PATH = Path(__file__).resolve().with_name("test_guard_allow.json")
FILES = ("session.py", "server.py", "protocol.py", "probe.py")

# Mutation targets: AST qualified-name prefixes.
MUTATE = {
    "session.py": (
        "DuplexSession.step_audio",
        "DuplexSession.enter_playing",
        "DuplexSession.transition_playing_to_listening",
        "DuplexSession._run_in_gen_playing_probe",
        # the nod detection (2026-12-16): its state is set up, advanced and read in these
        "DuplexSession.__init__",
        "DuplexSession._open_span",
        "DuplexSession._observe",
        "DuplexSession._probe_current_span",
    ),
    "server.py": ("create_app.ws_duplex",),
    "probe.py": ("",),  # "" = every function in the file
    "protocol.py": ("",),
}

CMP_SWAP = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In,
}


# --------------------------------------------------------------------------- inventory
def _norm(qualname: str) -> str:
    return qualname.replace(".<locals>", "")


def _code_objects(code: types.CodeType):
    yield code
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from _code_objects(c)


def _is_function(code: types.CodeType) -> bool:
    """A real function or lambda: not a class body, a comprehension, or the `__annotate__` Python 3.14 makes."""
    if code.co_name == "__annotate__":
        return False
    return bool(code.co_flags & 0x1) and (not code.co_name.startswith("<") or code.co_name == "<lambda>")


def _is_stub(co: types.CodeType, lines: list[str]) -> bool:
    """A body that is only `...` / a docstring (a Protocol method): there is nothing to run."""
    first = co.co_firstlineno
    body = [ln.strip() for ln in lines[first - 1 : first + 6]]
    text = " ".join(body)
    return bool(re.search(r"\)(?: -> [^:]+)?:\s*(?:\"\"\"[^\"]*\"\"\"\s*)?\.\.\.", text)) and co.co_stacksize <= 1


def load_modules() -> dict[str, types.ModuleType]:
    """The four modules, imported the ordinary way (this script never builds or runs code of its own)."""
    if str(SRC.parent) not in sys.path:
        sys.path.insert(0, str(SRC.parent))
    import tofu_duplex.probe as probe  # noqa: PLC0415
    import tofu_duplex.protocol as protocol  # noqa: PLC0415
    import tofu_duplex.server as server  # noqa: PLC0415
    import tofu_duplex.session as session  # noqa: PLC0415

    return {"session.py": session, "server.py": server, "protocol.py": protocol, "probe.py": probe}


def module_codes(file: str) -> list[types.CodeType]:
    """Code objects of every function, method and lambda defined in the module's file (nested ones included)."""
    mod = load_modules()[file]
    path = str(SRC / file)
    funcs: list[types.FunctionType] = []

    def take(obj: object) -> None:
        obj = getattr(obj, "__func__", obj)
        if isinstance(obj, property):
            for part in (obj.fget, obj.fset, obj.fdel):
                if part is not None:
                    take(part)
        elif isinstance(obj, types.FunctionType):
            funcs.append(obj)

    for _, member in inspect.getmembers(mod):
        if inspect.isclass(member) and member.__module__ == mod.__name__:
            for _, m in inspect.getmembers(member):
                take(m)
        else:
            take(member)
    out: dict[tuple[str, int], types.CodeType] = {}
    for fn in funcs:
        for co in _code_objects(fn.__code__):
            if co.co_filename == path and _is_function(co):
                out[(co.co_qualname, co.co_firstlineno)] = co
    return list(out.values())


def inventory(file: str) -> dict[str, dict[str, int]]:
    """{'functions': {key: line}, 'branches': {key: line}, 'handlers': {key: line}} for one source file."""
    path = SRC / file
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    out: dict[str, dict[str, int]] = {"functions": {}, "branches": {}, "handlers": {}}
    for co in module_codes(file):
        if not _is_function(co):
            continue
        q = _norm(co.co_qualname)
        if _is_stub(co, lines):
            continue
        out["functions"][f"{file}::{q}@{co.co_firstlineno}" if q.endswith("<lambda>") else f"{file}::{q}"] = co.co_firstlineno
        seen: dict[str, int] = {}
        for ins in dis.get_instructions(co):
            if not (ins.opname.startswith("POP_JUMP_IF_") or ins.opname == "FOR_ITER"):
                continue
            ln = ins.positions.lineno if ins.positions else None
            if ln is None or lines[ln - 1].strip().startswith(("assert", "with ", "async with ")):
                continue
            text_key = lines[ln - 1].strip()
            n = seen.get(text_key, 0)
            seen[text_key] = n + 1
            for d in ("L", "R"):
                out["branches"][f"{file}::{q}::{text_key}#{n}::{d}@{ins.offset}"] = ln
    # except arms: by the first statement of each handler body
    tree = ast.parse(text)

    def walk(node: ast.AST, path: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child, [*path, child.name])
                continue
            if isinstance(child, ast.ExceptHandler):
                ln = child.body[0].lineno
                k = f"{file}::{'.'.join(path)}::except@{lines[child.lineno - 1].strip()}"
                n = sum(1 for key in out["handlers"] if key.startswith(k))
                out["handlers"][f"{k}#{n}"] = ln
            walk(child, path)

    walk(tree, [])
    return out


def _branch_key(key: str) -> str:
    """Branch keys carry the instruction offset to be unique at run time; the recorded form drops it."""
    return key.rsplit("@", 1)[0]


def full_inventory() -> dict[str, dict[str, int]]:
    total: dict[str, dict[str, int]] = {"functions": {}, "branches": {}, "handlers": {}}
    for f in FILES:
        for kind, items in inventory(f).items():
            total[kind].update(items)
    return total


# --------------------------------------------------------------------------- verdict
def load_allow() -> dict[str, str]:
    if not ALLOW_PATH.exists():
        return {}
    return json.loads(ALLOW_PATH.read_text(encoding="utf-8"))


def verdict(inv: dict[str, dict[str, int]], recorded: dict, allow: dict[str, str]) -> list[str]:
    errors: list[str] = []
    fn_keys = set(inv["functions"])
    br_keys = {_branch_key(k) for k in inv["branches"]}
    hd_keys = set(inv["handlers"])
    for kind, keys in (("function", fn_keys), ("branch", br_keys), ("except arm", hd_keys)):
        known = set(recorded.get({"function": "functions", "branch": "covered_branches", "except arm": "covered_handlers"}[kind], []))
        known_all = set(recorded.get({"function": "all_functions", "branch": "all_branches", "except arm": "all_handlers"}[kind], []))
        for k in sorted(keys - known_all):
            errors.append(f"NEW (not in the recorded map; run the full check): {kind} {k}")
        for k in sorted((keys & known_all) - known):
            if k not in allow:
                errors.append(f"UNREACHED {kind} {k}")
    reached_fn = set(recorded.get("functions", {}))
    for k in sorted(fn_keys & set(recorded.get("all_functions", [])) - reached_fn):
        if k in allow:
            continue
    # a function must be reached; allow entries for functions are accepted with a reason like any other
    live = fn_keys | br_keys | hd_keys
    for k, why in allow.items():
        if k not in live and not k.startswith("mutant::"):
            errors.append(f"STALE allow entry (no such function/branch any more): {k}")
        if not why.strip() or why.strip().lower() in ("todo", "no test", "no test yet", "テストなし"):
            errors.append(f"allow entry without a real reason: {k}")
    return errors


# --------------------------------------------------------------------------- run under sys.monitoring
class _Plugin:
    def __init__(self, state: dict) -> None:
        self.state = state

    def _flush_file_time(self) -> None:
        cur = self.state.get("current", "")
        t0 = self.state.get("file_t0")
        if cur and t0 is not None:
            secs = self.state.setdefault("file_seconds", {})
            secs[cur] = secs.get(cur, 0.0) + (time.time() - t0)

    def pytest_runtest_logstart(self, nodeid: str, location) -> None:
        f = nodeid.split("::")[0]
        if f != self.state["current"]:
            self._flush_file_time()
            self.state["current"] = f
            self.state["file_t0"] = time.time()
            sys.monitoring.restart_events()  # let every function report once per test file

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        self._flush_file_time()

    def pytest_runtest_logreport(self, report) -> None:
        # Why record failures: a mutant run on a suite that already fails would count as killed for nothing.
        if report.failed and report.nodeid not in self.state.setdefault("failed", []):
            self.state["failed"].append(report.nodeid)


def measure(targets: list[str] | None = None) -> dict:
    mon = sys.monitoring
    tool = mon.PROFILER_ID
    mon.use_tool_id(tool, "test_guard")
    ev = mon.events
    watched = {str(SRC / f): f for f in FILES}
    state = {"current": ""}
    functions: dict[str, set[str]] = {}
    branches: set[str] = set()
    lines: set[tuple[str, int]] = set()
    branch_ofs: dict[tuple[str, str, int], set[str]] = {}

    def on_start(code, offset):
        f = watched.get(code.co_filename)
        if f is None:
            return mon.DISABLE
        if _is_function(code):
            q = _norm(code.co_qualname)
            key = f"{f}::{q}@{code.co_firstlineno}" if q.endswith("<lambda>") else f"{f}::{q}"
            functions.setdefault(key, set()).add(state["current"])
        return None

    def on_branch(direction):
        def cb(code, offset, dest):
            f = watched.get(code.co_filename)
            if f is None:
                return mon.DISABLE
            branch_ofs.setdefault((f, _norm(code.co_qualname), offset), set()).add(direction)
            return mon.DISABLE
        return cb

    def on_line(code, line):
        f = watched.get(code.co_filename)
        if f is None:
            return mon.DISABLE
        lines.add((f, line))
        return mon.DISABLE

    mon.register_callback(tool, ev.PY_START, on_start)
    mon.register_callback(tool, ev.BRANCH_LEFT, on_branch("L"))
    mon.register_callback(tool, ev.BRANCH_RIGHT, on_branch("R"))
    mon.register_callback(tool, ev.LINE, on_line)
    mon.set_events(tool, ev.PY_START | ev.BRANCH_LEFT | ev.BRANCH_RIGHT | ev.LINE)
    import pytest  # noqa: PLC0415

    t0 = time.time()
    rc = pytest.main([*(targets or [str(TESTS)]), "-q", "-p", "no:cacheprovider", "--no-header", "--tb=line"], plugins=[_Plugin(state)])
    mon.set_events(tool, 0)
    mon.free_tool_id(tool)
    return {
        "pytest_exit": int(rc),
        "failed_ids": list(state.get("failed", [])),
        "seconds": round(time.time() - t0, 1),
        "file_seconds": {Path(k).name: round(v, 2) for k, v in state.get("file_seconds", {}).items()},
        "functions": functions,
        "branch_ofs": branch_ofs,
        "lines": lines,
    }


def to_record(inv: dict, run: dict) -> dict:
    covered_br: set[str] = set()
    for key, ln in inv["branches"].items():
        base, _, ofs = key.rpartition("@")
        file, q = base.split("::")[0], base.split("::")[1]
        d = base.rsplit("::", 1)[1]
        if d in run["branch_ofs"].get((file, q, int(ofs)), set()):
            covered_br.add(_branch_key(key))
    covered_hd = {k for k, ln in inv["handlers"].items() if (k.split("::")[0], ln) in run["lines"]}
    return {
        "pytest_exit": run["pytest_exit"],
        "failed_ids": run.get("failed_ids", []),
        "file_seconds": run.get("file_seconds", {}),
        "all_functions": sorted(inv["functions"]),
        "all_branches": sorted({_branch_key(k) for k in inv["branches"]}),
        "all_handlers": sorted(inv["handlers"]),
        "functions": {k: sorted(run["functions"][k]) for k in sorted(inv["functions"]) if k in run["functions"]},
        "covered_branches": sorted(covered_br),
        "covered_handlers": sorted(covered_hd),
    }


# --------------------------------------------------------------------------- mutation
class _Mutator(ast.NodeTransformer):
    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.done = False

    def _hit(self, node: ast.AST, kind: str) -> bool:
        s = self.spec
        return (not self.done and node.lineno == s["line"] and node.col_offset == s["col"] and kind == s["kind"])

    def visit_Compare(self, node: ast.Compare):
        self.generic_visit(node)
        for i, op in enumerate(node.ops):
            if self._hit(node, f"cmp{i}") and type(op) in CMP_SWAP:
                node.ops[i] = CMP_SWAP[type(op)]()
                self.done = True
        for j, c in enumerate(node.comparators):
            if isinstance(c, ast.Constant) and type(c.value) is int:
                for kind, delta in ((f"+1@{j}", 1), (f"-1@{j}", -1)):
                    if self._hit(node, kind):
                        node.comparators[j] = ast.copy_location(ast.Constant(c.value + delta), c)
                        self.done = True
        return node

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, bool) and self._hit(node, "bool"):
            self.done = True
            return ast.copy_location(ast.Constant(not node.value), node)
        return node

    def visit_BoolOp(self, node: ast.BoolOp):
        self.generic_visit(node)
        if self._hit(node, "boolop"):
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            self.done = True
        return node

    def _neg(self, node):
        self.generic_visit(node)
        if self._hit(node, "neg"):
            node.test = ast.copy_location(ast.UnaryOp(ast.Not(), node.test), node.test)
            self.done = True
        return node

    visit_If = visit_While = visit_IfExp = _neg


def candidates(file: str) -> list[dict]:
    text = (SRC / file).read_text(encoding="utf-8")
    tree = ast.parse(text)
    out: list[dict] = []
    prefixes = MUTATE[file]

    def add(n: ast.AST, q: str) -> None:
        def mk(kind: str, desc: str) -> None:
            out.append({"file": file, "qual": q, "line": n.lineno, "col": n.col_offset, "kind": kind, "desc": f"{desc}  | {text.splitlines()[n.lineno - 1].strip()[:90]}"})

        if isinstance(n, ast.Compare):
            for i, op in enumerate(n.ops):
                if type(op) in CMP_SWAP:
                    mk(f"cmp{i}", f"{type(op).__name__} -> {CMP_SWAP[type(op)].__name__}")
            for j, c in enumerate(n.comparators):
                if isinstance(c, ast.Constant) and type(c.value) is int:
                    mk(f"+1@{j}", f"boundary {c.value} -> {c.value + 1}")
                    mk(f"-1@{j}", f"boundary {c.value} -> {c.value - 1}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, bool):
            mk("bool", f"{n.value} -> {not n.value}")
        elif isinstance(n, ast.BoolOp):
            mk("boolop", "and <-> or")
        elif isinstance(n, (ast.If, ast.While, ast.IfExp)):
            mk("neg", "condition negated")

    seen: set[tuple] = set()

    def add_unique(n: ast.AST, q: str) -> None:
        before = len(out)
        add(n, q)
        for m in out[before:]:
            key = (m["file"], m["line"], m["col"], m["kind"])
            if key in seen:
                out.remove(m)
            seen.add(key)

    def top_level(node: ast.AST, path: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = ".".join([*path, child.name])
                if any(p == "" or q == p or q.startswith(p + ".") for p in prefixes):
                    for n in ast.walk(child):
                        if hasattr(n, "lineno") and not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            add_unique(n, q)
                top_level(child, [*path, child.name])

    top_level(tree, [])
    return out


def _enclosing(file: str, line: int) -> str:
    """Innermost function key (as in the map) that contains `line`."""
    best, best_start = "", -1
    for key, start in inventory(file)["functions"].items():
        if "@" in key:
            continue
        if start <= line and start > best_start:
            end = _function_end(file, key.split("::", 1)[1])
            if line <= end:
                best, best_start = key, start
    return best


_ENDS: dict[str, dict[str, int]] = {}


def _function_end(file: str, qual: str) -> int:
    if file not in _ENDS:
        ends: dict[str, int] = {}

        def walk(node: ast.AST, path: list[str]) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    ends[".".join([*path, child.name])] = child.end_lineno or child.lineno
                    walk(child, [*path, child.name])
                else:
                    walk(child, path)

        walk(ast.parse((SRC / file).read_text(encoding="utf-8")), [])
        _ENDS[file] = ends
    return _ENDS[file].get(qual, 10**9)


def write_mutant(spec: dict, parent: Path) -> bool:
    """Copy the package under `parent` with one mutated file (source text, so no run-time code building)."""
    shutil.copytree(SRC, parent / "tofu_duplex", ignore=shutil.ignore_patterns("__pycache__"))
    tree = ast.parse((SRC / spec["file"]).read_text(encoding="utf-8"))
    m = _Mutator(spec)
    tree = m.visit(tree)
    if not m.done:
        return False
    ast.fix_missing_locations(tree)
    (parent / "tofu_duplex" / spec["file"]).write_text(ast.unparse(tree) + "\n", encoding="utf-8")
    return True


def run_mutant_child(parent: str, files: list[str], skip: list[str]) -> int:
    """Run the given test files against the mutated copy: it is imported before the tests can add the real source."""
    sys.path.insert(0, parent)
    import tofu_duplex.probe  # noqa: F401,PLC0415
    import tofu_duplex.protocol  # noqa: F401,PLC0415
    import tofu_duplex.server  # noqa: F401,PLC0415
    import tofu_duplex.session  # noqa: F401,PLC0415
    import pytest  # noqa: PLC0415

    deselect = [arg for node in skip for arg in ("--deselect", node)]
    return int(pytest.main([*files, *deselect, "-x", "-q", "-p", "no:cacheprovider", "--no-header", "--tb=no"]))


_LIST_LINE = re.compile(r"^\s*(?:SURVIVED|TIMEOUT) (\S+):(\d+) (\S+): (.+?)  \| (.*)$")


def only_from_list(path: Path) -> set[str]:
    """Mutants named in a result file, found again by file, function, kind and source text (not by line number)."""
    pools = {f: candidates(f) for f in MUTATE}
    wanted: list[tuple[str, str, str]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LIST_LINE.match(ln)
        if m:
            wanted.append((m.group(1), m.group(3), f"{m.group(4)}  | {m.group(5).strip()}"))
    out: set[str] = set()
    for file, qual, desc in dict.fromkeys(wanted):
        hits = [c for c in pools.get(file, []) if c["qual"] == qual and c["desc"].strip() == desc]
        if not hits:
            print(f"  NO MATCH in the current source: {file} {qual}: {desc}")
            raise SystemExit(1)
        out.update(f"{c['file']}:{c['line']} {c['qual']}: {c['desc']}" for c in hits)
    return out


def mutation_run(recorded: dict, n: int | None, seed: int, workers: int, allowed: set[str] | None = None, limit: int = 300, only: set[str] | None = None) -> dict:
    """`n` None = every candidate. A mutant that hangs the tests is counted as `timeout`, not `killed`."""
    rng = random.Random(seed)
    pools = {f: candidates(f) for f in MUTATE}
    chosen: list[dict] = []
    if n is None:
        for p in pools.values():
            chosen += p
    else:
        per = max(1, n // len(pools))
        for f, pool in pools.items():
            chosen += rng.sample(pool, min(per, len(pool)))
        chosen += rng.sample([c for p in pools.values() for c in p if c not in chosen], max(0, n - len(chosen)))
    if only is not None:
        chosen = [c for c in (x for p in pools.values() for x in p) if f"{c['file']}:{c['line']} {c['qual']}: {c['desc']}" in only]
    result = {"requested": n if n is not None else "all", "pool": {f: len(p) for f, p in pools.items()}, "ran": 0, "killed": 0, "timeout": 0, "timeouts": [], "survivors": [], "unreached": []}
    file_secs = recorded.get("file_seconds") or {}
    jobs: list[tuple[dict, str, list[str], int]] = []
    for spec in chosen:
        key = _enclosing(spec["file"], spec["line"])
        # Fastest files first: a killed mutant usually dies before slow FSM/state-space tests run.
        files = sorted(
            {str(TESTS / Path(f).name) for f in recorded.get("functions", {}).get(key, []) if f},
            key=lambda f: (file_secs.get(Path(f).name, 9999.0), Path(f).stat().st_size),
        )
        if not files:
            result["unreached"].append({**spec, "function": key})
        else:
            if file_secs:
                est = sum(file_secs.get(Path(f).name, 30.0) for f in files)
                job_limit = min(limit, max(60, int(est * 4 + 30)))
            else:
                job_limit = limit
            jobs.append((spec, key, files, job_limit))

    def one(job: tuple[dict, str, list[str], int]) -> tuple[dict, str, int | str | None]:
        spec, key, files, job_limit = job
        with tempfile.TemporaryDirectory() as tmp:
            if not write_mutant(spec, Path(tmp)):
                return spec, key, None
            try:
                rc: int | str = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--run-mutant", tmp, "--tests", ",".join(files), "--skip", "|".join(recorded.get("failed_ids", []))],
                    cwd=ROOT, capture_output=True, text=True, timeout=job_limit,
                ).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"  # may be a legitimate infinite loop; listed for a human to judge
        return spec, key, rc

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            spec, key, rc = fut.result()
            if rc is None:
                continue
            result["ran"] += 1
            if rc == "timeout":
                result["timeout"] += 1
                result["timeouts"].append({**spec, "function": key})
                state = "TIMEOUT"
            elif rc == 0:
                if allowed is not None and f"mutant::{spec['file']}::{spec['qual']}::{spec['desc']}@{spec['line']}" in allowed:
                    state = "survived (allowed)"
                else:
                    result["survivors"].append({**spec, "function": key})
                    state = f"SURVIVED {spec['file']}:{spec['line']} {spec['qual']}: {spec['desc']}"
            else:
                result["killed"] += 1
                state = "killed"
            print(f"  mutant {i}/{len(jobs)} {state}", flush=True)
    return result


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="static inventory and recorded map only (no test run)")
    ap.add_argument("--reuse-map", action="store_true", help="reuse recorded test_guard_map.json instead of rerunning the full baseline suite")
    ap.add_argument("--mutants", default="60", help="a count (random sample) or 'all'")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-mutate", action="store_true")
    ap.add_argument("--all", action="store_true", help="list every finding, not counts per function")
    ap.add_argument("--only", default="", help="development aid: measure just these test files and list what is still unreached (the map is not written)")
    ap.add_argument("--timeout", type=int, default=300, help="seconds a mutant may run before it counts as TIMEOUT")
    ap.add_argument("--only-timeouts", default="", help="a previous output file: rerun just the mutants it lists as TIMEOUT")
    ap.add_argument("--only-list", default="", help="a file of SURVIVED / TIMEOUT lines ('file:line qual: kind  | source line'): run just those mutants; the line number may have moved, file, function, kind and the source text must match")
    ap.add_argument("--run-mutant")
    ap.add_argument("--tests", default="")
    ap.add_argument("--skip", default="", help="test ids that already fail without any mutation")
    args = ap.parse_args(argv)
    if args.run_mutant:
        return run_mutant_child(args.run_mutant, [t for t in args.tests.split(",") if t], [t for t in args.skip.split("|") if t])

    os.chdir(ROOT)
    inv = full_inventory()
    allow = load_allow()
    if args.only:
        sys.path.insert(0, str(SRC.parent))
        run = measure([str(TESTS / f) for f in args.only.split(",")])
        base = json.loads(MAP_PATH.read_text(encoding="utf-8"))
        now = to_record(inv, run)
        missing = [e for e in verdict(inv, base, allow) if e.startswith("UNREACHED")]
        left = [e for e in missing if re.sub(r"^UNREACHED (branch|except arm|function) ", "", e) not in set(now["covered_branches"]) | set(now["covered_handlers"]) | set(now["functions"])]
        print(f"of {len(missing)} unreached, {len(left)} are still not reached by these files:")
        for e in left:
            print("  ", e)
        return 0
    if args.quick or args.reuse_map:
        if not MAP_PATH.exists():
            print("no recorded map: run the full check once")
            return 1
        recorded = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    else:
        sys.path.insert(0, str(SRC.parent))
        run = measure()
        recorded = to_record(inv, run)
        MAP_PATH.write_text(json.dumps(recorded, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"suite: pytest exit {run['pytest_exit']} in {run['seconds']} s")
    errors = verdict(inv, recorded, allow)
    print(
        f"functions {len(inv['functions'])}, branch directions {len({_branch_key(k) for k in inv['branches']})}, "
        f"except arms {len(inv['handlers'])}, allowed {len(allow)}"
    )
    unreached_fn = [k for k in inv["functions"] if k in recorded.get("all_functions", []) and k not in recorded.get("functions", {}) and k not in allow]
    grouped: dict[str, list[str]] = {}
    for e in errors:
        head, _, rest = e.partition(" ")
        kind_rest = e.split(" ", 2)
        key = e.split("::", 2)[0] + "::" + (e.split("::")[1] if "::" in e else "")
        grouped.setdefault(f"{kind_rest[0]} {kind_rest[1] if kind_rest[0] == 'UNREACHED' else ''} {key}", []).append(e)
    shown = 0
    for k, items in grouped.items():
        print(f"  {k.strip()}: {len(items)}")
        if args.all:
            for e in items:
                print("    ", e)
        shown += 1
    if unreached_fn:
        print(f"unreached functions: {len(unreached_fn)}")
        for k in unreached_fn:
            print("  UNREACHED function", k)
    if not args.quick and not args.no_mutate:
        print("running mutants ...", flush=True)
        # an equivalent mutant (no test can tell it from the source) is allowed with its reason, like a branch
        allowed = {k for k, why in allow.items() if k.startswith("mutant::") and why.strip()}
        only = None
        if args.only_timeouts:
            only = {m.group(1).strip() for m in re.finditer(r"^\s*TIMEOUT (\S+:\d+ .+)$", Path(args.only_timeouts).read_text(encoding="utf-8", errors="replace"), re.M)}
            print(f"rerunning {len(only)} mutants that timed out before")
        if args.only_list:
            listed = only_from_list(Path(args.only_list))
            only = (only or set()) | listed
            print(f"rerunning {len(listed)} mutants named in {args.only_list}")
        res = mutation_run(recorded, None if args.mutants == "all" or only is not None else int(args.mutants), args.seed, args.workers, allowed, args.timeout, only)
        print(f"mutants: pool {res['pool']}, ran {res['ran']} (seed {args.seed}), killed {res['killed']}, timeout {res['timeout']}, survived {len(res['survivors'])}, unreached {len(res['unreached'])}")
        for s in res["timeouts"]:
            print(f"  TIMEOUT {s['file']}:{s['line']} {s['qual']}: {s['desc']}")
        for s in res["survivors"]:
            print(f"  SURVIVED {s['file']}:{s['line']} {s['qual']}: {s['desc']}")
        for s in res["unreached"]:
            print(f"  NO TEST REACHES {s['file']}:{s['line']} {s['qual']}: {s['desc']}")
    pending = [s for s in res["timeouts"] if f"mutant::{s['file']}::{s['qual']}::{s['desc']}@{s['line']}" not in allowed] if (not args.quick and not args.no_mutate) else []
    if pending:
        print(f"TIMEOUT not yet judged: {len(pending)} (rerun with --only-timeouts FILE --timeout 900 --workers 4; a real infinite loop goes into the allow-list with its reason)")
    survived = bool(res["survivors"]) or bool(pending) if (not args.quick and not args.no_mutate) else False
    return 1 if (errors or unreached_fn or survived or (not args.quick and recorded.get("pytest_exit"))) else 0


if __name__ == "__main__":
    raise SystemExit(main())
