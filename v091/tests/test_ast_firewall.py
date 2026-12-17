"""AST 防火壁: クラスの外から private 属性・FSM のラッチを書き換えていないことを見る。

状態を変えるときは所定の公開メソッドを通す。違反は落ちたまま残す（緩めない）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIRS = ("src", "scripts", "train")
# DuplexSession の FSM 内部状態・ラッチ。ここに無くても `_xxx` は常に対象。
LATCHES = {"speech_seen_in_span", "playing"}
SELF_NAMES = {"self", "cls"}


def _py_files() -> list[Path]:
    out: list[Path] = []
    for d in DIRS:
        out += [p for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts]
    return sorted(out)


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _targets(node: ast.AST):
    if isinstance(node, ast.Assign):
        yield from node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        yield node.target
    elif isinstance(node, ast.Delete):
        yield from node.targets
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        yield node.target
    elif isinstance(node, ast.NamedExpr):
        yield node.target
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for it in node.items:
            if it.optional_vars is not None:
                yield it.optional_vars


def _flatten(t: ast.AST):
    if isinstance(t, (ast.Tuple, ast.List)):
        for e in t.elts:
            yield from _flatten(e)
    elif isinstance(t, ast.Starred):
        yield from _flatten(t.value)
    else:
        yield t


def _own_attrs(cls: ast.ClassDef) -> set[str]:
    """クラス本体のメソッド内で self.X に代入している名前（所有する属性）。"""
    names: set[str] = set()
    for fn in ast.walk(cls):
        for tgt in _targets(fn):
            for t in _flatten(tgt):
                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                        and t.value.id == "self"):
                    names.add(t.attr)
    return names


class _Finder(ast.NodeVisitor):
    def __init__(self) -> None:
        self.hits: list[tuple[int, str]] = []
        self.stack: list[ast.ClassDef] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    def _check_attr(self, t: ast.Attribute, lineno: int) -> None:
        recv = t.value
        attr = t.attr
        watched = _is_private(attr) or attr in LATCHES
        if not watched:
            return
        if isinstance(recv, ast.Name) and recv.id in SELF_NAMES:
            # self 経由はそのクラスの中でだけ許す。クラス外の関数では違反。
            if not self.stack:
                self.hits.append((lineno, f"クラス外で self.{attr} を書き換え"))
            return
        self.hits.append((lineno, f"外部から .{attr} を書き換え"))

    def generic_visit(self, node: ast.AST) -> None:
        for tgt in _targets(node):
            for t in _flatten(tgt):
                if isinstance(t, ast.Attribute):
                    self._check_attr(t, getattr(t, "lineno", node.lineno))
                elif (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Attribute)
                      and not (isinstance(t.value.value, ast.Name) and t.value.value.id in SELF_NAMES)):
                    # obj._buf[i] = ... のような中身の書き換え
                    if _is_private(t.value.attr) or t.value.attr in LATCHES:
                        self.hits.append((t.lineno, f"外部から .{t.value.attr}[...] を書き換え"))
        if isinstance(node, ast.Call):
            f = node.func
            fname = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if fname in {"setattr", "delattr", "__setattr__"}:
                args = node.args
                first_is_self = bool(args) and isinstance(args[0], ast.Name) and args[0].id in SELF_NAMES
                if isinstance(f, ast.Attribute) and fname == "__setattr__":
                    first_is_self = isinstance(f.value, ast.Name) and f.value.id in SELF_NAMES
                if not first_is_self:
                    self.hits.append((node.lineno, f"{fname}() による属性の書き換え"))
            # obj.__dict__.update(...) / vars(obj).update(...)
            if isinstance(f, ast.Attribute) and f.attr == "update":
                v = f.value
                if (isinstance(v, ast.Attribute) and v.attr == "__dict__") or (
                        isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "vars"):
                    self.hits.append((node.lineno, "__dict__ / vars() による属性の書き換え"))
        super().generic_visit(node)


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    f = _Finder()
    f.visit(tree)
    rel = path.relative_to(ROOT).as_posix()
    return [f"{rel}:{ln}: {msg}" for ln, msg in sorted(set(f.hits))]


def test_python_files_found():
    assert any(p.parts[-3:-1] == ("src", "tofu_duplex") for p in _py_files())


@pytest.mark.parametrize("path", _py_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_private_or_latch_write_from_outside(path: Path):
    v = _violations(path)
    assert not v, "内部状態の迂回書き換え:\n" + "\n".join(v)


def test_finder_detects_known_bad_patterns():
    """検査器自身の確認（検出できなければ防火壁が素通しになる）。"""
    bad = (
        "class A:\n    def f(self): self._x = 1\n"
        "def g(s):\n    s._turn_start = 0\n    s.playing = True\n    s.speech_seen_in_span += 1\n"
        "    setattr(s, 'playing', 1)\n    s._buf[0] = 1\n    del s._open_span\n"
        "def h(self):\n    self._y = 1\n"
    )
    f = _Finder()
    f.visit(ast.parse(bad))
    lines = {ln for ln, _ in f.hits}
    assert lines == {4, 5, 6, 7, 8, 9, 11}, sorted(lines)
