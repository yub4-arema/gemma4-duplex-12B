"""The facts behind the equivalent-mutant entries of `scripts/test_guard_allow.json`, checked on the source.

Why: an allow-list reason is a claim about the code. If the code changes so that the claim no longer holds, the
entry must not silently keep excusing a mutant.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "tofu_duplex"


def _callers(file: str, attr: str) -> list[str]:
    """Names of the innermost functions that call `<x>.attr(...)`."""
    tree = ast.parse((SRC / file).read_text(encoding="utf-8"))
    found: list[str] = []

    def walk(node: ast.AST, stack: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, [*stack, child.name])
                continue
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == attr:
                found.append(stack[-1] if stack else "<module>")
            walk(child, stack)

    walk(tree, [])
    return found


def test_the_server_enters_playback_only_where_it_resets_the_yield_flag() -> None:
    """`yield_sent` starts False and is reset by `_reply` and an accepted `playback.started`: nothing else plays."""
    assert sorted(_callers("server.py", "enter_playing")) == ["_announce", "_generate_sync"]
