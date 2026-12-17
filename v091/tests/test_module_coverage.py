"""src/tofu_duplex の各モジュールに対応するテストファイルがあることを確かめる。

対応規則: <module>.py には tests/test_<module>.py を置く。無ければ落ちる。
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "tofu_duplex"
MODULES = sorted(p.stem for p in PKG.glob("*.py") if p.stem != "__init__")


def test_modules_found():
    assert MODULES


@pytest.mark.parametrize("module", MODULES)
def test_module_has_test_file(module: str):
    t = ROOT / "tests" / f"test_{module}.py"
    assert t.is_file(), f"tests/test_{module}.py がありません"
    assert "def test_" in t.read_text(encoding="utf-8"), f"{t.name} にテストがありません"
