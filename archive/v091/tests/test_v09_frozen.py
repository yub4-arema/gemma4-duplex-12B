"""v09 is frozen (`v091/AGENTS.md`): no file in it may change, and no v091 code may import or write there."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import pytest

V091_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V091_ROOT.parent
if str(V091_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(V091_ROOT / "scripts"))

import check_v09_frozen  # noqa: E402

_WRITE_TARGET_RE = re.compile(r"(?:OUT|REPORT|REVIEW|AUDIT)\w*\s*=\s*V09_ROOT")


@pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="not a git checkout")
def test_v09_is_untouched() -> None:
    assert check_v09_frozen.problems() == []


def test_the_package_under_test_is_the_v091_one() -> None:
    sys.path.insert(0, str(V091_ROOT / "src"))
    import tofu_duplex

    assert Path(tofu_duplex.__file__).resolve().is_relative_to(V091_ROOT)


def test_no_script_names_a_v09_output() -> None:
    for script in sorted((V091_ROOT / "scripts").glob("*.py")):
        assert not _WRITE_TARGET_RE.search(script.read_text(encoding="utf-8")), script.name
