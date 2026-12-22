"""Stdlib-unittest deterministic checks for v0.9.4 memory hygiene and proactive defaults.

The project venv intentionally does not carry pytest, so this file is executable both as
`python -m unittest v094.tests.test_v094_memory_and_proactive` and directly as a script.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from tofu_duplex.memory import (
    MEMORY_SUMMARY_MAX_CHARS,
    MEMORY_SUMMARY_MAX_LINES,
    MEMORY_SUMMARY_SYSTEM,
    EvictedTurn,
    build_memory_update_prompt,
    clean_memory_summary,
    clean_memory_summary_detailed,
)
from tofu_duplex.proactive import ProactiveConfig
from tofu_duplex.server import build_proactive_config, parse_args


class TestMemoryPromptConstants(unittest.TestCase):
    def test_prompts_have_no_simplified_kanji_and_share_limits(self) -> None:
        prompt = build_memory_update_prompt(
            "- ご学友は猫を飼っている",
            [EvictedTurn(turn_id=1, user_text="猫の名前はモカ", ai_text="かわいいですね")],
        )
        surface = f"{MEMORY_SUMMARY_SYSTEM}\n{prompt}"
        self.assertNotIn("复述", surface)
        self.assertIn("復唱", MEMORY_SUMMARY_SYSTEM)
        self.assertIn(str(MEMORY_SUMMARY_MAX_CHARS), MEMORY_SUMMARY_SYSTEM)
        self.assertIn(str(MEMORY_SUMMARY_MAX_CHARS), prompt)
        self.assertIn(str(MEMORY_SUMMARY_MAX_LINES), MEMORY_SUMMARY_SYSTEM)
        self.assertIn(str(MEMORY_SUMMARY_MAX_LINES), prompt)


class TestMemorySummaryCleaning(unittest.TestCase):
    def test_default_cap_is_220_and_trims_to_whole_lines(self) -> None:
        lines = [
            "- ご学友は" + "あ" * 64,
            "- トウフは" + "い" * 64,
            "- ご学友は" + "う" * 64,
            "- トウフは" + "え" * 64,
        ]
        raw = "\n".join(lines)
        self.assertGreater(len(raw), MEMORY_SUMMARY_MAX_CHARS)
        out = clean_memory_summary(raw)
        self.assertLessEqual(len(out), MEMORY_SUMMARY_MAX_CHARS)
        self.assertTrue(out.startswith(lines[0]))
        for line in out.splitlines():
            self.assertIn(line, lines)

    def test_explicit_max_chars_is_still_respected(self) -> None:
        out = clean_memory_summary("- ご学友は猫を飼っている", max_chars=10)
        self.assertLessEqual(len(out), 10)
        self.assertTrue(out.endswith("…"))

    def test_detailed_counts_subjectless_drops_without_inventing_subjects(self) -> None:
        raw = (
            "会話メモ:\n"
            "- 猫の名前はモカ\n"
            "- ご学友は猫を飼っている\n"
            "・週末は北海道へ行く予定\n"
            "- トウフは読書が好き\n"
            "今日はいい天気ですね\n"
        )
        res = clean_memory_summary_detailed(raw)
        self.assertEqual(res.dropped_no_subject_count, 3)
        self.assertEqual(res.kept_line_count, 2)
        self.assertEqual(res.summary, "- ご学友は猫を飼っている\n- トウフは読書が好き")
        self.assertFalse(res.truncated)
        self.assertNotIn("猫の名前はモカ", res.summary)
        self.assertNotIn("週末は北海道", res.summary)
        self.assertNotIn("いい天気", res.summary)

    def test_detailed_reports_line_cap_truncation(self) -> None:
        raw = "\n".join(f"- ご学友は項目{i}について話した" for i in range(6))
        res = clean_memory_summary_detailed(raw)
        self.assertEqual(res.kept_line_count, MEMORY_SUMMARY_MAX_LINES)
        self.assertEqual(res.dropped_no_subject_count, 0)
        self.assertTrue(res.truncated)

    def test_empty_and_all_subjectless_input(self) -> None:
        self.assertEqual(clean_memory_summary(""), "")
        res = clean_memory_summary_detailed("```\n- ただのメモ\n```")
        self.assertEqual(res.summary, "")
        self.assertEqual(res.dropped_no_subject_count, 1)
        self.assertEqual(res.kept_line_count, 0)
        self.assertFalse(res.truncated)


class TestProactiveConfigDefaults(unittest.TestCase):
    def test_max_consecutive_initiatives_default_is_one(self) -> None:
        self.assertEqual(ProactiveConfig().max_consecutive_initiatives, 1)

    def test_dataclass_defaults_match_cli_defaults(self) -> None:
        args = parse_args(["--model", "m.gguf", "--mmproj", "mm.gguf"])
        cli_cfg = build_proactive_config(args)
        dataclass_cfg = ProactiveConfig()
        for f in dataclasses.fields(ProactiveConfig):
            with self.subTest(field=f.name):
                self.assertEqual(getattr(cli_cfg, f.name), getattr(dataclass_cfg, f.name))


if __name__ == "__main__":
    unittest.main()
