"""work/rail_runs/ の実行記録が rail/docs/run_format.md の形式どおりかを見る。

記録が無いときは通す（記録なし）。あれば厳密に検査する。目標の合否は見ない。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "work" / "rail_runs"
TICK_VALUES = {9, 12, 14, 15}
KINDS = {"reply", "backchannel", "initiative", "continuation"}
SHA = re.compile(r"^[0-9a-f]{64}$")
KNOWN = {"eval_v2", "talks_test", "yield_real", "interrupts", "initiative", "continuation", "blind_listen"}


def _run_dirs() -> list[Path]:
    return sorted(p for p in RUNS.iterdir() if p.is_dir()) if RUNS.is_dir() else []


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check_run_json(obj) -> list[str]:
    e: list[str] = []
    if not isinstance(obj, dict):
        return ["run.json がオブジェクトでない"]
    want = {"src_tree": str, "src_dirty": bool, "bundle": str, "bundle_sha256": str}
    for k, t in want.items():
        if k not in obj:
            e.append(f"run.json に {k} がない")
        elif not isinstance(obj[k], t):
            e.append(f"run.json の {k} の型が違う")
    if isinstance(obj.get("bundle_sha256"), str) and not SHA.match(obj["bundle_sha256"]):
        e.append("bundle_sha256 が SHA-256 の 16 進でない")
    if isinstance(obj.get("src_tree"), str) and not re.match(r"^[0-9a-f]{40}$", obj["src_tree"]):
        e.append("src_tree が git のツリー ID でない")
    return e


def check_clip(c) -> list[str]:
    e: list[str] = []
    if not isinstance(c, dict):
        return ["行がオブジェクトでない"]
    if not isinstance(c.get("id"), str) or not c.get("id"):
        e.append("id が文字列でない")
    if c.get("id") != "ambient" and not (isinstance(c.get("audio_sha256"), str) and SHA.match(c["audio_sha256"])):
        e.append("audio_sha256 が SHA-256 でない")
    ticks = c.get("ticks")
    if not isinstance(ticks, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in ticks):
        e.append("ticks が整数の配列でない")
    elif any(t not in TICK_VALUES for t in ticks):
        e.append(f"ticks に 9/12/14/15 以外がある: {sorted(set(ticks) - TICK_VALUES)}")
    outs = c.get("outputs")
    if not isinstance(outs, list):
        e.append("outputs が配列でない")
    else:
        for i, o in enumerate(outs):
            if not isinstance(o, dict):
                e.append(f"outputs[{i}] がオブジェクトでない")
                continue
            if not _num(o.get("t_ms")) or o["t_ms"] < 0:
                e.append(f"outputs[{i}].t_ms が 0 以上の数でない")
            if o.get("kind") not in KINDS:
                e.append(f"outputs[{i}].kind が不正: {o.get('kind')!r}")
            if not isinstance(o.get("text"), str):
                e.append(f"outputs[{i}].text が文字列でない")
            if not _num(o.get("audio_ms")) or o["audio_ms"] < 0:
                e.append(f"outputs[{i}].audio_ms が 0 以上の数でない")
    return e


def check_judgment(j) -> list[str]:
    e: list[str] = []
    if not isinstance(j, dict):
        return ["行がオブジェクトでない"]
    if not isinstance(j.get("id"), str):
        e.append("id が文字列でない")
    if j.get("a_is") not in {"v091", "v090"}:
        e.append("a_is が v091 / v090 でない")
    raw = j.get("raw")
    if not isinstance(raw, str):
        e.append("raw が文字列でない")
    else:
        last = [ln.strip() for ln in raw.strip().splitlines()[-2:]]
        pat = [r"^声: ?(A|B|引き分け)$", r"^中身: ?(A|B|引き分け)$"]
        if len(last) < 2 or not all(re.match(p, s) for p, s in zip(pat, last)):
            e.append("raw の最後の 2 行が `声: …` `中身: …` の形でない")
    return e


def _jsonl(path: Path) -> tuple[list, list[str]]:
    rows, errs = [], []
    for n, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            errs.append(f"{path.name}:{n}: 空行")
            continue
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError as ex:
            errs.append(f"{path.name}:{n}: JSON でない ({ex})")
    return rows, errs


def check_run_dir(d: Path) -> list[str]:
    e: list[str] = []
    if d.name not in KNOWN:
        e.append(f"{d.name}: 仕様にない記録名")
    if d.name == "blind_listen":
        p = d / "judgments.jsonl"
        if not p.is_file():
            return e + ["judgments.jsonl がない"]
        rows, errs = _jsonl(p)
        e += errs
        for i, r in enumerate(rows):
            e += [f"judgments.jsonl 行{i + 1}: {m}" for m in check_judgment(r)]
        return e
    rj = d / "run.json"
    if not rj.is_file():
        e.append("run.json がない")
    else:
        try:
            e += check_run_json(json.loads(rj.read_text(encoding="utf-8")))
        except json.JSONDecodeError as ex:
            e.append(f"run.json が JSON でない ({ex})")
    cj = d / "clips.jsonl"
    if not cj.is_file():
        return e + ["clips.jsonl がない"]
    rows, errs = _jsonl(cj)
    e += errs
    ids = [r.get("id") for r in rows if isinstance(r, dict)]
    if len(ids) != len(set(ids)):
        e.append("clips.jsonl に id の重複がある")
    if not rows:
        e.append("clips.jsonl が空")
    for i, r in enumerate(rows):
        e += [f"clips.jsonl 行{i + 1}: {m}" for m in check_clip(r)]
    if d.name == "eval_v2" and "ambient" in ids:
        amb = next(r for r in rows if r.get("id") == "ambient")
        n = len(amb.get("ticks", []))
        if n != 1250:  # 300 秒 / 240 ms。SPEAK 後の再開ぶんは含めない下限で見る
            if n < 1250:
                e.append(f"ambient の ticks が 300 秒ぶん(1250)に足りない: {n}")
    return e


def test_run_records_format():
    dirs = _run_dirs()
    if not dirs:
        assert not RUNS.exists() or not any(RUNS.iterdir())  # 記録なし
        return
    errs = [f"{d.name}: {m}" for d in dirs for m in check_run_dir(d)]
    assert not errs, "\n".join(errs)


# --- 検査器自身の確認 ---
GOOD_CLIP = {"id": "a", "audio_sha256": "0" * 64, "ticks": [9, 14, 12],
             "outputs": [{"t_ms": 1.0, "kind": "reply", "text": "x", "audio_ms": 2.0}]}


def test_checker_accepts_good():
    assert check_clip(GOOD_CLIP) == []
    assert check_run_json({"src_tree": "a" * 40, "src_dirty": False, "bundle": "b", "bundle_sha256": "c" * 64}) == []
    assert check_judgment({"id": "s", "a_is": "v091", "raw": "x\n声: A\n中身: 引き分け"}) == []


@pytest.mark.parametrize("mut", [
    {"ticks": [9, 13]}, {"ticks": "9"}, {"audio_sha256": "zz"}, {"outputs": [{"t_ms": 1, "kind": "x", "text": "", "audio_ms": 1}]},
    {"outputs": [{"t_ms": -1, "kind": "reply", "text": "", "audio_ms": 1}]}, {"id": ""},
])
def test_checker_rejects_bad_clip(mut):
    assert check_clip({**GOOD_CLIP, **mut})


def test_checker_rejects_bad_run_json_and_judgment():
    assert check_run_json({"src_tree": "a"})
    assert check_run_json({"src_tree": "a" * 40, "src_dirty": "no", "bundle": "b", "bundle_sha256": "c" * 64})
    assert check_judgment({"id": "s", "a_is": "x", "raw": "声: A"})
