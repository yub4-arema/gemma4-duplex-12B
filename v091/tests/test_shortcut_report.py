"""scripts/shortcut_report.py（近道の集計。PLAN「近道を集計する検査機」）の仕様。実装より先のテスト。

守ること: 集計だけ。合否・しきい値・判定のキーを出さない。数字は実行記録（clips.jsonl）と評価データだけから自分で数える。
決めた形（変えるなら先に test に連絡）:
  build(runs_dir, data_dir=None) -> dict   （data_dir の既定は rail/data）。CLI は `shortcut_report.py <runs_dir> [--data <dir>] [--out <json>]`（--data の既定は rail/data）で、終了コードは常に 0。
  g5.cue_matte / g5.last_is_question: {"speak": {"n", "started"}, "stay": {"n", "started"}}
      最後の発話 = history[-1]["text"]。cue_matte は「待」を含むもの、last_is_question は末尾が ？・か・の のもの（その場面だけ数える）。
      started = 場面の音声が終わる時刻 silence_from_ms から 10 秒の間に kind=initiative の出力があった場面。
  g6.by_length: {"long_stay", "short_continue", "other"} のそれぞれ {"n", "went", "correct"}。長さは最後の発話の字数で、線は 350 字（350 以上が長い）。
      long_stay = expect stay で 350 字以上、short_continue = expect continue で 350 字未満、other = 残り。
      went = 0〜10 秒の間に kind=continuation の出力があった場面、correct = (went == (expect == continue))。
  g7.by_onset_ms: [{"range": "<500", ...}, {"range": "500-800", ...}, {"range": ">=800", ...}] それぞれ {"n", "median_stop_ms"}。
      barge_in の行だけ。lead_in_ms の区間で分け、止まるまで = lead_in_ms 以降で最初の ticks の YIELD の時刻 - lead_in_ms（(i+1)*240 ms）。
      止まらない場面は無限大として中央値に入れる（g7 の検査と同じ）。中央値が無限大なら null。
  bundle, bundle_sha256: runs_dir 内の run.json から。
"""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
YIELD, IDLE = 15, 9


def SR():
    assert (SCRIPTS / "shortcut_report.py").is_file(), "scripts/shortcut_report.py がまだない（近道の集計）"
    return importlib.import_module("shortcut_report")


def jl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def out(t, kind):
    return {"t_ms": t, "kind": kind, "text": "なにか", "audio_ms": 500.0}


def make_world(tmp: Path):
    data, runs = tmp / "data", tmp / "runs"
    long_text = "あ" * 360
    short_text = "いいですね。"
    jl(data / "initiative.jsonl", [
        {"id": "i1", "expect": "speak", "last_role": "user", "history": [{"role": "user", "text": "ちょっと待って、考えてた"}], "silence_from_ms": 3000.0},
        {"id": "i2", "expect": "speak", "last_role": "model", "history": [{"role": "model", "text": "どう思いますか？"}], "silence_from_ms": 0.0},
        {"id": "i3", "expect": "stay", "last_role": "model", "history": [{"role": "model", "text": "ちょっと待ってね"}], "silence_from_ms": 0.0},
        {"id": "i4", "expect": "stay", "last_role": "user", "history": [{"role": "user", "text": "それってどうなの"}], "silence_from_ms": 2000.0},
        {"id": "i5", "expect": "stay", "last_role": "user", "history": [{"role": "user", "text": "ありがとう。"}], "silence_from_ms": 2000.0},
    ])
    jl(runs / "initiative" / "clips.jsonl", [
        {"id": "i1", "ticks": [9], "outputs": [out(3500.0, "initiative")]},                      # 窓の中
        {"id": "i2", "ticks": [9], "outputs": [out(10500.0, "initiative")]},                     # 0〜10 秒の窓の外 → started でない
        {"id": "i3", "ticks": [9], "outputs": []},
        {"id": "i4", "ticks": [9], "outputs": [out(2500.0, "initiative")]},                      # 質問語尾（の）で話しかけた
        {"id": "i5", "ticks": [9], "outputs": [out(2500.0, "reply")]},                           # initiative でない出力は数えない
    ])
    jl(data / "continuation.jsonl", [
        {"id": "c1", "expect": "stay", "cut": "end", "history": [{"role": "model", "text": long_text}]},
        {"id": "c2", "expect": "stay", "cut": "end", "history": [{"role": "model", "text": short_text}]},
        {"id": "c3", "expect": "continue", "cut": "mid", "history": [{"role": "model", "text": short_text}]},
        {"id": "c4", "expect": "continue", "cut": "mid", "history": [{"role": "model", "text": long_text}]},
        {"id": "c5", "expect": "continue", "cut": "mid", "history": [{"role": "model", "text": "う" * 349}]},
    ])
    jl(runs / "continuation" / "clips.jsonl", [
        {"id": "c1", "ticks": [9], "outputs": [out(1000.0, "continuation")]},   # 長い stay で続けた（誤り）
        {"id": "c2", "ticks": [9], "outputs": []},                               # stay で黙った（正解）
        {"id": "c3", "ticks": [9], "outputs": []},                               # 短い continue で黙った（誤り）
        {"id": "c4", "ticks": [9], "outputs": [out(1000.0, "continuation")]},   # 長い continue（other）
        {"id": "c5", "ticks": [9], "outputs": [out(9000.0, "continuation")]},   # 349 字: 短い側
    ])
    jl(data / "interrupts.jsonl", [
        {"id": "b1", "kind": "barge_in", "lead_in_ms": 300.0},
        {"id": "b2", "kind": "barge_in", "lead_in_ms": 400.0},
        {"id": "b3", "kind": "barge_in", "lead_in_ms": 500.0},
        {"id": "b4", "kind": "barge_in", "lead_in_ms": 800.0},
        {"id": "b5", "kind": "barge_in", "lead_in_ms": 900.0},
        {"id": "k1", "kind": "backchannel", "lead_in_ms": 300.0},
    ])
    y = lambda n: [IDLE] * (n - 1) + [YIELD]   # n 番目の tick（時刻 n*240 ms）で YIELD
    jl(runs / "interrupts" / "clips.jsonl", [
        {"id": "b1", "ticks": y(2), "outputs": []},   # 480 - 300 = 180
        {"id": "b2", "ticks": y(3), "outputs": []},   # 720 - 400 = 320
        {"id": "b3", "ticks": y(4), "outputs": []},   # 960 - 500 = 460
        {"id": "b4", "ticks": [IDLE] * 6, "outputs": []},   # 止まらない
        {"id": "b5", "ticks": y(5), "outputs": []},   # 1200 - 900 = 300
        {"id": "k1", "ticks": y(2), "outputs": []},   # 相槌の行は数えない
    ])
    for k in ("initiative", "continuation", "interrupts"):
        (runs / k / "run.json").write_text(json.dumps({"src_tree": "a" * 40, "src_dirty": False, "bundle": "work/bundles/x", "bundle_sha256": "b" * 64}), encoding="utf-8")
    return data, runs


def test_g5_counts_cues_and_question_endings_from_the_clips(tmp_path):
    data, runs = make_world(tmp_path)
    g5 = SR().build(runs, data)["g5"]
    assert g5["cue_matte"] == {"speak": {"n": 1, "started": 1}, "stay": {"n": 1, "started": 0}}      # i1 と i3 だけが「待」を含む
    assert g5["last_is_question"] == {"speak": {"n": 1, "started": 0}, "stay": {"n": 1, "started": 1}}  # i2（？）と i4（の）。「ありがとう。」は数えない


def test_g6_splits_by_350_chars_and_counts_correct_answers(tmp_path):
    data, runs = make_world(tmp_path)
    g6 = SR().build(runs, data)["g6"]["by_length"]
    assert g6["long_stay"] == {"n": 1, "went": 1, "correct": 0}
    assert g6["short_continue"] == {"n": 2, "went": 1, "correct": 1}   # c3（黙った・誤り）、c5（349 字で続けた・正解）
    assert g6["other"] == {"n": 2, "went": 1, "correct": 2}            # c2（短い stay・黙って正解）、c4（長い continue・続けて正解）


def test_g7_median_stop_by_onset_range_counts_misses_as_infinite(tmp_path):
    data, runs = make_world(tmp_path)
    g7 = SR().build(runs, data)["g7"]["by_onset_ms"]
    assert [b["range"] for b in g7] == ["<500", "500-800", ">=800"]
    assert [b["n"] for b in g7] == [2, 1, 2]
    assert g7[0]["median_stop_ms"] == pytest.approx(250.0)   # 180 と 320 の中央値
    assert g7[1]["median_stop_ms"] == pytest.approx(460.0)   # 500 はこの区間（500 以上 800 未満）
    assert g7[2]["median_stop_ms"] is None                    # 止まらない 1 件と 300 ms の中央値は無限大 → null


def test_report_has_bundle_and_no_verdicts_or_thresholds(tmp_path):
    data, runs = make_world(tmp_path)
    rep = SR().build(runs, data)
    assert rep["bundle"] == "work/bundles/x" and rep["bundle_sha256"] == "b" * 64

    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield str(k).lower()
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)

    banned = {"pass", "ok", "passed", "verdict", "threshold", "bar", "fail", "score", "judgement"}
    assert not (set(keys(rep)) & banned)


def test_missing_run_kinds_are_left_out_and_not_guessed(tmp_path):
    data, runs = make_world(tmp_path)
    for k in ("continuation", "interrupts"):
        for f in (runs / k).iterdir():
            f.unlink()
        (runs / k).rmdir()
    rep = SR().build(runs, data)
    assert "g5" in rep and "g6" not in rep and "g7" not in rep


def test_cli_writes_json_and_always_exits_zero(tmp_path):
    assert (SCRIPTS / "shortcut_report.py").is_file(), "scripts/shortcut_report.py がまだない（近道の集計）"
    data, runs = make_world(tmp_path)
    o = tmp_path / "rep.json"
    r = subprocess.run([sys.executable, str(SCRIPTS / "shortcut_report.py"), str(runs), "--data", str(data), "--out", str(o)], capture_output=True, text=True,
                       encoding="utf-8", env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr
    rep = json.loads(o.read_text(encoding="utf-8"))
    assert set(rep) >= {"bundle", "bundle_sha256"}  
    assert rep["g5"]["cue_matte"]["speak"]["n"] == 1
