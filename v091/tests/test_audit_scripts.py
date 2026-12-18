"""audit_dataset.py の台本入口（Gemini Task の g8/g4/g5/g6/g7 の jsonl の学習前監査）。

機械テンプレが 1 件でも混ざる・評価と重なる・同じ文が別の役に使われるなら、非 0 で終わる。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_dataset as A  # noqa: E402
from test_audit_manifest import UTTER  # noqa: E402

EV = {"texts": {"評価側にだけ出てくる独特な話題について語っている長めの文章です"}, "hashes": set(),
      "speakers": set(), "unresolved_eval_ids": 0}


def write(folder: Path, name: str, rows: list[dict]) -> None:
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def build(tmp: Path, mutate=None) -> Path:
    u = UTTER
    files = {
        "g8_decl": [{"id": f"g8d_{i}", "text": u[i]} for i in range(0, 6)],
        "g8_wait": [{"id": f"g8w_{i}", "text": u[6 + i][:12] + "、"} for i in range(6)],
        "g4_talks": [{"id": f"g4_{i}", "segments": [{"text": u[12 + i] + "。", "bc": False}]} for i in range(4)],
        "g5_scenes": [
            {"id": f"g5_{i}", "expect": ("speak", "stay")[i % 2], "last_role": "model", "user_final": "",
             "history": [{"role": "user", "text": u[16 + i]}, {"role": "model", "text": u[20 + i]}]}
            for i in range(4)
        ],
        "g6_scenes": [
            {"id": f"g6_{i}", "expect": ("continue", "stay")[i % 2], "cut": "end",
             "history": [{"role": "user", "text": u[24 + i]}, {"role": "model", "text": u[i + 8]}]}
            for i in range(4)
        ],
        "g7_barge": [{"id": f"g7b_{i}", "ai_segments": [u[i][:20] + "、", u[i][20:] + "。"], "user_text": u[10 + i]} for i in range(4)],
        "g7_backchannel": [{"id": f"g7c_{i}", "ai_segments": [u[14 + i][:20] + "、", u[14 + i][20:] + "。"], "bc_text": "うん"} for i in range(4)],
    }
    if mutate:
        mutate(files)
    for n, rows in files.items():
        write(tmp, n, rows)
    return tmp


def run(tmp, mutate=None):
    return A.audit_scripts(build(tmp, mutate), ev=EV)


def failed(rep):
    out = []
    for k, c in rep["checks"].items():
        if "pass" in c and not c["pass"]:
            out.append(k)
        out += [f"{k}/{t}" for t, v in c.items() if isinstance(v, dict) and not v.get("pass", True)]
    return out


def test_clean_scripts_pass(tmp_path):
    rep, ok = run(tmp_path)
    assert ok and not failed(rep), failed(rep)


def test_missing_file_fails(tmp_path):
    build(tmp_path)
    (tmp_path / "g7_backchannel.jsonl").unlink()
    rep, ok = A.audit_scripts(tmp_path, ev=EV)
    assert not ok and rep["checks"]["S0_files"]["missing"] == ["g7_backchannel"]


def test_reply_sentence_reused_in_scenes_fails(tmp_path):
    def m(f):
        for r in f["g5_scenes"]:
            r["history"][1]["text"] = "承知しました。確認してきますね。"
    rep, ok = run(tmp_path, m)
    assert not ok and any("T3" in x or "T1" in x for x in failed(rep)), failed(rep)


def test_fixed_dummy_response_fails(tmp_path):
    def m(f):
        for r in f["g6_scenes"]:
            r["history"][1]["text"] = "なるほど、そうなんですね。"
    rep, ok = run(tmp_path, m)
    assert not ok and any("T2" in x for x in failed(rep))


def test_duplicate_g8_sentences_fail(tmp_path):
    def m(f):
        for r in f["g8_decl"][1:5]:
            r["text"] = f["g8_decl"][0]["text"]
    rep, ok = run(tmp_path, m)
    assert not ok and "g8_decl/T1_exact_duplicates" in failed(rep)


@pytest.mark.parametrize("where", ["g4_talks", "g7_barge_user"])
def test_eval_overlap_fails(tmp_path, where):
    def m(f):
        if where == "g4_talks":
            f["g4_talks"][0]["segments"] = [{"text": "ところで評価側にだけ出てくる独特な話題の件ですが。", "bc": False}]
        else:
            f["g7_barge"][0]["user_text"] = "ところで評価側にだけ出てくる独特な話題の件ですが"
    rep, ok = run(tmp_path, m)
    assert not ok and not rep["checks"]["S1_no_overlap_with_rail_data"]["pass"]


def test_same_ai_text_in_barge_and_backchannel_fails(tmp_path):
    def m(f):
        f["g7_backchannel"][0]["ai_segments"] = list(f["g7_barge"][0]["ai_segments"])
    rep, ok = run(tmp_path, m)
    assert not ok and rep["checks"]["S2_cross_file_reuse"]["g7_shared_ai_texts"] == 1


def test_wait_made_by_cutting_decl_fails(tmp_path):
    def m(f):
        f["g8_wait"][0]["text"] = f["g8_decl"][0]["text"].rstrip("。") 
    rep, ok = run(tmp_path, m)
    assert not ok and rep["checks"]["S2_cross_file_reuse"]["g8_wait_is_decl_minus_ending"] == 1


def build_more(tmp: Path, mutate=None) -> Path:
    u = UTTER
    files = {
        "m5_stay_think": [
            {"id": f"m5s_{i}", "expect": "stay", "last_role": "model", "user_final": "",
             "history": [{"role": "user", "text": u[i]}, {"role": "model", "text": u[6 + i]}]} for i in range(4)],
        "m5_speak_wait": [
            {"id": f"m5k_{i}", "expect": "speak", "last_role": "model", "user_final": "",
             "history": [{"role": "user", "text": u[12 + i]}, {"role": "model", "text": u[16 + i]}]} for i in range(4)],
        "m4_talks_eval_style": [{"id": f"m4_{i}", "segments": [{"text": u[20 + i] + "。", "bc": False}]} for i in range(4)],
        "m7_barge": [{"id": f"m7b_{i}", "ai_segments": [u[i][:20] + "、", u[i][20:] + "。"], "user_text": u[10 + i]} for i in range(4)],
        "m7_backchannel": [{"id": f"m7c_{i}", "ai_segments": [u[14 + i][:20] + "、", u[14 + i][20:] + "。"], "bc_text": "うん"} for i in range(4)],
    }
    if mutate:
        mutate(files)
    for n, rows in files.items():
        write(tmp, n, rows)
    return tmp


def test_more_set_passes_and_missing_file_is_named(tmp_path):
    rep, ok = A.audit_scripts(build_more(tmp_path), ev=EV)
    assert ok and not failed(rep), failed(rep)
    (tmp_path / "m7_barge.jsonl").unlink()
    rep, ok = A.audit_scripts(tmp_path, ev=EV)
    assert not ok and rep["checks"]["S0_files"]["missing"] == ["m7_barge"]


def test_copy_of_earlier_script_fails(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    build(old)
    def m(f):
        f["m4_talks_eval_style"][0]["segments"] = [{"text": UTTER[12] + "。", "bc": False}]  # same as g4_talks[0]
    build_more(new, m)
    rep, ok = A.audit_scripts(new, ev=EV, prior=[old])
    assert not ok and rep["checks"]["S3_no_copy_of_prior_scripts"]["ids"] and "m4_0" in rep["checks"]["S3_no_copy_of_prior_scripts"]["ids"]
    rep, ok = A.audit_scripts(new, ev=EV)
    assert ok
