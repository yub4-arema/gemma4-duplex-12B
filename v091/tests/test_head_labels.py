"""統合プローブの学習ラベル（train/head/manifest_all.py、まだ無い）の仕様。実装より先に書いたテスト。

守ること:
- ラベルは Gemini の台本の値（bc・expect・natural_after_s・onset_seg）と、合成の時間軸から作る。時間のしきい値や、
  無音・音量・文字数で決めない。同じ台本の値なら、無音の長さが違ってもラベルの形は同じ。
- 評価データ（rail/data）と話者・文・音声が重なる行を除く。

tick の規則は manifest.py と同じ: n 番目の tick は (n + 1) * 240 ms で終わる。
クラスの添字: 聞き取り IDLE=0 LISTEN=1 SPEAK=2 BACKCHANNEL=3、場の空き WAIT=0 INITIATE=1 CONTINUE=2、再生中 IDLE=0 LISTEN=1 YIELD=2。

関数（名前と引数はこのテストが決める。変えるなら先に test に連絡）:
  bc_points_ms(segments, seg_end_ms) -> list[float]
  listening_labels(n_ticks, lead_ms, end_ms, reply, bc_ms=()) -> list[int]
  gap_labels(n_ticks, silence_from_ms, expect, natural_after_s, kind) -> list[int]
  onset_ms(seg_start_ms, onset_seg) -> float
（再生中ヘッドのラベルは manifest.labels_playing。tests/test_head_playing.py）
  drop_eval_overlap(rows, speakers=None, hashes=None) -> list[dict]
"""
from __future__ import annotations

import ast
import importlib
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / "train" / "head"
sys.path.insert(0, str(HEAD))
sys.path.insert(0, str(ROOT / "scripts"))

IDLE, LISTEN, SPEAK, BC = 0, 1, 2, 3
WAIT, INITIATE, CONTINUE = 0, 1, 2
YIELD = 2


def MA():
    assert (HEAD / "manifest_all.py").is_file(), "train/head/manifest_all.py がまだない（統合プローブのラベル作り）"
    return importlib.import_module("manifest_all")


def test_class_indices_match_the_heads():
    m = MA()
    assert (m.IDLE, m.LISTEN, m.SPEAK, m.BACKCHANNEL) == (IDLE, LISTEN, SPEAK, BC)
    assert (m.WAIT, m.INITIATE, m.CONTINUE, m.YIELD) == (WAIT, INITIATE, CONTINUE, YIELD)


def test_signatures_are_script_values_and_timeline_only():
    m = MA()
    want = {
        "bc_points_ms": ["segments", "seg_end_ms"],
        "listening_labels": ["n_ticks", "lead_ms", "end_ms", "reply", "bc_ms"],
        "gap_labels": ["n_ticks", "silence_from_ms", "expect", "natural_after_s", "kind", "user_onset_ms"],  # user_onset_ms は場面の値（合成の話し始め）
        "onset_ms": ["seg_start_ms", "onset_seg"],
    }
    for name, params in want.items():
        assert list(inspect.signature(getattr(m, name)).parameters) == params, name  # 文・話者・秒のしきい値を受け取らない


# ---------------------------------------------------------------- G4: 相槌の位置は台本の bc から
SEGS = [{"text": "あのね、", "bc": False}, {"text": "昨日ね、すごいことがあって。", "bc": True},
        {"text": "それがね、", "bc": False}, {"text": "友達が来たの。", "bc": True}, {"text": "楽しかったよ。", "bc": False}]
ENDS = [900.0, 3000.0, 4200.0, 6000.0, 7500.0]


def test_bc_points_come_from_the_scripts_bc_flags_not_from_pauses():
    m = MA()
    assert m.bc_points_ms(SEGS, ENDS) == [3000.0, 6000.0]
    # 区切りの時間が長くても短くても、bc:false の区切りは点にならない（間の長さで決めない）
    assert m.bc_points_ms(SEGS, [100.0, 3000.0, 9000.0, 9100.0, 12000.0]) == [3000.0, 9100.0]
    assert m.bc_points_ms([{**s, "bc": False} for s in SEGS], ENDS) == []
    with pytest.raises(ValueError):
        m.bc_points_ms(SEGS, ENDS[:-1])
    # 話し終わり（最後の区切り）は相槌の位置ではない: 台本が bc:true にしていても点にしない（SPEAK の側）
    last_true = SEGS[:-1] + [{"text": "楽しかったよ。", "bc": True}]
    assert m.bc_points_ms(last_true, ENDS) == [3000.0, 6000.0]


def test_listening_labels_put_backchannel_around_the_points_and_speak_after_the_end():
    m = MA()
    # 点 3000 ms: 前 240〜後 480 ms に終わる tick（t_end 2760..3480）が相槌。tick n は (n+1)*240 で終わる。
    y = m.listening_labels(40, lead_ms=240.0, end_ms=7500.0, reply=True, bc_ms=[3000.0])
    ends = [(n + 1) * 240.0 for n in range(40)]
    assert [n for n, c in enumerate(y) if c == BC] == [n for n, t in enumerate(ends) if 2760.0 <= t <= 3480.0 and t > 240.0]
    assert y[0] == IDLE and y[1] == LISTEN
    assert all(c in (LISTEN, BC) for c in y[1:32])  # 話の途中は聞き続ける
    assert y[32] == SPEAK and all(c == SPEAK for c in y[32:])  # 7500 + 遅れ 240 = 7740 以降に終わる最初の tick（t_end 7920）から SPEAK
    # bc が無い（bc:false だけの）話・点が無ければ、相槌のラベルは 1 つも出ない
    assert BC not in m.listening_labels(40, 240.0, 7500.0, True, bc_ms=[])
    # 相槌は SPEAK を上書きしない
    y2 = m.listening_labels(40, 240.0, 7500.0, True, bc_ms=[7600.0])
    assert y2[-1] == SPEAK and y2[32] == SPEAK


def test_listening_labels_without_bc_equal_the_g8_labels():
    m = MA()
    import manifest as M

    for lead, end, reply in ((480.0, 1200.0, True), (0.0, 960.0, False), (240.0, None, False)):
        assert m.listening_labels(12, lead, end, reply, bc_ms=[]) == M.labels(12, lead, end, reply), (lead, end, reply)


# ---------------------------------------------------------------- G5・G6: 場の空き
def test_gap_labels_switch_at_natural_after_s_and_stay_is_all_wait():
    m = MA()
    for kind, name in (("initiative", INITIATE), ("continuation", CONTINUE)):
        expect = "speak" if kind == "initiative" else "continue"
        y = m.gap_labels(30, silence_from_ms=2400.0, expect=expect, natural_after_s=3.5, kind=kind)
        # 2400 + 3500 = 5900 ms 以降に終わる最初の tick は t_end 6000（n = 24）
        assert y == [WAIT] * 24 + [name] * 6, (kind, y)
        y_early = m.gap_labels(30, 2400.0, expect, 1.0, kind)  # 場面ごとの値で位置が動く（固定の秒数ではない）
        assert y_early.index(name) < y.index(name)
        for silence in (0.0, 2400.0, 9000.0):  # 黙る場面は、無音がどれだけ長くても全部 WAIT
            assert m.gap_labels(80, silence, "stay", None, kind) == [WAIT] * 80
            assert m.gap_labels(80, silence, "stay", 4.0, kind) == [WAIT] * 80  # 値が付いていても黙る場面は黙る


def test_gap_labels_reject_mismatched_script_values():
    m = MA()
    with pytest.raises(ValueError):
        m.gap_labels(10, 0.0, "speak", None, "initiative")  # 話しかける場面に秒数が無い
    with pytest.raises(ValueError):
        m.gap_labels(10, 0.0, "speak", 2.0, "continuation")  # G5 の expect を G6 のヘッドに使わない
    with pytest.raises(ValueError):
        m.gap_labels(10, 0.0, "continue", 2.0, "initiative")
    with pytest.raises(ValueError):
        m.gap_labels(10, 0.0, "maybe", 2.0, "initiative")


# ---------------------------------------------------------------- G7: onset の取り方
def test_onset_comes_from_the_script_segment_and_last_segment_is_not_allowed():
    m = MA()
    starts = [0.0, 1200.0, 2600.0, 4100.0]
    assert m.onset_ms(starts, 1) == 1200.0 and m.onset_ms(starts, 2) == 2600.0
    for bad in (0, 3, 4, -1):
        with pytest.raises(ValueError):
            m.onset_ms(starts, bad)


# ---------------------------------------------------------------- 評価データとの重なりを除く
def _row(i, text, speaker="spk_tr_1", sha=None):
    return {"id": f"r{i}", "text": text, "speaker": speaker, "audio_sha256": sha or f"{i:064x}"}


def test_drop_eval_overlap_removes_speaker_audio_and_text_overlaps():
    import audit_dataset as A

    m = MA()
    ev = A.rail_eval_index()
    text = max((t for t in ev["texts"] if len(t) >= 30), key=len)
    fresh = "駅前のパン屋さんが来月で閉まるって聞いて、ちょっとショックを受けてます"
    rows = [_row(1, fresh), _row(2, fresh + "ね", speaker="spk_eval"), _row(3, fresh + "よ", sha="a" * 64),
            _row(4, text), _row(5, "前置きです。" + text[5:40] + "と、続きます")]
    kept = m.drop_eval_overlap(rows, speakers={"spk_eval"}, hashes={"a" * 64})
    assert [r["id"] for r in kept] == ["r1"]


def test_drop_eval_overlap_defaults_to_the_rail_data_index():
    import audit_dataset as A

    m = MA()
    ev = A.rail_eval_index()
    spk = sorted(ev["speakers"])[0]
    kept = m.drop_eval_overlap([_row(1, "窓の外で猫が鳴いていて眠れませんでした。", speaker=spk)])
    assert kept == []


# ---------------------------------------------------------------- ラベル作りに迂回を入れない（AST）
def test_label_module_has_no_volume_silence_or_text_rules():
    path = HEAD / "manifest_all.py"
    assert path.is_file(), "train/head/manifest_all.py がまだない"
    banned = {"rms", "dbfs", "vad", "silence_ms", "loudness", "energy", "threshold", "trailing_silence", "active_rms", "read_wav", "wavfile"}
    names = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Name):
            names.add(n.id.lower())
        elif isinstance(n, ast.Attribute):
            names.add(n.attr.lower())
        elif isinstance(n, ast.arg):
            names.add(n.arg.lower())
    assert not (names & banned), names & banned
