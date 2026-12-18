"""G7: 再生中ヘッド（YIELD）の再学習道具の仕様。実装より先に書いたテスト（work/PLAN.md「G7 再生中ヘッドの再学習計画」）。

守ること:
- ラベルは話し始めの時刻（lead_ms）と種類だけで決まる。YIELD は話し始めを含む tick から、相槌は話し始め以降も LISTEN、
  環境音は全部 IDLE。1 tick ずらす設定（shift_ticks / --onset-shift-ticks）がある。
- 評価（rail/data）と同じ話者・文・音声は入らない。変分法ログ（mic_conn1）は学習に入らない。
- src は変えない: 出力は HEAD_CLASSES["playing"] のまま、聞き取りの重み・較正は差し替えで動かない。

決めた名前（code 担当はこれに合わせる）:
  manifest.labels_playing(n_ticks, lead_ms, kind, shift_ticks=0)、manifest.v09_playing_rows(skip_spk, skip_txt, per_class, seed)、
  manifest.py の --head {listening,playing}、fit.py の swap_head(base_cfg, base_weights, state, head_cfg, head_weights, calib=None)
  （numpy だけの関数）、fit.py の --head と --onset-shift-ticks（既定 0）、extract.py の --state {listening,playing}（既定 listening）。
"""
from __future__ import annotations

import ast
import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from tofu_duplex import probe as PR

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / "train" / "head"
sys.path.insert(0, str(HEAD))
sys.path.insert(0, str(ROOT / "scripts"))
import manifest as M  # noqa: E402

IDLE, LISTEN, YIELD = 0, 1, 2  # HEAD_CLASSES["playing"] の順


def need(mod, name):
    assert hasattr(mod, name), f"{mod.__name__}.{name} がまだない（G7 の仕様）"
    return getattr(mod, name)


# ---------------------------------------------------------------- ラベル（話し始めの時刻だけから）
def test_labels_playing_signature_has_only_the_timeline_and_the_shift():
    import inspect

    ps = inspect.signature(need(M, "labels_playing")).parameters
    assert list(ps) == ["n_ticks", "lead_ms", "kind", "shift_ticks"] and ps["shift_ticks"].default == 0


def test_yield_starts_at_the_tick_that_holds_the_onset():
    f = need(M, "labels_playing")
    # tick n は (n+1)*240 ms で終わる。話し始め 1200 ms ちょうどは tick 4（t_end 1200）の終わりで、音は次の tick 5 から。
    assert f(10, 1200.0, "yield") == [IDLE] * 5 + [YIELD] * 5
    assert f(10, 1199.0, "yield") == [IDLE] * 4 + [YIELD] * 6  # tick の途中で話し始めたら、その tick から
    assert f(10, 1300.0, "yield") == [IDLE] * 5 + [YIELD] * 5
    assert f(10, 0.0, "yield") == [YIELD] * 10  # 先頭から話し始めた
    assert f(10, 230.6, "yield")[0] == YIELD  # 実データの値（lead 230.6）
    # クリップの末尾の外で話し始める（YIELD の tick が 1 つも無い）: 全部 IDLE。作った表は reachable の確認で落とす。
    assert f(10, 2400.0, "yield") == [IDLE] * 10 and f(10, 5000.0, "yield") == [IDLE] * 10


def test_shift_moves_yield_later_by_whole_ticks_and_never_earlier():
    f = need(M, "labels_playing")
    assert f(10, 1200.0, "yield", 1) == [IDLE] * 6 + [YIELD] * 4
    assert f(10, 1200.0, "yield", 2) == [IDLE] * 7 + [YIELD] * 3
    assert f(10, 1200.0, "yield", 20) == [IDLE] * 10
    with pytest.raises(ValueError):
        f(10, 1200.0, "yield", -1)


def test_backchannel_stays_listen_after_the_onset_and_never_yields():
    f = need(M, "labels_playing")
    for lead in (0.0, 230.6, 1199.0, 1200.0, 1300.0):
        y = f(12, lead, "backchannel")
        assert YIELD not in y
        first = y.index(LISTEN)
        assert y[:first] == [IDLE] * first and y[first:] == [LISTEN] * (12 - first)  # 話し始め以降は最後まで LISTEN
        assert first == f(12, lead, "yield").index(YIELD)  # 開始の tick は YIELD と同じ規則
    assert f(12, 1200.0, "backchannel", 1) == [IDLE] * 6 + [LISTEN] * 6
    assert f(10, 5000.0, "backchannel") == [IDLE] * 10


def test_ambient_is_all_idle_whatever_the_values():
    f = need(M, "labels_playing")
    for lead in (None, 0.0, 500.0, 99999.0):
        for shift in (0, 1, 3):
            assert f(15, lead, "ambient", shift) == [IDLE] * 15


def test_unknown_kind_is_rejected():
    f = need(M, "labels_playing")
    for bad in ("barge", "", None, "speak"):
        with pytest.raises(ValueError):
            f(5, 100.0, bad)


# ---------------------------------------------------------------- 表づくり（--head playing）
def _prow(i, kind, text, speaker="spk_tr_1", lead=500.0, n_ticks=20, audio=None):
    return {"id": f"p{i}", "src": "v09", "kind": kind, "audio": audio or f"wav/p{i}.wav", "split": "train", "speaker": speaker,
            "text": text, "lead_ms": lead, "end_ms": lead + 800.0 if kind != "ambient" else None, "reply": False,
            "n_ticks": n_ticks, "system": "sys", "history": [{"user_text": "x", "ai_text": "y", "evt_id": 10}],
            "state": "playing", "label_kind": {"play_listen": "backchannel", "idle": "ambient"}.get(kind, kind)}


def _run_playing(tmp_path, monkeypatch, rows, hashes=frozenset(), listening=()):
    for r in rows:
        p = tmp_path / r["audio"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r["id"].encode())
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "excluded", lambda: ({"spk_eval"}, {"評価の文です。"}, set(hashes)))
    monkeypatch.setattr(M, "prev_rows", lambda spk, txt: list(listening))
    monkeypatch.setattr(M, "v09_rows", lambda spk, txt, n, seed: list(listening))
    monkeypatch.setattr(M, "v09_playing_rows", lambda spk, txt, n, seed: [r for r in rows if r["speaker"] not in spk and r["text"] not in txt], raising=False)
    monkeypatch.setattr(M.random.Random, "sample", lambda self, pop, k: list(pop)[:k])
    monkeypatch.setattr(sys, "argv", ["manifest.py", str(out), "--head", "playing"])
    M.main()
    return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]


def test_playing_table_has_only_playing_rows_and_keeps_repeated_short_barge_ins(tmp_path, monkeypatch):
    need(M, "v09_playing_rows")
    rows = [_prow(1, "yield", "あ、違う", "spk_a"), _prow(2, "yield", "あ、違う", "spk_b"),  # 同じ短い言葉・別の声: 割り込みでは普通に起きる
            _prow(3, "play_listen", "うん", "spk_c"), _prow(4, "idle", "", "ambient", lead=0.0)]
    listening = [{**_prow(9, "talks", "聞き取りの行です。", "spk_z"), "state": "listening", "label_kind": None}]
    out = _run_playing(tmp_path, monkeypatch, rows, listening=listening)
    assert sorted(r["id"] for r in out) == ["p1", "p2", "p3", "p4"], "聞き取りの行が混ざった・同じ短い言葉が消えた"
    assert {r["state"] for r in out} == {"playing"} and {r["label_kind"] for r in out} == {"yield", "backchannel", "ambient"}


def test_playing_table_drops_eval_speakers_texts_audio_and_unreachable_yield(tmp_path, monkeypatch):
    import audit_dataset as A

    need(M, "v09_playing_rows")
    ev = A.rail_eval_index()
    rail_text = max((t for t in ev["texts"] if len(t) >= 30), key=len)
    rows = [
        _prow(1, "yield", "ちょっと待ってください", "spk_a"),
        _prow(2, "yield", "窓を閉めてください", "spk_eval"),                      # 評価の話者
        _prow(3, "yield", "評価の文です。", "spk_b"),                               # 評価と同じ文
        _prow(4, "yield", rail_text, "spk_c"),                                       # 評価の文と 8 文字が重なる
        _prow(5, "yield", "あとで話しますね", "spk_d", lead=9000.0, n_ticks=10),    # 話し始めがクリップの外（YIELD の tick が無い）
    ]
    out = _run_playing(tmp_path, monkeypatch, rows)
    assert [r["id"] for r in out] == ["p1"]


def test_playing_table_rejects_rail_audio_and_the_variational_log(tmp_path, monkeypatch):
    import hashlib

    need(M, "v09_playing_rows")
    with pytest.raises(SystemExit):  # 評価と同じ音声
        _run_playing(tmp_path, monkeypatch, [_prow(1, "yield", "ちょっと待ってください")], hashes={hashlib.sha256(b"p1").hexdigest()})
    # 変分法ログ（v09/work/talk_logs/20261216_000545 の mic_conn1）は学習に入らない: 除くか、止まるか。
    bad = _prow(2, "yield", "もう一度言って", audio="v09/work/talk_logs/20261216_000545/mic_conn1.wav")
    good = _prow(3, "yield", "ちょっと待ってください")
    try:
        out = _run_playing(tmp_path, monkeypatch, [bad, good])
    except SystemExit:
        return
    assert [r["id"] for r in out] == ["p3"]


def test_v09_playing_rows_label_from_the_metadata_and_skip_excluded(tmp_path, monkeypatch):
    f = need(M, "v09_playing_rows")
    base = tmp_path / "v09" / "data" / "duplex_v2"
    base.mkdir(parents=True)

    def rec(i, cat, sub, spk, text, lead, total, speech):
        return {"id": f"t{i}", "split": "train", "category": cat, "subtype": sub, "speaker": spk, "system_text": "s", "history": [],
                "evt_id": 11, "audio_path": f"work/w/t{i}.wav", "full_text": text,
                "meta": {"lead_in_ms": lead, "total_ms": total, "speech_dur_ms": speech}}

    recs = [rec(1, "yield", "yield_stop", "spk_a", "あ、違う", 230.6, 1569.2, 1020.0),
            rec(2, "play_listen", "play_bc_long", "spk_b", "うん", 400.0, 2000.0, 500.0),
            rec(3, "idle", "idle_playing", "ambient", "", 0.0, 4792.1, 0.0),
            rec(4, "yield", "yield_barge", "spk_eval", "窓を閉めて", 300.0, 1500.0, 900.0),
            rec(5, "yield", "yield_barge", "spk_c", "評価の文です。", 300.0, 1500.0, 900.0),
            {**rec(6, "speak", "x", "spk_d", "聞き取り", 100.0, 1000.0, 500.0), "evt_id": 10}]
    (base / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    monkeypatch.setattr(M, "ROOT", tmp_path)
    out = {r["id"]: r for r in f({"spk_eval"}, {"評価の文です。"}, 10, 1)}
    assert set(out) == {"t1", "t2", "t3"}
    assert (out["t1"]["label_kind"], out["t2"]["label_kind"], out["t3"]["label_kind"]) == ("yield", "backchannel", "ambient")
    assert out["t1"]["lead_ms"] == 230.6 and out["t1"]["n_ticks"] == 7  # ceil(1569.2 / 240)
    assert out["t1"]["audio"] == "v09/work/w/t1.wav" and out["t1"]["state"] == "playing"
    assert all(r["state"] == "playing" for r in out.values())


# ---------------------------------------------------------------- fit.py: playing の重みだけを差し替える
def _load_fit(*names):
    src = (HEAD / "fit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    have = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert set(names) <= have, f"fit.py に {sorted(set(names) - have)} がまだない（G7 の仕様）"
    mod = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], [])
    ns = {"np": np, "copy": copy}
    exec(compile(mod, "fit.py", "exec"), ns)
    return types.SimpleNamespace(**{n: ns[n] for n in names})


def _bundle(tmp, **kw):
    from test_probe import make_bundle

    d = make_bundle(tmp, **kw)
    return json.loads((d / PR.CONFIG_FILE).read_text(encoding="utf-8")), dict(np.load(d / PR.WEIGHTS_FILE))


def test_swap_head_replaces_playing_only_and_keeps_listening_weights_calibration_and_config(tmp_path):
    fit = _load_fit("swap_head")
    base_cfg, base_w = _bundle(tmp_path / "base", seed=1, listening_bias={"ACT_IDLE": 1.5}, playing_bias={"ACT_YIELD": -0.5},
                               logit_ema_alpha_listening=0.5, hysteresis={"onset_confirm_ticks": 2, "speak_confirm_ticks": 3, "yield_confirm_ticks": 1})
    new_cfg, new_w = _bundle(tmp_path / "new", seed=2)
    before_cfg, before_w = copy.deepcopy(base_cfg), {k: v.copy() for k, v in base_w.items()}
    cfg, w = fit.swap_head(base_cfg, base_w, PR.PLAYING, new_cfg["heads"][PR.PLAYING], {k: v for k, v in new_w.items() if k.startswith("playing.")},
                           calib={"playing_bias": {"ACT_YIELD": 0.25}, "logit_ema_alpha_playing": 0.8})
    # 入力は書き換えない
    assert base_cfg == before_cfg and all(np.array_equal(base_w[k], before_w[k]) for k in before_w)
    # 聞き取りの重みは 1 つ残らず同じ。playing は新しい重み。
    for k, v in base_w.items():
        if k.startswith("playing."):
            assert np.array_equal(w[k], new_w[k]), k
        else:
            assert np.array_equal(w[k], v), k
    assert set(w) == set(base_w)
    # 設定: 聞き取りの較正・ヒステリシスはそのまま、再生中の較正だけが入れ替わる。yield_confirm_ticks は 1 のまま。
    assert cfg["listening_bias"] == base_cfg["listening_bias"] and cfg["logit_ema_alpha_listening"] == 0.5
    assert cfg["hysteresis"] == base_cfg["hysteresis"] and cfg["hysteresis"]["yield_confirm_ticks"] == 1
    assert cfg["heads"][PR.LISTENING] == base_cfg["heads"][PR.LISTENING]
    assert cfg["playing_bias"] == {"ACT_YIELD": 0.25} and cfg["logit_ema_alpha_playing"] == 0.8
    assert cfg["heads"][PR.PLAYING]["classes"] == list(PR.HEAD_CLASSES[PR.PLAYING])
    # 出来たバンドルは、そのまま OptionCProbe で読める
    out = tmp_path / "out"
    out.mkdir()
    (out / PR.CONFIG_FILE).write_text(json.dumps(cfg), encoding="utf-8")
    np.savez(out / PR.WEIGHTS_FILE, **w)
    p = PR.OptionCProbe(out)
    assert set(p.step(PR.PLAYING, np.zeros((6, 8), np.float32)))


def test_swap_head_rejects_wrong_state_classes_and_missing_weights(tmp_path):
    fit = _load_fit("swap_head")
    cfg, w = _bundle(tmp_path / "b")
    head = cfg["heads"][PR.PLAYING]
    pw = {k: v for k, v in w.items() if k.startswith("playing.")}
    with pytest.raises(ValueError):
        fit.swap_head(cfg, w, "nonsense", head, pw)
    with pytest.raises(ValueError):  # 出力が YIELD でないヘッド
        fit.swap_head(cfg, w, PR.PLAYING, {**head, "classes": list(PR.HEAD_CLASSES[PR.LISTENING])}, pw)
    with pytest.raises(ValueError):  # 重みに別の状態の名前が混ざる
        fit.swap_head(cfg, w, PR.PLAYING, head, {**pw, "listening.0.body.0.bias": w["listening.0.body.0.bias"]})
    with pytest.raises(ValueError):  # 空
        fit.swap_head(cfg, w, PR.PLAYING, head, {})


# ---------------------------------------------------------------- コマンドの形（既定は今までと同じ動き）
def _options(path: Path) -> dict[str, ast.Call]:
    out = {}
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument" and n.args:
            a = n.args[0]
            if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--"):
                out[a.value] = n
    return out


def _kw(call: ast.Call, key: str):
    for k in call.keywords:
        if k.arg == key:
            return ast.literal_eval(k.value)
    return None


@pytest.mark.parametrize("file,flag,choices,default", [
    ("manifest.py", "--head", ["listening", "playing"], "listening"),
    ("fit.py", "--head", ["listening", "playing"], "listening"),
    ("extract.py", "--state", ["listening", "playing", "gap"], "listening"),
])
def test_playing_options_exist_and_default_to_the_old_behaviour(file, flag, choices, default):
    opts = _options(HEAD / file)
    assert flag in opts, f"{file} に {flag} がまだない（G7 の仕様）"
    assert sorted(_kw(opts[flag], "choices") or []) == sorted(choices) and _kw(opts[flag], "default") == default


def test_fit_has_onset_shift_ticks_default_zero():
    opts = _options(HEAD / "fit.py")
    assert "--onset-shift-ticks" in opts, "fit.py に --onset-shift-ticks がまだない（G7 の仕様）"
    assert _kw(opts["--onset-shift-ticks"], "default") == 0
