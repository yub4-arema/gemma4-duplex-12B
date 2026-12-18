"""v091/train/head/（聞き取りヘッドの学習）の検査。重い処理もモデルも使わない。

- fit.py の bias 選択の再生（decisions）が、実際の DuplexSession の判断（EMA・bias・argmax）と tick ごとに一致する。
- manifest.py のラベル規則（時間軸だけから決まる）と、学習表が rail/data と内容語で重ならない。
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from _fakes import FakeEngine
from tofu_duplex.protocol import ACT_IDLE, ACT_LISTEN, ACT_SPEAK, AUDIO_FRAME_SAMPLES, STEP_FRAMES
from tofu_duplex.session import DuplexSession, SessionConfig

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / "train" / "head"
sys.path.insert(0, str(HEAD))
sys.path.insert(0, str(ROOT / "scripts"))
import manifest as M  # noqa: E402
import audit_dataset as A  # noqa: E402



def _load_fit_functions(*names):
    """fit.py は torch を読むが、再生の関数は numpy だけ。本物のソースから関数だけを取り出す（torch が無い環境でも検査できる）。"""
    import ast

    src = (HEAD / "fit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mod = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], [])
    ns = {"np": np, "SPEAK": M.SPEAK, "TICK_MS": M.TICK_MS}
    exec(compile(mod, "fit.py", "exec"), ns)
    return types.SimpleNamespace(**{n: ns[n] for n in names})


fit = _load_fit_functions("decisions")
CLASS_ACT = {M.IDLE: ACT_IDLE, M.LISTEN: ACT_LISTEN, M.SPEAK: ACT_SPEAK}
ACT_CLASS = {v: k for k, v in CLASS_ACT.items()}
TICK_SAMPLES = STEP_FRAMES * AUDIO_FRAME_SAMPLES


# ---------------------------------------------------------------- fit.decisions == セッションの判断
class TickEngine(FakeEngine):
    """各 tick の音声は定数で、値から tick 番号を戻せる。probe 用の埋め込みはその番号を持つ。"""

    n_embd_out = 4

    def push_audio_pcm(self, pcm_f32, flush_pad=False, compute_embeddings=False, **kw):
        n = super().push_audio_pcm(pcm_f32, flush_pad=flush_pad)
        frames = np.asarray(pcm_f32, dtype=np.float32).reshape(-1, AUDIO_FRAME_SAMPLES)[:n]
        self._emb = np.zeros((n, self.n_embd_out), dtype=np.float32)
        self._emb[:, 0] = np.round(frames[:, 0] * 200.0) - 1.0
        return n

    def get_last_n_embeddings(self, n):
        return self._emb[-n:]


class ScriptProbe:
    """tick 番号 → 台本の対数確率。状態を持たない（EMA はセッションの仕事）。"""

    embedding_dim = 4

    def __init__(self, rows):
        self.rows = rows

    def step(self, state, emb):
        row = self.rows[int(emb[-1, 0])]
        return {ACT_IDLE: float(row[0]), ACT_LISTEN: float(row[1]), ACT_SPEAK: float(row[2])}

    def reset_state(self, state_name=None):
        pass


def session_decisions(rows, alpha, bias):
    """台本の各 tick をセッションに流し、SPEAK が出るまでの raw_decision（クラス番号）を返す。"""
    cfg = SessionConfig(
        logit_ema_alpha_listening=alpha,
        listening_bias={ACT_IDLE: float(bias[0]), ACT_LISTEN: float(bias[1]), ACT_SPEAK: float(bias[2])},
    )
    sess = DuplexSession(TickEngine(), cfg=cfg, probe=ScriptProbe(rows))
    sess.start(playing=False)
    out = []
    for i in range(len(rows)):
        res = sess.step_audio(np.full(TICK_SAMPLES, (i + 1) / 200.0, dtype=np.float32))
        out.append(ACT_CLASS[res.raw_decision])
        if res.decision == ACT_SPEAK:
            break
    return out


def script(seed, n=40, lead=12):
    """lead tick の間は IDLE 寄り、そのあとは LISTEN 寄りで、終わり際に SPEAK が立つ現実的な台本（対数確率）。"""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.0, (n, 3))
    logits[:lead, M.IDLE] += 2.5
    logits[lead : n - 6, M.LISTEN] += 2.5
    logits[n - 6 :, M.SPEAK] += 2.5
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("bias", [(0.0, 0.0, 0.0), (1.0, 0.0, -2.0), (0.0, 0.0, -3.0)])
def test_fit_replay_matches_session_decisions(seed, bias):
    rows = script(seed)
    want = fit.decisions(rows, 0.7, np.array(bias))
    got = session_decisions(rows, 0.7, bias)
    first = next((i for i, d in enumerate(want) if d == M.SPEAK), len(want) - 1)
    assert got == list(want[: len(got)]), f"tick ごとの判断が違う: fit {list(want[:first + 1])} / session {got}"
    assert len(got) == first + 1, "SPEAK の出る tick が違う"


def test_fit_replay_matches_session_on_noisy_scores():
    """台本が荒れていても一致する。IDLE で span を捨てるたびにセッションは EMA を作り直すので、再生が継ぎ目なしだと食い違う。"""
    bad = []
    for seed in range(200):
        r = np.random.default_rng(seed)
        rows = r.normal(0.0, 2.0, (30, 3))
        rows -= np.log(np.exp(rows).sum(axis=1, keepdims=True))
        bias = (float(r.choice([0.0, 1.0])), 0.0, float(r.choice([-3.0, -1.5, 0.0])))
        want = [int(d) for d in fit.decisions(rows, 0.7, np.array(bias))]
        got = session_decisions(rows, 0.7, bias)
        first = next((i for i, d in enumerate(want) if d == M.SPEAK), len(want) - 1)
        if got != want[: len(got)] or len(got) != first + 1:
            bad.append(seed)
    assert not bad, f"fit.decisions とセッションの判断が食い違う seed: {bad}"


# ---------------------------------------------------------------- manifest のラベル規則
def test_labels_idle_listen_speak_boundaries():
    # tick n は (n+1)*240 ms で終わる。lead 480 ms ちょうどで終わる tick 1 はまだ IDLE、tick 2 から LISTEN。
    # end 1200 ms + delay 240 ms = 1440 ms で終わる tick 5 から SPEAK。
    y = M.labels(8, lead_ms=480.0, end_ms=1200.0, reply=True, delay_ms=240.0)
    assert y == [M.IDLE, M.IDLE, M.LISTEN, M.LISTEN, M.LISTEN, M.SPEAK, M.SPEAK, M.SPEAK]


def test_labels_respect_delay_ms():
    y = M.labels(8, 0.0, 960.0, True, delay_ms=480.0)
    assert y.index(M.SPEAK) == 5  # 960 + 480 = 1440 ms で終わる tick
    assert y[:5] == [M.LISTEN] * 5  # lead 0 でも、最初の tick から IDLE にはならない


def test_labels_no_speak_unless_reply():
    y = M.labels(20, 240.0, 1000.0, False)
    assert M.SPEAK not in y and y[0] == M.IDLE and y[-1] == M.LISTEN


def test_labels_without_speech_are_all_idle():
    assert M.labels(5, 0.0, None, False) == [M.IDLE] * 5
    assert M.labels(5, 0.0, None, True) == [M.IDLE] * 5


def test_labels_depend_only_on_the_timeline():
    # 同じ時間軸なら、テキストや話者が何でも同じラベル（引数に出てこない）。
    import inspect

    assert list(inspect.signature(M.labels).parameters) == ["n_ticks", "lead_ms", "end_ms", "reply", "delay_ms"]


def test_reachable_requires_a_tick_after_end_plus_delay():
    ok = {"reply": True, "end_ms": 1000.0, "n_ticks": 6}  # 1440 ms >= 1000+240
    ng = {"reply": True, "end_ms": 1000.0, "n_ticks": 5}  # 1200 ms < 1240
    assert M.reachable(ok) and not M.reachable(ng)
    assert M.reachable({**ng, "reply": False})
    for r, n in ((ok, 6),):
        assert M.labels(n, 0.0, r["end_ms"], True).count(M.SPEAK) >= 1
    assert M.labels(5, 0.0, 1000.0, True).count(M.SPEAK) == 0


# ---------------------------------------------------------------- 学習表と rail/data の分離
RAIL_TEXT = None


def rail_text():
    global RAIL_TEXT
    if RAIL_TEXT is None:
        ev = A.rail_eval_index()
        RAIL_TEXT = max((t for t in ev["texts"] if len(t) >= 30), key=len)
    return RAIL_TEXT


def row(i, text, speaker="s"):
    return {"id": f"c{i}", "text": text, "speaker": speaker}


def test_drop_content_overlap_removes_rail_text_and_keeps_unrelated():
    t = rail_text()
    fresh = "駅前のパン屋さんが来月で閉まるって聞いて、ちょっとショックを受けてます"
    assert not (A.extract_char_ngrams(fresh) & {g for x in A.rail_eval_index()["texts"] for g in A.extract_char_ngrams(x)})
    kept = M.drop_content_overlap([row(1, t), row(2, "前置きです。" + t[5:40] + "と、続きます"), row(3, fresh)])
    assert [r["id"] for r in kept] == ["c3"]


def test_one_audio_per_sentence_shares_no_sentence_between_kept_clips():
    rows = [
        row(1, "今日は雨が降っていて、洗濯物が乾かなくて困っています。", "a"),
        row(2, "今日は雨が降っていて、洗濯物が乾かなくて困っています。", "b"),
        row(3, "今日は雨が降っていて、洗濯物が乾かなくて困っています。続けて、もう一つ別の話があります。", "c"),
        row(4, "昨日の夜は星がきれいに見えて、しばらく眺めていました。", "a"),
    ]
    kept = M.one_audio_per_sentence(rows)
    import re

    sents = [{p for p in re.split(r"[。！？!?\n]+", r["text"]) if p.strip()} for r in kept]
    for i in range(len(sents)):
        for j in range(i + 1, len(sents)):
            assert not (sents[i] & sents[j])
    assert len(kept) == 2


def test_excluded_covers_rail_data_speakers_texts_and_audio():
    prev = ROOT.parent / "v091_prev" / "work" / "backchannel"
    if not prev.is_dir():
        pytest.skip("生データがない")
    spk, txt, hashes = M.excluded()
    ev = A.rail_eval_index()
    assert ev["speakers"] <= spk
    assert ev["hashes"] <= hashes
    assert {t for t in ev["texts"] if t in txt} or not txt


# ---------------------------------------------------------------- manifest.main の --extra / --wait-open-only
def _run_manifest_main(tmp_path, monkeypatch, extra_rows, flags=(), hashes=frozenset()):
    import json

    for r in extra_rows:
        p = tmp_path / r["audio"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r["id"].encode())
    extra = tmp_path / "rows.jsonl"
    extra.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extra_rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "excluded", lambda: ({"spk_eval"}, {"評価の文です。"}, set(hashes)))
    monkeypatch.setattr(M, "prev_rows", lambda spk, txt: [])
    monkeypatch.setattr(M, "v09_rows", lambda spk, txt, n, seed: [])
    monkeypatch.setattr(M.random.Random, "sample", lambda self, pop, k: list(pop)[:k])  # 目視用の抜き取り（24 件）が少数の表で落ちないように
    monkeypatch.setattr(sys, "argv", ["manifest.py", str(out), "--extra", str(extra), *flags])
    M.main()
    return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]


def _extra_row(i, text, kind, reply, speaker="spk_tr_1"):
    return {"id": f"x{i}", "src": "head_gemini", "kind": kind, "audio": f"wav/x{i}.wav", "split": "train", "speaker": speaker,
            "text": text, "lead_ms": 500.0, "end_ms": 2500.0, "reply": reply, "n_ticks": 20, "system": None, "history": [],
            "audio_sha256": "stale"}


def test_manifest_extra_rows_drop_excluded_speaker_and_text_and_strip_hash(tmp_path, monkeypatch):
    rows = [
        _extra_row(1, "駅前のパン屋さんが来月で閉まると聞きました。", "short_reply", True),
        _extra_row(2, "窓の外で猫が鳴いていて眠れませんでした。", "short_reply", True, speaker="spk_eval"),
        _extra_row(3, "評価の文です。", "short_reply", True),
    ]
    out = _run_manifest_main(tmp_path, monkeypatch, rows)
    assert [r["id"] for r in out] == ["x1"]
    assert "audio_sha256" not in out[0]


def test_manifest_wait_open_only_drops_only_finished_no_reply_clips(tmp_path, monkeypatch):
    rows = [
        _extra_row(1, "ちょっと待ってね、えっと。", "short_wait", False),
        _extra_row(2, "どうしようかなあ、うーん、", "short_wait", False),
        _extra_row(3, "いいお天気ですね。", "short_reply", True),
        _extra_row(4, "昨日見た映画がとても良かったです。", "short_wait", False),
    ]
    kept = {r["id"] for r in _run_manifest_main(tmp_path, monkeypatch, rows, ["--wait-open-only"])}
    assert kept == {"x2", "x3"}
    kept_all = {r["id"] for r in _run_manifest_main(tmp_path, monkeypatch, rows)}
    assert kept_all == {"x1", "x2", "x3", "x4"}


def test_manifest_rejects_extra_audio_that_is_rail_audio(tmp_path, monkeypatch):
    import hashlib

    rows = [_extra_row(1, "駅前のパン屋さんが来月で閉まると聞きました。", "short_reply", True)]
    with pytest.raises(SystemExit):
        _run_manifest_main(tmp_path, monkeypatch, rows, hashes={hashlib.sha256(b"x1").hexdigest()})
