"""判定点の音を作る（PHASE2 #4・#7・#9）。points_v2.jsonl の 1 行 = 1 WAV。

切り位置:
- SPEAK・LISTEN（間・最中）・曖昧な頭: 全文を合成して強制アラインメント（pyopenjtalk＋pydomino）し、
  聞こえた部分の最後の音素の終わりで切る。切ったあとの末尾は lib_points_audio.finish_point で
  pause_ms の無音（部屋の音）に直す。
- YIELD・LISTEN（再生中）: AI の返事（ai_speaker の声）を再生しながら、ユーザーの発話を
  o 秒（0.3〜1.0 s、私の決め）のところから重ねる。ユーザーの発話の後ろに pause_ms の無音をつけ、
  その間も AI の再生は続く（PHASE2 で「重なり」をこう読んだ。PLAN に明記なし）。
  AI の再生音はゲイン 0.5（−6 dB、私の決め）で重ねる。
- 回り込み（PLAN §4.4「1 割」）: AI が鳴っている点（YIELD・再生中）の 1 割に、AI の音を −30 dB で
  30 ms 遅らせて重ねる。AI が鳴っていない点には入れない（物理的に起きないため）。
- IDLE: 声のない無音（1.0〜4.0 s）に、同じ加工の部屋の音だけを入れる。
  部屋の音の基準は、発話点の発話 RMS の中央値（PHASE2 で計算して記録）。

加工（PLAN §4.4）は全判定で lib_points_audio の同じ関数を使う。
出力: work/points/<split>/<pid>.wav（16 kHz float32、git 対象外）、data/points_manifest.jsonl（音なし）。
"""
from __future__ import annotations

import json, pathlib, random, sys, zlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
V08_1 = HERE.parent
sys.path.insert(0, str(HERE))
import lib_points_audio as lp  # noqa: E402
import align_lib as al  # noqa: E402
import synth_points_utts as sp  # noqa: E402

SR = lp.SR
MIN_BARGE_CHARS = 6  # 割り込みの最低の字数（私の決め）
TTS = V08_1 / "work" / "tts"
OUT = V08_1 / "work" / "points"
DOMAIN = {}


def load_index():
    return json.load(open(TTS / "index.json", encoding="utf-8"))


def tts16(index, voice, text):
    """合成済みの発話（48 kHz）を 16 kHz にして返す。"""
    seed = sp.seed_of(voice, text)
    e = index[sp.key_of(voice, text, seed)]
    import soundfile as sf
    x, sr = sf.read(str(V08_1 / e["file"]), dtype="float32")
    return lp.resample_to_16k(x, sr)


def cut_by_alignment(y16, full_text, heard):
    """full_text の音声で、heard（その接頭辞）の最後の音素の終わりを求めて、そこで切る。
    返り値: (切った音, 切った時刻[s], 先頭の時刻[s], 整列の音素列)"""
    segs, ph = al.align(y16, full_text)
    real = [(s, e, p) for s, e, p in segs if p != "pau"]
    k = len([p for p in al.phones_of(heard) if p != "pau"])
    k = max(1, min(k, len(real)))
    start = real[0][0]
    t_cut = real[k - 1][1]
    a, b = int(round(start * SR)), int(round(t_cut * SR))
    return y16[a:b].copy(), t_cut - start, start, t_cut


def playback(index, ai_voice, ai_text, n_samples):
    """AI の再生音（16 kHz）を、長さ n_samples に切るか 0 で伸ばす。"""
    y = tts16(index, ai_voice, ai_text)
    if len(y) >= n_samples:
        return y[:n_samples]
    return np.concatenate([y, np.zeros(n_samples - len(y), dtype=np.float32)])


MIN_BARGE_CHARS = 3  # 割り込みの最低の字数（2 字以下は内容として分からないので YIELD にしない。私の決め）
BARGE_MIN_S, BARGE_MAX_S = 0.16, 0.60  # 重なり（PLAN §4.2 の 160〜600 ms）


def barge_cut(u16, text):
    """割り込みの発話 u16 を、句の終わりで切る。返り値: (切った音, 聞こえた字, 重なりの長さ[s])。
    候補: 句の終わり（、。）の位置を優先、無ければどの字の境目でも。3 字以上で、重なりが 160〜600 ms のもの。"""
    segs, _ = al.align(u16, text)
    real = [(s0, e0, p0) for s0, e0, p0 in segs if p0 != "pau"]
    if not real:
        raise ValueError("barge: no phones")
    start = real[0][0]
    cands = []  # (優先度, 字数, 字数位置, 長さ)
    for c in range(MIN_BARGE_CHARS, len(text) + 1):
        if text[c - 1] in "、。？！" or c == len(text):
            pri = 0
        else:
            pri = 1
        k = len([p0 for p0 in al.phones_of(text[:c]) if p0 != "pau"])
        if k < 1 or k > len(real):
            continue
        d = real[k - 1][1] - start
        if BARGE_MIN_S <= d <= BARGE_MAX_S:
            cands.append((pri, c, d))
    if not cands:
        raise ValueError("barge: no cut with 3+ chars in 160-600 ms")
    pri, c, d = min(cands)  # 句の終わりを優先し、その中で最初（句が最初に分かる位置）
    k = len([p0 for p0 in al.phones_of(text[:c]) if p0 != "pau"])
    a, b = int(round(start * SR)), int(round(real[k - 1][1] * SR))
    return u16[a:b].copy(), text[:c], d


def make_one(r, index, rng, ref_rms, bc_durs=None):
    cond = lp.pick_profile(rng)
    info = {}
    act, kind = r["action"], r["kind"]
    pause = r.get("pause_ms")
    if act == "IDLE":
        L = int(round(rng.uniform(1.0, 4.0) * SR))
        x = np.zeros(L, dtype=np.float32)
        x = lp.la.band_limit(x, cond["hp_hz"], cond["lp_hz"])
        bed = lp.la.generate_room_tone_bed(L, ref_rms, cond["snr_db"], lp.la.AcousticProfile(
            "pt", cond["hp_hz"], cond["lp_hz"], cond["rt60_s"], cond["wet"], 0.0), rng)
        y = np.clip(x + bed.astype(np.float32), -1, 1).astype(np.float32)
        info.update(len_sec=round(L / SR, 3))
        return y, cond, info, None

    ai_mix = None
    if kind == "speak":
        u = tts16(index, r["user_speaker"], r["utt"])
        speech = lp.trim_to_speech(u)
    elif kind in ("gap", "mid", "head"):
        # 2026-12-12 夜（5）: 聞こえた部分（heard）を 1 発話として合成する（切ったものではない。レビュー 3-1）
        u = tts16(index, r["user_speaker"], r["heard"])
        speech = lp.trim_to_speech(u)
    elif kind == "barge":
        # 2026-12-12 夜（6）: 割り込みは「割り込みと分かる最初の句の終わり」で切る（Opus レビュー 2）。
        # 条件: 3 字以上（MIN_BARGE_CHARS）、聞こえた音の長さ（重なり）が 160〜600 ms（PLAN §4.2）。
        # 句の終わり（、。）を優先し、無ければ字の境目。条件に合う位置が無ければ点を作らない（失敗として数える）。
        u = tts16(index, r["user_speaker"], r["utt"])
        text = r["utt"]
        speech, heard_cut, dur = barge_cut(u, text)
        speech = np.asarray(speech, dtype=np.float32)
        info.update(heard=heard_cut, barge_cut=True, overlap_ms=round(dur * 1000))
    elif kind == "backchannel":
        u = tts16(index, r["user_speaker"], r["utt"])
        speech = lp.trim_to_speech(u)
    else:
        raise ValueError(kind)

    if kind in ("barge", "head", "backchannel"):
        o = rng.uniform(0.3, 1.0)
        lead = np.zeros(int(round(o * SR)), dtype=np.float32)
        speech = np.concatenate([lead, speech])
        info.update(onset_sec=round(o, 3))
    pause_ms = float(pause) if pause is not None else 0.0
    if kind == "barge":
        # 2026-12-12 夜（6）: YIELD の後の無音は 相槌（再生中 LISTEN）と同じ一様 160〜600 ms にそろえる。
        # 0 ms にすると末尾無音だけで YIELD と相槌が分かれる（検査 2 の近道。AUC 0.995 を確認）。
        pause_ms = float(round(rng.uniform(160, 600)))
    speech = lp.trim_end_strict(speech)  # 全判定で同じ末尾の規則（−35 dB。レビュー 3-1）
    y, cond = lp.finish_point(speech, pause_ms, rng, cond)
    user_only = None
    if kind in ("barge", "head", "backchannel"):
        user_only = y.copy()  # 検査 1 用（AI の再生音を重ねる前のユーザーの音）
        ai = playback(index, r["ai_speaker"], r["ai"], len(y))
        # 2026-12-12 夜（3）: PLAN §4.4「回り込み 1 割」の読み。9 割は AI の再生音を入れない（ヘッドセット前提）。
        # 1 割だけ、−30 dB・30 ms 遅れの弱い漏れを入れる（設計レビュー 5-2）。
        leak = rng.random() < 0.10
        ai_mix = np.zeros(len(y), dtype=np.float32)
        if leak:
            d = int(0.03 * SR)
            lk = np.concatenate([np.zeros(d, dtype=np.float32), ai[:-d]]) * 10 ** (-30 / 20)
            ai_mix = ai_mix + lk
            info.update(leak=True)
        else:
            info.update(leak=False)
        y = np.clip(y + ai_mix, -1, 1).astype(np.float32)
    return y, cond, info, user_only


def make_yodas(r, rng):
    """YODAS の実声（LISTEN 間）: 発話の音を切って、pause_ms の無音（部屋の音）を足す。加工は同じ。"""
    import soundfile as sf
    x, sr = sf.read(str(V08_1 / r["wav"]), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = lp.resample_to_16k(x, sr)
    speech = lp.trim_to_speech(x)
    y, cond = lp.finish_point(speech, float(r["pause_ms"]), rng)
    return y, cond, dict(source="yodas", video=r["video"], gap_next=r["gap_next"])


def apply_yodas(points, rng):
    """YODAS の実声（LISTEN 間）を足す。合成の LISTEN の枠は build_points_v2 が YODAS の分を引いて取ってある
    （話者ごとのラウンドロビンを崩さないため、ここでは外さない）。完結して聞こえるものは使わない（complete_rules）。"""
    from complete_rules import looks_complete
    sel = [json.loads(l) for l in open(HERE / "yodas_selected.jsonl", encoding="utf-8")]
    sel = [r for r in sel if not looks_complete(r["text"])]
    added = []
    for j, r in enumerate(sel):
        added.append(dict(pid=f"LISTEN_yodas_{r['split']}_{j:04d}", split=r["split"], action="LISTEN", kind="gap_real",
                          heard=r["text"], utt=r["text"], user_speaker=f"yodas:{r['video']}", ai_speaker=None,
                          domain=f"yodas:{r['video']}", conv=None, turn=None, pause_ms=round(rng.uniform(160, 600)),
                          wav=r["wav"], yodas=True, video=r["video"], gap_next=r["gap_next"]))
    return points + added, 0


def backchannel_durations(points, index):
    """相槌（再生中）の発話長（トリム後・秒）の一覧。割り込みの長さをこれに合わせる。"""
    out = []
    for r in points:
        if r.get("kind") == "backchannel" and r.get("utt"):
            u = tts16(index, r["user_speaker"], r["utt"])
            out.append(len(lp.trim_to_speech(u)) / SR)
    return out


def speech_ref_rms(points, index):
    """IDLE の部屋の音の基準（発話 RMS の中央値）。最初の 300 件の発話で測る。"""
    vals = []
    for r in points:
        if r["action"] in ("SPEAK",) and r.get("utt"):
            u = tts16(index, r["user_speaker"], r["utt"])
            s = lp.trim_to_speech(u)
            vals.append(float(np.sqrt(np.mean(s ** 2))))
            if len(vals) >= 300:
                break
    return float(np.median(vals))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--with-yodas", action="store_true")
    ap.add_argument("--points", default="points_v2.jsonl")
    ap.add_argument("--out", default="points_manifest.jsonl")
    a = ap.parse_args()
    points = [json.loads(l) for l in open(HERE / a.points, encoding="utf-8")]
    n_dropped = 0
    if a.with_yodas:  # 2026-12-12 夜（3）: ミニ学習では YODAS を外す（オーナー決定）。既定は外す
        points, n_dropped = apply_yodas(points, random.Random(20261212))
    scripts = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "scripts_v11.jsonl", encoding="utf-8")}  # 2026-12-12 夜（6）: v7 → v8（v8 は重複 id を直して混ぜたもの）
    index = load_index()
    ref_rms = speech_ref_rms(points, index)
    bc_durs = backchannel_durations(points, index)
    manifest, failed = [], []
    todo = points[: a.limit] if a.limit else points
    for n, r in enumerate(todo):
        rng = np.random.default_rng(zlib.crc32(r["pid"].encode()) ^ 20261212)
        try:
            if r.get("yodas"):
                y, cond, info = make_yodas(r, rng)
                user_only = None
            else:
                y, cond, info, user_only = make_one(r, index, rng, ref_rms, bc_durs)
        except Exception as e:  # 失敗は数えて報告する（黙って捨てない）
            failed.append(dict(pid=r["pid"], err=str(e)))
            continue
        rel = f"work/points/{r['split']}/{r['pid']}.wav"
        lp.save_point_wav(V08_1 / rel, y)
        if user_only is not None:
            lp.save_point_wav(V08_1 / f"work/points_user_only/{r['split']}/{r['pid']}.wav", user_only)
        row = dict(pid=r["pid"], split=r["split"], action=r["action"], kind=r["kind"], wav=rel,
                   wav_user_only=(f"work/points_user_only/{r['split']}/{r['pid']}.wav" if user_only is not None else None),
                   pause_ms=r.get("pause_ms"), user_speaker=r.get("user_speaker"), ai_speaker=r.get("ai_speaker"),
                   domain=r.get("domain") or (scripts[r["conv"]]["domain"] if r.get("conv") in scripts else None),
                   conv=r.get("conv"), turn=r.get("turn"), utt=r.get("utt"), heard=info.get("heard", r.get("heard")),
                   sec=round(len(y) / SR, 3), cond={k: round(v, 3) for k, v in cond.items()}, **{k: v for k, v in info.items() if k != "heard"})
        manifest.append(row)
        if n % 200 == 0:
            print(n, len(todo), flush=True)
    out = HERE / a.out
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(dict(made=len(manifest), failed=len(failed), dropped_synth_listen=n_dropped, ref_rms=round(ref_rms, 5),
                          failed_head=failed[:5]), ensure_ascii=False))


if __name__ == "__main__":
    main()
