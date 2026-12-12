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
    elif kind in ("gap", "mid"):
        u = tts16(index, r["user_speaker"], r["utt"])
        speech, dur, start, t_cut = cut_by_alignment(u, r["utt"], r["heard"])
        info.update(cut_t=round(t_cut, 3))
    elif kind == "head":
        u = tts16(index, r["user_speaker"], r["utt"])
        speech, dur, start, t_cut = cut_by_alignment(u, r["utt"], r["heard"])
        info.update(cut_t=round(t_cut, 3))
    elif kind == "barge":
        # 割り込みの発話は、相槌（LISTEN 再生中）と長さを揃えるため、頭の一部で切る（PLAN §4.2:「聞こえた部分で
        # 割り込みと分かる位置で切る」）。目標の長さは相槌の発話長の分布から引く（検査 2 の近道を防ぐため。私の決め）。
        u = tts16(index, r["user_speaker"], r["utt"])
        # 2026-12-12 夜（3）: 割り込みの声の長さは 160〜600 ms（PLAN §4.2 の重なり。設計レビュー 5-3）。
        target = rng.uniform(0.16, 0.60)
        if target is not None:
            full = lp.trim_to_speech(u)
            segs, _ = al.align(u, r["utt"])
            real = [(a_, b_, p_) for a_, b_, p_ in segs if p_ != "pau"]
            # 実質的な内容を含むよう、最低 MIN_BARGE_CHARS 字は残す（PLAN §4.2「実質的な内容を言い始めた」。私の決め）
            k_min = 2  # 最低 2 音素（設計レビュー 1-4: 「え」「あ」だけの割り込みは内容にしない）
            if 0 < k_min <= len(real):
                target = max(target, real[k_min - 1][1] - real[0][0])
            k_target = None
            for k in range(1, len(real) + 1):
                if real[k - 1][1] - real[0][0] >= target:
                    k_target = k; break
            if k_target is not None and k_target < len(real):
                text = r["utt"]
                best = None
                for c_ in range(1, len(text)):
                    kk = len([p_ for p_ in al.phones_of(text[:c_]) if p_ != "pau"])
                    if best is None or abs(kk - k_target) < abs(best[1] - k_target):
                        best = (c_, kk)
                if best is not None:
                    heard_cut = text[:best[0]]
                    speech, _, _, t_cut = cut_by_alignment(u, text, heard_cut)
                    speech = np.asarray(speech, dtype=np.float32)
                    info.update(heard=heard_cut, barge_cut=True)
                else:
                    speech = full
            else:
                speech = full
        else:
            speech = lp.trim_to_speech(u)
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
    if kind in ("gap", "mid", "head"):
        speech = lp.trim_tail_quiet(speech)  # 2026-12-12 夜（4）: 切った末尾の静かな部分を落としてから無音を足す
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
    a = ap.parse_args()
    points = [json.loads(l) for l in open(HERE / "points_v2.jsonl", encoding="utf-8")]
    n_dropped = 0
    if a.with_yodas:  # 2026-12-12 夜（3）: ミニ学習では YODAS を外す（オーナー決定）。既定は外す
        points, n_dropped = apply_yodas(points, random.Random(20261212))
    scripts = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "scripts_v7.jsonl", encoding="utf-8")}  # 2026-12-12 夜（4）: v5 → v7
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
    if a.limit:
        out = HERE / "points_manifest_test.jsonl"
    else:
        out = HERE / "points_manifest.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(dict(made=len(manifest), failed=len(failed), dropped_synth_listen=n_dropped, ref_rms=round(ref_rms, 5),
                          failed_head=failed[:5]), ensure_ascii=False))


if __name__ == "__main__":
    main()
