"""音の加工の動作確認（GPU なし）。tts_check の既存の合成音（9 本）を使い、SPEAK 相当の点を作って測る。
合格の目安: 測った末尾無音が狙いの pause_ms から ±40 ms 以内、デジタルゼロ 0.1% 以下、クリップなし。
使い方: python smoke_points_audio.py  （出力は scratchpad 側。リポジトリには書かない）"""
import json, pathlib, sys, numpy as np
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import lib_points_audio as lp
out_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
out_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
res = []
for wp in sorted((HERE.parent / "tts_check").glob("*.wav")):
    x = lp.read_wav_16k(wp)
    sp = lp.trim_to_speech(x)
    pause = float(rng.uniform(160, 600))
    y, cond = lp.finish_point(sp, pause, rng)              # 発話の終わりで切り、残響の後に D の無音
    meas = lp.trailing_silence_ms(y)
    res.append(dict(file=wp.name, sec=round(len(y) / lp.SR, 2), target_pause_ms=round(pause),
                    measured_tail_ms=round(meas), diff_ms=round(meas - pause),
                    zero_ratio=round(lp.digital_zero_ratio(y), 5), peak=round(float(np.abs(y).max()), 3),
                    snr_db=round(cond["snr_db"], 1), rt60=round(cond["rt60_s"], 3)))
    lp.la.save_pcm16_wav(out_dir / f"smoke_{wp.stem}.wav", y)
ok = all(abs(r["diff_ms"]) <= 40 and r["zero_ratio"] <= 0.001 and r["peak"] <= 1.0 for r in res)
json.dump(dict(rows=res, pass_=ok), open(out_dir / "smoke_points_audio.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in res: print(r)
print("PASS" if ok else "FAIL", "n=", len(res))
