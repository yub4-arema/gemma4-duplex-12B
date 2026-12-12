"""検査スクリプトの動作確認（GPU なし）。既存の合成音 9 本から、変種を 12 ずつ作って判定点にする。
- 正常系: SPEAK と LISTEN（間）を同じ D（160〜600 ms）で作る → 検査 3 は通るはず（検査 2 は 0.5 付近）
- 負の対照: LISTEN（間）の無音だけ 160〜300 ms に寄せる → 検査 3 は落ちるはず（検査がちゃんと効くか）
出力は smoke_out/ の中（wav は gitignore 済み）。"""
import json, pathlib, sys, numpy as np
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import lib_points_audio as lp, check_points as cp
out = HERE / "smoke_out"; (out / "audio").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(11)
src = sorted((HERE.parent / "tts_check").glob("*.wav"))
for neg in (False, True):
    rows = []
    for si, wp in enumerate(src):
        base = lp.trim_to_speech(lp.read_wav_16k(wp))
        for v in range(12):
            for cls_ in ("SPEAK", "LISTEN_gap"):
                if neg and cls_ == "LISTEN_gap":
                    pause = float(rng.uniform(160, 300))
                else:
                    pause = float(rng.uniform(160, 600))
                y, cond = lp.finish_point(base, pause, rng)
                name = f"{'neg' if neg else 'pos'}_{si}_{v}_{cls_}.wav"
                lp.save_point_wav(out / "audio" / name, y, rng)
                split = "eval" if v >= 9 else "train"
                action = "SPEAK" if cls_ == "SPEAK" else "LISTEN"
                rows.append(dict(pid=name, split=split, action=action, kind="speak" if cls_ == "SPEAK" else "gap",
                                 wav="audio/" + name, pause_ms=round(pause), user_speaker=f"spk{si}", domain=f"d{si}"))
    man = out / f"manifest_{'neg' if neg else 'pos'}.jsonl"
    open(man, "w", encoding="utf-8").write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    rep = out / f"report_{'neg' if neg else 'pos'}.json"
    sys.argv = ["check_points.py", str(man), "--audio-root", str(out), "--out", str(rep)]
    print("=====", "負の対照" if neg else "正常系")
    cp.main()
