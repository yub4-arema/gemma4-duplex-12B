"""YODAS（espnet/yodas1.1, ja000 の 00000000 シャード）から、本物の自然発話の LISTEN（間）を選ぶ（PHASE2 #5・PLAN §4.3）。

根拠: データセットの公式カード（ライセンス表示 cc-by-4.0。本文は「原文は CC BY 3.0」とも書く）。
使う条件（オーナー決定 2026-12-12）: 公式の CC 表示を根拠に使う。動画ごとの追加確認はしない。
  原文の帰属表示（データセット名・ライセンス・動画 ID の一覧）は data/yodas_attribution.json に残す。
音声は git に入れない（work/yodas/ は gitignore 対象の *.wav）。

選び方（私の決め）:
- 同じ動画の連続する 2 発話 a, b で、間 0.16〜0.6 s（PLAN の D と同じ帯）、a の長さ 0.5 s 以上、文字 4 字以上。
- 長さ 12 秒以下、音素 4〜16 個/秒（字起こしと音声が合うかの確認。私の決め）。
- 完結して聞こえる終わり（build_points_v2 と同じ COMPLETE）は外す。
- 間の後も同じ動画の続きがある（＝続きがある間、の正解と同じ条件）。話者が同じかは確かめられない（YODAS に話者はない）。
- 動画単位で学習と評価に分ける（評価は動画の約 15%）。
- 目標数は points の LISTEN 940 の 3 割 = 282（PLAN §4.5「実声は LISTEN の 3 割程度」）。

入力: scratchpad の YODAS 展開先（--src）。出力: data/yodas_selected.jsonl、data/yodas_attribution.json、work/yodas/<split>/<key>.wav
"""
from __future__ import annotations

import argparse, collections, json, pathlib, random, shutil

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import align_lib as al  # noqa: E402  音素数（字起こしの長さの確認に使う）
import lib_points_audio as lp  # noqa: E402  音声の発話の長さ（トリム後）を測る

HERE = pathlib.Path(__file__).resolve().parent
V08_1 = HERE.parent
COMPLETE = ("わ", "ね", "よ", "た", "だ", "ます", "です", "でした", "ました", "かな", "かも", "よね", "よな", "そう",
            "楽しみ", "ない", "ください", "ましょう", "う", "か", "な")
TARGET = 282
EVAL_VIDEO_SHARE = 0.15
SEED = 20261212


def load_segments(txt: pathlib.Path):
    seg = []
    for line in txt.read_text(encoding="utf-8").splitlines():
        if " " not in line:
            continue
        key, text = line.split(" ", 1)
        vid, idx, s, e = key.rsplit("-", 3)
        seg.append(dict(key=key, vid=vid, start=int(s) / 100, end=int(e) / 100, text=text.strip()))
    return seg


def candidates(seg):
    out = []
    for a, b in zip(seg, seg[1:]):
        if a["vid"] != b["vid"]:
            continue
        gap = b["start"] - a["end"]
        if not (0.16 <= gap <= 0.6):
            continue
        if a["end"] - a["start"] < 0.5 or len(a["text"]) < 4:
            continue
        if a["text"].rstrip("、").endswith(COMPLETE):
            continue
        # 文末の記号（。！？ など）や笑いの「w」で終わるものは、言い終わって聞こえる（間の LISTEN から外す。2026-12-12 の読み直しで追加）
        if a["text"].rstrip().endswith(("。", "！", "？", "!", "?", "w", "W", "…", "ー")):
            continue
        # 字起こしと音声が合わない候補を外す（28 秒の音声に 17 音素の字など。私の決め）:
        # 長さは 12 秒以下、音素の数は 1 秒あたり 4〜16（通常の話し言葉はおよそ 7〜12）
        dur = a["end"] - a["start"]
        if dur > 12.0:
            continue
        n_ph = len([p for p in al.phones_of(a["text"]) if p != "pau"])
        if not (4.0 <= n_ph / dur <= 16.0):
            continue
        out.append(dict(a, gap_next=round(gap, 3), next_key=b["key"]))
    return out


def audio_ok(wav_path, text):
    """音声を切ったあと（発話だけ）の長さで、字起こしと合うかを見る（2026-12-12 追加）。
    0.5 秒未満、または音素が 4〜16/秒 の外なら外す。音声が小さすぎて発話が検出できないものが混ざるため。"""
    import soundfile as sf
    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = lp.resample_to_16k(x, sr)
    sp_ = lp.trim_to_speech(x)
    sec = len(sp_) / lp.SR
    if sec < 0.5:
        return False
    n_ph = len([p for p in al.phones_of(text) if p != "pau"])
    return 4.0 <= n_ph / sec <= 16.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="YODAS の展開先（text/ と ex/00000000/ を含むフォルダ）")
    ap.add_argument("--txt", required=True)
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    seg = load_segments(pathlib.Path(a.txt))
    cands = candidates(seg)
    srcdir = pathlib.Path(a.src)
    cands = [c for c in cands if audio_ok(srcdir / "ex" / "00000000" / f"{c['key']}.wav", c["text"])]
    print("audio-checked candidates:", len(cands), file=sys.stderr)
    rng = random.Random(SEED)
    vids = sorted({c["vid"] for c in cands})
    rng.shuffle(vids)
    n_eval_v = max(1, round(len(vids) * EVAL_VIDEO_SHARE))
    eval_v = set(vids[:n_eval_v])
    ev = [c for c in cands if c["vid"] in eval_v]
    tr = [c for c in cands if c["vid"] not in eval_v]
    n_ev = round(TARGET * 0.15)
    n_tr = TARGET - n_ev
    pick_ev = rng.sample(ev, min(n_ev, len(ev)))
    pick_tr = rng.sample(tr, min(n_tr, len(tr)))
    picked = [dict(c, split="eval") for c in pick_ev] + [dict(c, split="train") for c in pick_tr]
    shortfall = TARGET - len(picked)
    out_rows = []
    (V08_1 / "work" / "yodas").mkdir(parents=True, exist_ok=True)
    for c in picked:
        wav_src = src / "ex" / "00000000" / f"{c['key']}.wav"
        dst = V08_1 / "work" / "yodas" / c["split"] / f"{c['key']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy(wav_src, dst)
        out_rows.append(dict(key=c["key"], video=c["vid"], split=c["split"], text=c["text"],
                             start=c["start"], end=c["end"], gap_next=c["gap_next"],
                             wav=f"work/yodas/{c['split']}/{c['key']}.wav", source="espnet/yodas1.1 ja000/00000000"))
    with open(HERE / "yodas_selected.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vids_used = collections.defaultdict(lambda: dict(n=0, split=None))
    for r in out_rows:
        vids_used[r["video"]]["n"] += 1
        vids_used[r["video"]]["split"] = r["split"]
    attribution = dict(
        dataset="YODAS（espnet/yodas1.1、ja000 シャード 00000000。元データは YouTube の動画の字幕と音声）",
        url="https://huggingface.co/datasets/espnet/yodas1.1",
        license_on_dataset_card="cc-by-4.0（カードのヘッダ）。本文は「原文の内容は CC BY 3.0 で公開された」と書く",
        decision="公式の CC 表示を根拠に使う（オーナー決定 2026-12-12）。動画ごとの追加確認はしない",
        videos_used=[dict(video_id=v, url=f"https://www.youtube.com/watch?v={v}", clips=d["n"], split=d["split"])
                     for v, d in sorted(vids_used.items())],
        clips_total=len(out_rows),
        shortfall=shortfall,
        note="音声本体は git に入れない（work/yodas/）。学習と評価は動画で分けた",
    )
    (HERE / "yodas_attribution.json").write_text(json.dumps(attribution, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dict(candidates=len(cands), videos=len(vids), eval_videos=len(eval_v),
                          picked=len(out_rows), shortfall=shortfall,
                          split=dict(collections.Counter(r["split"] for r in out_rows))), ensure_ascii=False))


if __name__ == "__main__":
    main()
