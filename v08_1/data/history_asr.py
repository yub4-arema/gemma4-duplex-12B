"""履歴の ASR 置き換え（PHASE2 #6・PLAN §4.1「約 3 割は、合成した前ターン音声を音声認識にかけた結果に置き換える」）。

scripts_v4.jsonl の全発話（ユーザーと AI の各ターン）を v5 Small RF（SI の声）で合成し、
30% の発話（無作為、seed 20261212。私の決め）だけ speech asr（qwen3-asr-1.7b:q6_k、CPU）にかける。
ASR の文字は履歴テキストの代わりに使う。残りは台本の文のまま。

出力: data/history_asr.jsonl（音声なし）。replaced=true の行に asr の文がある。
   CER（文字の編集距離 / 台本の長さ）を、置き換えた行すべてで測って data/history_asr_report.json に書く。
"""
from __future__ import annotations

import json, pathlib, random, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
V08_1 = HERE.parent
sys.path.insert(0, str(HERE))
import synth_points_utts as sp  # noqa: E402
from check_points import edit_distance  # noqa: E402

REPLACE_SHARE = 0.30
ASR_MODEL = "qwen3-asr-1.7b:q6_k"
from tts_worker import SPEECH  # noqa: E402


def units():
    """(conv, turn, role, speaker, text) の全件。"""
    out = []
    for line in open(HERE / "scripts_v4.jsonl", encoding="utf-8"):
        r = json.loads(line)
        for i, t in enumerate(r["turns"]):
            u = t["user"].replace("｜", "")
            out.append((r["id"], i, "user", r["user_speaker"], u))
            out.append((r["id"], i, "ai", r["ai_speaker"], t["ai"]))
    return out


def ensure_tts(us):
    from tts_worker import TTSWorker, write_wav48
    bank = json.load(open(HERE / "voice_bank.json", encoding="utf-8"))
    voices = {s["speaker_id"]: s["voice_gguf"] for s in bank["speakers"]}
    voices["ai_tofu_v5"] = "work/voices/ai_tofu_v5.voice.gguf"
    index_path = V08_1 / "work" / "tts" / "index.json"
    index = json.load(open(index_path, encoding="utf-8"))
    todo = {}
    for _, _, _, spk, text in us:
        seed = sp.seed_of(spk, text)
        k = sp.key_of(spk, text, seed)
        if k not in index and k not in todo:
            todo[k] = (spk, text, seed)
    print("tts todo", len(todo), flush=True)
    if not todo:
        return
    w = TTSWorker(voices=voices, device="gpu")
    for n, (k, (spk, text, seed)) in enumerate(todo.items(), 1):
        x = w.synth(text, voice=spk, seed=seed)
        rel = f"work/tts/{k}.wav"
        write_wav48(V08_1 / rel, x)
        index[k] = dict(voice=spk, text=text, seed=seed, file=rel, sec=round(len(x) / 48000, 3))
    w.close()
    json.dump(index, open(index_path, "w", encoding="utf-8"), ensure_ascii=False)


def asr(paths):
    """speech asr で、paths（v08_1 からの相対パス）を順に文字起こしする。"""
    out = subprocess.run([SPEECH, "asr", ASR_MODEL, "--device", "cpu", "--format", "text", *paths],
                         cwd=V08_1, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [l for l in out.stdout.splitlines()]
    if out.returncode not in (0, 3) or len(lines) < len(paths):
        raise RuntimeError(f"asr 失敗 rc={out.returncode} lines={len(lines)} err={out.stderr[-400:]}")
    return lines[-len(paths):]


def main():
    us = units()
    ensure_tts(us)
    index = json.load(open(V08_1 / "work" / "tts" / "index.json", encoding="utf-8"))
    rng = random.Random(20261212)
    chosen = set(rng.sample(range(len(us)), round(len(us) * REPLACE_SHARE)))
    rows = []
    for idx, (conv, turn, role, spk, text) in enumerate(us):
        rows.append(dict(conv=conv, turn=turn, role=role, speaker=spk, orig=text, replaced=idx in chosen, asr=None))
    todo = [i for i, r in enumerate(rows) if r["replaced"]]
    t0 = time.time()
    for b in range(0, len(todo), 50):
        batch = todo[b:b + 50]
        paths = []
        for i in batch:
            r = rows[i]
            k = sp.key_of(r["speaker"], r["orig"], sp.seed_of(r["speaker"], r["orig"]))
            paths.append(index[k]["file"])
        texts = asr(paths)
        for i, t in zip(batch, texts):
            rows[i]["asr"] = t.strip()
        print("asr", b + len(batch), "/", len(todo), f"{time.time()-t0:.0f}s", flush=True)
    with open(HERE / "history_asr.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = [r for r in rows if r["replaced"]]
    cer = [edit_distance(list(r["orig"]), list(r["asr"])) / max(1, len(r["orig"])) for r in rep if r["asr"] is not None]
    report = dict(units=len(rows), replaced=len(rep), share=round(len(rep) / len(rows), 4), asr_done=len(cer),
                  asr_model=ASR_MODEL, cer_mean=round(sum(cer) / len(cer), 4) if cer else None,
                  cer_median=round(sorted(cer)[len(cer) // 2], 4) if cer else None)
    (HERE / "history_asr_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
