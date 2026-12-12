"""判定点に使う発話を v5 Small RF（SI の声）で合成する（PHASE2 #7）。

points_v2.jsonl から、必要な（話者, 文）の組を集めて 1 回ずつ合成する。
- ユーザーの発話（LISTEN・SPEAK・YIELD の割り込み・再生中の相槌）: user_speaker の声
- AI の返事（再生中の音）: ai_speaker の声（YIELD・LISTEN 再生中）
seed は（声, 文）から決まる固定値で、manifest にも書く（同じ組は何度作っても同じ音）。

出力: v08_1/work/tts/<key>.wav（48 kHz float32、git 対象外）、work/tts/index.json
"""
from __future__ import annotations

import hashlib, json, pathlib, shutil, sys, time, zlib

HERE = pathlib.Path(__file__).resolve().parent
V08_1 = HERE.parent
sys.path.insert(0, str(HERE))
from tts_worker import TTSWorker, write_wav48  # noqa: E402

TTS = V08_1 / "work" / "tts"
VOICES = V08_1 / "work" / "voices"


def seed_of(voice: str, text: str) -> int:
    return zlib.crc32(f"{voice}|{text}".encode("utf-8")) % 1_000_000 + 1


def key_of(voice: str, text: str, seed: int) -> str:
    return hashlib.sha1(f"{voice}|{seed}|{text}".encode("utf-8")).hexdigest()[:16]


def needed(points_path):
    need = {}  # key -> dict
    for line in open(points_path, encoding="utf-8"):
        r = json.loads(line)
        if r["action"] == "IDLE":
            continue
        items = []
        if r["action"] in ("LISTEN", "SPEAK") and r["kind"] in ("gap", "mid", "speak"):
            items.append((r["user_speaker"], r["utt"]))
        if r["action"] == "LISTEN" and r["kind"] in ("gap", "mid", "head"):
            items.append((r["user_speaker"], r["heard"]))  # 2026-12-12 夜（5）: 聞こえた部分を 1 発話として合成
        elif r["kind"] in ("barge", "head", "backchannel"):
            items.append((r["user_speaker"], r["utt"]))
            items.append((r["ai_speaker"], r["ai"]))  # AI の再生音
        for voice, text in items:
            if not text:
                continue
            seed = seed_of(voice, text)
            k = key_of(voice, text, seed)
            need.setdefault(k, dict(key=k, voice=voice, text=text, seed=seed))
    return list(need.values())


def main():
    points = V08_1 / "data" / "points_v2.jsonl"
    TTS.mkdir(parents=True, exist_ok=True)
    # 声の一覧（worker は相対パスを読む）。Tofu の voice は work/voices にコピーしておく
    tofu_src = pathlib.Path("/mnt/c/Users/tsuch/dev/tofu/voice/tofu-v5.voice.gguf")  # SI（v5 Small）
    tofu_dst = VOICES / "ai_tofu_v5.voice.gguf"
    if not tofu_dst.exists():
        shutil.copy(tofu_src, tofu_dst)
    bank = json.load(open(V08_1 / "data" / "voice_bank.json", encoding="utf-8"))
    voices = {s["speaker_id"]: s["voice_gguf"] for s in bank["speakers"]}
    voices["ai_tofu_v5"] = "work/voices/ai_tofu_v5.voice.gguf"
    items = needed(points)
    index_path = TTS / "index.json"
    index = json.load(open(index_path, encoding="utf-8")) if index_path.exists() else {}
    todo = [it for it in items if it["key"] not in index or not (V08_1 / index[it["key"]]["file"]).exists()]
    print(f"needed {len(items)}, todo {len(todo)}", flush=True)
    w = TTSWorker(voices=voices, device="gpu")
    t0 = time.time()
    for n, it in enumerate(todo, 1):
        x = w.synth(it["text"], voice=it["voice"], seed=it["seed"])
        rel = f"work/tts/{it['key']}.wav"
        write_wav48(V08_1 / rel, x)
        index[it["key"]] = dict(voice=it["voice"], text=it["text"], seed=it["seed"], file=rel,
                                sec=round(len(x) / 48000, 3))
        if n % 100 == 0:
            json.dump(index, open(index_path, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"{n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    w.close()
    json.dump(index, open(index_path, "w", encoding="utf-8"), ensure_ascii=False)
    print("done", len(index), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
