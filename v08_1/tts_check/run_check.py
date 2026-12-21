"""v5 MF（トウフの声）の合成チェック: 時間・音量・ASR の突き合わせ。"""
import json, subprocess, time, wave, io, os, sys, random, difflib
import numpy as np, httpx
S = os.path.expandvars(r"%LOCALAPPDATA%\Programs\speech.cpp\current\speech.exe")
VOICE = r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.voice.gguf"
rows = [json.loads(l) for l in open("../data/scripts_v1.jsonl", encoding="utf-8")]
random.seed(3); pool = [t["ai"] for d in rows for t in d["turns"]]
lines = random.sample(pool, 8)
procs = []
def serve(args, port):
    p = subprocess.Popen([S, "serve", *args, "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); procs.append(p)
    for _ in range(240):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200: return
        except Exception: time.sleep(0.5)
    raise RuntimeError(port)
try:
    serve(["irodori-tts-v5:q8_0", "--device", "gpu", "--add-voice", f"t={VOICE}", "--voice", "t"], 18091)
    serve(["qwen3-asr-1.7b:q6_k", "--device", "cpu"], 18092)
    tm = httpx.get("http://127.0.0.1:18091/v1/models").json()["data"][0]["id"]
    am = httpx.get("http://127.0.0.1:18092/v1/models").json()["data"][0]["id"]
    c = httpx.Client(timeout=120); out = []
    for i in range(-1, len(lines)):
        text = lines[max(i, 0)]
        t0 = time.perf_counter()
        r = c.post("http://127.0.0.1:18091/v1/audio/speech", json={"model": tm, "input": text, "voice": "t", "response_format": "wav"})
        dt = time.perf_counter() - t0
        if i < 0: continue                                    # 1 本目はウォームアップ
        r.raise_for_status(); open(f"v5mf_{i:02d}.wav", "wb").write(r.content)
        w = wave.open(io.BytesIO(r.content)); x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768; dur = len(x) / w.getframerate()
        a = c.post("http://127.0.0.1:18092/v1/audio/transcriptions", files={"file": ("a.wav", r.content, "audio/wav")}, data={"model": am, "language": "ja", "response_format": "json"}).json()["text"]
        norm = lambda s: "".join(ch for ch in s if ch not in "、。？！ 　,.?!")
        cer = 1 - difflib.SequenceMatcher(None, norm(text), norm(a)).ratio()
        out.append(dict(i=i, text=text, asr=a, sec=round(dur, 1), synth_s=round(dt, 2), rtf=round(dt / dur, 2), rms=round(float(np.sqrt((x**2).mean())), 3), peak=round(float(np.abs(x).max()), 2), diff=round(cer, 3)))
        print(out[-1], flush=True)
    json.dump(out, open("v5mf_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("平均 RTF %.2f / 平均差 %.3f / 最大差 %.3f" % (np.mean([o["rtf"] for o in out]), np.mean([o["diff"] for o in out]), max(o["diff"] for o in out)))
finally:
    for p in procs: p.kill()
