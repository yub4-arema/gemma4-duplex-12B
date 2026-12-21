import subprocess, time, os, httpx, wave, io
S = os.path.expandvars(r"%LOCALAPPDATA%\Programs\speech.cpp\current\speech.exe")
V = r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.voice.gguf"
for typ, steps in (("q8_0", None),):
    p = subprocess.Popen([S, "serve", f"irodori-tts-v5:{typ}", "--device", "cpu", "--threads", "4", "--add-voice", f"t={V}", "--voice", "t", "--port", "18093"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                if httpx.get("http://127.0.0.1:18093/health", timeout=2).status_code == 200: break
            except Exception: time.sleep(0.5)
        m = httpx.get("http://127.0.0.1:18093/v1/models").json()["data"][0]["id"]
        for text in ["こんにちは。今日はいい天気ですね。", "はい、それがいいと思います。比べる材料がそろえば、落ち着いて判断できますよ。納得できる答えを選んでくださいね。"] * 2:
            t0 = time.perf_counter()
            r = httpx.post("http://127.0.0.1:18093/v1/audio/speech", json={"model": m, "input": text, "voice": "t", "response_format": "wav"}, timeout=300)
            dt = time.perf_counter() - t0; w = wave.open(io.BytesIO(r.content)); d = w.getnframes() / w.getframerate()
            print(f"{typ} CPU4: {d:.1f}s の音声を {dt:.1f}s で合成 RTF {dt/d:.2f}", flush=True)
    finally: p.kill()
