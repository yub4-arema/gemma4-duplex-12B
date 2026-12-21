import subprocess, time, os, httpx
S = os.path.expandvars(r"%LOCALAPPDATA%\Programs\speech.cpp\current\speech.exe")
p = subprocess.Popen([S, "serve", "irodori-tts-v5:q8_0", "--add-voice", r"tofu=C:\Users\tsuch\dev\tofu\voice\tofu-v5.voice.gguf", "--port", "18094"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(240):
        try:
            if httpx.get("http://127.0.0.1:18094/health", timeout=2).status_code == 200: break
        except Exception: time.sleep(0.5)
    base = {"input": "こんにちは。今日はいい天気ですね。", "voice": "tofu", "seed": 1, "response_format": "wav"}
    for extra in ({}, {"style_caption": "嬉しそうに"}, {"instructions": "嬉しそうに"}, {"voice_caption": "低めの男性の声"}, {"speed": 1.5}, {"steps": 8}, {"input": "[pause]<whisper>こんにちは。</whisper>"}):
        r = httpx.post("http://127.0.0.1:18094/v1/audio/speech", json={**base, **extra}, timeout=120)
        print(extra, r.status_code, len(r.content) if r.status_code == 200 else r.text[:200])
finally: p.kill()
