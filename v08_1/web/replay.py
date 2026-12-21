"""録音を実時間（0.24 秒ごと）でサーバーに流して、リアルタイム対話を試す。マイクの代わり。
使い方: python replay.py 録音.wav [--auto] [--speed 1.0]
  サーバー（server.py）は起動しておく。返事の音声はブラウザ側（開いたページ）で鳴る。
  ログ（時刻つきの イベント）は 録音.replay.json に保存。判定は --auto でモデル自身の判定を使う。"""
import argparse, asyncio, json, time, wave
import numpy as np, websockets

ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--auto", action="store_true")
ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
A = ap.parse_args()
w = wave.open(A.wav); assert w.getframerate() == 16000, "16kHz の WAV にしてください"
x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
if w.getnchannels() > 1: x = x.reshape(-1, w.getnchannels())[:, 0]
chunks = [x[i:i+3840] for i in range(0, len(x) - 3839, 3840)]

async def main():
    log = []
    async with websockets.connect(A.url, max_size=None) as ws:
        t0 = time.time()
        async def rx():
            async for m in ws:
                if isinstance(m, bytes): continue
                j = json.loads(m); j["t"] = round(time.time() - t0, 2); log.append(j)
                if j["type"] in ("user", "ai", "log", "state", "chunk", "stop"): print(j["t"], j["type"], j.get("text") or j.get("state") or "", flush=True)
        r = asyncio.create_task(rx())
        if A.auto: await ws.send(json.dumps({"type": "ctl", "kind": "auto_on"}))
        for i, c in enumerate(chunks):
            await ws.send(c.tobytes()); await asyncio.sleep(0.24 / A.speed)
        await asyncio.sleep(15); r.cancel()
    json.dump(log, open(A.wav.rsplit(".", 1)[0] + ".replay.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
asyncio.run(main())
