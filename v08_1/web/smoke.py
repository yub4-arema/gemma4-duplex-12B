"""ブラウザなしで 1 往復: WAV を流す → SPEAK → 返事と TTS を受信 → 再生中に YIELD。"""
import asyncio, json, sys, time, wave
import numpy as np, websockets
wav = sys.argv[1] if len(sys.argv) > 1 else r"data/audio/reazon/reazon_000.wav"
w = wave.open(wav); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
lead = float(sys.argv[2]) if len(sys.argv) > 2 else 0
x = np.concatenate([(np.random.randn(int(16000*lead))*0.003).astype(np.float32), x])
chunks = [x[i:i+3840] for i in range(0, len(x) - 3839, 3840)]
async def main():
    async with websockets.connect("ws://127.0.0.1:8000/ws", max_size=None) as ws:
        t0 = time.time(); ev = []
        async def rx():
            async for m in ws:
                if isinstance(m, bytes): ev.append((round(time.time()-t0,2), "wav", len(m))); await ws.send(json.dumps({"type":"started","seq":len([e for e in ev if e[1]=="wav"])-1}))
                else:
                    j = json.loads(m); ev.append((round(time.time()-t0,2), j.get("type"), j.get("text") or j.get("state") or "")); print(ev[-1], flush=True)
        r = asyncio.create_task(rx())
        for c in chunks: await ws.send(c.tobytes()); await asyncio.sleep(0.05)
        await ws.send(json.dumps({"type":"ctl","kind":"speak"})); await ws.send(np.zeros(3840,np.float32).tobytes())
        await asyncio.sleep(14)
        await ws.send(json.dumps({"type":"ctl","kind":"yield"}))
        for _ in range(8): await ws.send(np.zeros(3840,np.float32).tobytes()); await asyncio.sleep(0.1)
        await asyncio.sleep(3); r.cancel()
asyncio.run(main())
