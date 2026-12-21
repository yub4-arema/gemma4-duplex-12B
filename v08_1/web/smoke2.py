"""再生を最後まで聞き終えて次のターンへ（固まりの再現と回帰）＋ 2 ターン目で履歴が残っているか。"""
import asyncio, json, sys, time, wave
import numpy as np, websockets
w = wave.open("data/audio/reazon/reazon_000.wav"); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
chunks = [x[i:i+3840] for i in range(0, len(x) - 3839, 3840)]
async def main():
    async with websockets.connect("ws://127.0.0.1:8000/ws", max_size=None) as ws:
        t0 = time.time(); n = {"wav": 0}
        async def rx():
            async for m in ws:
                if isinstance(m, bytes):
                    await ws.send(json.dumps({"type": "started", "seq": n["wav"]})); n["wav"] += 1
                else:
                    j = json.loads(m)
                    if j["type"] != "log" or "エラー" in j["text"] or "最初" in j["text"]: print(round(time.time()-t0,1), j.get("type"), j.get("text") or j.get("state") or "", flush=True)
        r = asyncio.create_task(rx())
        for turn in range(3):
            for c in chunks: await ws.send(c.tobytes()); await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "ctl", "kind": "speak"})); await ws.send(np.zeros(3840, np.float32).tobytes())
            await asyncio.sleep(6)
            await ws.send(json.dumps({"type": "idle"}))            # ブラウザが「再生し終わった」と伝える
            for _ in range(5): await ws.send(np.zeros(3840, np.float32).tobytes()); await asyncio.sleep(0.1)
            await asyncio.sleep(1)
            print(f"--- turn {turn+1} 終了 ---", flush=True)
        r.cancel()
asyncio.run(main())
