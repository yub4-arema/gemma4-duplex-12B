"""v0.8.1 Phase 1: 素のモデルで 3 本の流れを確かめる、ごく簡単な Web アプリ。

  ブラウザ(マイク 16kHz) --WebSocket--> [取り込み] -> queue -> [LLM 流れ: 判定ループ・返事生成] -> [TTS 流れ] --> ブラウザ(再生)
  TTS・音声認識は speech.cpp の `speech serve`（HTTP）を使う。KV に触るのは LLM 流れだけ。

素のモデルは判定を出せないので、判定はボタンで強制する（PLAN §6 Phase 1）。
起動: .venv\\Scripts\\python.exe v08_1\\web\\server.py   →  http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse, asyncio, io, json, os, queue, subprocess, sys, threading, time, wave
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "runtime"))
from session import (DuplexSession, Lv1Config, Lv1StreamingEngine, Turn,  # noqa: E402
                     SPEAK, LISTEN, YIELD, FRAME, STEP_FRAMES)

SPEECH = Path(os.environ["LOCALAPPDATA"]) / "Programs/speech.cpp/current/speech.exe"
MODELS = Path(r"C:\Users\tsuch\models")
SYSTEM = ("あなたはユーザーと音声で会話するAIです。返事は話し言葉で、1〜2文、60字前後にしてください。"
          "記号や箇条書きは使わないでください。")
FORBIDDEN = list(range(6, 18)) + [48, 49, 100, 101, 105]
TURN_END = 106
SR = 16000
STEP = STEP_FRAMES * FRAME
CTX_SOFT_LIMIT = 3000

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(MODELS / "gemma-4-12b-it-qat-q4_0.gguf"))
ap.add_argument("--mmproj", default=str(MODELS / "mmproj-gemma-4-12B-it-BF16.gguf"))
ap.add_argument("--tts", default="irodori-tts-v5-mf:q8_0")
ap.add_argument("--asr", default="qwen3-asr-1.7b:q6_k")
ap.add_argument("--voice", default=r"C:\Users\tsuch\dev\tofu\voice\tofu-v5-mf-20261212.voice.gguf", help="声ファイル(.gguf)か参照 WAV。空なら既定の声")
ap.add_argument("--port", type=int, default=8000)
ARGS = ap.parse_args()
TTS_URL, ASR_URL = "http://127.0.0.1:18081", "http://127.0.0.1:18082"


def wav_bytes(x: np.ndarray) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return b.getvalue()


class Brain(threading.Thread):
    """LLM の流れ。KV に触るのはこのスレッドだけ。"""

    def __init__(self, emit, tts_put, tts_clear):
        super().__init__(daemon=True)
        self.emit, self.tts_put, self.tts_clear = emit, tts_put, tts_clear
        self.q: queue.Queue = queue.Queue()
        self.ctl: queue.Queue = queue.Queue()
        self.auto = False
        self.eng = Lv1StreamingEngine(Lv1Config(model_path=ARGS.model, mmproj_path=ARGS.mmproj, n_ctx=4096))
        self.sess = DuplexSession(self.eng, SYSTEM, [])
        self.http = httpx.Client(timeout=60)
        self.started: set[int] = set()       # ブラウザが再生を始めたチャンク
        self.chunk_text: dict[int, str] = {}
        self.gen_done = True
        self.play_idle = threading.Event()   # ブラウザの再生キューが空になった
        self.state = "LISTENING"
        self.audio_buf: list[np.ndarray] = []
        self.ring: list[np.ndarray] = []
        self.ai_start = 0
        self.last_md = None
        self.gen_end = 0.0
        self.sess.start()

    # ---- 外から呼ばれる ----
    def push_audio(self, x: np.ndarray): self.q.put(("audio", x))
    def control(self, kind: str): self.ctl.put(kind)

    # ---- ASR（CPU、別 HTTP） ----
    def asr(self, chunks: list[np.ndarray]) -> str:
        """履歴用のテキストだけを作る（LLM の入力・判定には関係しない）。長い音声の取りこぼしを避けるため、
        0.7 秒以上の無音で区切って 1 つずつ認識する。"""
        if not chunks: chunks = [np.zeros(STEP, np.float32)]
        segs, cur, quiet = [], [], 0
        for c in chunks:
            cur.append(c); quiet = quiet + 1 if float(np.sqrt(np.mean(c * c))) < 0.008 else 0
            if quiet >= 3 and len(cur) > quiet: segs.append(np.concatenate(cur)); cur, quiet = [], 0
        if cur: segs.append(np.concatenate(cur))
        return "".join(t for t in (self._asr1(p) for p in segs) if t)

    def _asr1(self, pcm: np.ndarray) -> str:
        r = self.http.post(f"{ASR_URL}/v1/audio/transcriptions",
                           files={"file": ("a.wav", wav_bytes(pcm), "audio/wav")},
                           data={"model": self.asr_model, "language": "ja", "response_format": "json"})
        r.raise_for_status()
        return r.json().get("text", "").strip()

    # ---- 返事の生成（SPEAK の直後、末尾が KV に付いた状態から） ----
    def generate(self) -> str:
        e, out, buf, seq, first = self.eng, [], "", 0, True
        t0 = time.perf_counter(); self.started.clear(); self.chunk_text.clear(); self.gen_done = False
        self.play_idle.clear()

        def flush(text):
            nonlocal seq
            if text.strip():
                self.chunk_text[seq] = text; self.tts_put(seq, text); seq += 1

        for _ in range(160):
            lg = e.get_last_logits(); lg[FORBIDDEN] = -1e9
            t = e.sample_next_token(lg, temperature=0.7, top_p=0.9)
            if t == TURN_END:
                break
            piece = e.token_to_piece(t).replace("<audio|>", "").replace("<|audio>", ""); out.append(piece); buf += piece
            e.decode_tokens([t], compute_last_logits=True)
            if first and (len(buf) >= 18 or (len(buf) >= 5 and buf[-1] in "、。！？")):
                self.emit({"type": "log", "text": f"最初の文字まで {int((time.perf_counter()-t0)*1000)} ms"})
                flush(buf); buf, first = "", False
            elif not first and ((buf[-1:] in "。！？" and len(buf) >= 4) or len(buf) >= 30):
                flush(buf); buf = ""
        flush(buf)
        self.gen_done = True; self.gen_end = time.time()
        return "".join(out).strip()

    def played_text(self) -> str:
        return "".join(self.chunk_text[i] for i in sorted(self.started) if i in self.chunk_text)

    # ---- 状態の遷移 ----
    def to_listening(self):
        self.state, self.sess.playing = "LISTENING", False
        if self.eng.cur_pos > CTX_SOFT_LIMIT:
            self.sess.history = self.sess.history[-3:]; self.sess.start()
        else:
            self.sess._open_turn()
        self.audio_buf = []
        self.emit({"type": "state", "state": self.state})

    def do_speak(self):
        chunks = list(self.audio_buf)
        if chunks:
            a = np.concatenate(chunks)
            self.emit({"type": "log", "text": f"入力音声: {len(a)/SR:.1f} 秒 / 音量 rms {float(np.sqrt(np.mean(a*a))):.4f}・最大 {float(np.abs(a).max()):.3f}"})
        fut: dict = {}
        th = threading.Thread(target=lambda: fut.setdefault("t", self.asr(chunks)), daemon=True); th.start()
        ai = self.generate()
        th.join(); user = fut.get("t", "")
        self.emit({"type": "user", "text": user}); self.emit({"type": "ai", "text": ai})
        s, e = self.sess, self.eng
        e.rewind_and_recommit_turn(s._turn_start, f"<|turn>user\n{user}<turn|>\n<|turn>model\n")
        self.ai_start = e.cur_pos
        e.decode_text(f"{ai}<turn|>\n")
        s.history.append(Turn(user, ai))
        s.playing = True; s._open_turn(); self.state = "PLAYING"; self.ring = []
        self.emit({"type": "state", "state": self.state})

    def do_yield(self):
        played = self.played_text()
        self.tts_clear(); self.emit({"type": "stop"})
        e, s = self.eng, self.sess
        e.rollback(self.ai_start)
        e.decode_text(f"{played}<turn|>\n")
        s.history[-1] = Turn(s.history[-1].user, played)
        self.emit({"type": "log", "text": f"割り込み: 再生済み『{played}』で切る"})
        keep = self.ring[-8:]                     # 直近 約 2 秒を、新しいターンに入れ直す
        self.to_listening()
        for x in keep:
            self.audio_buf.append(x); s.step(x, always_rollback=True)

    def recover(self, ex):
        """どこで例外が出ても流れを止めない: 履歴は残して、KV を作り直して聞く状態に戻す。"""
        self.emit({"type": "log", "text": f"エラー: {ex!r}（立て直します）"})
        self.state, self.sess.playing = "LISTENING", False
        self.tts_clear(); self.emit({"type": "stop"})
        try:
            self.sess.start()
        except Exception as ex2:
            self.emit({"type": "log", "text": f"立て直し失敗: {ex2!r}"})
        self.audio_buf = []
        self.emit({"type": "state", "state": self.state})

    def run(self):
        while True:
            try:
                kind, x = self.q.get(timeout=0.05)
            except queue.Empty:
                x = None
            force = None
            while not self.ctl.empty():
                c = self.ctl.get()
                if c == "speak" and self.state == "LISTENING": force = SPEAK
                elif c == "yield" and self.state == "PLAYING": force = YIELD
                elif c == "reset":
                    try:
                        self.sess.history, self.sess.playing = [], False
                        self.tts_clear(); self.state = "LISTENING"; self.audio_buf = []; self.ring = []
                        self.sess.start(); self.emit({"type": "state", "state": self.state})
                    except Exception as ex: self.recover(ex)
                elif c == "auto_on": self.auto = True
                elif c == "auto_off": self.auto = False
            if self.state == "PLAYING" and self.gen_done and not self.started and time.time() - self.gen_end > 10:
                self.play_idle.set()          # 再生が始まらなかった（TTS 失敗など）: 固まらないよう抜ける
            if self.state == "PLAYING" and self.gen_done and self.play_idle.is_set():
                try:
                    self.sess.engine.rollback(self.sess._turn_start)   # 再生が終わった: 再生中ターンを捨てる
                    self.to_listening()
                except Exception as ex:
                    self.recover(ex)
                continue
            if x is None:
                continue
            try:
                self.ring = (self.ring + [x])[-40:]
                if self.state == "LISTENING": self.audio_buf.append(x)
                d, md = self.sess.step(x, force=force, auto=self.auto)
                if d == SPEAK and self.state == "LISTENING": self.do_speak()
                elif d == YIELD and self.state == "PLAYING": self.do_yield()
                elif force is not None or (self.auto and md != LISTEN and md != self.last_md):
                    self.emit({"type": "log", "text": f"モデルの判定: {md}（採用: {d}）"})
                self.last_md = md
            except Exception as ex:
                self.recover(ex)


app = FastAPI()
procs: list[subprocess.Popen] = []


@app.get("/")
def index(): return FileResponse(HERE / "index.html")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    loop = asyncio.get_running_loop()
    out: asyncio.Queue = asyncio.Queue()
    tts_q: asyncio.Queue = asyncio.Queue()
    gen = {"n": 0}                                # 割り込みで古い合成を捨てるための世代

    def emit(o): loop.call_soon_threadsafe(out.put_nowait, ("j", o))
    def tts_put(seq, text): loop.call_soon_threadsafe(tts_q.put_nowait, (gen["n"], seq, text))
    def tts_clear(): gen["n"] += 1

    async def tts_loop():
        async with httpx.AsyncClient(timeout=60) as c:
            while True:
                g, seq, text = await tts_q.get()
                if g != gen["n"]: continue
                body = {"model": tts_model, "input": text, "response_format": "wav"}
                body["voice"] = "v" if ARGS.voice else "none"
                t0 = time.perf_counter()
                r = await c.post(f"{TTS_URL}/v1/audio/speech", json=body)
                if g != gen["n"]: continue
                if r.status_code != 200:
                    await out.put(("j", {"type": "log", "text": f"TTS エラー {r.status_code}: {r.text[:120]}"})); continue
                await out.put(("j", {"type": "chunk", "seq": seq, "text": text, "ms": int((time.perf_counter() - t0) * 1000)}))
                await out.put(("b", r.content))

    async def sender():
        while True:
            k, v = await out.get()
            await (sock.send_json(v) if k == "j" else sock.send_bytes(v))

    brain.emit, brain.tts_put, brain.tts_clear = emit, tts_put, tts_clear
    tasks = [asyncio.create_task(tts_loop()), asyncio.create_task(sender())]
    emit({"type": "state", "state": brain.state})
    brain.control("reset")                        # 接続し直したら履歴を空にする（失敗した返事を真似させない）
    try:
        while True:
            m = await sock.receive()
            if m.get("type") == "websocket.disconnect": break
            if m.get("bytes"):
                brain.push_audio(np.frombuffer(m["bytes"], np.float32).copy())
            elif m.get("text"):
                j = json.loads(m["text"])
                if j["type"] == "started": brain.started.add(j["seq"]); brain.play_idle.clear()
                elif j["type"] == "idle": brain.play_idle.set()
                elif j["type"] == "ctl": brain.control(j["kind"])
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks: t.cancel()


def start_speech():
    def launch(args, port):
        procs.append(subprocess.Popen([str(SPEECH), "serve", *args, "--port", str(port)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    tts_args = [ARGS.tts, "--device", "gpu"] + (["--add-voice", f"v={ARGS.voice}", "--voice", "v"] if ARGS.voice else [])
    launch(tts_args, 18081)
    launch([ARGS.asr, "--device", "cpu"], 18082)      # 履歴用の音声認識は CPU
    for url in (TTS_URL, ASR_URL):
        for _ in range(240):
            try:
                if httpx.get(f"{url}/health", timeout=2).status_code == 200: break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"speech serve が起動しない: {url}")
    mid = lambda u: httpx.get(f"{u}/v1/models").json()["data"][0]["id"]
    return mid(TTS_URL), mid(ASR_URL)


if __name__ == "__main__":
    try:
        tts_model, asr_model = start_speech()
        print("TTS:", tts_model, " ASR:", asr_model)
        brain = Brain(lambda o: None, lambda *a: None, lambda: None)
        brain.asr_model = asr_model
        brain.start()
        print(f"http://127.0.0.1:{ARGS.port}")
        uvicorn.run(app, host="127.0.0.1", port=ARGS.port, log_level="warning")
    finally:
        for p in procs: p.kill()
