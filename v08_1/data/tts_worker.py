"""speech.cpp の worker（JSON Lines, protocol 4）に合成を頼む小さなクライアント（PHASE2 #7）。

モデルは v5 Small RF（irodori-tts-v5:q8_0）に固定する（2026-12-12 オーナー決定。声は SI の voice/tofu-v5.voice.gguf だけ）。steps は 16。1 回ロードして何本も合成するためのもの。
worker が返す PCM は 48 kHz・16 bit mono（base64）。ここでは float32（-1〜1）にして返す。
"""
from __future__ import annotations

import base64, json, pathlib, subprocess
import numpy as np

SPEECH = "/mnt/c/Users/tsuch/AppData/Local/Programs/speech.cpp/current/speech.exe"
MODEL = "irodori-tts-v5:q8_0"
STEPS = 16
SR_OUT = 48000


class TTSWorker:
    def __init__(self, voices: dict[str, str] | None = None, device: str = "gpu"):
        args = [SPEECH, "worker", MODEL, "--device", device, "--no-warmup"]
        for name, path in (voices or {}).items():
            args += ["--add-voice", f"{name}={path}"]
        # 声のパスは v08_1 からの相対パス。どこから起動しても読めるよう、cwd を v08_1 にする
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
                                  cwd=pathlib.Path(__file__).resolve().parents[1])
        ready = json.loads(self.p.stdout.readline())
        assert ready.get("type") == "ready", ready
        self.model_info = ready.get("model", {})
        self.n = 0

    def synth(self, text: str, voice: str = "none", seed: int = 1, instructions: str | None = None) -> np.ndarray:
        self.n += 1
        rid = f"r{self.n}"
        req = {"id": rid, "type": "synthesize", "text": text, "voice": voice, "seed": int(seed), "steps": STEPS}
        if instructions:
            req["instructions"] = instructions
        self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        chunks = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("worker が止まった")
            msg = json.loads(line)
            if msg.get("id") != rid and msg.get("type") != "ready":
                continue
            if msg["type"] == "chunk":
                chunks.append(np.frombuffer(base64.b64decode(msg["pcm"]), dtype="<i2"))
            elif msg["type"] == "end":
                if msg.get("stop") != "complete":
                    raise RuntimeError(f"合成が途中で止まった: {msg}")
                break
            elif msg["type"] == "error":
                raise RuntimeError(f"合成エラー: {msg}")
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32) / 32768.0

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def write_wav48(path, x: np.ndarray):
    import soundfile as sf
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1, 1).astype(np.float32), SR_OUT, subtype="FLOAT")
