"""Minimal localhost OpenAI-compatible Irodori-TTS server (`tofu-v5` speaker) for real-time Lv.1 tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import time
import wave

import numpy as np
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

CKPT = (
    r"C:\Users\tsuch\.cache\huggingface\hub\models--Aratako--Irodori-TTS-v5-Small-Quantized"
    r"\snapshots\7d55569c9b1c54fc2713a4cf93e8d7d21187b3f1\int8-weight-only\model.safetensors"
)
TOFU_SPEAKER = r"C:\Users\tsuch\dev\tofu\voice\tofu-v5.speaker.safetensors"

t0 = time.perf_counter()
RT = InferenceRuntime.from_key(RuntimeKey(checkpoint=CKPT, model_device="cuda", model_precision="bf16"))
print(f"Irodori mini-server ready in {time.perf_counter() - t0:.2f}s on 127.0.0.1:18089", flush=True)


def wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    if audio.ndim > 1:
        audio = audio.mean(axis=0)
    r = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    if r > 1e-6:
        audio = audio * (0.15 / r)
    pk = float(np.max(np.abs(audio))) if audio.size else 0.0
    if pk > 0.95:
        audio = audio * (0.95 / pk)
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        text = str(body.get("input", "")).strip()
        style = body.get("instructions") or "明るく自然な日常会話の口調"
        ts = time.perf_counter()
        res = RT.synthesize(
            SamplingRequest(text=text, ref_embed=TOFU_SPEAKER, style_caption=style, num_steps=12)
        )
        data = wav_bytes(res.audio.detach().float().cpu().numpy(), int(res.sample_rate))
        print(f"  [TTS] {len(text)}ch -> {len(data)//1024}KB in {(time.perf_counter()-ts)*1000:.0f}ms", flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 18089), Handler).serve_forever()
