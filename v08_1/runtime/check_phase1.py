"""Phase 1 確認: (a) FSM、(b) ターン確定の入れ替えが作り直しと一致するか、(c) VRAM と判定 1 回の時間。
実行: .venv\\Scripts\\python.exe v08_1\\runtime\\check_phase1.py [--model PATH] [--ctx 4096]
"""
import argparse, subprocess, time, wave
from pathlib import Path
import numpy as np
from session import (DuplexSession, Turn, Lv1Config, Lv1StreamingEngine, pick_decision,
                     SPEAK, LISTEN, YIELD, IDLE, FRAME, STEP_FRAMES)

M = Path(r"C:\Users\tsuch\models")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(M / "gemma-4-12b-it-qat-q4_0.gguf"))
ap.add_argument("--mmproj", default=str(M / "mmproj-gemma-4-12B-it-BF16.gguf"))
ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--wav", default=str(Path(__file__).resolve().parents[2] / "data/audio/reazon/reazon_000.wav"))
a = ap.parse_args()


def vram_mib():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(o.split()[0])


def load_wav(p):
    with wave.open(p) as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, "16kHz/16bit のみ"
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x.reshape(-1, w.getnchannels())[:, 0]


# (a) FSM
lg = np.zeros(300000, np.float32); lg[SPEAK] = 9; lg[YIELD] = 8
assert pick_decision(lg, (SPEAK, LISTEN, IDLE)) == SPEAK
assert pick_decision(lg, (LISTEN, YIELD, IDLE)) == YIELD          # 再生中は SPEAK を選べない
assert pick_decision(lg, (SPEAK, LISTEN, IDLE), {SPEAK: -20}) in (LISTEN, IDLE)
print("FSM ok")

pcm = load_wav(a.wav)
step = STEP_FRAMES * FRAME
n_steps = min(len(pcm) // step, 40)
chunks = [pcm[i * step:(i + 1) * step] for i in range(n_steps)]
base = vram_mib()
eng = Lv1StreamingEngine(Lv1Config(model_path=a.model, mmproj_path=a.mmproj, n_ctx=a.ctx))
print(f"loaded. VRAM +{vram_mib()-base} MiB (total {vram_mib()} MiB)")

SYS = "あなたはユーザーと音声で会話するAIです。"
HIST = [Turn("最近パン作りにはまってて。", "いいですね、どんなパンを焼くんですか？")]

# (b) 入れ替え: A=流して確定→次ターン / B=最初から履歴テキストで作る。同じ音声に対する判定ロジットを比べる
A = DuplexSession(eng, SYS, list(HIST)); A.start()
for c in chunks[:12]: A.step(c, always_rollback=True)
A.commit_turn("食パンなんだけど、何回やっても膨らまなくてさ。", "生地の発酵が足りないのかもしれません。")
t_ids = []
for c in chunks[12:20]:
    eng_pos = eng.cur_pos
    d = A.step(c, always_rollback=True)[0]; t_ids.append(d)
la = None
A_pos = eng.cur_pos
# 最後の判定ロジットを直接取り直す: 末尾を付けた状態で logits を取る
def final_logits(s):
    n = s.engine.audio_span_tokens
    s.engine.end_audio_span(__import__("session").TAIL, compute_last_logits=True)
    l = s.engine.get_last_logits()
    s.engine.rollback(s._audio_pos); s.engine.in_audio_span, s.engine.audio_span_tokens = True, n
    return l
la = final_logits(A)

B = DuplexSession(eng, SYS, list(HIST) + [Turn("食パンなんだけど、何回やっても膨らまなくてさ。", "生地の発酵が足りないのかもしれません。")])
B.start()
for c in chunks[12:20]: B.step(c, always_rollback=True)
lb = final_logits(B)
ids = [SPEAK, LISTEN, YIELD, IDLE]
print("A(確定→継続) 判定ロジット", {i: round(float(la[i]), 3) for i in ids})
print("B(最初から)   判定ロジット", {i: round(float(lb[i]), 3) for i in ids})
print("max|Δ| (判定4種):", max(abs(float(la[i] - lb[i])) for i in ids), " argmax 一致:", int(np.argmax(la)) == int(np.argmax(lb)))

# (c) 判定 1 回の時間（音声取り込み＋末尾＋判定）
S = DuplexSession(eng, SYS, list(HIST)); S.start()
ts = []
for c in chunks:
    t0 = time.perf_counter(); S.step(c, always_rollback=True); ts.append((time.perf_counter() - t0) * 1000)
ts = np.array(ts[2:])
print(f"判定1回: 中央値 {np.median(ts):.1f} ms / p95 {np.percentile(ts,95):.1f} ms / max {ts.max():.1f} ms  (周期 {STEP_FRAMES*40} ms)")
t0 = time.perf_counter(); S.commit_turn("テスト", "了解です。"); print(f"ターン確定の入れ替え: {(time.perf_counter()-t0)*1000:.1f} ms")
print(f"VRAM 最終 {vram_mib()} MiB / 16303 MiB (TTS 抜き)  KV pos {eng.cur_pos}")
