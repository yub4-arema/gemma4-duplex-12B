"""入れ替えのずれ(0.23)が、テキストの分け方（バッチ形状）だけでも出るかを見る。"""
import numpy as np, sys
from pathlib import Path
from session import *
import session, wave
M = Path(r"C:\Users\tsuch\models")
eng = Lv1StreamingEngine(Lv1Config(model_path=str(M/"gemma-4-12b-it-qat-q4_0.gguf"), mmproj_path=str(M/"mmproj-gemma-4-12B-it-BF16.gguf"), n_ctx=4096))
w = wave.open(str(Path(__file__).resolve().parents[2]/"data/audio/reazon/reazon_000.wav")); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)/32768
st = STEP_FRAMES*FRAME; ch = [x[i*st:(i+1)*st] for i in range(len(x)//st)][12:20]
SYS="あなたはユーザーと音声で会話するAIです。"
T=[Turn("最近パン作りにはまってて。","いいですね、どんなパンを焼くんですか？"),Turn("食パンなんだけど、何回やっても膨らまなくてさ。","生地の発酵が足りないのかもしれません。")]
def logits(split):
    s = DuplexSession(eng, SYS, list(T)); eng.reset()
    full = s.history_text(SYS, T)
    if split:  # 履歴を 2 回に分けて入れる（確定の入れ替えと同じ分け方）
        cut = s.history_text(SYS, T[:1]); eng.decode_text(cut); eng.decode_text(full[len(cut):])
    else: eng.decode_text(full)
    s._open_turn()
    for c in ch: s.step(c, always_rollback=True)
    n = eng.audio_span_tokens; eng.end_audio_span(session.TAIL, compute_last_logits=True)
    return eng.get_last_logits()
a, b, c = logits(False), logits(True), logits(False)
ids=[SPEAK,LISTEN,YIELD,IDLE]
d=lambda p,q: max(abs(float(p[i]-q[i])) for i in ids)
print("同じ分け方どうし:", d(a,c), " 分け方だけ違う:", d(a,b))
