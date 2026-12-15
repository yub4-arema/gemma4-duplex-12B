"""実 DuplexSession(Option C, option_c_v4)で、スライドを見せながら音声で質問する確認。

 A 画像 → 質問 → 画像を差し替え → 次の質問(2 枚が KV にある)
 B 窓でターンが落ちた後も、表示中の画像について答える(max_audio_history_turns=2)
 C 発話の途中で画像を見せる(聞き取り側のラッチ・カウントが残り、質問に答える)
 D 返答の再生中に画像を見せる(聞き取りは続き、次の利用者ターンが画像を持つ)
正解は画像の中身(make_slides.ps1)から決めた文字列を返答が含むか。合成音声は Windows 標準の Haruka で、
聞き取りの人手評価ではない。使い方: python v091/work/vision/session_check.py [seed]
"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from tofu_duplex.llama_engine import Gemma4AudioEngine, EngineConfig
from tofu_duplex.probe import OptionCProbe
from tofu_duplex.protocol import ACT_SPEAK, ACT_YIELD, STEP_FRAMES, AUDIO_FRAME_SAMPLES
from tofu_duplex.session import DuplexSession, SessionConfig
from tofu_duplex.vision import rgb_from_png_bytes
from tofu_duplex.audio_dsp import read_wav_16k
from dataclasses import replace

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261216
SYSTEM = "あなたは丁寧な日本語で簡潔に答えるアシスタントです。"
STEP = STEP_FRAMES * AUDIO_FRAME_SAMPLES
BUNDLE = HERE.parents[2] / "v09" / "work" / "probe_bundles" / "option_c_v4"  # 読み取りのみ
MODELS = Path(r"C:\Users\tsuch\models")
Q = {  # 音声 -> (画像, 返答に含まれるべき文字列のどれか)
    "q_table": ("slide_table", ["210"]),
    "q_barchart": ("slide_barchart", ["5月", "五月", "610"]),
    "q_linechart": ("slide_linechart", ["14"]),
    "q_bullets": ("slide_bullets", ["来年4月", "来年の4月", "4月"]),
}
wav = lambda n: read_wav_16k(str(HERE / "audio" / f"{n}.wav")).astype(np.float32)
png = lambda n: rgb_from_png_bytes((HERE / "images" / f"{n}.png").read_bytes())
log = []


def say(*a):
    print(*a, flush=True)


def chunks(pcm):
    pad = (-len(pcm)) % STEP
    pcm = np.concatenate([pcm, np.zeros(pad, np.float32)]) if pad else pcm
    return [pcm[i:i + STEP] for i in range(0, len(pcm), STEP)]


def feed(sess, pcm, hook=None, silence_s=4.0, stop_at_speak=True):
    """Step `pcm` then silence; returns (ticks, tick where SPEAK was reached or None, all decisions)."""
    ticks, decs = [], []
    seq = chunks(pcm) + chunks(np.zeros(int(silence_s * 16000), np.float32))
    n_speech = len(chunks(pcm))
    for i, ch in enumerate(seq):
        if hook:
            hook(i)
        r = sess.step_audio(ch)
        decs.append(None if r is None else int(r.decision))
        ticks.append(r)
        if r is not None and r.decision == ACT_SPEAK and i >= 1 and stop_at_speak:
            return ticks, i, decs
        if r is not None and r.decision == ACT_YIELD:
            return ticks, i, decs
    return ticks, None, decs


def reply_turn(sess, ticks, speak_at):
    """After SPEAK: generate, commit like the server does, and return to listening."""
    toks = ticks[speak_at].audio_tokens_in_turn
    t0 = time.perf_counter()
    gen = sess.generate_reply()
    ms = (time.perf_counter() - t0) * 1000
    sess.enter_playing(user_turn_text=None, user_audio_n_tokens=toks, ai_text=gen.text)
    sess.transition_playing_to_listening(spoken_prefix=gen.text, triggered_by_yield=False)
    return gen.text, ms


def ask(sess, name, hook=None):
    ticks, at, decs = feed(sess, wav(name), hook=hook)
    forced = False
    if at is None:  # the probe never said SPEAK: force it on the last tick so the check still reads the answer
        at, forced = len(ticks) - 1, True
        r = sess.step_audio(np.zeros(STEP, np.float32), force_decision=ACT_SPEAK)
        ticks.append(r); at = len(ticks) - 1
    text, ms = reply_turn(sess, ticks, at)
    return text, dict(speak_tick=at, forced_speak=forced, reply_ms=round(ms))


def img_state(sess):
    n_hist = sum(1 for t in sess.history if t.user_image is not None)
    n_kv = sum(1 for x in sess._kv_tokens if isinstance(x, tuple) and x[0] == "image")  # 検査用に読むだけ
    return dict(history_images=n_hist, kv_image_positions=n_kv, shown=sess.image_digest and sess.image_digest[:8])


def record(case, expect, text, extra):
    ok = any(k in text for k in expect) if expect else None
    row = dict(case=case, expect=expect, ok=ok, reply=text, **extra)
    log.append(row)
    say(("--  " if ok is None else "OK  " if ok else "NG  ") + case, "|", text.replace("\n", " ")[:90], "|", extra)


def new_session(eng, probe, **over):
    cfg = replace(SessionConfig(**probe.session_config_overrides()),
                  max_audio_history_turns=over.pop("cap", 3), quarantine_repeat_replies=False, **over)
    s = DuplexSession(eng, system_text=SYSTEM, cfg=cfg, seed=SEED, probe=probe)
    s.start()
    return s


def main():
    probe = OptionCProbe(str(BUNDLE))
    eng = Gemma4AudioEngine(EngineConfig(
        model_path=str(MODELS / "gemma-4-12b-it-qat-q4_0.gguf"), mmproj_path=str(MODELS / "mmproj-gemma-4-12B-it-BF16.gguf"),
        n_ctx=8192, kv_q8_0=True, swa_full=True, require_patched_tokens=False, verify_control_tokens=False))
    try:
        say("supports_vision", eng.supports_vision)
        # ---- A: show, ask, replace, ask
        s = new_session(eng, probe)
        assert s.supports_images
        t0 = time.perf_counter(); enc = eng.encode_image(png("slide_table")); enc_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); n = s.show_image(enc); show_ms = (time.perf_counter() - t0) * 1000
        text, ex = ask(s, "q_table")
        record("A1 table", Q["q_table"][1], text, dict(encode_ms=round(enc_ms), show_ms=round(show_ms), kv=n, **ex, **img_state(s)))
        s.show_image(eng.encode_image(png("slide_barchart")))
        text, ex = ask(s, "q_barchart")
        record("A2 replaced by barchart", Q["q_barchart"][1], text, dict(**ex, **img_state(s)))
        s.show_image(eng.encode_image(png("slide_linechart")))  # a third image: the oldest leaves the KV (max_images=2)
        text, ex = ask(s, "q_linechart")
        record("A3 third image, cap 2", Q["q_linechart"][1], text, dict(**ex, **img_state(s)))
        s.clear_image()
        record("A4 cleared", None, "", img_state(s))

        # ---- B: the turn holding the image falls out of the window
        s = new_session(eng, probe, cap=2)
        s.show_image(eng.encode_image(png("slide_barchart")))
        order = ["q_barchart", "q_table", "q_linechart", "q_bullets", "q_barchart"]
        for i, q in enumerate(order):
            text, ex = ask(s, q)
            holder = [j for j, t in enumerate(s.history) if t.user_image is not None]
            record(f"B{i + 1} {q} (barchart on display)", Q[q][1] if q == "q_barchart" else None, text,
                   dict(**ex, audio_turns=len(s.history), holder_index=holder, **img_state(s)))

        # ---- C: image shown in the middle of an utterance
        s = new_session(eng, probe)
        enc = eng.encode_image(png("slide_table"))
        seen = {}

        def hook(i):
            if i == 5:
                seen["before"] = dict(speech=s.speech_seen_in_span, idle=s.post_speech_idle_ticks, frames=len(s.listening_pcm()))
                t0 = time.perf_counter(); s.show_image(enc); seen["rebuild_ms"] = round((time.perf_counter() - t0) * 1000)
                seen["after"] = dict(speech=s.speech_seen_in_span, idle=s.post_speech_idle_ticks, frames=len(s.listening_pcm()))
        text, ex = ask(s, "q_table", hook=hook)
        record("C mid-utterance show", Q["q_table"][1], text, dict(**seen, **ex, **img_state(s)))

        # ---- D: image shown while the previous reply plays and the user barges in
        s = new_session(eng, probe)
        s.show_image(eng.encode_image(png("slide_table")))
        ticks, at, _ = feed(s, wav("q_table"))
        gen = s.generate_reply()
        s.enter_playing(user_turn_text=None, user_audio_n_tokens=ticks[at].audio_tokens_in_turn, ai_text=gen.text)
        record("D1 table (reply now playing)", Q["q_table"][1], gen.text, dict(playing=s.playing, **img_state(s)))
        enc2 = eng.encode_image(png("slide_barchart"))
        shown_at, post = {}, []

        def hook2(i):
            if i == 1:  # while the reply still plays, before the barge-in is confirmed
                s.show_image(enc2); shown_at["tick"] = i; shown_at["playing"] = s.playing
        ticks, at, decs = feed(s, wav("q_barchart"), hook=hook2, silence_s=0.0)
        yielded = at is not None and ticks[at].decision == ACT_YIELD
        if yielded:
            s.transition_playing_to_listening(spoken_prefix=gen.text[:6], triggered_by_yield=True)
        ticks2, at2, decs2 = feed(s, np.zeros(0, np.float32), silence_s=4.0)
        if at2 is None:
            r = s.step_audio(np.zeros(STEP, np.float32), force_decision=ACT_SPEAK); ticks2.append(r); at2 = len(ticks2) - 1
        text, ms = reply_turn(s, ticks2, at2)
        record("D2 show during playback, barge-in", Q["q_barchart"][1], text,
               dict(yielded=yielded, shown_at=shown_at, ticks_after_show=sum(d is not None for d in decs[2:]), image_in_live_turn=s.image_digest and s.image_digest[:8],
                    decisions=decs, reply_ms=round(ms), **img_state(s)))
    finally:
        eng.close()
        out = HERE / ("session_check.json" if SEED == 20261216 else f"session_check_seed{SEED}.json")
        out.write_text(json.dumps(dict(seed=SEED, rows=log), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        ok = [r["ok"] for r in log if r["ok"] is not None]
        say(f"passed {sum(ok)}/{len(ok)}")


main()
