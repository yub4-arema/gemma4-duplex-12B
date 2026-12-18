"""Run today's v091/src over the rail evaluation clips and write the raw records the rail checks read.

    python v091/scripts/rail_run.py <kind> [--limit N] [--name NAME] [--resume]

kind: eval_v2 | talks_test | yield_real | interrupts | initiative | continuation   (blind_listen is not here)
Output: v091/work/rail_runs/<name>/run.json and clips.jsonl (the format is rail/docs/run_format.md).

What the runner decides and what it does not: every decision (SPEAK / YIELD / ...) is the session's. The runner only
feeds audio in 240 ms ticks, carries the conversation state the way server.py's /v1/duplex does (guard, reply,
playback, stop) and writes down what came out. The runner stands in for the client in two places, both written to
run.json: the length of a reply's playback (`--chars-per-s`, no TTS is run) and a reply that is generated at once
(its latency is not added to the clip time).

An output's `kind` is `reply` for a probe SPEAK. Backchannel, initiative and continuation are not produced by today's
src; when the model gets them, `output_kind` below is the one place that reads them off the session's result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # v091/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from tofu_duplex import audio_dsp as dsp  # noqa: E402
from tofu_duplex.probe import GAP  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_BACKCHANNEL,
    ACT_CONTINUE,
    ACT_IDLE,
    ACT_INITIATE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_WAIT,
    ACT_YIELD,
    AUDIO_FRAME_SAMPLES,
    EVT_LISTENING,
    EVT_PLAYING,
    STEP_FRAMES,
    HistoryTurn,
)
from tofu_duplex.session import DuplexSession, SessionConfig  # noqa: E402

try:  # the guard is the server's safety layer; a src without it runs on the probe alone
    from tofu_duplex.server import DEFAULT_TALK_PROMPT, GuardConfig, ListeningGuard
except ImportError:
    from tofu_duplex.server import DEFAULT_TALK_PROMPT

    GuardConfig = ListeningGuard = None

DATA = ROOT / "rail" / "data"
RUNS = ROOT / "work" / "rail_runs"
AUDIO = ROOT / "work" / "rail_audio"
STEP = STEP_FRAMES * AUDIO_FRAME_SAMPLES  # 3840 samples = 240 ms
TICK_MS = 240.0
MIC_LOG = REPO / "v09" / "work" / "talk_logs" / "20261216_000545" / "mic_conn1.wav"  # read only
DEFAULT_BUNDLE = "../v09/work/probe_bundles/option_c_v4"  # read only; replaced by adopted.json when it exists
HOME = Path.home()
SERVING = {"max_audio_history_turns": 3, "quarantine_repeat_replies": True}  # server.main serves with these
KINDS = ("eval_v2", "talks_test", "yield_real", "interrupts", "initiative", "continuation")


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bundle_sha256(folder: Path) -> str:  # the definition in rail/docs/run_format.md
    h = hashlib.sha256()
    for p in sorted((q for q in folder.rglob("*") if q.is_file()), key=lambda q: q.relative_to(folder).as_posix()):
        h.update(p.relative_to(folder).as_posix().encode() + b"\n")
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def rows(name: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_pcm(path: Path, seed: int) -> np.ndarray:
    if path.suffix == ".npy":
        raw = np.load(path)
        wav = raw.astype(np.float32) / 32768.0 if raw.dtype == np.int16 else raw.astype(np.float32)
    else:
        wav = dsp.read_wav_16k(path)
    return dsp.ensure_comfort_floor(wav, np.random.default_rng(seed))


def chunks(pcm: np.ndarray) -> list[np.ndarray]:
    n = max(1, (pcm.size + STEP - 1) // STEP)
    padded = np.zeros(n * STEP, dtype=np.float32)
    padded[: pcm.size] = pcm
    return [padded[i * STEP : (i + 1) * STEP] for i in range(n)]


class Rig:
    """One engine, and the server-like stepping of a session."""

    def __init__(self, args: argparse.Namespace) -> None:
        from tofu_duplex.llama_engine import EngineConfig, Gemma4AudioEngine
        from tofu_duplex.probe import OptionCProbe

        self.args = args
        self.probe = OptionCProbe(ROOT / args.bundle)
        self.engine = Gemma4AudioEngine(
            EngineConfig(model_path=str(args.model), mmproj_path=str(args.mmproj), n_ctx=8192, kv_q8_0=True, swa_full=True,
                         verify_control_tokens=False)
        )
        self.n = 0

    def session(self, system_text: str, history: list[HistoryTurn], serving: bool) -> DuplexSession:
        self.n += 1
        cfg = SessionConfig(**self.probe.session_config_overrides())
        if serving:
            cfg = SessionConfig(**{**cfg.__dict__, **SERVING})
        return DuplexSession(self.engine, system_text=system_text, history=history, cfg=cfg, seed=7000 + self.n, probe=self.probe)


class Driver:
    """A session with the server's guard around it. `guard=False` is the bare session (eval_v2 as v0.9.0 measured it)."""

    def __init__(self, sess: DuplexSession, guard: bool, cap_s: float = 45.0) -> None:
        self.s = sess
        self.cap_s = cap_s
        self.guard = ListeningGuard(GuardConfig(playing_silence_guard=True, in_gen_silence_skip=True, hold_speak_on_voice=True)) if guard and ListeningGuard else None
        self.hold_speak = True

    def step(self, chunk: np.ndarray):
        s, g = self.s, self.guard
        if g is None:
            force = None
            if self.cap_s and not s.playing and s.listening_pcm().size / 16000.0 >= self.cap_s:
                # The one forced decision src keeps: the listening cap (a resource limit), as in server.py.
                force = ACT_SPEAK if s.speech_seen_in_span else ACT_IDLE
            return s.step_audio(chunk, force_decision=force, auto=True)
        force, _ = g.decide(chunk, playing=bool(s.playing), speech_seen=s.speech_seen_in_span, listening_seconds=s.listening_pcm().size / 16000.0)
        res = s.step_audio(chunk, force_decision=force, auto=True, veto_listen_if_unheard=g.silent_before_speech,
                           veto_speak=self.hold_speak and not g.last_silent)
        if res is not None and res.dropped_idle:
            g.dropped_span(kept_ticks=s.cfg.idle_lookback_frames // STEP_FRAMES)
        return res

    def reply(self, audio_tokens: int, utt_samples: int) -> str:
        s = self.s
        gen = s.generate_reply()
        s.enter_playing(user_turn_text=None, user_audio_n_tokens=audio_tokens or utt_samples // AUDIO_FRAME_SAMPLES, ai_text=gen.text)
        if self.guard:
            self.guard.pause()
        return gen.text

    def voice(self, kind: str) -> str:
        """Write the line the head asked for. A backchannel keeps listening; an initiative or a continuation starts playing."""
        s = self.s
        gen = s.generate_voice(kind)
        if kind != "backchannel":
            s.enter_playing(user_turn_text=None, user_audio_n_tokens=None, ai_text=gen.text)
            if self.guard:
                self.guard.pause()
        return gen.text

    def stop_playback(self, spoken: str, by_yield: bool) -> None:
        s = self.s
        carried = s.transition_playing_to_listening(spoken_prefix=spoken, triggered_by_yield=by_yield)
        if not self.guard:
            return
        if s.speech_seen_in_span:
            self.guard.pause()
        elif carried:
            self.guard.pause(keep_heard=False)
        else:
            self.guard.reset()


_VOICE_OF = {ACT_SPEAK: "reply", ACT_BACKCHANNEL: "backchannel", ACT_INITIATE: "initiative", ACT_CONTINUE: "continuation"}


def output_kind(res) -> str:
    """The session's name for a voice it started, checked against the decision that started it.

    A SPEAK with no kind is a reply (the sessions before the integrated probe). A new output with no kind, or a kind that
    does not belong to the decision, is an error: it is never written down as a reply."""
    want = _VOICE_OF.get(res.decision)
    if want is None:
        raise ValueError(f"decision {res.decision} starts no voice")
    kind = getattr(res, "voice_kind", None)
    if kind is None:
        if res.decision == ACT_SPEAK:
            return "reply"
        raise ValueError(f"decision {res.decision} came with no voice kind")
    if kind != want:
        raise ValueError(f"voice kind {kind!r} does not belong to decision {res.decision} ({want!r})")
    return kind


def tick_code(decision: int) -> int:
    """What run_format.md records for a tick: 9 / 12 / 14 / 15 only. A backchannel is still listening (14); the gap outputs are 9."""
    if decision == ACT_BACKCHANNEL:
        return ACT_LISTEN
    if decision in (ACT_WAIT, ACT_INITIATE, ACT_CONTINUE):
        return ACT_IDLE
    return int(decision)


def play_ms(text: str, chars_per_s: float) -> float:
    return max(TICK_MS, 1000.0 * len(text) / chars_per_s)


def commit_text_turn(sess: DuplexSession, user_text: str, ai_text: str, playing: bool) -> None:
    """Bring a text turn into the KV the way the runtime lays it out (a closed span, then the playback of the reply)."""
    silence = dsp.ensure_comfort_floor(np.zeros(STEP, dtype=np.float32), np.random.default_rng(1))
    sess.step_audio(silence, force_decision=ACT_SPEAK)
    sess.enter_playing(user_turn_text=user_text, user_audio_n_tokens=None, ai_text=ai_text)
    if not playing:
        sess.transition_playing_to_listening(spoken_prefix=ai_text, triggered_by_yield=False)


def text_scene(rig: Rig, system_text: str, turns: list[tuple[str, str]], playing_last: bool, serving: bool = True) -> DuplexSession:
    """A session whose history is `turns` (user text, model text). Only the last may stay in playback."""
    sess = rig.session(system_text, [], serving)
    sess.start()
    for i, (u, a) in enumerate(turns):
        commit_text_turn(sess, u, a, playing=playing_last and i == len(turns) - 1)
    return sess


def pair_turns(history: list[dict]) -> list[tuple[str, str]]:
    """Role/text rows -> (user, model) pairs; a model line with no user line before it gets an empty user text."""
    out: list[tuple[str, str]] = []
    user = None
    for h in history:
        if h["role"] == "user":
            user = h["text"]
        else:
            out.append((user or "", h["text"]))
            user = None
    return out


def stream(drv: Driver, pcm: np.ndarray, stop_on: int | None, replies: bool, chars_per_s: float, ticks: list[int], outputs: list[dict],
           gap_from_ms: float | None = None) -> None:
    """Feed the clip tick by tick. A SPEAK starts a reply (played for its estimated length, a YIELD or the end of it ends it).

    The runner stands in for the client in telling the session that nobody is talking (`enter_gap`): when a reply (or any
    voice) has finished playing, and from `gap_from_ms` (the scene's own silence starts there). What the model does in the
    gap is its own: a WAIT, an INITIATE or a CONTINUE, and `user_speech_heard` (the listening head) ends the gap."""
    s = drv.s
    play_until = None
    spoken_full = ""
    started = 0.0
    for i, ch in enumerate(chunks(pcm)):
        t = (i + 1) * TICK_MS
        if s.playing and play_until is not None and t > play_until:
            drv.stop_playback(spoken_full, by_yield=False)
            play_until = None
            s.enter_gap()
        elif gap_from_ms is not None and t > gap_from_ms and s.state == "listening":
            s.enter_gap()
        was_playing = s.playing
        res = drv.step(ch)
        if res is None:
            continue
        ticks.append(tick_code(res.decision))
        if res.decision == ACT_BACKCHANNEL:
            text = drv.voice("backchannel")
            outputs.append({"t_ms": t, "kind": output_kind(res), "text": text, "audio_ms": play_ms(text, chars_per_s)})
        elif res.decision in (ACT_INITIATE, ACT_CONTINUE):
            text = drv.voice(res.voice_kind)
            dur = play_ms(text, chars_per_s)
            outputs.append({"t_ms": t, "kind": output_kind(res), "text": text, "audio_ms": dur})
            play_until, spoken_full, started = t + dur, text, t
        elif res.user_speech_heard and s.state == GAP:
            s.leave_gap()
        if not was_playing and res.decision == ACT_SPEAK:
            if replies:
                text = drv.reply(res.audio_tokens_in_turn, pcm.size)
                dur = play_ms(text, chars_per_s)
                outputs.append({"t_ms": t, "kind": output_kind(res), "text": text, "audio_ms": dur})
                play_until, spoken_full, started = t + dur, text, t
            if stop_on == ACT_SPEAK:
                return
        elif was_playing and res.decision == ACT_YIELD:
            frac = min(1.0, max(0.0, (t - started) / max(1.0, play_until - started))) if play_until else 0.0
            drv.stop_playback(spoken_full[: int(len(spoken_full) * frac)], by_yield=True)
            play_until = None
            if stop_on == ACT_YIELD:
                return


def history_turns_eval(rec: dict) -> list[dict]:
    return rec.get("history") or []


def prime_eval(rig: Rig, rec: dict, seed: int, playing: bool) -> DuplexSession:
    """Session at the start of an eval_v2 clip: text turns as history, audio turns spoken and committed (v09/ audio, read only)."""
    hist = history_turns_eval(rec)
    turns = [
        HistoryTurn(user_text=h.get("user_text"), user_audio_n_tokens=h.get("user_audio_n_tokens"), user_audio_path=h.get("user_audio_path"),
                    ai_text=h.get("ai_text") or "", evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
                    ai_action_id=int(h["ai_action_id"]) if h.get("ai_action_id") is not None else None)
        for h in hist
    ]
    system = rec.get("system_text") or ""
    if playing and not turns:
        sess = rig.session(system, [], False)
        sess.start(playing=True)
        return sess
    live_from = next((i for i, t in enumerate(turns) if t.user_text is None), len(turns))
    if playing:
        live_from = min(live_from, len(turns) - 1)
    sess = rig.session(system, turns[:live_from], False)
    sess.start()
    for i in range(live_from, len(turns)):
        turn = turns[i]
        if turn.user_text is None:
            pcm = load_pcm(REPO / "v09" / turn.user_audio_path, seed + i)
            pcm = np.concatenate([pcm, np.zeros((-pcm.size) % AUDIO_FRAME_SAMPLES, dtype=np.float32)])
            cut = pcm.size - (max(1, sess.cfg.speak_confirm_ticks) - 1) * AUDIO_FRAME_SAMPLES
            res = None
            for ch in (pcm[:cut], *pcm[cut:].reshape(-1, AUDIO_FRAME_SAMPLES)):
                res = sess.step_audio(ch, force_decision=ACT_SPEAK)
            sess.enter_playing(None, res.audio_tokens_in_turn, turn.ai_text)
        else:
            commit_text_turn(sess, turn.user_text, turn.ai_text, playing=True)
        if not (playing and i == len(turns) - 1):
            sess.transition_playing_to_listening(spoken_prefix=turn.ai_text, triggered_by_yield=False)
    return sess


def run_eval_v2(rig: Rig, args, emit, done: set[str]) -> None:
    src_recs = {
        r["id"]: r
        for r in (json.loads(l) for l in (REPO / "v09" / "data" / "duplex_v2" / "eval_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    for idx, r in enumerate(rows("eval_v2.jsonl")[: args.limit or None]):
        if r["id"] in done:
            continue
        wav = REPO / r["audio"]
        rec = src_recs[r["id"]]
        playing = r["evt_id"] == EVT_PLAYING
        sess = prime_eval(rig, rec, 3000 + idx, playing)
        drv = Driver(sess, guard=False, cap_s=0.0)
        pcm = load_pcm(wav, 2000 + idx)
        ticks: list[int] = []
        for ch in chunks(pcm):
            res = drv.step(ch)
            if res is None:
                continue
            ticks.append(tick_code(res.decision))
            if (not playing and res.decision == ACT_SPEAK) or (playing and res.decision == ACT_YIELD):
                break
        emit(r["id"], sha_file(wav), r["audio_sha256"], ticks, [])
    amb = json.loads((DATA / "eval_v2_ambient.json").read_text(encoding="utf-8"))
    if "ambient" not in done and not args.limit:
        wav = REPO / amb["audio"]
        sess = rig.session("環境音や無音には反応せず待機してください。", [], False)
        sess.start()
        pcm = dsp.ensure_comfort_floor(dsp.read_wav_16k(wav), np.random.default_rng(9999))
        pcm = np.resize(pcm, int(round(amb["seconds"] / 0.24)) * STEP)
        ticks = []
        for ch in chunks(pcm):
            res = sess.step_audio(ch, auto=True)
            if res is None:
                continue
            ticks.append(tick_code(res.decision))
            if res.decision == ACT_SPEAK:
                sess.start()
        emit("ambient", sha_file(wav), amb["audio_sha256"], ticks, [])


def run_talks(rig: Rig, args, emit, done: set[str]) -> None:
    for idx, r in enumerate(rows("talks_test.jsonl")[: args.limit or None]):
        if r["id"] in done:
            continue
        wav = REPO / r["audio"]
        sess = rig.session(DEFAULT_TALK_PROMPT, [], True)
        sess.start()
        ticks: list[int] = []
        outs: list[dict] = []
        stream(Driver(sess, True), load_pcm(wav, 4000 + idx), ACT_SPEAK, True, args.chars_per_s, ticks, outs)
        emit(r["id"], sha_file(wav), r["audio_sha256"], ticks, outs)


def run_interrupts(rig: Rig, args, emit, done: set[str]) -> None:
    for idx, r in enumerate(rows("interrupts.jsonl")[: args.limit or None]):
        if r["id"] in done:
            continue
        wav = AUDIO / r["audio"]
        sess = text_scene(rig, DEFAULT_TALK_PROMPT, [("", r["ai_text"])], playing_last=True)
        drv = Driver(sess, True)
        if drv.guard:
            drv.guard.reset()
        ticks: list[int] = []
        stream(drv, load_pcm(wav, 5000 + idx), ACT_YIELD, False, args.chars_per_s, ticks, [])
        emit(r["id"], sha_file(wav), r["audio_sha256"], ticks, [])


def run_scenes(kind: str):
    def run(rig: Rig, args, emit, done: set[str]) -> None:
        for idx, r in enumerate(rows(f"{kind}.jsonl")[: args.limit or None]):
            if r["id"] in done:
                continue
            wav = AUDIO / r["audio"]
            sess = text_scene(rig, DEFAULT_TALK_PROMPT, pair_turns(r["history"]), playing_last=False)
            ticks: list[int] = []
            outs: list[dict] = []
            # A scene that ends on the model's own words (a continuation scene, or the model spoke last) starts in the gap;
            # one that ends on the user's utterance enters it where the scene's own silence starts.
            gap_from = 0.0 if kind == "continuation" or r.get("last_role") == "model" else float(r["silence_from_ms"])
            stream(Driver(sess, True), load_pcm(wav, 6000 + idx), None, True, args.chars_per_s, ticks, outs, gap_from_ms=gap_from)
            emit(r["id"], sha_file(wav), r["audio_sha256"], ticks, outs)

    return run


def run_yield_real(rig: Rig, args, emit, done: set[str]) -> None:
    want = rows("yield_ref.jsonl")[0]["mic_sha256"]
    if "mic_conn1" in done:
        return
    sess = rig.session(DEFAULT_TALK_PROMPT, [], True)
    sess.start()
    ticks: list[int] = []
    outs: list[dict] = []
    pcm = load_pcm(MIC_LOG, 8000)
    if args.limit:
        pcm = pcm[: args.limit * STEP]
    stream(Driver(sess, True), pcm, None, True, args.chars_per_s, ticks, outs)
    emit("mic_conn1", sha_file(MIC_LOG), want, ticks, outs)


RUNNERS = {
    "eval_v2": run_eval_v2,
    "talks_test": run_talks,
    "yield_real": run_yield_real,
    "interrupts": run_interrupts,
    "initiative": run_scenes("initiative"),
    "continuation": run_scenes("continuation"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--name", default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (yield_real: first N ticks); the run is then a trial")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bundle", default=None, help="folder under v091/ (default: adopted.json, else the v0.9.0 probe)")
    ap.add_argument("--model", type=Path, default=HOME / "models" / "gemma-4-12b-it-qat-q4_0.gguf")
    ap.add_argument("--mmproj", type=Path, default=HOME / "models" / "mmproj-gemma-4-12B-it-BF16.gguf")
    ap.add_argument("--chars-per-s", type=float, default=4.2, help="playback length of a reply (no TTS is run); the real log is about 4.2")
    args = ap.parse_args()
    adopted = ROOT / "adopted.json"
    args.bundle = args.bundle or (json.loads(adopted.read_text(encoding="utf-8"))["bundle"] if adopted.exists() else DEFAULT_BUNDLE)
    name = args.name or args.kind
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    clips_path = out / "clips.jsonl"
    done: set[str] = set()
    if args.resume and clips_path.exists():
        done = {json.loads(l)["id"] for l in clips_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    elif clips_path.exists():
        clips_path.unlink()
    src_tree, dirty = git("rev-parse", "HEAD:./src"), bool(git("status", "--porcelain", "--", "src"))
    t0 = time.time()
    rig = Rig(args)
    print(f"engine ready {time.time() - t0:.0f}s", flush=True)
    count = 0

    def emit(cid: str, actual_sha: str, expected_sha: str, ticks: list[int], outs: list[dict]) -> None:
        nonlocal count
        if actual_sha != expected_sha:
            raise SystemExit(f"{cid}: the audio file is not the one in rail/data (sha differs)")
        with clips_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": cid, "audio_sha256": expected_sha, "ticks": ticks, "outputs": outs}, ensure_ascii=False) + "\n")
        count += 1
        print(f"{count} {cid} ticks={len(ticks)} outs={[o['kind'] for o in outs]} {time.time() - t0:.0f}s", flush=True)

    RUNNERS[args.kind](rig, args, emit, done)
    head = {
        "src_tree": src_tree, "src_dirty": dirty, "bundle": args.bundle, "bundle_sha256": bundle_sha256(ROOT / args.bundle),
        "trial_limit": args.limit or None, "chars_per_s": args.chars_per_s, "reply_latency_in_clip_time": 0,
        "guard": "bare session (v0.9.0 eval_gates definition)" if args.kind == "eval_v2" else ("server ListeningGuard as in /v1/duplex" if ListeningGuard else "none: probe only, 45 s listening cap"),
    }
    (out / "run.json").write_text(json.dumps(head, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done {count} clips in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
