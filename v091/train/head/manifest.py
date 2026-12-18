"""Training manifest for the listening head (G8): which clips, how many ticks, which label per tick.

    python v091/train/head/manifest.py <out.jsonl> [--v09-per-class N]

Sources (read only, raw data):
  prev  v091_prev/work/backchannel/b1..b4, split train/val: spoken talks (20-35 s) and short turns, scripts by Gemini Task.
  v09   v09/data/duplex_v2/train.jsonl: short utterances (speak / mid-sentence listen / idle), a sample that keeps the
        v0.9.0 behaviour on eval_v2 (G9) while the head is retrained.
Nothing that shares a speaker, a sentence or an audio file with rail/data (talks_test, eval_v2) goes in.

Labels (per 240 ms tick; tick n ends at (n + 1) * 240 ms), from the clip's own timeline and nothing else:
  IDLE   the tick ends before the speech starts
  LISTEN the speech has started and (for a reply-worthy clip) its end + SPEAK_DELAY_MS has not been reached
  SPEAK  a reply-worthy clip, from the first tick that ends at or after (speech end + SPEAK_DELAY_MS)
A clip that is not reply-worthy (a pause in mid-sentence, a trailing-off short turn) never gets SPEAK.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # repo root
V091 = ROOT / "v091"
TICK_MS = 240.0
SPEAK_DELAY_MS = 240.0
IDLE, LISTEN, SPEAK = 0, 1, 2  # class indices of the head, in the order of HEAD_CLASSES["listening"]
YIELD = 2  # class index in HEAD_CLASSES["playing"] (IDLE, LISTEN, YIELD)
PLAYING_KINDS = ("yield", "backchannel", "ambient")


def labels(n_ticks: int, lead_ms: float, end_ms: float | None, reply: bool, delay_ms: float = SPEAK_DELAY_MS) -> list[int]:
    out = []
    for n in range(n_ticks):
        t_end = (n + 1) * TICK_MS
        if end_ms is None or t_end <= lead_ms:
            out.append(IDLE)
        elif reply and t_end >= end_ms + delay_ms:
            out.append(SPEAK)
        else:
            out.append(LISTEN)
    return out


def labels_playing(n_ticks: int, lead_ms: float | None, kind: str, shift_ticks: int = 0) -> list[int]:
    """Labels of the playing head per tick, from the moment the user starts to talk (`lead_ms`) and the clip's kind only.

    yield        IDLE before the tick that holds the onset, YIELD from it (the tick n holds the onset when (n + 1) * 240 > lead_ms)
    backchannel  IDLE before that tick, LISTEN from it to the end (a backchannel must not stop the reply)
    ambient      all IDLE
    `shift_ticks` moves the first tick later by whole ticks (never earlier).
    """
    if kind not in PLAYING_KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {PLAYING_KINDS}")
    if shift_ticks < 0:
        raise ValueError("shift_ticks must be 0 or more")
    if kind == "ambient" or lead_ms is None:
        return [IDLE] * n_ticks
    first = int(lead_ms // TICK_MS) + shift_ticks
    on = YIELD if kind == "yield" else LISTEN
    return [IDLE if n < first else on for n in range(n_ticks)]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def excluded() -> tuple[set[str], set[str], set[str]]:
    """Speakers, sentences and audio hashes that rail/data uses (never trained on)."""
    test = read_jsonl(V091 / "rail" / "data" / "talks_test.jsonl")
    tids = {r["id"] for r in test}
    speakers, texts = set(), set()
    for d in ("b1", "b2", "b3", "b4"):
        for r in read_jsonl(ROOT / "v091_prev" / "work" / "backchannel" / d / "clips.jsonl"):
            if r["id"] in tids:
                speakers.add(r["speaker"])
                texts.add(r["audio_text"])
    for r in read_jsonl(ROOT / "v09" / "data" / "duplex_v2" / "eval_v2.jsonl"):
        if r["speaker"] != "ambient":  # not a person: the idle clips of every split are room sound
            speakers.add(r["speaker"])
        if r["full_text"]:
            texts.add(r["full_text"])
    # Everything under rail/data (interrupts, blind_*, initiative, continuation, mic audio too): the audit's own index.
    sys.path.insert(0, str(V091 / "scripts"))
    import audit_dataset as audit_mod

    ev = audit_mod.rail_eval_index()
    speakers |= ev["speakers"]
    texts |= ev["texts"]
    hashes = set(ev["hashes"])
    return speakers, texts, hashes


def prev_rows(skip_spk: set[str], skip_txt: set[str]) -> list[dict]:
    out = []
    for d in ("b1", "b2", "b3", "b4"):
        base = ROOT / "v091_prev" / "work" / "backchannel" / d
        for r in read_jsonl(base / "clips.jsonl"):
            if r["source"] not in ("talks", "short_turns") or r["split"] not in ("train", "val"):
                continue
            if r["speaker"] in skip_spk or r["audio_text"] in skip_txt:
                continue
            reply = r["source"] == "talks" or r.get("expect") == "reply"
            end = r["lead_ms"] + r["speech_ms"]
            out.append({
                "id": r["id"], "src": "prev", "kind": r["source"] if r["source"] == "talks" else f"short_{r.get('expect')}",
                "audio": (base.relative_to(ROOT) / r["audio"]).as_posix(), "split": r["split"], "speaker": r["speaker"],
                "text": r["audio_text"], "lead_ms": r["lead_ms"], "end_ms": end, "reply": reply,
                "n_ticks": int(r["n_chunks"]), "system": None, "history": [],
            })
    return out


def v09_rows(skip_spk: set[str], skip_txt: set[str], per_class: int, seed: int) -> list[dict]:
    rows = [r for r in read_jsonl(ROOT / "v09" / "data" / "duplex_v2" / "train.jsonl") if r.get("audio_path") and r["evt_id"] == 10]
    rng = random.Random(seed)
    out = []
    for cat, n in (("speak", per_class), ("listen", per_class), ("idle", per_class // 2)):
        pool = [r for r in rows if r["category"] == cat and r["speaker"] not in skip_spk and (r["full_text"] or "") not in skip_txt]
        rng.shuffle(pool)
        for r in pool[:n]:
            m = r["meta"]
            lead = float(m.get("lead_in_ms") or 0.0)
            dur = float(m.get("speech_dur_ms") or 0.0)
            out.append({
                "id": r["id"], "src": "v09", "kind": cat, "audio": "v09/" + r["audio_path"], "split": "train",
                "speaker": r["speaker"], "text": r["full_text"] or "", "lead_ms": lead,
                "end_ms": lead + dur if dur > 0 else None, "reply": cat == "speak",
                "n_ticks": max(1, -(-int(round(float(m["total_ms"]) * 16)) // 3840)), "system": None, "history": [],
            })
    return out


PLAYING_CATEGORIES = {"yield": "yield", "play_listen": "backchannel", "idle": "ambient"}
VARIATIONAL_LOG = "20261216_000545"  # the real log kept for G7's evaluation (mic_conn1): never trained on


def v09_playing_rows(skip_spk: set[str], skip_txt: set[str], per_class: int, seed: int) -> list[dict]:
    """v09 clips of the playing state (evt_id 11): a user talks over the AI (yield), a backchannel (play_listen), room sound (idle).
    The audio is the user's side only, as in rail/data/interrupts. `per_class` clips of each kind (ambient: a third of it)."""
    rows = [r for r in read_jsonl(ROOT / "v09" / "data" / "duplex_v2" / "train.jsonl") if r.get("audio_path") and r.get("evt_id") == 11]
    rng = random.Random(seed)
    out = []
    for cat, kind in PLAYING_CATEGORIES.items():
        pool = [r for r in rows if r["category"] == cat and r["speaker"] not in skip_spk and (r.get("full_text") or "") not in skip_txt]
        rng.shuffle(pool)
        for r in pool[: per_class // 3 if cat == "idle" else per_class]:
            m = r["meta"]
            lead = float(m.get("lead_in_ms") or 0.0)
            dur = float(m.get("speech_dur_ms") or 0.0)
            out.append({
                "id": r["id"], "src": "v09", "kind": cat, "audio": "v09/" + r["audio_path"], "split": "train", "speaker": r["speaker"],
                "text": r.get("full_text") or "", "lead_ms": lead, "end_ms": lead + dur if dur > 0 and kind != "ambient" else None, "reply": False,
                "n_ticks": max(1, -(-int(round(float(m["total_ms"]) * 16)) // 3840)), "system": r.get("system_text"),
                "history": r.get("history") or [], "state": "playing", "label_kind": kind,
            })
    return out


def reachable(r: dict) -> bool:
    """A reply-worthy clip needs at least one tick that ends after (speech end + SPEAK_DELAY_MS), or it has no SPEAK label."""
    if r.get("state") == "playing":  # the tick that holds the onset must be inside the clip, or there is no YIELD (LISTEN) tick
        want = {"yield": YIELD, "backchannel": LISTEN}.get(r["label_kind"])
        return want is None or want in labels_playing(r["n_ticks"], r["lead_ms"], r["label_kind"])
    return not (r["reply"] and r["end_ms"] is not None and r["n_ticks"] * TICK_MS < r["end_ms"] + SPEAK_DELAY_MS)


def one_audio_per_sentence(rows: list[dict]) -> list[dict]:
    """Keep one clip for each sentence. Which one is decided without chance: sentences in text order, and for each the
    clip whose speaker has the fewest kept clips so far (a hash of the id breaks ties), so no speaker piles up."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        groups[r["text"] or r["id"]].append(r)
    kept: list[dict] = []
    per_speaker: collections.Counter = collections.Counter()
    for text in sorted(groups):
        pick = min(groups[text], key=lambda r: (per_speaker[r["speaker"]], hashlib.sha1(r["id"].encode()).hexdigest()))
        per_speaker[pick["speaker"]] += 1
        kept.append(pick)
    # A sentence that also sits inside another clip's longer text counts as reused: the first clip in text order keeps it.
    seen: set[str] = set()
    unique: list[dict] = []
    for r in sorted(kept, key=lambda r: r["text"] or r["id"]):
        parts = {p.strip() for p in re.split(r"[。！？!?\n]+", r["text"] or "") if p.strip()}
        if parts & seen:
            continue
        seen |= parts
        unique.append(r)
    order = {r["id"]: i for i, r in enumerate(rows)}
    return sorted(unique, key=lambda r: order[r["id"]])


def drop_content_overlap(rows: list[dict]) -> list[dict]:
    """Drop clips that share an 8-gram with a rail/data text unless the gram is only a spoken ending. The audit's own
    index and rule are used, so what it would reject is what is removed here."""
    sys.path.insert(0, str(V091 / "scripts"))
    import audit_dataset as audit_mod

    ev = audit_mod.rail_eval_index()
    grams: set[str] = set()
    for t in ev["texts"]:
        grams |= audit_mod.extract_char_ngrams(t)
    keep = []
    for r in rows:
        shared = audit_mod.extract_char_ngrams(r["text"]) & grams if r["text"] else set()
        if not any(not audit_mod.is_ending_only_gram(g) for g in shared):
            keep.append(r)
    return keep


def audit(rows: list[dict]) -> dict:
    rep: dict = {"n": len(rows), "by_src_kind_split": dict(collections.Counter(f"{r['src']}/{r['kind']}/{r['split']}" for r in rows))}
    texts = [r["text"] for r in rows if r["text"]]
    rep["duplicate_text_rate"] = round(1 - len(set(texts)) / max(1, len(texts)), 4)
    for kind in ("short_reply", "short_wait", "talks"):
        ts = [r["text"] for r in rows if r["kind"] == kind]
        if ts:
            heads = collections.Counter(t[:4] for t in ts)
            rep[f"{kind}_top_head4_share"] = round(heads.most_common(1)[0][1] / len(ts), 3)
            rep[f"{kind}_mean_chars"] = round(sum(map(len, ts)) / len(ts), 1)
    bad = [r["id"] for r in rows if r["reply"] and r["end_ms"] is not None and labels(r["n_ticks"], r["lead_ms"], r["end_ms"], True).count(SPEAK) < 1]
    rep["reply_clips_without_a_speak_tick"] = len(bad)
    rep["speakers"] = len({r["speaker"] for r in rows})
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--head", choices=["listening", "playing"], default="listening", help="which head's clips: the listening table (default) or the playing table (G7)")
    ap.add_argument("--v09-per-class", type=int, default=None, help="default 600 for listening, 880 for playing")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--wait-open-only", action="store_true", help="drop no-reply short clips that end as a finished sentence (。！？): the evaluation's no-reply scenes are all trailing off, and a finished statement is a reply-worthy one")
    ap.add_argument("--extra", type=Path, action="append", default=[], help="rows.jsonl from synth.py (Gemini Task scripts, spoken); added before the filters")
    args = ap.parse_args()
    spk, txt, hashes = excluded()
    playing = args.head == "playing"
    per_class = args.v09_per_class or (880 if playing else 600)
    rows = v09_playing_rows(spk, txt, per_class, args.seed) if playing else prev_rows(spk, txt) + v09_rows(spk, txt, per_class, args.seed)
    for extra in args.extra:
        rows += [{k: v for k, v in r.items() if k != "audio_sha256"} for r in read_jsonl(extra) if r["speaker"] not in spk and r["text"] not in txt]
    if args.wait_open_only:
        rows = [r for r in rows if not (r["kind"] == "short_wait" and r["text"].rstrip().endswith(("。", "！", "？", "!", "?")))]
    dropped = [r["id"] for r in rows if not reachable(r)]
    rows = [r for r in rows if reachable(r)]
    rows = [r for r in rows if VARIATIONAL_LOG not in r["audio"]]
    n_before = len(rows)
    if not playing:  # a short barge-in ("あ、違う") is spoken by many voices; only the listening table keeps one voice per sentence
        rows = one_audio_per_sentence(rows)
    n_unique = len(rows)
    rows = drop_content_overlap(rows)
    for r in rows:
        p = ROOT / r["audio"]
        if not p.exists():
            raise SystemExit(f"missing {p}")
        if sha(p) in hashes:
            raise SystemExit(f"{r['id']}: same audio as rail/data")
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    rep = audit(rows)
    rep["dropped_unreachable_reply_clips"] = len(dropped)
    rep["dropped_same_sentence_other_voice"] = n_before - n_unique
    rep["dropped_content_8gram_overlap_with_rail_data"] = n_unique - len(rows)
    rep["excluded_speakers"], rep["excluded_texts"] = len(spk), len(txt)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    rng = random.Random(3)
    print("sample for a meaning check (text, kind):")
    pool = [r for r in rows if r["text"]]
    for r in rng.sample(pool, min(24, len(pool))):
        print(" ", r["kind"], "|", r["text"][:70])


if __name__ == "__main__":
    main()
