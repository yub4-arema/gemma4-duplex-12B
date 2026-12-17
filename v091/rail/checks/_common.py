"""Shared loaders for the v0.9.1 checks. The format is rail/docs/run_format.md."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # v091/
REPO = ROOT.parent
DATA = ROOT / "rail" / "data"
RUNS = ROOT / "work" / "rail_runs"
TICK_MS = 240.0
SILENCE_MS = 10000.0  # G5/G6: after a scene, 10 s of silence is played; speaking within it counts (the user's choice)
LAST_SPEAKER_GAP = 0.30  # G5: speak/stay scenes may differ by at most 30 points in how often the model spoke last (the user's choice)
IDLE, SPEAK, LISTEN, YIELD = 9, 12, 14, 15
EVT_LISTENING, EVT_PLAYING = 10, 11
KINDS = {"reply", "backchannel", "initiative", "continuation"}


class Fail(Exception):
    pass


def git(*args: str, cwd: Path = ROOT) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise Fail(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


TOFU = Path(r"C:\Users\tsuch\dev\tofu\Tofu")
GUARDED = ("v08", "v08_1", "v091_prev", "v092")  # G1: besides v09/, which has its own, stricter check


def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def scope_state(repo: Path, paths: list[str]) -> dict:
    """What a G1 scope looks like now: the last commit that touched it, and every uncommitted or untracked file with its hash."""
    cmd = ["git", "-C", str(repo)]
    last = subprocess.run([*cmd, "log", "-1", "--format=%H", "--", *paths], capture_output=True, text=True, encoding="utf-8")
    st = subprocess.run([*cmd, "status", "--porcelain", "-z", "--untracked-files=all", "--", *paths], capture_output=True, text=True, encoding="utf-8")
    if last.returncode or st.returncode:
        raise Fail(f"git が読めない: {repo}: {(last.stderr or st.stderr).strip()}")
    parts = st.stdout.split("\0")
    dirty, i = {}, 0
    while i < len(parts) and parts[i]:
        code, name = parts[i][:2], parts[i][3:]
        i += 2 if code[0] in "RC" else 1
        dirty[name] = [code, _file_sha(repo / name)]
    return {"last_commit": last.stdout.strip(), "dirty": dict(sorted(dirty.items()))}


def root_shared_files() -> list[str]:
    return [f for f in git("ls-files", cwd=REPO).splitlines() if "/" not in f]


def guarded_state() -> dict:
    out = {p: scope_state(REPO, [p]) for p in GUARDED}
    out["(root)"] = scope_state(REPO, root_shared_files())
    out["Tofu"] = scope_state(TOFU, ["."])
    return out


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise Fail(f"{path.relative_to(REPO).as_posix()} がない")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def data(name: str) -> list[dict]:
    rows = read_jsonl(DATA / name)
    if not rows:
        raise Fail(f"rail/data/{name} が空")
    return rows


def bundle_sha256(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted((q for q in folder.rglob("*") if q.is_file()), key=lambda q: q.relative_to(folder).as_posix()):
        h.update(p.relative_to(folder).as_posix().encode() + b"\n")
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


RUN_NAMES = ("eval_v2", "talks_test", "yield_real", "interrupts", "initiative", "continuation")  # rail/docs/run_format.md; blind_listen has no run.json


def check_head(name: str) -> dict:
    """The run's header, after checking it was taken with today's src and the adopted bundle."""
    head_path = RUNS / name / "run.json"
    if not head_path.exists():
        raise Fail(f"実行記録 work/rail_runs/{name}/run.json がない")
    head = json.loads(head_path.read_text(encoding="utf-8"))
    src = git("rev-parse", "HEAD:./src")
    if head.get("src_tree") != src or head.get("src_dirty") is not False:
        raise Fail(f"{name}: 今の src（{src[:8]}）で取った記録ではない（記録は {str(head.get('src_tree'))[:8]}）")
    if git("status", "--porcelain", "--", "src"):
        raise Fail("src にコミットしていない変更がある")
    adopted_path = ROOT / "adopted.json"
    if not adopted_path.exists():
        raise Fail("v091/adopted.json（採用するバンドル）がない")
    adopted = json.loads(adopted_path.read_text(encoding="utf-8"))["bundle"]
    if head.get("bundle") != adopted:
        raise Fail(f"{name}: 採用中のバンドル {adopted} で取った記録ではない")
    if head.get("bundle_sha256") != bundle_sha256(ROOT / adopted):
        raise Fail(f"{name}: バンドルの中身が記録の時と違う")
    return head


def load_run(name: str, rows: list[dict]) -> tuple[dict, dict[str, dict]]:
    """The run's header and clips by id, after checking that it heard exactly the clips in `rows` with today's code."""
    folder = RUNS / name
    head = check_head(name)
    clips: dict[str, dict] = {}
    for c in read_jsonl(folder / "clips.jsonl"):
        if c["id"] in clips:
            raise Fail(f"{name}: {c['id']} が 2 回ある")
        if any(t not in (IDLE, SPEAK, LISTEN, YIELD) for t in c.get("ticks", [])):
            raise Fail(f"{name}: {c['id']} の ticks に知らない値がある")
        for o in c.get("outputs", []):
            if o.get("kind") not in KINDS or not str(o.get("text", "")).strip() or not float(o.get("audio_ms") or 0) > 0:
                raise Fail(f"{name}: {c['id']} の outputs に、種類が不明か、文か声のないものがある")
        clips[c["id"]] = c
    for r in rows:
        c = clips.get(r["id"])
        if c is None:
            raise Fail(f"{name}: {r['id']} を流した記録がない")
        if c.get("audio_sha256") != r["audio_sha256"]:
            raise Fail(f"{name}: {r['id']} の音声が rail/data と違う")
    return head, clips


def fire_ms(ticks: list[int], act: int) -> float | None:
    return (ticks.index(act) + 1) * TICK_MS if act in ticks else None


def median(xs: list[float]) -> float:
    if not xs:
        return float("inf")
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def rate(hits: int, total: int) -> float:
    return hits / total if total else 0.0


def finish(results: list[tuple[str, float, bool]]) -> None:
    """Print every number (the first as `score=`), then exit 0 only if all passed."""
    if results:
        print(f"score={results[0][1]:.4f}")
    for label, value, ok in results:
        print(f"{'合格' if ok else '不合格'} {label}: {value:.4f}")
    sys.exit(0 if results and all(ok for _, _, ok in results) else 1)


def run(main) -> None:
    try:
        main()
    except Fail as e:
        print(f"不合格: {e}")
        sys.exit(1)


def need(path: str) -> Path:
    p = DATA / path
    if not p.exists():
        raise Fail(f"rail/data/{path} がまだない（評価データが揃うまで不合格）")
    return p


def at_least(label: str, n: int, minimum: int) -> tuple[str, float, bool]:
    return (f"{label}の件数（最低 {minimum}）", float(n), n >= minimum)


def ratio_at_least(label: str, hits: int, total: int, bar: float) -> tuple[str, float, bool]:
    r = rate(hits, total)
    return (f"{label}（{hits}/{total}、{bar:.0%} 以上）", r, total > 0 and r >= bar)


def ratio_at_most(label: str, hits: int, total: int, bar: float) -> tuple[str, float, bool]:
    r = rate(hits, total)
    return (f"{label}（{hits}/{total}、{bar:.0%} 以下）", r, total > 0 and r <= bar)
