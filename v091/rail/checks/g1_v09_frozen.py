"""G1: v09/ is exactly as frozen (tree, no later commit, no file written since — ignored ones too), and the other guarded places
(v08, v08_1, v091_prev, v092, the root files, the Tofu repository) are as in rail/data/baseline.json."""

import hashlib
import json

from _common import DATA, REPO, Fail, finish, git, guarded_state, run


def main() -> None:
    frozen = json.loads((DATA / "v09_frozen.json").read_text(encoding="utf-8"))
    v09 = REPO / "v09"
    h = hashlib.sha256()
    for p in sorted((q for q in v09.rglob("*") if q.is_file() and "__pycache__" not in q.parts), key=lambda q: q.as_posix()):
        st = p.stat()
        h.update(f"{p.relative_to(v09).as_posix()}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    status = git("status", "--porcelain", "--", "v09", cwd=REPO)
    if status:
        raise Fail(f"v09/ にコミットしていない変更がある:\n{status}")
    base = json.loads((DATA / "baseline.json").read_text(encoding="utf-8"))["scopes"]
    now = guarded_state()
    other = [(f"{name} が基準時点から変わっていない", 1.0 if now[name] == base.get(name) else 0.0, now[name] == base.get(name)) for name in now]
    for name in now:
        if now[name] != base.get(name):
            a, b = base.get(name) or {"dirty": {}}, now[name]
            changed = sorted(k for k in set(a["dirty"]) | set(b["dirty"]) if a["dirty"].get(k) != b["dirty"].get(k))
            print(f"変わった {name}: 最後のコミット {a.get('last_commit', '')[:8]} -> {b['last_commit'][:8]}、未コミットの差 {changed[:8]}")
    finish(
        [
            ("v09 の tree が凍結時と同じ", 1.0 if git("rev-parse", "HEAD:v09", cwd=REPO) == frozen["tree"] else 0.0, git("rev-parse", "HEAD:v09", cwd=REPO) == frozen["tree"]),
            ("凍結後に v09 を触ったコミットがない", 1.0 if git("log", "-1", "--format=%H", "--", "v09", cwd=REPO) == frozen["last_commit"] else 0.0,
             git("log", "-1", "--format=%H", "--", "v09", cwd=REPO) == frozen["last_commit"]),
            ("v09 の全ファイル（git の外も）の大きさと更新時刻が凍結時と同じ", 1.0 if h.hexdigest() == frozen["stat_sha256"] else 0.0, h.hexdigest() == frozen["stat_sha256"]),
            *other,
        ]
    )


run(main)