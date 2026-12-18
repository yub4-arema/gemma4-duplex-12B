#!/usr/bin/env python3
"""railsearch の本体。守るのは rail/ の中だけ。外は全部自由。

Python 3.11 以上と OpenSSH (ssh-keygen) だけで動く。
"""
import argparse
import base64
import contextlib
import difflib
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import tomllib
except ImportError:
    raise SystemExit("Python 3.11 以上が必要です。")

ACHIEVED, WAITING, HELD, UNMET = "達成", "人間確認待ち", "保留", "未達"
DECIDE = {"auto": "自動", "auto+human": "自動 + 人間", "human": "人間"}
HUMAN_EVENTS = ("approve", "accept", "reject", "answer")
ME = "python rail/rail.py"
JUNK = {"__pycache__", ".DS_Store", "Thumbs.db", "desktop.ini"}
BIG = 10 * 1024 * 1024  # これより大きいファイルは、指紋を覚えて読み直しを省き、承認の画面に中身を出さない


class Refuse(Exception):
    def __init__(self, text, code=2):
        super().__init__(text)
        self.code = code


# ---- 小道具 ----

def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def when(e):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(e["t"] / 1000))


def parse_log(data):
    """記録の行を読む。({id: 記録}, 読めないか書き換えられた行の数)"""
    good, bad = {}, 0
    for line in data.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            eid = e.pop("id")
            if digest(e) != eid or not isinstance(e["t"], int):
                raise ValueError
            good[eid] = {**e, "id": eid}
        except (ValueError, KeyError, AttributeError, TypeError):
            bad += 1
    return good, bad


def clean(text):
    """検査の出力に混じる色や進み具合の文字で、画面を乱さない。"""
    return "".join(c if c.isprintable() or c == "\t" else "�" for c in text)


def patiently(fn):
    """Windows でほかのプログラムが一瞬つかんでいるファイルを、少し待ってやり直す。"""
    for wait in (0.1, 0.3, 0.6, None):
        try:
            return fn()
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    patiently(lambda: tmp.replace(path))


def file_id(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Rail:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.key = Path.home() / ".rail" / "key"
        self.home = Path.home() / ".rail" / f"{self.root.name}-{digest(str(self.root))[:10]}"
        self.mirror = self.home / "log"
        self.log = self.root / "rail/log"
        self.before_sign = lambda: True  # 画面（tui.py）が差し替える。署名する前に中身を見せる
        self.terminal = contextlib.nullcontext  # 同じく、パスフレーズを打つ間だけ端末を空ける

    # ---- 記録 ----

    @contextlib.contextmanager
    def lock(self):
        """複数の AI が同時に使っても記録が混ざらない。プロセスが落ちれば OS が外す。"""
        self.home.mkdir(parents=True, exist_ok=True)
        with open(self.home / "lock", "a+b") as f:
            if os.name == "nt":
                import msvcrt
                while True:
                    try:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX)
                yield

    # 記録は作業フォルダごとに1ファイル。git で衝突せず、ほかの PC の記録は合わせて読むだけで済む。
    # ~/.rail の控えを正とし、rail/log はそれを共有するための写し。

    def writer(self):
        path = self.home / "writer"
        if not path.exists():
            write_atomic(path, secrets.token_hex(4).encode())
        return path.read_text("utf-8")

    def _known(self):
        return {f.stem: parse_log(f.read_bytes())[0] for f in sorted(self.mirror.glob("*.jsonl"))}

    def _events(self):
        return sorted((e for es in self._known().values() for e in es.values()), key=lambda e: (e["t"], e["id"]))

    def events(self):
        with self.lock():
            return self._events()

    def sync_log(self):
        """ほかの PC から届いた記録を取り込む。消えたり変わったりした記録は、知らせて書き直す。"""
        with self.lock():
            known, fixed = self._known(), 0
            files = {f.stem: f for f in self.log.glob("*.jsonl")}
            for name in sorted(files.keys() | known.keys()):
                data = patiently(files[name].read_bytes) if name in files else b""
                have, bad = parse_log(data)
                mine = known.setdefault(name, {})
                fresh = {k: e for k, e in have.items() if k not in mine}
                if fresh:
                    self.mirror.mkdir(parents=True, exist_ok=True)
                    with open(self.mirror / f"{name}.jsonl", "ab") as f:
                        f.write("".join(dump(e) + "\n" for e in fresh.values()).encode())
                    mine.update(fresh)
                if have.keys() == mine.keys() and not bad:
                    continue
                if bad:
                    write_atomic(self.home / "displaced" / f"log-{name}-{time.time_ns()}.jsonl", data)
                write_atomic(self.log / f"{name}.jsonl", "".join(dump(e) + "\n" for e in mine.values()).encode())
                fixed += 1
            if fixed:
                print(f"※ rail/log に足りない記録や壊れた記録があったので、控えから書き直しました（{fixed} ファイル）。")

    def stamp(self, kind, data):
        """時計が多少ずれた PC の記録と混ざっても、見た後に書いたものは必ず後に並ぶ。"""
        last = max((e["t"] for e in self._events()), default=0)
        return {"t": max(time.time_ns() // 1_000_000, last + 1), "event": kind, **data}

    def record(self, kind, **data):
        with self.lock():
            self._append(self.stamp(kind, data))

    def _append(self, body):
        line = (dump({**body, "id": digest(body)}) + "\n").encode()
        for folder in (self.mirror, self.log):
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / f"{self.writer()}.jsonl", "ab") as f:
                f.write(line)

    # ---- rail/ の見張り ----

    def scan(self):
        """rail/ の今の姿。{パス: 指紋}。読めないものは "unreadable"、リンクは "link"。"""
        cache_file = self.home / "cache.json"
        try:
            cache = json.loads(cache_file.read_text("utf-8"))
        except (OSError, ValueError):
            cache = {}
        before, out, failed = dict(cache), {}, []
        for base, dirs, files in os.walk(self.root / "rail", onerror=failed.append):
            here = Path(base)
            if here == self.root / "rail" and "log" in dirs:
                dirs.remove("log")
            dirs[:] = [d for d in dirs if d not in JUNK]
            links = [d for d in dirs if (here / d).is_symlink() or (here / d).is_junction()] \
                if sys.version_info >= (3, 12) else [d for d in dirs if (here / d).is_symlink()]
            dirs[:] = [d for d in dirs if d not in links]
            for name in links + [f for f in files if f not in JUNK]:
                path = here / name
                rel = path.relative_to(self.root).as_posix()
                if name in links or path.is_symlink():
                    out[rel] = "link"
                    continue
                try:
                    st = path.stat()
                    stamp = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
                    hit = cache.get(rel)
                    if hit and hit[0] == stamp:
                        out[rel] = hit[1]
                        continue
                    out[rel] = patiently(lambda: file_id(path))
                    # 大きいデータだけ覚えて、毎回読み直さずに済ませる。書かれた直前のものは覚えない
                    if st.st_size > BIG and time.time_ns() - max(stamp[1:]) > 2_000_000_000:
                        cache[rel] = [stamp, out[rel]]
                except FileNotFoundError:
                    continue
                except OSError:
                    out[rel] = "unreadable"
        for e in failed:
            if not isinstance(e, FileNotFoundError):
                out[Path(e.filename).relative_to(self.root).as_posix()] = "unreadable"
        if cache != before:
            write_atomic(cache_file, dump(cache).encode())
        return out

    def problems(self, st):
        """承認した姿との違い。[(何が起きたか, パス)]"""
        want, have = st["files"], self.scan()
        blind = [r for r, v in have.items() if v == "unreadable"]
        out = []
        for rel in sorted(want.keys() | have.keys()):
            if rel in blind or (rel not in have and any(rel.startswith(b + "/") for b in blind)):
                out.append(("読めない", rel))
            elif rel not in have:
                out.append(("消えた", rel))
            elif rel not in want:
                out.append(("増えた", rel))
            elif want[rel] != have[rel]:
                out.append(("変わった", rel))
        # 承認どおりのものは控える。clone や pull で届いた分も、ここで控えができる
        self.keep({rel: fid for rel, fid in want.items() if have.get(rel) == fid})
        body = want.get("rail/rail.py")
        copy = self.home / "rail.py"
        if body and self.blob(body).exists() and (not copy.exists() or file_id(copy) != body):
            shutil.copyfile(self.blob(body), copy)  # 本体が壊れて動かなくても restore できるように
            write_atomic(self.home / "root", str(self.root).encode())
        return out

    def guard(self, st):
        bad = self.problems(st)
        if bad:
            raise Refuse(violation_text(bad), 3)

    def blob(self, fid):
        return self.home / "blobs" / fid[:2] / fid

    def keep(self, files):
        for rel, fid in files.items():
            dst = self.blob(fid)
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f"{fid}.{os.getpid()}.tmp")
            shutil.copy(self.root / rel, tmp)
            if file_id(tmp) != fid:
                tmp.unlink()
                raise Refuse(f"控えを取る間に {rel} が変わりました。もう一度実行してください。")
            tmp.replace(dst)

    def move_aside(self, rel, aside):
        src = self.root / rel
        if os.path.lexists(src):
            (aside / rel).parent.mkdir(parents=True, exist_ok=True)
            patiently(lambda: shutil.move(str(src), str(aside / rel)))

    # ---- 署名 ----

    def ssh(self, *args, data=None, quiet=False):
        env = {k: v for k, v in os.environ.items() if k != "SSH_AUTH_SOCK"}  # agent に署名させない
        try:
            with contextlib.nullcontext() if quiet else self.terminal():
                return subprocess.run(["ssh-keygen", *args], input=data, capture_output=quiet, env=env)
        except FileNotFoundError:
            raise Refuse("ssh-keygen が見つかりません。OpenSSH を入れてください。")

    def local_key(self):
        """この PC の公開鍵。コメントは含めない。"""
        pub = Path(f"{self.key}.pub")
        return " ".join(pub.read_text("utf-8").split()[:2]) if pub.exists() else None

    def signer(self, events):
        """この研究の承認者。最初に見た鍵を覚え、後から別の鍵に変わっても従わない。"""
        pin = self.home / "signer"
        if not pin.exists():
            keys = [e["signer"] for e in events if e["event"] == "approve" and self.verify(e, e["signer"])]
            if not keys:
                return None
            write_atomic(pin, keys[-1].encode())
            mine = "この PC の鍵" if keys[-1] == self.local_key() else "ほかの PC で承認された研究"
            print(f"※ 承認者を覚えました: {fingerprint(keys[-1])}（{mine}）")
            if len(set(keys)) > 1:
                print("■ この研究は、2つ以上の鍵で承認されています。最後に承認した人に従うので、正しい承認者かを本人に確かめてください。")
        return pin.read_text("utf-8")

    def verify(self, e, signer):
        if not e.get("sig") or e.get("signer") != signer:
            return False
        done = self.home / "verified"
        mark = digest([e["id"], signer])
        if done.exists() and mark in done.read_text("utf-8").split():
            return True
        body = {k: v for k, v in e.items() if k not in ("id", "sig")}
        tmp = self.home / f"verify.{os.getpid()}"
        sig = Path(f"{tmp}.sig")
        try:
            tmp.write_bytes(f"human {signer}\n".encode())
            sig.write_bytes(e["sig"].encode())
            r = self.ssh("-Y", "verify", "-f", str(tmp), "-I", "human", "-n", "railsearch", "-s", str(sig),
                         data=dump(body).encode(), quiet=True)
        finally:
            tmp.unlink(missing_ok=True)
            sig.unlink(missing_ok=True)
        if r.returncode:
            return False
        with open(done, "a", encoding="utf-8") as f:
            f.write(mark + "\n")
        return True

    def signed(self, events):
        """承認者の署名がある、人間の操作だけ。[(順番, 記録)]"""
        signer = self.signer(events)
        return [(i, e) for i, e in enumerate(events) if e["event"] in HUMAN_EVENTS and self.verify(e, signer)]

    def state(self):
        """承認者が最後に承認した姿。"""
        events = self.events()
        ok = [e for _, e in self.signed(events) if e["event"] == "approve"]
        seen = [e for e in events if e["event"] == "approve"]
        if not ok:
            raise Refuse("まだ承認されていません。rail/goals.toml と rail/checks/ を用意し、"
                         f"人間が自分の端末で `{ME} approve` を実行してください。書き方は rail/RULES.md。")
        if seen[-1]["id"] != ok[-1]["id"]:
            print(f"※ 別の鍵（{fingerprint(seen[-1]['signer'])}）の承認があります。この研究の承認者ではないので無視しました。\n"
                  f"  承認者が変わったと本人に確かめられたら、人間が {self.home / 'signer'} を消してください。")
        return ok[-1]

    def sign(self, kind, **data):
        """人間の操作を、署名を付けて記録する。"""
        if not self.before_sign():
            raise Refuse("やめました。何も変えていません。")
        with self.lock():
            body = self.stamp(kind, {**data, "signer": self.local_key()})
        tmp = self.home / f"sign.{os.getpid()}"
        sig = Path(f"{tmp}.sig")
        try:
            tmp.write_bytes(dump(body).encode())
            print("\nよければ鍵のパスフレーズを入力してください（やめるなら Ctrl+C）。", flush=True)
            if self.ssh("-q", "-Y", "sign", "-n", "railsearch", "-f", str(self.key), str(tmp)).returncode or not sig.exists():
                raise Refuse("署名されなかったので、何も変えていません（パスフレーズが違うか、途中でやめたため）。")
            with self.lock():
                self._append({**body, "sig": sig.read_text("utf-8").replace("\r\n", "\n")})
        finally:
            tmp.unlink(missing_ok=True)
            sig.unlink(missing_ok=True)

    def need_signer(self):
        need_human()
        self.state()
        if self.local_key() != self.signer(self.events()) or not self.key.exists():
            raise Refuse(f"この PC に、この研究の承認者の鍵がありません。承認者本人なら、鍵のある PC から {self.key} と "
                         f"{self.key}.pub を写してください。秘密鍵は git に入れないでください。")
        self.check_key()

    def ensure_key(self):
        if not self.key.exists():
            self.key.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            print(f"承認用の鍵を {self.key} に作ります。AI に教えないパスフレーズを決めてください。", flush=True)
            self.ssh("-q", "-t", "ed25519", "-C", "railsearch", "-f", str(self.key))
            if not self.key.exists():
                raise Refuse("鍵を作れませんでした。")
        if not self.local_key():
            raise Refuse(f"{self.key}.pub がありません。鍵と一緒に写してください。")
        self.check_key()

    def check_key(self):
        def load():
            return self.ssh("-y", "-P", "", "-f", str(self.key), quiet=True)
        r = load()
        if b"UNPROTECTED" in r.stderr:  # 別の PC から写した鍵は権限が緩く、ssh-keygen が使わせてくれない
            if os.name == "nt":
                me = f"{os.environ.get('USERDOMAIN', '.')}\\{os.environ['USERNAME']}"
                for args in (["/reset"], ["/inheritance:r", "/grant:r", f"{me}:F"]):
                    subprocess.run(["icacls", str(self.key), *args], capture_output=True)
            else:
                self.key.chmod(0o600)
            r = load()
            if b"UNPROTECTED" in r.stderr:
                raise Refuse(f"{self.key} をほかのユーザーも読める状態です。自分だけが読めるように権限を直してください。")
        if r.returncode == 0:
            raise Refuse(f"{self.key} にパスフレーズがなく、AI も承認できてしまいます。"
                         f"`ssh-keygen -p -f \"{self.key}\"` で付けてから、やり直してください。")


def fingerprint(pub):
    """ssh-keygen -l と同じ形の指紋。"""
    raw = hashlib.sha256(base64.b64decode(pub.split()[1])).digest()
    return "SHA256:" + base64.b64encode(raw).decode().rstrip("=")


def at_terminal():
    if os.name != "nt":
        return sys.stdin.isatty()
    import ctypes  # Windows の isatty は、空の入力（NUL）でも True になる
    import msvcrt
    try:
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    except (OSError, ValueError):
        return False
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.c_ulong())))


def need_human():
    if not at_terminal():
        raise Refuse("これは人間だけの操作です。人間が自分の端末（Windows なら PowerShell か cmd）で実行してください。")


def violation_text(bad):
    lines = [f"■ rail/ が承認した姿と違います（{len(bad)} 件）。直るまで、検査も状態の更新も受け付けません。"]
    lines += [f"  {what}: {rel}" for what, rel in bad[:20]]
    if len(bad) > 20:
        lines.append(f"  … ほか {len(bad) - 20} 件")
    if any(what == "読めない" for what, _ in bad):
        lines.append("→ 読めないものは、無事かどうかを確かめられていません。開いているプログラムを閉じるか、権限を直してください。")
    if any(what != "読めない" for what, _ in bad):
        lines.append(f"→ 人間が同意した変更なら、何を変えたかを伝えて、人間に `{ME} approve` を頼んでください。")
        lines.append(f"→ 同意のない変更なら `{ME} restore` で戻してください（今の中身は退避します）。同じ変更を繰り返さないでください。")
    return "\n".join(lines)


# ---- 目標と状態 ----

def read_goals(rail):
    try:
        goals = tomllib.loads((rail.root / "rail/goals.toml").read_text("utf-8-sig")).get("goal", [])
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise Refuse(f"rail/goals.toml を読めません: {e}")
    if not isinstance(goals, list) or not goals:
        raise Refuse("rail/goals.toml に [[goal]] がありません。")
    seen = set()
    for g in goals:
        gid = g.get("id")
        if not isinstance(gid, str) or not re.fullmatch(r"[\w-]+", gid) or gid in seen:
            raise Refuse(f"目標の id が空か、使えない文字か、重複です: {gid!r}")
        seen.add(gid)
        extra = g.keys() - {"id", "goal", "done", "not_done", "decide", "check"}
        if extra:
            raise Refuse(f"{gid}: 知らない項目があります: {'、'.join(sorted(extra))}")
        if not isinstance(g.get("goal"), str) or not g["goal"].strip():
            raise Refuse(f"{gid}: goal（人間の言葉のままの目標）を書いてください。")
        for field in ("done", "not_done"):
            v = g.get(field)
            if not isinstance(v, list) or not v or not all(isinstance(x, str) and x.strip() for x in v):
                raise Refuse(f"{gid}: {field} に例を1つ以上書いてください。例がないと、言葉の解釈がずれます。")
        if "（ここに" in dump(g):
            raise Refuse(f"{gid}: ひな形の「（ここに…）」が残っています。")
        if g.get("decide") not in DECIDE:
            raise Refuse(f"{gid}: decide は {' / '.join(DECIDE)} のどれかです。")
        if g["decide"] == "human":
            if "check" in g:
                raise Refuse(f"{gid}: decide = \"human\" に check は要りません。使うなら \"auto+human\" にしてください。")
            continue
        try:
            words = shlex.split(g.get("check", ""))
        except (ValueError, AttributeError, TypeError) as e:
            raise Refuse(f"{gid}: check を読めません: {e}")
        inside = [w for w in words if w.startswith("rail/")]
        if not any(w.startswith("rail/checks/") for w in inside):
            raise Refuse(f"{gid}: check は rail/checks/ の検査コードを動かすコマンドにしてください。")
        for w in inside:
            if not (rail.root / w).exists():
                raise Refuse(f"{gid}: {w} がありません。")
    return goals


def check_key(goal, files):
    """目標、検査コード、評価データのどれかが変われば、前の検査結果は引き継がない。"""
    return digest([goal, {k: v for k, v in files.items() if k.startswith(("rail/checks/", "rail/data/"))}])


def run_check(rail, goal):
    """(記録する結果, 画面に出す出力の終わり)"""
    cmd = shlex.split(goal["check"])
    if cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
    else:
        local = rail.root / cmd[0]
        cmd[0] = str(local) if "/" in cmd[0] and local.exists() else shutil.which(cmd[0]) or cmd[0]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        r = subprocess.run(cmd, cwd=rail.root, env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, code = r.stdout.decode("utf-8", "replace"), r.returncode
    except OSError as e:
        out, code = f"起動できません: {e}", -1
    found = dict(re.findall(r"^(score|answer)=(.*?)\s*$", out, re.M))
    result = {"ok": code == 0, "score": found.get("score"), "answer": found.get("answer")}
    return result, [clean(x)[:300] for x in out.splitlines()[-8:]]


def result_text(e):
    out = "合格" if e["ok"] else "不合格"
    if e["answer"] is not None:
        out += f"、答え {e['answer']}"
    if e["score"] is not None:
        out += f"、数値 {e['score']}"
    return out


class View:
    """署名済みの承認と記録から、目標の今の状態を組み立てる。"""

    def __init__(self, st, events, signed):
        self.st, self.events = st, list(enumerate(events))
        self.rejects = [e for _, e in signed if e["event"] == "reject"]
        self.decisions = {e["goal"]: (i, e) for i, e in signed if e["event"] in ("accept", "reject")}
        self.answers = {e["question"]: e["text"] for _, e in signed if e["event"] == "answer"}
        self.questions = {e["question"]: e for _, e in self.events if e["event"] == "ask"}

    def goal(self, gid):
        for g in self.st["goals"]:
            if g["id"] == gid:
                return g
        raise Refuse(f"目標 {gid} はありません。ある目標: {'、'.join(g['id'] for g in self.st['goals'])}")

    def results(self, goal):
        key = check_key(goal, self.st["files"])
        return [(i, e) for i, e in self.events if e["event"] == "check" and e["goal"] == goal["id"] and e["key"] == key]

    def decision(self, goal):
        """(順番, 記録)。目標の書き方が変わったら「認める」は無効になるが、「戻す」は残る。"""
        at, d = self.decisions.get(goal["id"], (-1, None))
        return (at, d) if d and (d["event"] == "reject" or d["goal_hash"] == digest(goal)) else (-1, None)

    def open_questions(self, gid):
        return [q for q, e in self.questions.items() if e["goal"] == gid and q not in self.answers]

    def status(self, goal):
        base = self._base(goal)
        return HELD if base == UNMET and self.open_questions(goal["id"]) else base

    def _base(self, goal):
        at, d = self.decision(goal)
        accepted = d and d["event"] == "accept"
        asked = [i for i, e in self.events if e["event"] == "review" and e["goal"] == goal["id"]
                 and e["goal_hash"] == digest(goal)]
        again = bool(asked) and (not d or asked[-1] > at)
        if goal["decide"] == "human":
            if accepted:
                return ACHIEVED
            return WAITING if again else UNMET
        results = self.results(goal)
        if not results or not results[-1][1]["ok"]:
            return UNMET
        if goal["decide"] == "auto":
            return ACHIEVED
        if accepted:  # 認めた後に一度でも不合格になったら、もう一度見てもらう
            broke = any(e["event"] == "check" and e["goal"] == goal["id"] and not e["ok"]
                        for i, e in self.events if i > at)
            return WAITING if broke else ACHIEVED
        return WAITING if not d or again else UNMET

    def open_goals(self):
        return [g["id"] for g in self.st["goals"] if self.status(g) == UNMET]

    def text(self):
        goals = self.st["goals"]
        done = sum(self.status(g) == ACHIEVED for g in goals)
        out = [f"全体: {'すべて達成' if done == len(goals) else '未達あり'}（達成 {done}/{len(goals)}）"]
        for g in goals:
            s = self.status(g)
            out.append(f"\n[{s}] {g['id']} {g['goal']}（決め方: {DECIDE[g['decide']]}）")
            if s != ACHIEVED:
                out.append("    これなら達成: " + " / ".join(g["done"]))
                out.append("    これは違う: " + " / ".join(g["not_done"]))
            out += ["    " + x for x in self._progress(g, s)]
            back = [e for e in self.rejects if e["goal"] == g["id"] and s != ACHIEVED]
            out += [f"    人間が未達に戻した理由（{when(e)}）: {e['reason']}" for e in back]
            if back and s == UNMET:
                out.append(f"    → 直したら `{ME} review {g['id']} \"直した内容\"` で、もう一度確認を頼む")
            if s == WAITING:
                notes = [e["text"] for _, e in self.events if e["event"] == "review" and e["goal"] == g["id"]]
                out += [f"    確認の依頼: {notes[-1]}"] if notes else []
                out.append(f"    → 人間が確かめて `{ME} accept {g['id']}` か `{ME} reject {g['id']} \"理由\"`")
            for q, e in self.questions.items():
                if e["goal"] == g["id"]:
                    a = self.answers.get(q)
                    out.append(f"    質問 {q}: {e['text']}")
                    out.append(f"      回答: {a}" if a is not None else f"      未回答 → 人間が `{ME} answer {q} \"回答\"`")
        if done < len(goals):
            can = self.open_goals()
            out.append(f"\n進められる目標: {'、'.join(can)}" if can else "\n進められる目標はありません。人間の返事を待って止まってください。")
        return "\n".join(out)

    def _progress(self, goal, status):
        if goal["decide"] == "human":
            asked = any(e["event"] == "review" and e["goal"] == goal["id"] for _, e in self.events)
            return [] if asked or status == ACHIEVED else ["⚠ まだ一度も、人間に確認を頼んでいない"]
        rs = [e for _, e in self.events if e["event"] == "check" and e["goal"] == goal["id"]]
        if not rs:
            return []
        shape = [(e["ok"], e["score"], e["answer"]) for e in rs]
        moved = [when(rs[i]) for i in range(1, len(rs)) if shape[i] != shape[i - 1]]
        line = f"検査: {result_text(rs[-1])}（{len(rs)} 回検査"
        if moved:
            first = rs[0]["score"]
            line += f"、最初の数値 {first}" if first is not None else ""
            line += f"、最後に動いたのは {moved[-1]}"
        out = [line + "）"]
        if status != ACHIEVED and not moved:
            out.append(f"⚠ {len(rs)} 回検査して、一度も結果が動いていない" if len(rs) > 1 else "⚠ 承認のとき以外、一度も検査していない")
        return out


def view(rail, st):
    events = rail.events()
    return View(st, events, rail.signed(events))


# ---- AI も使うコマンド ----

def check_goals(rail, st, goals):
    """検査して記録する。検査コードが rail/ を壊したら、その結果は記録しない。"""
    out = {}
    for g in goals:
        print(f"{g['id']} を検査しています…", flush=True)
        r, tail = run_check(rail, g)
        out[g["id"]] = r
        rail.guard(st)
        rail.record("check", goal=g["id"], key=check_key(g, st["files"]), **r)
        print(f"  {result_text(r)}")
        if not r["ok"]:
            print("\n".join("    | " + x for x in tail))
    return out


def check_all(rail, st):
    rail.guard(st)
    check_goals(rail, st, [g for g in st["goals"] if "check" in g])


PREMISE_HEAD = (
    "# 運用前提\n\n"
    "<!-- 開発者からの運用前提（使える計算資源、サブエージェントの分け方、触ってはいけない場所など）。\n"
    "     AGENTS.md や計画メモ・AI のメモリと食い違う場合は、このファイルを正とする。\n"
    "     承認の後は、人間の承認なしに変えられない。空のままでよい。 -->\n"
)


def premise_text(rail):
    """rail/PREMISE.md から、ひな形の注釈と見出しを除いた本文を返す。空なら ""。"""
    p = rail.root / "rail/PREMISE.md"
    if not p.is_file():
        return ""
    try:
        text = p.read_text("utf-8-sig")
    except OSError:
        return ""
    body = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    lines = [x for x in body.splitlines() if x.strip() and x.strip() != "# 運用前提"]
    return "\n".join(lines).strip()


def premise_note(rail):
    return "\n※ 運用前提あり: rail/PREMISE.md（未読なら確認。AGENTS.md やメモより優先）" if premise_text(rail) else ""


def cmd_status(rail, a):
    st = rail.state()
    print(view(rail, st).text() + premise_note(rail))
    bad = rail.problems(st)
    if bad:
        raise Refuse("\n" + violation_text(bad), 3)


def cmd_check(rail, a):
    st = rail.state()
    check_all(rail, st)
    v = view(rail, st)
    print("\n" + v.text() + premise_note(rail))
    if any(v.status(g) != ACHIEVED for g in st["goals"]):
        raise SystemExit(1)


def cmd_ask(rail, a):
    st = rail.state()
    rail.guard(st)
    view(rail, st).goal(a.goal)
    with rail.lock():
        n = sum(e["event"] == "ask" for e in rail._known().get(rail.writer(), {}).values()) + 1
        qid = f"Q{rail.writer()}-{n}"  # ほかの PC の質問と番号がぶつからないように
        rail._append(rail.stamp("ask", {"question": qid, "goal": a.goal, "text": a.text}))
    v = view(rail, st)
    can = v.open_goals()
    print(f"{qid} を残しました。{a.goal} は「{v.status(v.goal(a.goal))}」です。")
    print(f"待たずに進められる目標: {'、'.join(can)}" if can else "ほかに進められる目標はありません。ここで止まってください。")
    if note := premise_note(rail):
        print(note.lstrip("\n"))


def cmd_review(rail, a):
    st = rail.state()
    rail.guard(st)
    goal = view(rail, st).goal(a.goal)
    if goal["decide"] == "auto":
        raise Refuse(f"{a.goal} は検査コードだけで決まります。確認を頼む必要はありません。")
    if "check" in goal and not check_goals(rail, st, [goal])[a.goal]["ok"]:
        raise Refuse("検査に合格していないので、まだ確認は頼めません。", 1)
    rail.record("review", goal=a.goal, goal_hash=digest(goal), text=a.text)
    print(f"確認の依頼を残しました。{a.goal} は「{view(rail, st).status(goal)}」です。")
    if note := premise_note(rail):
        print(note.lstrip("\n"))


def cmd_restore(rail, a):
    st = rail.state()
    bad = rail.problems(st)
    if not bad:
        print("rail/ は承認した姿のままです。戻すものはありません。")
        return
    aside = rail.home / "displaced" / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    failed = []
    for what, rel in bad:
        if what == "読めない":
            failed.append((rel, "読めない"))
            continue
        try:
            fid = st["files"].get(rel)
            if fid and (not rail.blob(fid).exists() or file_id(rail.blob(fid)) != fid):
                failed.append((rel, "控えがない"))
                continue
            rail.move_aside(rel, aside)
            if fid:
                for up in reversed(Path(rel).parents):  # フォルダの場所にファイルやリンクがあればどける
                    here = rail.root / up
                    if here != rail.root and os.path.lexists(here) and (here.is_symlink() or not here.is_dir()):
                        rail.move_aside(up.as_posix(), aside)
                (rail.root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(rail.blob(fid), rail.root / rel)
        except OSError as e:
            failed.append((rel, str(e)))
    print(f"rail/ への変更を {len(bad) - len(failed)} 件、承認した姿に戻しました。")
    if aside.exists():
        print(f"戻す前の中身: {aside}")
    print(f"rail/ を変えるときは、先に人間に聞いて同意を得てから書き換え、`{ME} approve` を頼んでください。")
    if failed:
        raise Refuse("戻せなかったもの:\n" + "\n".join(f"  {r}（{why}）" for r, why in failed), 3)


def cmd_loop(rail, a):
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or a.rounds < 1:
        raise Refuse("`loop --rounds 5 -- <AI のコマンド>` の形で、回数とコマンドを書いてください。")
    exe = shutil.which(cmd[0])
    if not exe:
        raise Refuse(f"{cmd[0]} が見つかりません。")

    def look():
        """(AI に渡す状態, 続けるか)。rail/ が壊れていれば、検査せずに直し方を渡す。"""
        st = rail.state()
        try:
            check_all(rail, st)
        except Refuse as e:
            v = view(rail, st)
            return f"{e}\n\n{v.text()}", bool(v.open_goals())
        v = view(rail, st)
        return v.text(), bool(v.open_goals())

    text, go = look()
    for n in range(1, a.rounds + 1):
        if not go:
            break
        print(f"\n--- {n}/{a.rounds} 回目 ---", flush=True)
        read = "rail/RULES.md と rail/PREMISE.md を読み" if premise_text(rail) else "rail/RULES.md を読み"
        prompt = f"{read}、進められる目標の研究を続けてください。今の状態:\n\n{text}{premise_note(rail)}\n"
        if a.say:
            prompt += f"\n人間からの指示: {a.say}\n"
        given = any("{status}" in x for x in cmd)
        subprocess.run([exe] + [x.replace("{status}", prompt) for x in cmd[1:]], cwd=rail.root,
                           **({"stdin": subprocess.DEVNULL} if given else {"input": prompt.encode()}))
        rail.sync_log()
        text, go = look()
    print("\n" + text)
    print("\n進められる目標がないので終わりました。" if not go else f"\n{a.rounds} 回で終わりました。")


# ---- 人間だけのコマンド ----

def show_text(rail, old, new):
    """控えどうしを比べて出す。表示の後で作業フォルダが変わっても、署名するのは表示した中身。"""
    sides = []
    for fid in (old, new):
        path = rail.blob(fid) if fid else None
        if path and (path.stat().st_size > BIG or b"\0" in path.read_bytes()):
            print("    （文章ではないか、大きすぎるので、中身は出せません）")
            return
        sides.append(path.read_text("utf-8", "replace").splitlines() if path else [])
    lines = difflib.unified_diff(*sides, "承認済み", "今", lineterm="") if old else sides[1]
    for line in lines:
        print("    | " + line)


def show_goal(g):
    print(f"\n{g['id']} {g['goal']}")
    print(f"  決め方: {DECIDE[g['decide']]}")
    print("  これなら達成: " + " / ".join(g["done"]))
    print("  これは違う: " + " / ".join(g["not_done"]))


def cmd_approve(rail, a):
    need_human()
    goals = read_goals(rail)
    rail.ensure_key()
    events = rail.events()
    signer, mine = rail.signer(events), rail.local_key()
    if signer and signer != mine:
        print(f"■ この研究の承認者（{fingerprint(signer)}）とは別の鍵です。続けると、この PC では承認者があなたの鍵に変わり、\n"
              "  前の承認者が認めた達成と、質問への回答は引き継がれません。")
    old = rail.state() if signer == mine and signer else None
    files = rail.scan()
    odd = [f"  {r}（{'リンク' if v == 'link' else '読めない'}）" for r, v in files.items() if v in ("link", "unreadable")]
    if odd:
        raise Refuse("rail/ には、読める普通のファイルだけを置いてください:\n" + "\n".join(odd))
    last = [e["id"] for e in events if e["event"] == "approve"][-1:]
    if old and old["files"] == files and last == [old["id"]]:
        print("前の承認から変わっていません。")
        return

    print("検査コードを流しています…", flush=True)
    results = {g["id"]: run_check(rail, g) for g in goals if "check" in g}
    if rail.scan() != files:
        raise Refuse("検査の間に rail/ が変わりました。検査コードは rail/ に書き込まないようにしてください。")
    # 別の PC に写した研究もあるので、記録に残っている目標は「新しい目標」とみなさない
    known = {x for e in events if e["event"] == "approve" for x in [g["id"] for g in e["goals"]]}
    early = [gid for gid, (r, _) in results.items() if r["ok"] and gid not in known]
    if early:
        raise Refuse(f"研究を始める前なのに検査に合格しています: {'、'.join(early)}。"
                     "目標に届いたかを確かめられていないので、検査コードを直してください。")
    rail.keep(files)

    print("\n== 目標 ==")
    for g in goals:
        show_goal(g)
        if g["id"] in results:
            r, tail = results[g["id"]]
            print(f"  検査: {g['check']} → 今は{result_text(r)}")
            if r["ok"]:
                print("  ■ 今の時点で合格しています。承認すると、" +
                      ("すぐ達成になります。" if g["decide"] == "auto" else "人間の確認へ進みます。"))
            print("\n".join("    | " + x for x in tail))
    for g in old["goals"] if old else []:
        if g["id"] not in [x["id"] for x in goals]:
            print(f"\n■ なくなる目標: {g['id']} {g['goal']}")
    before = old["files"] if old else {}
    if old:
        print("\n== 前の承認との違い ==")
    else:
        size = sum((rail.root / r).stat().st_size for r in files)
        print(f"\n== 最初の承認 ==\nrail/ の {len(files)} ファイル（{size:,} バイト）を守ります。控えは {rail.home} に取りました。")
    for rel in sorted(before.keys() | files.keys()):
        was, is_ = before.get(rel), files.get(rel)
        if was == is_:
            continue
        print(f"{'変更' if was and is_ else '追加' if is_ else '削除'}: {rel}")
        if (old and is_) or rel.startswith("rail/checks/") or (rel == "rail/PREMISE.md" and premise_text(rail)):
            show_text(rail, was, is_)

    print("\n== 承認の前に見ること ==\n"
          "1. 「これは違う」の例が、この検査で不合格になるか（検査コードの間違いで落ちているだけではないか）\n"
          "2. 点数を検査コードが自分で測っているか。rail/ の外に書かれた点数や合否を信じていないか\n"
          "3. 評価用のデータと正解が rail/data/ にあるか\n"
          "4. 問いの研究なら、答えを出す条件（比べる対象、回数、データ量）が足りているか")

    rail.sign("approve", files=files, goals=goals)
    write_atomic(rail.home / "signer", mine.encode())
    for g in goals:
        if g["id"] in results:
            rail.record("check", goal=g["id"], key=check_key(g, files), **results[g["id"]][0])
    rail.problems(rail.state())
    print("承認しました。")


def decide(rail, gid, ok, reason):
    rail.need_signer()
    st = rail.state()
    rail.guard(st)
    v = view(rail, st)
    goal = v.goal(gid)
    if goal["decide"] == "auto":
        raise Refuse(f"{gid} は検査コードだけで決まります。結果がおかしいなら、検査コードか決め方を直して `{ME} approve` してください。")
    show_goal(goal)
    if ok and "check" in goal and not check_goals(rail, st, [goal])[gid]["ok"]:
        raise Refuse("今の検査に合格していないので、達成にできません。", 1)
    print(f"\n{gid} を{'達成にします' if ok else f'未達に戻します。理由: {reason}'}。")
    rail.sign("accept" if ok else "reject", goal=gid, goal_hash=digest(goal), reason=reason)
    print(f"[{view(rail, st).status(goal)}] {gid}")


def cmd_accept(rail, a):
    decide(rail, a.goal, True, None)


def cmd_reject(rail, a):
    decide(rail, a.goal, False, a.reason)


def cmd_answer(rail, a):
    rail.need_signer()
    st = rail.state()
    rail.guard(st)
    q = view(rail, st).questions.get(a.question)
    if not q:
        raise Refuse(f"質問 {a.question} はありません。")
    print(f"{a.question}（{q['goal']}）{q['text']}\n回答: {a.text}")
    rail.sign("answer", question=a.question, text=a.text)
    print("回答を残しました。")


# ---- 入口 ----

def text_arg(s):
    if not s.strip():
        raise argparse.ArgumentTypeError("空にはできません")
    return s


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    here = Path(__file__).resolve().parent
    copy = here / "root"  # ~/.rail の控えから動かしたとき
    root = copy.read_text("utf-8") if copy.exists() else here.parent
    p = argparse.ArgumentParser(prog="rail", description="守るのは rail/ の中だけ。外は全部自由。端末で引数なしに動かすと、画面が開く。")
    sub = p.add_subparsers(dest="name", required=True)
    commands = [
        ("status", cmd_status, "目標の状態を出す", []),
        ("check", cmd_check, "全目標を検査して、結果を残す（すべて達成なら終了コード 0）", []),
        ("ask", cmd_ask, "人間への質問を残し、その目標を保留にする", ["goal", "text"]),
        ("review", cmd_review, "人間に確認を頼む", ["goal", "text"]),
        ("restore", cmd_restore, "rail/ を承認した姿に戻す", []),
        ("loop", cmd_loop, "AI を外から繰り返し起動する", None),
        ("approve", cmd_approve, "【人間】rail/ の変更を、差分を見て承認する", []),
        ("accept", cmd_accept, "【人間】目標を達成と認める", ["goal"]),
        ("reject", cmd_reject, "【人間】理由を付けて未達に戻す", ["goal", "reason"]),
        ("answer", cmd_answer, "【人間】質問に答える", ["question", "text"]),
    ]
    for name, fn, text, args in commands:
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        if args is None:
            s.add_argument("--rounds", type=int, required=True, help="最大の回数")
            s.add_argument("--say", help="AI への指示")
            s.add_argument("command", nargs=argparse.REMAINDER)
        for x in args or []:
            s.add_argument(x, type=text_arg)
    rail = Rail(root)
    if len(sys.argv) == 1 and not copy.exists() and at_terminal() and sys.stdout.isatty():
        sys.dont_write_bytecode = True
        import tui
        raise SystemExit(tui.main(argparse.Namespace(**globals()), rail))
    a = p.parse_args()
    try:
        rail.sync_log()
        a.fn(rail, a)
    except Refuse as e:
        print(e)
        raise SystemExit(e.code)
    except OSError as e:
        print(f"ファイルを読み書きできません: {e}\nAI のサンドボックスの中なら、{rail.home.parent} への書き込みを許可してください。")
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("\n中断しました。")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
