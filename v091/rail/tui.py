"""人間のための画面。`python rail/rail.py` を端末で引数なしに動かすと開く。

判定、検査、署名はすべて rail.py のコマンドを呼ぶ。ここにあるのは見せ方とキーだけ。
"""
import argparse
import codecs
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import unicodedata

core = None  # rail.py の中身
QUIT = "quit"
TRUECOLOR = os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit")
# (256-color, truecolor) — ink & paper の静かなミニマリズム（無彩色の濃淡＋最小限の意味色）
PALETTE = {
    "bold": ("1", "1"),
    "ink": ("38;5;255", "38;2;242;242;242"),
    "sub": ("38;5;248", "38;2;166;166;166"),
    "dim": ("38;5;244", "38;2;122;122;122"),
    "muted": ("38;5;241", "38;2;102;102;102"),
    "border": ("38;5;236", "38;2;48;48;48"),
    "rev": ("48;5;235;38;5;255;1", "48;2;34;34;34;38;2;246;246;246;1"),
    "panel": ("38;5;252", "38;2;216;216;216"),
    "panel_head": ("38;5;243", "38;2;118;118;118"),
    "code_bg": ("48;5;234;38;5;250", "48;2;23;23;23;38;2;204;204;204"),
    "bar": ("38;5;244", "38;2;126;126;126"),
    "bar_brand": ("38;5;255;1", "38;2;242;242;242;1"),
    "key": ("38;5;252", "38;2;210;210;210"),
    "btn": ("48;5;235;38;5;248", "48;2;30;30;30;38;2;168;168;168"),
    "btn_sel": ("48;5;254;38;5;232;1", "48;2;238;238;238;38;2;17;17;17;1"),
    # 意味のある最小限の色（彩度を抑えた静かなトーン）
    "red": ("38;5;174", "38;2;212;130;130"),
    "green": ("38;5;108", "38;2;134;193;150"),
    "yellow": ("38;5;180", "38;2;212;184;122"),
    "magenta": ("38;5;255;1", "38;2;242;242;242;1"),
    "cyan": ("38;5;250", "38;2;196;196;196"),
    "accent": ("38;5;254", "38;2;232;232;232"),
}
PRESETS = {  # 対話は最後に、自走は標準入力で、AI への言葉を渡す
    "claude": ("claude", "claude -p --permission-mode auto"),
    "codex": ("codex --add-dir {home}", "codex exec --sandbox workspace-write --add-dir {home} -"),
}


# ---- 文字の幅と色 ----

def width(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def fit(text, cols):
    """cols に収まるように切る。"""
    if width(text) <= cols:
        return text
    out = ""
    for c in text:
        if width(out + c) > cols - 2:
            break
        out += c
    return out + ".."


def wrap(text, cols):
    """折り返す。続きの行は、元の行と同じだけ字下げする。"""
    indent = re.match(r" *", text)[0][:cols // 2]
    out, line = [], ""
    for c in text:
        if width(line + c) > cols:
            out.append(line)
            line = indent + c.lstrip()
        else:
            line += c
    return out + [line]


LOGO = (
    "█▀█ ▄▀█ █ █   █▀▀ █▀▀ ▄▀█ █▀█ █▀▀ █ █",
    "█▀▄ █▀█ █ █   ▀▀█ █▀▀ █▀█ █▀▄ █   █▀█",
    "▀ ▀ ▀ ▀ ▀ ▀▀▀ ▀▀▀ ▀▀▀ ▀ ▀ ▀ ▀ ▀▀▀ ▀ ▀",
)
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
GRAD_STOPS = ((240, 240, 240), (168, 168, 168), (112, 112, 112))
GRAD_256 = (254, 251, 248, 245, 243)


def gradient(text, stops=GRAD_STOPS, bg=None):
    """oh-my-logo 風の横グラデーション。NO_COLOR なら太字のみ。"""
    if os.environ.get("NO_COLOR"):
        return f"\x1b[1m{text}\x1b[0m"
    n = max(len(text) - 1, 1)
    bg_code = f"48;2;{bg[0]};{bg[1]};{bg[2]};" if (bg and TRUECOLOR) else (f"48;5;{bg};" if isinstance(bg, int) else "")
    out = []
    for i, ch in enumerate(text):
        if ch == " ":
            out.append(f"\x1b[{bg_code[:-1]}m \x1b[0m" if bg_code else " ")
            continue
        t = i / n
        if TRUECOLOR:
            seg = t * (len(stops) - 1)
            idx = min(int(seg), len(stops) - 2)
            f = seg - idx
            r = round(stops[idx][0] + (stops[idx + 1][0] - stops[idx][0]) * f)
            g = round(stops[idx][1] + (stops[idx + 1][1] - stops[idx][1]) * f)
            b = round(stops[idx][2] + (stops[idx + 1][2] - stops[idx][2]) * f)
            out.append(f"\x1b[{bg_code}38;2;{r};{g};{b};1m{ch}\x1b[0m")
        else:
            c256 = GRAD_256[min(int(t * len(GRAD_256)), len(GRAD_256) - 1)]
            out.append(f"\x1b[{bg_code}38;5;{c256};1m{ch}\x1b[0m")
    return "".join(out)


def pad(text, cols):
    t = fit(text, cols)
    return t + " " * max(0, cols - width(t))


def paint(text, style):
    if not style:
        return text
    no_color = bool(os.environ.get("NO_COLOR"))
    codes = []
    for s in style.split():
        if no_color:
            if s == "bold":
                codes.append("1")
            elif s in ("dim", "muted", "border", "code_num"):
                codes.append("2")
            elif s in ("rev", "btn_sel"):
                codes.append("7")
        elif s in PALETTE:
            codes.append(PALETTE[s][1 if TRUECOLOR else 0])
    return f"\x1b[{';'.join(codes)}m{text}\x1b[0m" if codes else text


# ---- 端末とキー ----

class Terminal:
    """キーは名前（"up" など）か、打たれた1文字で返す。知らないキーは "" にして、ほかのキーに化けさせない。"""

    CTRL = {1: "home", 3: "ctrl-c", 5: "end", 8: "backspace", 9: "tab", 10: "enter", 13: "enter", 21: "clear", 27: "esc", 127: "backspace"}
    FINAL = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end", "Z": "shift-tab"}
    TILDE = {"1": "home", "7": "home", "4": "end", "8": "end", "3": "delete", "5": "pgup", "6": "pgdn"}

    def __init__(self):
        self.out, self.buf, self.pasted, self.last, self.on = sys.stdout, b"", "", None, False
        self.nt = os.name == "nt"
        self.fd = sys.stdin.fileno()
        if self.nt:
            import ctypes
            import msvcrt
            self.ct, self.k32, self.utf16 = ctypes, ctypes.windll.kernel32, codecs.getincrementaldecoder("utf-16-le")("ignore")
            self.handles = [ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno())) for f in (sys.stdin, self.out)]
            self.modes = []
            for h in self.handles:
                m = ctypes.c_ulong()
                self.k32.GetConsoleMode(h, ctypes.byref(m))
                self.modes.append(m.value)
        else:
            import termios
            self.tc = termios
            self.cooked = termios.tcgetattr(self.fd)

    def mode(self, name):
        """screen: キーを全部受け取る / busy: 同じ画面のまま Ctrl+C で止められる / shell: 普通の端末に戻す"""
        if self.nt:
            # 0x200: キーを Linux と同じ信号で受け取る / 1: Ctrl+C で止められる / 0xE0: 選択や貼り付けの設定は残す
            keys = self.modes[0] & 0xE0 | 0x200 | (name == "busy")
            self.k32.SetConsoleMode(self.handles[0], self.modes[0] if name == "shell" else keys)
            self.k32.SetConsoleMode(self.handles[1], self.modes[1] | (0 if name == "shell" else 4))
        else:
            t = self.tc
            new = [x[:] if isinstance(x, list) else x for x in self.cooked]
            if name != "shell":
                new[0] &= ~(t.ICRNL | t.IXON | t.INLCR | t.IGNCR)
                new[3] &= ~(t.ICANON | t.ECHO | t.IEXTEN | (0 if name == "busy" else t.ISIG))
                new[6][t.VMIN], new[6][t.VTIME] = 1, 0
            t.tcsetattr(self.fd, t.TCSADRAIN, new)
        self.forget_keys()

    def forget_keys(self):
        """待っている間に打たれたキーを捨てる。戻った画面で勝手に動かさないため。"""
        self.buf = b""
        if self.nt:
            self.k32.FlushConsoleInputBuffer(self.handles[0])
        else:
            self.tc.tcflush(self.fd, self.tc.TCIFLUSH)

    def enter(self):
        self.mode("screen")
        self.out.write("\x1b[?1049h\x1b[?7l\x1b[?2004h\x1b[2J")
        self.out.flush()
        self.last, self.on = None, True

    def leave(self):
        if not self.on:
            return
        self.on = False
        self.out.write("\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[0m\x1b[?1049l")
        self.out.flush()
        self.mode("shell")

    def draw(self, parts, cursor=None):
        """parts は (行, 桁, 文字)。cursor があれば、そこで文字を打つ（日本語の変換候補もそこに出る）。"""
        text = "\x1b[?25l" + "".join(f"\x1b[{r + 1};{c + 1}H{s}\x1b[K" for r, c, s in parts) + "\x1b[J"
        if cursor:
            text += f"\x1b[{cursor[0] + 1};{cursor[1] + 1}H\x1b[?25h"
        if text != self.last:
            self.out.write(text)
            self.out.flush()
            self.last = text

    def _fill(self, timeout):
        if self.nt:
            return self._fill_nt(timeout)
        import select
        if not select.select([self.fd], [], [], timeout)[0]:
            return False
        data = os.read(self.fd, 4096)
        if not data:
            raise EOFError
        self.buf += data
        return True

    def _fill_nt(self, timeout):
        """Windows の端末から、キーの信号を読む。msvcrt は日本語の後の Enter や Shift+Tab を取りこぼす。"""
        ct = self.ct
        records, count, had = (ct.c_ushort * 10 * 64)(), ct.c_ulong(), len(self.buf)
        end = time.monotonic() + timeout
        while (left := end - time.monotonic()) > 0:
            if self.k32.WaitForSingleObject(self.handles[0], int(left * 1000)):
                return False
            if not self.k32.ReadConsoleInputW(self.handles[0], records, 64, ct.byref(count)):
                raise EOFError
            for kind, _, down, _, repeat, vk, _, char, *_ in records[:count.value]:
                if kind == 1 and char and (down or vk == 0x12):  # 0x12: Alt を離したときに届く文字
                    self.buf += self.utf16.decode(char.to_bytes(2, "little") * max(repeat, 1)).encode()
            if len(self.buf) > had:
                return True
        return False

    def _take(self, n):
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def key(self, timeout):
        size, end = shutil.get_terminal_size(), time.monotonic() + timeout
        while not self.buf and not self._fill(0.2):
            if time.monotonic() > end or shutil.get_terminal_size() != size:
                self.last = None  # 大きさが変わって乱れた画面も、次で描き直す
                return None
        b = self.buf[0]
        if b == 27:
            return self._escape()
        if b < 32 or b == 127:
            return self.CTRL.get(self._take(1)[0], "")
        n = 1 if b < 0xC0 else 2 if b < 0xE0 else 3 if b < 0xF0 else 4
        while len(self.buf) < n and self._fill(0.3):
            pass
        return self._take(n).decode("utf-8", "ignore")

    def _escape(self):
        if len(self.buf) == 1 and not self._fill(0.05) or self.buf[1] == 27:
            self._take(1)
            return "esc"
        if self.buf[1] not in b"[O":
            self._take(2)  # Alt + 文字
            return ""
        while not (m := re.match(rb"\x1b(?:O.|\[\[.|\[([0-?]*)[ -/]*([@-Z\\-~]))", self.buf, re.S)):
            if not self._fill(0.3):
                self.buf = b""
                return ""
        seq = self._take(m.end()).decode("latin-1")
        if seq == "\x1b[200~":
            while b"\x1b[201~" not in self.buf and self._fill(1):
                pass
            body, _, self.buf = self.buf.partition(b"\x1b[201~")
            self.pasted = body.decode("utf-8", "ignore")
            return "paste"
        if seq[-1] == "~":
            return self.TILDE.get(seq[2:-1].split(";")[0], "")
        return "" if seq.startswith("\x1b[[") else self.FINAL.get(seq[-1], "")


class Item:
    def __init__(self, key, label, act=None, detail=(), style="", head=None):
        self.key, self.label, self.act, self.detail, self.style, self.head = key, label, act, detail, style, head


class Busy(io.StringIO):
    """コマンドの出力を受け取り、動いている間の画面に出す。"""

    def __init__(self, ui, title):
        super().__init__()
        self.ui, self.title, self.shown, self.drawn = ui, title, 0, 0.0

    def write(self, text):
        n = super().write(text)
        now = time.monotonic()
        if "\n" in text and now - self.drawn >= 0.05:
            self.drawn = now
            self.ui.busy_screen(self.title, self.getvalue())
        return n

    def unseen(self):
        text, self.shown = self.getvalue()[self.shown:], len(self.getvalue())
        return text


class UI:
    def __init__(self, rail):
        self.rail, self.term = rail, Terminal()
        self.at, self.drafts, self.notice, self.mark = {}, {}, "", None
        self.config = rail.home / "ui.json"

    # ---- 部品 ----

    def size(self):
        s = shutil.get_terminal_size()
        return s.lines, s.columns

    def frame(self, title, keys):
        """静かな見出しと、下のキー案内。"""
        rows, cols = self.size()
        head = paint(" " + fit(title, max(cols - 2, 0)), "bar_brand")
        rule = paint("─" * cols, "border")
        if isinstance(keys, (list, tuple)):
            used, foot = 1, " "
            for k, desc in keys:
                label = f" {desc}   "
                need = width(k) + width(label)
                if used + need > cols:
                    break
                foot += paint(k, "key") + paint(label, "muted")
                used += need
        else:
            foot = paint(" " + fit(keys, max(cols - 2, 0)), "muted")
        return [(0, 0, head), (1, 0, rule), (rows - 1, 0, foot)]

    def lines(self, text, cols):
        out = []
        for line in text:
            body, style = line if isinstance(line, tuple) else (line, "")
            for x in body.split("\n"):
                out += [(y, style) for y in wrap(core.clean(x.expandtabs(4)), cols)]
        return out

    def menu(self, name, build, hero=None):
        """build() は (見出し, 項目)。選んだ項目を返す。戻るなら None。"""
        scroll, shown = 0, None
        title, items = build()
        self.mark = self.changes()
        while True:
            keys = [i.key for i in items]
            pos = keys.index(self.at[name]) if self.at.get(name) in keys else 0
            self.at[name] = keys[pos]
            if shown != keys[pos]:
                scroll, shown = 0, keys[pos]
            rows, cols = self.size()
            home = name == "home"
            hints = [("↑↓", "選ぶ"), ("Enter/→", "開く")]
            if not home:
                hints.append(("Esc/←", "戻る"))
            hints += [("PgUp/PgDn", "説明を送る"), ("?", "説明"), ("q", "終了" if home else "戻る")]
            parts = self.frame(title, hints)
            start = 2
            if hero and rows >= 22 and cols >= 78:
                hlines = hero(cols)
                for idx, h in enumerate(hlines):
                    parts.append((start + idx, 0, h))
                parts.append((start + len(hlines), 0, paint("─" * cols, "border")))
                start += len(hlines) + 1
            table, here = [], 0
            for i, item in enumerate(items):
                if item.head:
                    table += [("", "")] * bool(table) + [("  " + item.head, "panel_head")]
                if i == pos:
                    here = len(table)
                row_style = ("rev " + item.style).strip() if i == pos else item.style
                table.append(((" > " if i == pos else "   ") + core.clean(item.label), row_style))
            body = max(rows - start - 2, 1)
            wide = cols >= 96
            left = min(max(cols * 2 // 5, 36), 56) if wide else cols
            high = body if wide else min(len(table), max(body // 2, body - 8))
            top = max(0, min(here - high // 2, len(table) - high))
            for r, (text, style) in enumerate(table[top:top + high]):
                shown_text = pad(text, left) if "rev" in style.split() else fit(text, left)
                parts.append((start + r, 0, paint(shown_text, style)))
            if wide:
                for r in range(max(rows - start - 1, 0)):
                    parts.append((start + r, left, paint("│", "border")))
                y, x = start, left + 2
            else:
                if start + high < rows - 1:
                    parts.append((start + high, 0, paint("─" * cols, "border")))
                y, x = start + high + 1, 1
            room = rows - 2 - y
            rw = max(cols - x - 1, 1)
            detail = self.lines(items[pos].detail, rw)
            scroll = max(0, min(scroll, len(detail) - room))
            for r, (text, style) in enumerate(detail[scroll:scroll + max(room, 0)]):
                if style == "code_bg":
                    parts.append((y + r, x, paint(pad(text, rw), "code_bg")))
                else:
                    parts.append((y + r, x, paint(text, style)))
            if len(detail) > room > 0:
                info = f" {scroll + 1}–{min(scroll + room, len(detail))} / {len(detail)} 行（PgUp/PgDn）"
                parts.append((rows - 2, x, paint(fit(info, max(cols - x - 1, 1)), "muted")))
            self.term.draw(self.blank(parts, rows))

            key = self.term.key(2)
            if key is None:
                if self.changes() != self.mark:  # AI やほかの端末が進めたら、描き直す
                    title, items = build()
                    self.mark = self.changes()
            elif key in ("up", "shift-tab", "down", "tab"):
                self.at[name] = keys[(pos + (1 if key in ("down", "tab") else -1)) % len(keys)]
            elif key in ("home", "end"):
                self.at[name] = keys[0 if key == "home" else -1]
            elif key in ("pgup", "pgdn"):
                scroll += max(room - 1, 1) * (1 if key == "pgdn" else -1)
            elif key in ("enter", "right"):
                return items[pos]
            elif key in ("esc", "left") and not home or key == "q":
                return None
            elif key == "?":
                self.help()
            elif key == "ctrl-c":
                raise SystemExit(0)

    def blank(self, parts, rows):
        """何も書かない行も消す。行の順に並べ、左の欄が右の欄を消さないようにする。"""
        used = {r for r, c, _ in parts if c == 0}
        return sorted([p for p in parts if p[0] < rows] + [(r, 0, "") for r in range(rows) if r not in used], key=lambda p: p[:2])

    def page(self, title, text, buttons=("戻る",)):
        """長い文を見せて、下のボタンで選ばせる。最初は一番左（やめる側）にいる。番号を返す。"""
        scroll = pick = 0
        while True:
            rows, cols = self.size()
            lines = self.lines([t if isinstance(t, tuple) else (t, self.tint(t)) for t in text], cols - 3)
            room = max(rows - 5, 1)
            last = max(0, len(lines) - room)
            scroll = max(0, min(scroll, last))
            hints = [("↑↓/PgUp/PgDn", "送る")] + ([("←→", "選ぶ"), ("Enter", "決める"), ("Esc", "やめる")] if len(buttons) > 1 else [("Enter/Esc", "戻る")])
            parts = self.frame(title, hints)
            parts += [(2 + r, 1, paint(x, s)) for r, (x, s) in enumerate(lines[scroll:scroll + room])]
            bar = "  ".join(paint(f"[ {b} ]", "btn_sel" if i == pick else "btn") for i, b in enumerate(buttons))
            pos_info = f"   {scroll + 1}–{min(scroll + room, len(lines))} / {len(lines)} 行" if len(lines) > room else ""
            left = f"（あと {last - scroll} 行）" if scroll < last else ""
            parts.append((rows - 2, 1, bar + paint(pos_info + left, "muted")))
            self.term.draw(self.blank(parts, rows))
            key = self.term.key(2)
            if key in ("up", "down"):
                scroll += 1 if key == "down" else -1
            elif key in ("pgup", "pgdn", " "):
                scroll += (room - 1) * (-1 if key == "pgup" else 1)
            elif key in ("home", "end"):
                scroll = 0 if key == "home" else last
            elif key in ("right", "tab"):
                pick = min(pick + 1, len(buttons) - 1) if key == "right" else (pick + 1) % len(buttons)
            elif key in ("left", "shift-tab"):
                pick = max(pick - 1, 0) if key == "left" else (pick - 1) % len(buttons)
            elif key == "enter":
                return pick
            elif key in ("esc", "q"):
                return 0
            elif key == "ctrl-c":
                raise SystemExit(0)

    @staticmethod
    def tint(line):
        x = line.strip()
        if x.startswith("=="):
            return "bold cyan"
        if x.startswith(("■", "⚠", "※")):
            return "yellow"
        if x.startswith("| +"):
            return "green"
        return "red" if x.startswith("| -") else ""

    def write(self, title, hint, text="", empty=False):
        """1行の文を打たせる。Esc で None。やめても打った文は、次に同じ欄を開いたときに残っている。"""
        chars = list(self.drafts.pop(title, text))
        pos, warn = len(chars), ""
        while True:
            rows, cols = self.size()
            parts = self.frame(title, [("Enter", "決める"), ("Esc", "やめる"), ("←→", "動く"), ("Ctrl+U", "全消去")])
            top = 2
            for x, style in self.lines([hint], max(cols - 3, 1)):
                parts.append((top, 1, paint(x, "dim")))
                top += 1
            top += 1
            box = cols >= 24
            inner = max(cols - (7 if box else 5), 1)
            grid, spot = [""], (0, 0)
            for i, c in enumerate(chars + [" "]):
                if width(grid[-1] + c) > inner:
                    grid.append("")
                if i == pos:
                    spot = (len(grid) - 1, width(grid[-1]))
                grid[-1] += c
            room = max(rows - top - (4 if box else 2), 1)
            skip = max(0, spot[0] - room + 1)
            if box:
                w = cols - 2
                parts.append((top, 1, paint("╭" + "─" * (w - 2) + "╮", "border")))
                for r, x in enumerate(grid[skip:skip + room]):
                    prefix = paint("> " if r + skip == 0 else "  ", "ink bold")
                    fill = " " * max(0, w - 4 - 2 - width(x))
                    parts.append((top + 1 + r, 1, paint("│ ", "border") + prefix + x + fill + paint(" │", "border")))
                parts.append((top + 1 + min(len(grid) - skip, room), 1, paint("╰" + "─" * (w - 2) + "╯", "border")))
                cur = (top + 1 + spot[0] - skip, 5 + spot[1])
            else:
                parts += [(top + r, 1, paint("> " if r + skip == 0 else "  ", "cyan") + x) for r, x in enumerate(grid[skip:skip + room])]
                cur = (top + spot[0] - skip, 3 + spot[1])
            parts.append((rows - 2, 1, paint(warn, "yellow")))
            self.term.draw(self.blank(parts, rows), cur)
            key = self.term.key(2)
            if key is None:
                continue
            warn = ""
            if key == "enter":
                out = "".join(chars).strip()
                if out or empty:
                    return out
                warn = "空にはできません"
            elif key in ("esc", "ctrl-c"):
                self.drafts[title] = "".join(chars)
                return None
            elif key == "backspace" and pos:
                pos -= 1
                del chars[pos]
            elif key == "delete":
                del chars[pos:pos + 1]
            elif key == "clear":
                chars, pos = [], 0
            elif key in ("left", "right"):
                pos = max(0, min(len(chars), pos + (1 if key == "right" else -1)))
            elif key in ("home", "up", "end", "down"):
                pos = 0 if key in ("home", "up") else len(chars)
            elif key == "paste" or len(key) == 1:
                new = [c for c in re.sub(r"\s+", " ", self.term.pasted if key == "paste" else key) if c.isprintable()]
                chars[pos:pos] = new
                pos += len(new)

    def busy_screen(self, title, text):
        rows, cols = self.size()
        spin = SPIN[int(time.monotonic() * 10) % len(SPIN)]
        tail = text.rstrip().split("\n")[-(rows - 4):]
        lines = self.lines([(t, self.tint(t)) for t in tail], max(cols - 3, 1))
        parts = self.frame(f"{spin} {title} — 動いています", [("Ctrl+C", "止める")])
        parts += [(2 + r, 1, paint(x, s)) for r, (x, s) in enumerate(lines[-(rows - 4):])]
        self.term.draw(self.blank(parts, rows))

    @contextlib.contextmanager
    def shell(self, text=""):
        """画面を閉じて、端末をほかのプログラム（パスフレーズの入力や AI）に渡す。"""
        self.term.leave()
        try:
            print(text, end="", file=self.term.out, flush=True)
            yield
        finally:
            self.term.enter()

    def run(self, title, fn, **args):
        """rail.py のコマンドを動かす。署名の前には、出力を見せて確かめる。うまくいけば True。"""
        out = Busy(self, title)

        def confirm():
            self.term.mode("screen")
            ok = self.page(title, out.unseen().strip("\n").split("\n"), ("やめる", "署名する"))
            self.term.mode("busy")
            return ok

        @contextlib.contextmanager
        def terminal():
            with self.shell(out.unseen()):
                yield
            self.term.mode("busy")

        self.rail.before_sign, self.rail.terminal = confirm, terminal
        good = True
        self.term.mode("busy")
        try:
            with contextlib.redirect_stdout(out):
                fn(self.rail, argparse.Namespace(**args))
        except core.Refuse as e:
            good = False
            out.seek(0, 2)
            io.StringIO.write(out, f"\n■ {e}\n")
        except KeyboardInterrupt:
            good = False
            io.StringIO.write(out, "\n■ 中断しました。\n")
        except SystemExit:  # check は、未達が残っていれば終了コード 1 で終わる
            pass
        except OSError as e:
            good = False
            io.StringIO.write(out, f"\n■ ファイルを読み書きできません: {e}\n")
        finally:
            self.term.mode("screen")
        rest = out.unseen().strip("\n")
        if rest:
            self.page(title, rest.split("\n"))
        return good

    def help(self):
        self.page("キーの説明", [
            "== 一覧の画面 ==", "↑ ↓ / Tab          選ぶ（端まで行くと反対側へ）", "Enter / →           開く",
            "Esc / ←             ひとつ戻る（最初の画面では何も起きない）", "Home / End          最初 / 最後の項目へ",
            "PgUp / PgDn         説明の欄を送る", "q                   ひとつ戻る。最初の画面では終了", "Ctrl+C              どこからでも終了", "",
            "== 長い文の画面 ==", "↑ ↓ / PgUp PgDn / Home End   送る", "← → / Tab          下のボタンを選ぶ",
            "Enter               選んだボタンを押す", "Esc / q             やめる（何も変えない）", "",
            "== 文を打つ画面 ==", "Enter               決める", "Esc / Ctrl+C        やめる（打った文は、次に開いたときに残っている）",
            "← → / Home End     カーソルを動かす", "Ctrl+U              全部消す", "q や ? などの文字     そのまま入力される", "",
            "== 検査や自走が動いている間 ==", "Ctrl+C              止めて画面に戻る", "",
            "この一覧にないキーは無視します。動いている間に打ったキーも捨てるので、戻った画面が勝手に動くことはありません。",
        ])

    # ---- 研究の今の姿 ----

    def changes(self):
        """rail/ と記録の、変わったかどうかだけを見る印。"""
        out = []
        for top in (self.rail.root / "rail", self.rail.mirror):
            for base, _, files in os.walk(top):
                for f in files:
                    with contextlib.suppress(OSError):
                        s = os.stat(os.path.join(base, f))
                        out.append((base, f, s.st_mtime_ns, s.st_size))
        return sorted(out)

    def load(self):
        """(承認した姿か None, View か None, rail/ の違い, 下書きの目標, 下書きを読めない理由)"""
        out = io.StringIO()
        view, bad = None, []
        with contextlib.redirect_stdout(out):
            self.rail.sync_log()
            try:
                st = self.rail.state()
                view = core.view(self.rail, st)
                bad = self.rail.problems(st)
            except core.Refuse as e:
                st = None
                if self.rail.signer(self.rail.events()):
                    print(e)
        self.notice = out.getvalue().strip() or self.notice
        draft, why = [], ""
        try:
            draft = core.tomllib.loads((self.rail.root / "rail/goals.toml").read_text("utf-8-sig")).get("goal", [])
            draft = [self.without_hint(g) for g in draft]
            draft = [g for g in draft if g.get("goal")]
        except (OSError, ValueError, AttributeError, TypeError) as e:
            why = f"rail/goals.toml を読めません: {e}"
        return st, view, bad, draft, why

    @staticmethod
    def goal_changes(old, new):
        """承認した目標と今の目標の違いを、目標ごとに短く言う。"""
        before, after = {g["id"]: g for g in old}, {g.get("id"): g for g in new}
        return ([f"{i} を足した" for i in after if i not in before] + [f"{i} を直した" for i in after if i in before and after[i] != before[i]]
                + [f"{i} を消した" for i in before if i not in after])

    @staticmethod
    def without_hint(goal):
        """ひな形の「（ここに…）」は、書かれていないものとして扱う。"""
        def keep(x):
            return "（ここに" not in str(x)
        return {k: [x for x in v if keep(x)] if isinstance(v, list) else v for k, v in goal.items() if isinstance(v, list) or keep(v)}

    def about(self, v, g):
        """目標の説明（1週間ぶりに見ても判断できるよう、推移と採点基準まで静かに一望できる）。"""
        s = v.status(g)
        scol = {core.ACHIEVED: "green", core.WAITING: "ink bold", core.HELD: "yellow", core.UNMET: "muted"}[s]
        out = [
            (g["goal"], "ink bold"),
            (f"[{s}]   決め方: {core.DECIDE[g['decide']]}", scol),
            "",
            ("これなら達成", "sub bold"),
        ]
        out += [f"  - {x}" for x in g["done"]] + ["", ("これは違う", "sub bold")] + [f"  - {x}" for x in g["not_done"]] + [""]
        out += [(x, self.tint(x)) for x in v._progress(g, s)]
        for e in v.rejects:
            if e["goal"] == g["id"] and s != core.ACHIEVED:
                out.append((f"あなたが戻した理由（{core.when(e)}）: {e['reason']}", "yellow"))
        for _, e in v.events:
            if e["event"] == "review" and e["goal"] == g["id"] and s != core.ACHIEVED:
                out.append((f"AI からの確認の依頼（{core.when(e)}）: {e['text']}", "ink bold"))
        for q, e in v.questions.items():
            if e["goal"] == g["id"]:
                out += [(f"質問: {e['text']}", "yellow"), f"  回答: {v.answers.get(q, '（まだ）')}"]
        checks = [e for _, e in v.events if e["event"] == "check" and e["goal"] == g["id"]][-10:]
        if checks:
            out += ["", ("検査の記録（新しい順）", "sub bold")]
            nums = []
            for e in checks:
                try:
                    nums.append(float(e["score"]))
                except (TypeError, ValueError):
                    nums.append(None)
            real = [n for n in nums if n is not None and abs(n) != float("inf") and n == n]
            low, high = (min(real + [0]), max(real + [0])) if real else (0, 0)
            for e, n in list(zip(checks, nums))[::-1]:
                if n in real and high > low:
                    fill = round(10 * (n - low) / (high - low))
                    bar = "━" * fill + "─" * (10 - fill) + "  "
                else:
                    bar = " " * 12 if high > low else ""
                out.append((f"  {core.when(e)[5:]}  {bar}{core.result_text(e)}", "green" if e["ok"] else "dim"))
        cmd = g.get("check")
        if cmd:
            out += ["", ("採点基準（検査コード）", "sub bold"), (f"  {cmd}", "muted")]
            for part in cmd.split():
                f = self.rail.root / part
                if part.startswith("rail/") and f.is_file():
                    code = self.file_lines(f, limit=30)
                    out.append((f"  {part}", "muted"))
                    for i, line in enumerate(code[:30], 1):
                        out.append((f" {i:3d}  {line}", "code_bg"))
                    if len(code) > 30:
                        out.append(("  …（全文は「採点基準・検査コードを見る」で確認）", "muted"))
        return out

    # ---- 画面 ----

    def home(self):
        counts = {"st": None, "v": None}

        def hero(cols):
            st, v = counts["st"], counts["v"]
            gap = "     "
            meta_w = max(cols - 2 - width(LOGO[0]) - len(gap), 0)
            if st:
                gs = st["goals"]
                c_ok = sum(v.status(g) == core.ACHIEVED for g in gs)
                c_wait = sum(v.status(g) == core.WAITING for g in gs)
                c_held = sum(v.status(g) == core.HELD for g in gs)
                c_unmet = sum(v.status(g) == core.UNMET for g in gs)
                pct = round(100 * c_ok / len(gs)) if gs else 0
                fill = round(12 * c_ok / len(gs)) if gs else 0
                bar = paint("━" * fill, "ink") + paint("─" * (12 - fill), "border")
                line0 = paint(fit(self.rail.root.name, meta_w), "ink bold")
                if c_ok == len(gs) and gs:
                    line1 = paint("すべての目標を達成", "green bold")
                else:
                    line1 = (paint(f"達成 {c_ok}", "green" if c_ok else "muted") + "   "
                             + paint(f"確認待ち {c_wait}", "ink bold" if c_wait else "muted") + "   "
                             + paint(f"保留 {c_held}", "yellow" if c_held else "muted") + "   "
                             + paint(f"未達 {c_unmet}", "muted"))
                line2 = bar + paint(f"  {pct}%", "dim")
                right = (line0, line1, line2)
            else:
                right = (
                    paint(fit(self.rail.root.name, meta_w), "ink bold"),
                    paint("準備中 — 目標と運用前提を承認する", "sub"),
                    paint("free exploration, zero drift", "muted"),
                )
            return ["  " + gradient(LOGO[i]) + (gap + right[i] if meta_w >= 24 else "") for i in range(3)]

        def build():
            st, v, bad, draft, why = self.load()
            counts["st"], counts["v"] = st, v
            premises = self.load_premise()
            items = []
            color = {core.ACHIEVED: "green", core.WAITING: "magenta", core.HELD: "yellow", core.UNMET: ""}
            todo = []
            if why:
                todo.append(Item("broken", "目標のファイルを読めない", self.prepare_ai, [(why, "red"), "", "Enter で、AI に直してもらえます。"], "red"))
            if st is None:
                names = [f"  {g['id']} {g['goal']}" for g in draft]
                checks = [f for f in (self.rail.root / "rail/checks").rglob("*")
                          if f.is_file() and f.name != ".gitkeep" and "__pycache__" not in f.parts]
                ai = ["ふだんは、使っている AI に「rail/RULES.md を読んで準備して」と頼めば、AI が目標と検査コードを書き、",
                      "例や決め方をあなたに確かめます。", "ここから AI を開くこともできます。閉じると、ここへ戻ります。"]
                if draft:
                    detail = ["AI が書いた目標と検査コードを見て、鍵のパスフレーズで署名します。", "承認した後は、あなたの署名なしには変えられません。",
                              "初めてなら、先に鍵を作ります。AI に教えないパスフレーズを決めてください。", ""] + names
                    if premises:
                        detail += ["", "運用前提:"] + [f"  - {x}" for x in premises]
                    todo.append(Item("approve", f"中身を見て承認する（目標 {len(draft)} 個、検査コード {len(checks)} 個）", self.approve, detail))
                todo += [
                    Item("prepare", "AI と目標や検査コードを詰める" if draft else "AI に目標と検査コードを作ってもらう", self.prepare_ai, ai),
                    Item("goals", f"自分で目標を書く・直す（今 {len(draft)} 個）" if draft else "自分で目標を書く", self.goals,
                         ["研究の目標を、自分の言葉で書きます。", "「これなら達成」「これは違う」の例は、空けておけば AI が案を出します。", ""] + names),
                    Item("premise", f"運用前提を書く・直す（今 {len(premises)} 件）" if premises else "運用前提を書く（任意）", self.premise,
                         ["使える計算資源や担当分けなど、研究を通して守ってほしい前提を書きます。",
                          "AGENTS.md や計画メモより優先されます。使わなければ空のままで構いません。", ""]
                         + [f"  - {x}" for x in premises]),
                ]
            else:
                if bad:
                    what = self.goal_changes(st["goals"], draft) or [r for _, r in bad[:3]] + (["ほか"] if len(bad) > 3 else [])
                    todo.append(Item("changed", f"rail/ の変更を見て承認する（{'、'.join(what)}）", self.changed,
                                     ["rail/ が承認した姿から変わりました。見て承認するか、元に戻すまで、検査も記録も止まっています。", ""]
                                     + [f"  {w}: {r}" for w, r in bad], "yellow"))
                for q, e in v.questions.items():
                    if q not in v.answers:
                        todo.append(Item(q, f"質問に答える（{e['goal']}）: {e['text']}", lambda q=q: self.answer(q),
                                         [(e["text"], "bold"), "", f"{e['goal']} は、答えるまで保留です。", ""] + self.about(v, v.goal(e["goal"])), "yellow"))
                for g in st["goals"]:
                    if v.status(g) == core.WAITING:
                        todo.append(Item("w" + g["id"], f"確かめる: {g['id']} {g['goal']}", lambda g=g: self.goal(g["id"]), self.about(v, g), "magenta"))
            if todo:
                todo[0].head = "あなたの番"
            items += todo
            goals = [Item("g" + g["id"], f"[{v.status(g)}] {g['id']} {g['goal']}", lambda g=g: self.goal(g["id"]), self.about(v, g), color[v.status(g)])
                     for g in (st["goals"] if st else [])]
            if goals:
                goals[0].head = "目標"
            items += goals
            more = []
            if st:
                can = v.open_goals()
                more += [
                    Item("ai", "AI に指示して進めてもらう", self.ask_ai,
                         ["AI と話しながら進めるか、決めた回数だけ自走させます。", "", "進められる目標: " + ("、".join(can) or "なし（あなたの返事待ちか、すべて達成）")]),
                    Item("check", "今すぐ検査する", lambda: self.run("検査", core.cmd_check), ["すべての検査コードを動かして、結果を残します。"]),
                    Item("edit", "目標を足す・直す", self.goals, ["変えた後は、もう一度承認が要ります。"]),
                    Item("premise", f"運用前提を書く・直す（今 {len(premises)} 件）" if premises else "運用前提を書く（任意）", self.premise,
                         ["使える計算資源や担当分けなど、研究を通して守ってほしい前提を書きます。", "変えた後は、もう一度承認が要ります。", ""]
                         + [f"  - {x}" for x in premises]),
                ]
            if draft:
                more.append(Item("plan", "計画を全部見る（目標・合格の数字・検査コード・データ）", self.plan,
                                 ["rail/ の中身を、読むだけで開きます。承認の前でも後でも使えます。"]))
            more += [Item("help", "キーの説明", self.help), Item("quit", "終了", lambda: QUIT)]
            more[0].head = "操作"
            if self.notice:
                for i in todo[:1] + goals + more:
                    i.detail = list(i.detail) + ["", (self.notice, "yellow")]
            items += more
            done = sum(v.status(g) == core.ACHIEVED for g in st["goals"]) if st else 0
            if st:
                total = len(st["goals"])
                fill = round(10 * done / total) if total else 0
                bar = "━" * fill + "─" * (10 - fill)
                state = f"達成 {done}/{total}  {bar}"
            else:
                state = "準備中（まだ承認していません）"
            return f"railsearch   {self.rail.root.name}   {state}", items

        while True:
            item = self.menu("home", build, hero=hero)
            if item is None or item.act() == QUIT:
                return

    def check_one(self, gid):
        """1つの目標だけ検査して、合格しても生出力まで見せる。"""
        def run_one(rail, _):
            st = rail.state()
            rail.guard(st)
            g = core.view(rail, st).goal(gid)
            print(f"{gid} を検査しています…", flush=True)
            r, tail = core.run_check(rail, g)
            rail.guard(st)
            rail.record("check", goal=gid, key=core.check_key(g, st["files"]), **r)
            print(f"  {core.result_text(r)}")
            if tail:
                print("\n== 検査の出力 ==")
                print("\n".join("  | " + x for x in tail))
            else:
                print("  （出力なし）")

        self.run(f"{gid} の検査", run_one)

    def goal(self, gid):
        def build():
            _, v, _, _, _ = self.load()
            g = v.goal(gid)
            s, info = v.status(g), self.about(v, g)
            items = []
            if g["decide"] != "auto":
                if s != core.ACHIEVED:
                    items.append(Item("accept", "達成と認める", lambda: self.run(f"{gid} を達成と認める", core.cmd_accept, goal=gid), info, "green"))
                items.append(Item("reject", "理由を付けて未達に戻す", lambda: self.reject(gid), info, "yellow"))
            items.append(Item("criteria", "採点基準・検査コードを見る", lambda: self.plan_goal(g), info, "cyan"))
            if "check" in g:
                items.append(Item("check_one", "この目標だけ今すぐ検査する（出力を見る）", lambda: self.check_one(gid), info))
            for q in v.open_questions(gid):
                items.append(Item(q, "質問に答える: " + v.questions[q]["text"], lambda q=q: self.answer(q), info, "yellow"))
            items += [Item("ai", "この目標について AI に指示する", lambda: self.ask_ai(gid), info), Item("back", "戻る", None, info)]
            return f"[{s}] {gid} {g['goal']}", items

        self.at.pop("goal", None)
        while (item := self.menu("goal", build)) and item.act:
            item.act()

    def reject(self, gid):
        why = self.write(f"{gid} を未達に戻す理由", "何が違ったかを書きます。AI には、直るまでこの理由が出続けます。")
        if why and not self.run(f"{gid} を未達に戻す", core.cmd_reject, goal=gid, reason=why):
            self.drafts[f"{gid} を未達に戻す理由"] = why

    def answer(self, q):
        e = core.view(self.rail, self.rail.state()).questions[q]
        title = f"{e['goal']} の質問に答える（{q}）"
        text = self.write(title, e["text"])
        if text and not self.run(title, core.cmd_answer, question=q, text=text):
            self.drafts[title] = text

    def approve(self):
        if self.run("承認", core.cmd_approve):
            self.at["home"] = "ai"

    def changed(self):
        def build():
            _, _, bad, _, _ = self.load()
            info = [f"{w}: {r}" for w, r in bad] or ["もう違いはありません。"]
            return "rail/ の変更", [
                Item("see", "違いを見て、よければ承認する", self.approve, info),
                Item("restore", "承認した姿に戻す", lambda: self.run("元に戻す", core.cmd_restore),
                     info + ["", "あなたが同意していない変更なら、こちらを選びます。", "今の中身は消さずに、~/.rail/ へ退避します。"]),
                Item("back", "あとで決める", None, info)]

        item = self.menu("changed", build)
        if item and item.act:
            item.act()

    # ---- 計画を読む（読むだけ） ----

    def plan(self):
        def build():
            _, _, _, draft, _ = self.load()
            items = [Item("pg" + g["id"], f"{g['id']} {g['goal']}", lambda g=g: self.plan_goal(g), [g["goal"]]) for g in draft]
            if items:
                items[0].head = "目標（合格の数字は「これなら達成」にあります）"
            root = self.rail.root / "rail"
            if core.premise_text(self.rail):
                pf = root / "PREMISE.md"
                items.append(Item("pfrail/PREMISE.md", f"rail/PREMISE.md（{pf.stat().st_size:,} バイト）",
                                  lambda f=pf: self.plan_file(f), ["rail/PREMISE.md"], head="運用前提"))
            files = sorted(f for f in root.rglob("*") if f.is_file() and f.name != ".gitkeep"
                           and "__pycache__" not in f.parts and f.relative_to(root).parts[0] in ("checks", "data", "docs"))
            for i, f in enumerate(files):
                rel = f.relative_to(self.rail.root).as_posix()
                it = Item("pf" + rel, f"{rel}（{f.stat().st_size:,} バイト）", lambda f=f: self.plan_file(f), [rel])
                if i == 0:
                    it.head = "検査コードとデータ"
                items.append(it)
            items.append(Item("back", "戻る", None, ["" ], head="操作"))
            return "計画を全部見る", items

        while True:
            item = self.menu("plan", build)
            if item is None or item.act is None:
                return
            item.act()

    def plan_goal(self, g):
        out = [(g["goal"], "bold"), f"決め方: {core.DECIDE[g['decide']]}", "", ("これなら達成（合格の数字はここ）", "cyan")]
        out += [f"  - {x}" for x in g["done"]] + ["", ("これは違う", "cyan")] + [f"  - {x}" for x in g["not_done"]]
        cmd = g.get("check")
        out += ["", ("検査コード", "cyan"), f"  {cmd}" if cmd else "  なし（人間だけが決める）"]
        for part in (cmd or "").split():
            f = self.rail.root / part
            if part.startswith("rail/") and f.is_file():
                out += ["", (f"--- {part} ---", "cyan")] + self.file_lines(f)
        self.page(f"{g['id']} 全文", out)

    def plan_file(self, f):
        self.page(f.relative_to(self.rail.root).as_posix(), self.file_lines(f))

    @staticmethod
    def file_lines(f, limit=60):
        try:
            raw = f.read_bytes()[:400_000]
        except OSError as e:
            return [f"読めません: {e}"]
        if b"\0" in raw:
            return ["（文章ではないので、中身は出せません）"]
        lines = raw.decode("utf-8", "replace").splitlines()
        if f.suffix in (".jsonl", ".csv", ".tsv") or len(lines) > 400:
            n = len(lines) if len(raw) < 400_000 else f"{len(lines)} 以上"
            return [(f"全 {n} 行のうち、最初の {limit} 行を出します。", "yellow")] + lines[:limit]
        return lines

    # ---- 目標を書く ----

    def goals(self):
        _, _, _, draft, why = self.load()
        if why:
            self.page("目標を書く", [f"■ {why}", "", "AI に直してもらうか、元に戻してから開いてください。"])
            return

        def build():
            items = [Item(g["id"], f"{g['id']} {g['goal']}", lambda g=g: self.edit_goal(draft, g), self.sketch(g)) for g in draft]
            items += [Item("new", "新しい目標を足す", lambda: self.edit_goal(draft, None), ["1つの目標に、確かめたいことを1つだけ書くと、判定しやすくなります。"]),
                      Item("back", "戻る")]
            return "目標を書く", items

        if not draft:
            self.edit_goal(draft, None)
        self.at.pop("goals", None)
        while (item := self.menu("goals", build)) and item.act:
            item.act()

    @staticmethod
    def sketch(g):
        out = [(g.get("goal") or "（まだ）", "bold"), f"決め方: {core.DECIDE.get(g.get('decide'), '（まだ）')}"]
        for field, name in (("done", "これなら達成"), ("not_done", "これは違う")):
            out += [(name, "cyan")] + ([f"  - {x}" for x in g.get(field, [])] or ["  （まだ。AI に案を出してもらえます）"])
        return out

    def edit_goal(self, draft, old):
        g = json.loads(json.dumps(old)) if old else {"decide": "auto"}
        if not old:
            text = self.write("新しい目標", "自分の言葉で書きます。AI はこの言葉を言い換えられません。")
            if not text:
                return
            used = [x["id"] for x in draft] + [x["id"] for e in self.rail.events() if e["event"] == "approve" for x in e["goals"]]
            g = {"id": f"G{max([int(x[1:]) for x in used if re.fullmatch(r'G[0-9]+', x)], default=0) + 1}", "goal": text,
                 "done": [], "not_done": [], "decide": "auto"}
        start = json.dumps(old)

        def build():
            see = self.sketch(g)
            items = [Item("goal", "目標: " + g["goal"], lambda: self.change(g, "goal"), see),
                     Item("done", f"これなら達成（{len(g.get('done', []))} 個）", lambda: self.examples(g, "done", "これなら達成"), see),
                     Item("not_done", f"これは違う（{len(g.get('not_done', []))} 個）", lambda: self.examples(g, "not_done", "これは違う"), see),
                     Item("decide", "決め方: " + core.DECIDE.get(g.get("decide"), "（まだ）"), lambda: self.choose_decide(g), see),
                     Item("save", "保存する", lambda: "save", see, "green")]
            if old:
                items.append(Item("drop", "この目標を消す", lambda: "drop", see, "red"))
            return f"{g['id']} を書く", items

        self.at["edit"] = "save" if old else "done"
        while True:
            item = self.menu("edit", build)
            if item is None:
                if json.dumps(g) == start or self.page("保存していません", ["変えた所を捨てて戻りますか？"], ("書き続ける", "捨てて戻る")):
                    return
                continue
            what = item.act()
            if what == "drop" and self.page("目標を消す", [f"{g['id']} {g['goal']}", "", "この目標を消しますか？"], ("やめる", "消す")):
                draft.remove(old)
            elif what == "save":
                if g.get("decide") == "human":
                    g.pop("check", None)
                else:
                    g.setdefault("check", f"python rail/checks/{g['id'].lower()}.py")
                draft[:] = [g if x is old else x for x in draft] if old else draft + [g]
            else:
                continue
            self.save_goals(draft)
            return

    def change(self, g, field):
        text = self.write("目標", "自分の言葉で書きます。AI はこの言葉を言い換えられません。", g[field])
        if text:
            g[field] = text

    def examples(self, g, field, name):
        hint = {"done": "これが起きたら達成と言える、という具体例を書きます。", "not_done": "似ているけれど、これでは達成と言えない、という例を書きます。すり替えを防ぐ要です。"}[field]
        box = g.setdefault(field, [])
        if not box and (text := self.write(name, hint)):
            box.append(text)

        def build():
            return name, [Item(i, x, lambda i=i: self.edit_example(box, i, name, hint), ["Enter で直します。全部消して決めると、この例を消します。"]) for i, x in enumerate(box)] + \
                [Item("new", "例を足す", lambda: self.edit_example(box, None, name, hint), [hint]), Item("back", "戻る")]

        self.at["examples"] = "back" if box else "new"
        while (item := self.menu("examples", build)) and item.act:
            item.act()

    def edit_example(self, box, i, name, hint):
        text = self.write(name, hint, "" if i is None else box[i], empty=i is not None)
        if text is None:
            return
        if i is None:
            box.append(text)
        elif text:
            box[i] = text
        else:
            del box[i]

    def choose_decide(self, g):
        about = {"auto": "検査コードに合格したら、そのまま達成になります。", "auto+human": "検査コードに合格した後、あなたが使ったり聴いたりして認めたら、達成になります。",
                 "human": "検査コードは使わず、あなたが認めたら達成になります。"}
        self.at["decide"] = g.get("decide")
        item = self.menu("decide", lambda: ("決め方", [Item(k, core.DECIDE[k], None, [x]) for k, x in about.items()]))
        if item:
            g["decide"] = item.key

    def save_goals(self, draft):
        path = self.rail.root / "rail/goals.toml"
        head = []
        if path.exists():
            for line in path.read_text("utf-8-sig").splitlines():
                if line.strip() and not line.startswith("#"):
                    break
                head.append(line)
        out = "\n".join(head).rstrip() + "\n"
        for g in draft:
            out += "\n[[goal]]\n" + "".join(f"{k} = {json.dumps(v, ensure_ascii=False)}\n" for k, v in g.items())
        core.write_atomic(path, out.lstrip("\n").encode())

    # ---- 運用前提を書く ----

    def load_premise(self):
        text = core.premise_text(self.rail)
        if not text:
            return []
        return [re.sub(r"^\s*[-*]\s+", "", x).strip() for x in text.splitlines() if x.strip()]

    def save_premise(self, items):
        path = self.rail.root / "rail/PREMISE.md"
        out = core.PREMISE_HEAD
        if items:
            out += "\n" + "".join((f"{x}\n" if x.startswith("#") else f"- {x}\n") for x in items)
        core.write_atomic(path, out.encode())

    def premise(self):
        hint = "使える計算資源や担当分けなど、研究を通して守ってほしい運用前提を書きます。AGENTS.md やメモより優先されます。"
        box = self.load_premise()
        if not box and (text := self.write("運用前提", hint)):
            box.append(text)
            self.save_premise(box)

        def edit(i):
            text = self.write("運用前提", hint, "" if i is None else box[i], empty=i is not None)
            if text is None:
                return
            if i is None:
                box.append(text)
            elif text:
                box[i] = text
            else:
                del box[i]
            self.save_premise(box)

        def build():
            return "運用前提（rail/PREMISE.md）", [
                Item(i, x, lambda i=i: edit(i), ["Enter で直します。全部消して決めると、この項目を消します。"])
                for i, x in enumerate(box)
            ] + [Item("new", "前提を足す", lambda: edit(None), [hint]), Item("back", "戻る")]

        self.at["premise"] = "back" if box else "new"
        while (item := self.menu("premise", build)) and item.act:
            item.act()

    # ---- AI ----

    def prepare_ai(self):
        text = self.write("AI への指示（準備）", "伝えたいことがあれば書きます。なければ、そのまま Enter を押してください。", empty=True)
        if text is not None:
            self.talk("rail/RULES.md を読んで「準備」をしてください。目標がまだなければ、私に聞いて rail/goals.toml に書いてください。"
                      "書かれている goal は私の言葉なので、言い換えないでください。"
                      "計算資源や担当分けなどの運用前提があれば rail/PREMISE.md に書いてください。"
                      "例や検査コードの案ができたら、私に確かめてください。承認は、この会話を閉じた後に私がします。", text, "AI への指示（準備）")

    def ask_ai(self, gid=None):
        title = f"AI への指示（{gid}）" if gid else "AI への指示"
        text = self.write(title, "伝えたいことを書きます。なければ、そのまま Enter を押すと、今の状態の続きを頼みます。", empty=True)
        if text is None:
            return
        say = f"目標 {gid} について。{text}" if gid else text
        item = self.menu("way", lambda: ("進め方", [
            Item("talk", "AI と話しながら進める", None, ["AI の画面がそのまま開きます。閉じると、ここへ戻ります。"]),
            Item("loop", "任せて自走させる", None, ["AI を決めた回数だけ起動し、毎回いまの状態を渡します。", "進められる目標がなくなれば、そこで終わります。途中で止めるなら Ctrl+C です。"])]))
        if item is None:
            self.drafts[title] = text
        elif item.key == "talk":
            read = "rail/RULES.md と rail/PREMISE.md を読み" if core.premise_text(self.rail) else "rail/RULES.md を読み"
            self.talk(f"{read}、python rail/rail.py status で状態を見て、研究を続けてください。", say, title, text)
        else:
            self.loop(say, title, text)

    def pick_command(self, kind):
        """使う AI のコマンドを選ぶ。前に使ったものを先頭に出す。kind は talk か loop。"""
        try:
            saved = json.loads(self.config.read_text("utf-8"))
        except (OSError, ValueError):
            saved = {}
        home = shlex.quote(self.rail.key.parent.as_posix())
        found = [p[kind == "loop"].replace("{home}", home) for name, p in PRESETS.items() if shutil.which(name)]
        choices = list(dict.fromkeys(([saved[kind]] if kind in saved else []) + found))
        note = ["このコマンドで AI を起動します。"]
        if kind == "loop":
            note += ["", "AI がどこまで許可なしに動けるかは、このコマンドで決まります。変えるなら「コマンドを書く」を選んでください。"]
        items = [Item(c, c, None, note) for c in choices]
        items.append(Item("own", "コマンドを書く", None, ["ほかの AI や、別の設定で動かすときに使います。", "", "AI への言葉は、" + ("標準入力で渡します。" if kind == "loop" else "最後の引数で渡します。")]))
        self.at.pop("command", None)
        item = self.menu("command", lambda: ("使う AI", items))
        if item is None:
            return None
        cmd = item.key if item.key != "own" else self.write("AI を起動するコマンド", "例: " + (choices or ["claude"])[0], (choices or [""])[0])
        if not cmd:
            return None
        try:
            words = shlex.split(cmd.replace("\\", "/") if self.term.nt else cmd)
        except ValueError as e:
            words = []
            why = f"コマンドを読めません: {e}"
        else:
            why = f"{words[0]} が見つかりません。"
        if not words or not shutil.which(words[0]):
            self.page("使う AI", [f"■ {why}"])
            return None
        core.write_atomic(self.config, json.dumps({**saved, kind: cmd}, ensure_ascii=False).encode())
        return [shutil.which(words[0])] + words[1:]

    def talk(self, prompt, say, title, draft=None):
        cmd = self.pick_command("talk")
        if not cmd:
            self.drafts[title] = say if draft is None else draft
            return
        if say:
            prompt += f" 人間からの指示: {say}"
        if self.term.nt and cmd[0].lower().endswith((".cmd", ".bat")):  # cmd.exe が記号を命令として読まないように
            prompt = prompt.translate(str.maketrans('"%&|<>^', "”％＆｜＜＞＾"))
        with self.shell():
            old = signal.signal(signal.SIGINT, lambda *_: None)  # Ctrl+C は AI のもの
            try:
                code = subprocess.run([*cmd, prompt], cwd=self.rail.root).returncode
                if code:
                    self.pause(f"\nAI が終了コード {code} で終わりました。")
            except OSError as e:
                self.pause(f"起動できません: {e}")
            finally:
                signal.signal(signal.SIGINT, old)

    def loop(self, say, title, draft):
        rounds = self.write("自走の回数", "最大で何回 AI を起動するかを、数字で書きます。", "5")
        cmd = self.pick_command("loop") if rounds and rounds.isdecimal() and int(rounds) else None
        if not cmd:
            self.drafts[title] = draft
            if rounds and not (rounds.isdecimal() and int(rounds)):
                self.page("自走の回数", ["■ 1 以上の数字を書いてください。"])
            return
        with self.shell("自走を始めます。止めるなら Ctrl+C。\n\n"):
            try:
                core.cmd_loop(self.rail, argparse.Namespace(rounds=int(rounds), command=cmd, say=say))
            except core.Refuse as e:
                print(f"\n■ {e}")
            except KeyboardInterrupt:
                print("\n■ 止めました。")
            except OSError as e:
                print(f"\n■ {e}")
            self.pause("")

    def pause(self, text):
        """AI の出力を読めるように、Enter を待つ。"""
        self.term.mode("shell")
        with contextlib.suppress(EOFError, KeyboardInterrupt):
            input(f"{text}\nEnter で画面に戻ります。")


def main(module, rail):
    global core
    core = module
    ui = UI(rail)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ui.term.enter()
    try:
        ui.home()
    except EOFError:
        pass
    except core.Refuse as e:
        ui.term.leave()
        print(e)
        return e.code
    except OSError as e:
        ui.term.leave()
        print(f"ファイルを読み書きできません: {e}")
        return 2
    finally:
        ui.term.leave()
    return 0
