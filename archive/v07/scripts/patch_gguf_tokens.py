import struct
import sys
from pathlib import Path

def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def _skip_val(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        f.seek(sizes[t], 1)
    elif t == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        if et in sizes:
            f.seek(sizes[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_val(f, et)

p = Path(sys.argv[1])
with p.open("r+b") as f:
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    _, nkv = struct.unpack("<QQ", f.read(16))
    for _ in range(nkv):
        k = _read_str(f)
        vt = struct.unpack("<I", f.read(4))[0]
        if k == "tokenizer.ggml.token_type":
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            off = f.tell()
            f.seek(off + 6 * 4)
            cur = list(struct.unpack("<12i", f.read(48)))
            print("BEFORE:", cur)
            f.seek(off + 6 * 4)
            f.write(struct.pack("<12i", *([4] * 12)))
            f.flush()
            f.seek(off + 6 * 4)
            print("AFTER:", list(struct.unpack("<12i", f.read(48))))
            break
        _skip_val(f, vt)
