"""Still-image helpers for Gemma 4 12B (`gemma4_unified`): encoded-image container and a pure-NumPy PNG reader.

The vision tower runs inside `mtmd.dll`; this module only holds what the engine hands back so a
history rebuild can re-inject the same image without encoding it again, and decodes PNG bytes
(the format a browser canvas or `System.Drawing` produces) without adding an imaging dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
import zlib

import numpy as np


@dataclass(frozen=True)
class EncodedImage:
    """Result of `Gemma4AudioEngine.encode_image`: projected rows plus the tokens that frame them.

    `embd` rows are decoder-ready (`[n_tokens, n_embd_inp]`, float32, read-only). The same object can be
    pushed into the KV cache any number of times; encoding is the slow part (see `report.md`).
    """

    embd: np.ndarray
    before_ids: tuple[int, ...]  # `<|image>`
    after_ids: tuple[int, ...]  # `<image|>`
    width: int  # source size in pixels, before mtmd's own resize
    height: int
    digest: str  # sha1 of the source RGB bytes plus its size
    encode_ms: float

    @property
    def n_tokens(self) -> int:
        """Number of image embedding rows (each takes one KV position)."""
        return int(self.embd.shape[0])

    @property
    def n_kv_tokens(self) -> int:
        """KV positions one push takes: begin token + image rows + end token."""
        return len(self.before_ids) + self.n_tokens + len(self.after_ids)


def image_digest(rgb: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(struct.pack("<II", rgb.shape[1], rgb.shape[0]))
    h.update(np.ascontiguousarray(rgb).tobytes())
    return h.hexdigest()


def rgb_from_png_bytes(data: bytes) -> np.ndarray:
    """Decode a non-interlaced 8-bit PNG (gray, gray+alpha, RGB, RGBA, palette) to `[H, W, 3]` uint8.

    Alpha is composited onto white. Interlaced and 16-bit PNGs are rejected rather than guessed.
    """
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    ihdr = None
    palette = None
    idat: list[bytes] = []
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif ctype == b"PLTE":
            palette = np.frombuffer(body, dtype=np.uint8).reshape(-1, 3)
        elif ctype == b"IDAT":
            idat.append(body)
        elif ctype == b"IEND":
            break
    if ihdr is None or not idat:
        raise ValueError("PNG has no IHDR/IDAT")
    width, height, depth, color, _comp, _filt, interlace = ihdr
    if depth != 8 or interlace != 0:
        raise ValueError(f"unsupported PNG (bit depth {depth}, interlace {interlace})")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color)
    if channels is None:
        raise ValueError(f"unsupported PNG color type {color}")
    stride = width * channels
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), dtype=np.uint8)
    if raw.size != height * (stride + 1):
        raise ValueError("PNG data size mismatch")
    rows = raw.reshape(height, stride + 1)
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    for y in range(height):
        ft = int(rows[y, 0])
        cur = rows[y, 1:].astype(np.int32)
        if ft == 0:
            line = cur
        elif ft == 1:  # Sub
            line = cur.copy()
            for c in range(channels):
                line[c::channels] = np.cumsum(cur[c::channels]) & 0xFF
        elif ft == 2:  # Up
            line = (cur + prev) & 0xFF
        elif ft == 3:  # Average
            line = cur.copy()
            for i in range(stride):
                left = int(line[i - channels]) if i >= channels else 0
                line[i] = (cur[i] + ((left + int(prev[i])) >> 1)) & 0xFF
        elif ft == 4:  # Paeth
            line = cur.copy()
            for i in range(stride):
                a = int(line[i - channels]) if i >= channels else 0
                b = int(prev[i])
                c_ = int(prev[i - channels]) if i >= channels else 0
                p = a + b - c_
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c_)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c_)
                line[i] = (cur[i] + pred) & 0xFF
        else:
            raise ValueError(f"bad PNG filter {ft}")
        out[y] = line.astype(np.uint8)
        prev = line
    img = out.reshape(height, width, channels)
    if color == 3:
        if palette is None:
            raise ValueError("palette PNG without PLTE")
        return palette[img[:, :, 0]]
    if color == 0:
        return np.repeat(img, 3, axis=2)
    if color == 4:
        a = img[:, :, 1:2].astype(np.float32) / 255.0
        return (np.repeat(img[:, :, :1], 3, axis=2).astype(np.float32) * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
    if color == 6:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
    return img
