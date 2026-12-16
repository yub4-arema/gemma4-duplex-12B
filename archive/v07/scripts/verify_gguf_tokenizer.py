"""Verify local Gemma 4 GGUF vocabulary matches Audio-IN Duplex Protocol v2 token IDs."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct

from tofu_llm.protocol import NATIVE_GEMMA4_TOKENS, TOKEN_SPECS


def read_gguf_tokens(gguf_path: Path) -> list[str]:
    with gguf_path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        struct.unpack("<I", f.read(4))
        _, nkv = struct.unpack("<QQ", f.read(16))

        def rs() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rv(t: int):
            if t == 0:
                return struct.unpack("<B", f.read(1))[0]
            if t == 1:
                return struct.unpack("<b", f.read(1))[0]
            if t == 2:
                return struct.unpack("<H", f.read(2))[0]
            if t == 3:
                return struct.unpack("<h", f.read(2))[0]
            if t == 4:
                return struct.unpack("<I", f.read(4))[0]
            if t == 5:
                return struct.unpack("<i", f.read(4))[0]
            if t == 6:
                return struct.unpack("<f", f.read(4))[0]
            if t == 7:
                return struct.unpack("<?", f.read(1))[0]
            if t == 8:
                return rs()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                return [rv(et) for _ in range(cnt)]
            if t == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if t == 11:
                return struct.unpack("<q", f.read(8))[0]
            if t == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unknown GGUF value type: {t}")

        for _ in range(nkv):
            key = rs()
            val_type = struct.unpack("<I", f.read(4))[0]
            val = rv(val_type)
            if key == "tokenizer.ggml.tokens":
                return val

    raise ValueError("tokenizer.ggml.tokens not found in GGUF metadata")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gguf",
        type=Path,
        default=Path(r"C:\Users\tsuch\models\gemma-4-12b-it-qat-q4_0.gguf"),
    )
    args = parser.parse_args()

    tokens = read_gguf_tokens(args.gguf)
    print(f"Loaded {len(tokens)} tokens from {args.gguf}")

    mismatches = 0
    print("\n--- Custom Duplex v2 tokens (12 slots) ---")
    for expected_id, expected_tok, logical_name in TOKEN_SPECS:
        actual = tokens[expected_id]
        ok = actual == expected_tok
        if not ok:
            mismatches += 1
        mark = "OK" if ok else "MISMATCH"
        print(f"  [{mark}] id={expected_id:6d} {logical_name:18s} expected={expected_tok!r} actual={actual!r}")

    print("\n--- Reused Gemma 4 native tokens (13 tokens) ---")
    for expected_id, expected_tok in NATIVE_GEMMA4_TOKENS:
        actual = tokens[expected_id] if expected_id < len(tokens) else "<OOB>"
        ok = actual == expected_tok
        if not ok:
            mismatches += 1
        mark = "OK" if ok else "MISMATCH"
        print(f"  [{mark}] id={expected_id:6d} expected={expected_tok!r:18s} actual={actual!r}")

    if mismatches:
        print(f"\nFAILED with {mismatches} mismatches.")
        return 1
    print(f"\nALL {len(TOKEN_SPECS)} protocol tokens + {len(NATIVE_GEMMA4_TOKENS)} Gemma 4 native tokens verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
