"""モデルなしで DuplexSession / サーバを動かす偽エンジン。

判断（SPEAK/LISTEN/IDLE/YIELD）は `heads` の台本だけから出す。音声の中身（音量・無音・長さ）は
一切見ない。同じ台本を別の音声で流して判断が変わらないことを、テストで確かめる。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from tofu_duplex.protocol import ACT_IDLE, ACT_SPEAK, AUDIO_FRAME_SAMPLES, MAX_AUDIO_SPAN_TOKENS as MAX_SPAN, TURN_END

VOCAB = 262144
EOG = 1  # 偽エンジンの終端トークン
CHAR_BASE = 5000


def enc(text: str) -> list[int]:
    return [CHAR_BASE + ord(c) for c in text]


def dec(tok: int) -> str:
    return chr(tok - CHAR_BASE)


class FakeEngine:
    """`heads`: 判断 id の台本。空になったら IDLE。`reply`: 返答の文字列、`endless` なら終わらない。"""

    def __init__(self, heads=(), reply="はい、わかりました。", endless=False):
        self.heads = list(heads)
        self.reply = reply
        self.endless = endless
        self.vocab_size = VOCAB
        self.cfg = SimpleNamespace()
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self.probe_calls = 0
        self._logits = np.zeros(VOCAB, dtype=np.float32)
        self._reply_idx = 0
        self._chunk = 0
        self.max_cur_pos = 0

    # -- tokenizer
    def tokenize(self, text, add_special=False, parse_special=False):
        return enc(text)

    def token_to_piece(self, token_id, special=False):
        return dec(token_id) if token_id >= CHAR_BASE else ""

    def is_eog(self, token_id):
        return int(token_id) == EOG

    # -- KV
    def reset(self):
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0

    def checkpoint(self):
        return self.cur_pos

    def rollback(self, pos):
        if pos < 0 or pos > self.cur_pos:
            raise ValueError(f"bad rollback {pos} (cur_pos={self.cur_pos})")
        self.cur_pos = pos

    def _advance(self, n):
        self.cur_pos += n
        self.max_cur_pos = max(self.max_cur_pos, self.cur_pos)

    def _set_spike(self, tid):
        self._logits = np.zeros(VOCAB, dtype=np.float32)
        self._logits[tid] = 100.0

    def _next_head(self):
        self.probe_calls += 1
        return self.heads.pop(0) if self.heads else ACT_IDLE

    def _reply_logits(self):
        if self.endless:
            # 繰り返し検出に掛からないよう、毎回違う字を出す。
            self._set_spike(CHAR_BASE + 0x4E00 + (self._reply_idx * 7919) % 5000)
        elif self._reply_idx < len(self.reply):
            self._set_spike(CHAR_BASE + ord(self.reply[self._reply_idx]))
        else:
            self._set_spike(TURN_END)
        self._reply_idx += 1

    def decode_tokens(self, tokens, compute_last_logits=False):
        toks = list(tokens)
        self._advance(len(toks))
        if toks and toks[-1] == ACT_SPEAK:
            self._reply_idx = 0
        if compute_last_logits:
            self._reply_logits()
        return len(toks)

    def get_last_logits(self):
        return self._logits

    # -- audio span
    def open_audio_span(self, prefix_ids):
        self._advance(len(prefix_ids))
        self.in_audio_span = True
        self.audio_span_tokens = 0
        self._chunk = 0
        return len(prefix_ids)

    def push_audio_pcm(self, pcm_f32, flush_pad=False, **kw):
        n = len(pcm_f32) // AUDIO_FRAME_SAMPLES  # 中身は見ない
        for _ in range(n):
            if self._chunk >= MAX_SPAN:  # 実エンジンと同じく 20 秒ごとに <audio|><|audio> を挟む
                self._advance(2)
                self._chunk = 0
            self._advance(1)
            self._chunk += 1
        self.audio_span_tokens += n
        return n

    def close_audio_span(self, tail_ids=(), compute_last_logits=True):
        self._advance(len(tail_ids))
        self.in_audio_span = False
        if compute_last_logits:
            self._set_spike(self._next_head())
        return len(tail_ids)


STEP = 3840  # 240 ms


def pcm(kind: str, n_steps: int = 1, seed: int = 0) -> np.ndarray:
    """音量・無音だけが違う音声。判断には影響しないはず。"""
    n = STEP * n_steps
    rng = np.random.default_rng(seed)
    if kind == "silence":
        return np.zeros(n, dtype=np.float32)
    if kind == "quiet":
        return (rng.standard_normal(n) * 1e-4).astype(np.float32)
    if kind == "loud":
        return np.clip(rng.standard_normal(n) * 0.5, -1, 1).astype(np.float32)
    if kind == "tone":
        t = np.arange(n) / 16000.0
        return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    raise ValueError(kind)


AUDIO_KINDS = ("silence", "quiet", "loud", "tone")
