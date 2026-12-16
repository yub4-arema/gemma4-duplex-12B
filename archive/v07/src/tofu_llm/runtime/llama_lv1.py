"""Lv.1 Continuous Streaming Audio Runtime backed directly by llama.dll + mtmd.dll.

Exploits two verified properties of Gemma 4 12B Unified (`gemma4_unified`):
1. Audio projection is 100% frame-independent: 16 kHz mono float32 PCM ->
   640-sample (40 ms, 25 tok/s) non-overlapping frames -> per-frame RMSNorm + Linear.
2. Attention over `<|audio>` spans is strictly causal (llama.cpp#28318).

Therefore, incoming 40 ms / 200 ms PCM chunks can be projected via `mtmd_encode_chunk`
and appended directly into the live KV cache via `llama_batch.embd` inside an open
`<|audio>` span, with zero re-prefill. Speculative turn-taking probes (ending `<audio|>`
and sampling `<|channel>thought` + `ACT_*`) can be rolled back cleanly via
`llama_memory_seq_rm(..., swa_full=True)` whenever the model decides `ACT_LISTEN`.

ABI target: llama.cpp build 12207 (commit 998200491).
"""

from __future__ import annotations

from collections import Counter
import ctypes
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_bool,
    c_char,
    c_char_p,
    c_float,
    c_int,
    c_int8,
    c_int32,
    c_size_t,
    c_uint32,
    c_void_p,
)
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np

# Gemma 4 audio span & channel boundary token IDs (verified against google/gemma-4-12B-it)
AUDIO_START_TOKEN_ID = 256000  # <|audio>
AUDIO_END_TOKEN_ID = 258883  # <audio|>
CHANNEL_END_TOKEN_ID = 101  # <channel|>
TURN_END_TOKEN_ID = 106  # <turn|>

# 16 kHz * 0.04 s = 640 PCM samples per Gemma 4 audio token (25 tok/s)
GEMMA4_AUDIO_SAMPLE_RATE = 16000
GEMMA4_AUDIO_FRAME_SAMPLES = 640

# Protocol & Gemma 4 native special token IDs that must never be suppressed by repeat_penalty
PROTECTED_REPEAT_TOKEN_IDS: frozenset[int] = frozenset(
    list(range(18))  # BOS/EOS/PAD + <unused0>..<unused11> (IDs 6..17)
    + [
        46, 47, 48, 49, 50, 51, 52,  # <|tool>, <tool|>, <|tool_call>, <tool_call|>, <|tool_response>, <tool_response|>, <|"|>
        98, 100, 101, 105, 106,  # <|think|>, <|channel>, <channel|>, <|turn>, <turn|>
        256000, 258881, 258883,  # <|audio>, <|audio|>, <audio|>
    ]
)

_CONTROL_TAG_RE = re.compile(r"<(?:unused\d+|channel\||\|channel|turn\||\|turn|tool_call\||\|tool_call)>")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?\n]+")
_WHITESPACE_PUNCT_RE = re.compile(r"[\s、,・…「」『』（）()\"'’]+")


def apply_repetition_penalty(
    logits: np.ndarray,
    recent_token_ids: Sequence[int],
    repeat_penalty: float = 1.15,
    repeat_last_n: int = 64,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    protected_ids: frozenset[int] = PROTECTED_REPEAT_TOKEN_IDS,
) -> np.ndarray:
    """Apply standard llama.cpp repetition/presence/frequency penalties while protecting control tokens."""
    if not recent_token_ids or repeat_last_n == 0:
        return logits
    has_rep = abs(float(repeat_penalty) - 1.0) > 1e-6
    has_pres = abs(float(presence_penalty)) > 1e-6
    has_freq = abs(float(frequency_penalty)) > 1e-6
    if not (has_rep or has_pres or has_freq):
        return logits

    window = recent_token_ids[-repeat_last_n:] if repeat_last_n > 0 else recent_token_ids
    counts = Counter(tid for tid in window if tid not in protected_ids and 0 <= tid < logits.shape[0])
    if not counts:
        return logits

    out = logits.copy()
    rp = float(repeat_penalty)
    pp = float(presence_penalty)
    fp = float(frequency_penalty)
    for tid, cnt in counts.items():
        val = float(out[tid])
        if has_rep:
            val = val * rp if val <= 0.0 else val / rp
        if has_pres:
            val -= pp
        if has_freq:
            val -= fp * float(cnt)
        out[tid] = val
    return out


def has_token_ngram_loop(
    token_ids: Sequence[int],
    min_n: int = 4,
    max_n: int = 24,
    min_repeats: int = 3,
) -> bool:
    """Return True if the tail of `token_ids` consists of `min_repeats` identical consecutive n-grams."""
    total = len(token_ids)
    if total < min_n * min_repeats:
        return False
    upper = min(max_n, total // min_repeats)
    for n in range(min_n, upper + 1):
        tail = token_ids[total - n :]
        matched = True
        for r in range(2, min_repeats + 1):
            start = total - r * n
            if token_ids[start : start + n] != tail:
                matched = False
                break
        if matched:
            return True
    return False


def has_sentence_repetition_loop(
    text: str,
    min_chars: int = 5,
    max_consecutive: int = 2,
    max_total: int = 3,
) -> bool:
    """Return True if the same normalized sentence repeats consecutively or excessively in one turn."""
    if not text:
        return False
    # Strip <channel>thought ... <channel|> prefix if present so we only inspect spoken body
    if "<channel|>" in text:
        text = text.split("<channel|>", 1)[1]
    cleaned = _CONTROL_TAG_RE.sub("", text)
    raw_parts = _SENTENCE_SPLIT_RE.split(cleaned)
    # Only evaluate completed sentences (drop trailing incomplete fragment if no trailing terminator)
    if cleaned and not _SENTENCE_SPLIT_RE.search(cleaned[-1]):
        raw_parts = raw_parts[:-1]

    sentences: list[str] = []
    for part in raw_parts:
        norm = _WHITESPACE_PUNCT_RE.sub("", part).strip()
        if len(norm) >= min_chars:
            sentences.append(norm)
    if not sentences:
        return False

    counts: Counter[str] = Counter()
    prev = ""
    run = 0
    for s in sentences:
        counts[s] += 1
        if counts[s] >= max_total:
            return True
        if s == prev:
            run += 1
            if run >= max_consecutive:
                return True
        else:
            prev = s
            run = 1
    return False

# Enums from llama.h / ggml.h / mtmd.h (commit 998200491)
LLAMA_FLASH_ATTN_TYPE_AUTO = -1
LLAMA_FLASH_ATTN_TYPE_DISABLED = 0
LLAMA_FLASH_ATTN_TYPE_ENABLED = 1

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

MTMD_INPUT_CHUNK_TYPE_TEXT = 0
MTMD_INPUT_CHUNK_TYPE_IMAGE = 1
MTMD_INPUT_CHUNK_TYPE_AUDIO = 2


# ---------------------------------------------------------------------------
# C ABI Structs (exact layout from llama.h & mtmd.h @ commit 998200491)
# ---------------------------------------------------------------------------

class LlamaModelParams(Structure):
    _fields_ = [
        ("devices", c_void_p),
        ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32),
        ("split_mode", c_int32),
        ("load_mode", c_int32),
        ("lazy_mode", c_int32),
        ("main_gpu", c_int32),
        ("tensor_split", POINTER(c_float)),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool),
        ("check_tensors", c_bool),
        ("use_extra_bufts", c_bool),
        ("no_host", c_bool),
        ("no_alloc", c_bool),
        ("load_mtp", c_bool),
    ]


class LlamaContextParams(Structure):
    _fields_ = [
        ("n_ctx", c_uint32),
        ("n_batch", c_uint32),
        ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32),
        ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32),
        ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32),
        ("n_threads_batch", c_int32),
        ("ctx_type", c_int32),
        ("rope_scaling_type", c_int32),
        ("pooling_type", c_int32),
        ("attention_type", c_int32),
        ("flash_attn_type", c_int32),
        ("rope_freq_base", c_float),
        ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float),
        ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float),
        ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("defrag_thold", c_float),
        ("cb_eval", c_void_p),
        ("cb_eval_user_data", c_void_p),
        ("type_k", c_int32),
        ("type_v", c_int32),
        ("moe_cache_size", c_size_t),
        ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("embeddings", c_bool),
        ("offload_kqv", c_bool),
        ("no_perf", c_bool),
        ("op_offload", c_bool),
        ("swa_full", c_bool),
        ("kv_unified", c_bool),
        ("samplers", c_void_p),
        ("n_samplers", c_size_t),
        ("ctx_other", c_void_p),
    ]


class LlamaBatch(Structure):
    _fields_ = [
        ("n_tokens", c_int32),
        ("token", POINTER(c_int32)),
        ("embd", POINTER(c_float)),
        ("pos", POINTER(c_int32)),
        ("n_seq_id", POINTER(c_int32)),
        ("seq_id", POINTER(POINTER(c_int32))),
        ("logits", POINTER(c_int8)),
    ]


class MtmdContextParams(Structure):
    _fields_ = [
        ("use_gpu", c_bool),
        ("device", c_void_p),
        ("print_timings", c_bool),
        ("n_threads", c_int),
        ("image_marker", c_char_p),
        ("media_marker", c_char_p),
        ("flash_attn_type", c_int32),
        ("warmup", c_bool),
        ("image_min_tokens", c_int),
        ("image_max_tokens", c_int),
        ("cb_eval", c_void_p),
        ("cb_eval_user_data", c_void_p),
        ("batch_max_tokens", c_int32),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
    ]


class MtmdInputText(Structure):
    _fields_ = [
        ("text", c_char_p),
        ("text_len", c_size_t),
        ("add_special", c_bool),
        ("parse_special", c_bool),
    ]


# ---------------------------------------------------------------------------
# DLL loader & C symbol binding
# ---------------------------------------------------------------------------

def default_llama_cpp_dir() -> Path:
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        cand = Path(local_app) / "Programs" / "llama.cpp" / "current"
        if cand.exists():
            return cand
    return Path(".")


class LlamaBindings:
    """Thin ctypes binding around llama.dll + mtmd.dll."""

    def __init__(self, dll_dir: Path | str | None = None) -> None:
        self.dll_dir = Path(dll_dir) if dll_dir else default_llama_cpp_dir()
        self._dll_dir_handle = None
        if os.name == "nt" and self.dll_dir.exists():
            # Prepend to PATH so ggml-cuda.dll resolves cublas64_13.dll / cudart64_13.dll via LoadLibrary
            cur_path = os.environ.get("PATH", "")
            dll_str = str(self.dll_dir)
            if dll_str.lower() not in cur_path.lower():
                os.environ["PATH"] = dll_str + os.pathsep + cur_path
            self._dll_dir_handle = os.add_dll_directory(dll_str)
            ggml_path = str(self.dll_dir / "ggml.dll")
            llama_path = str(self.dll_dir / "llama.dll")
            mtmd_path = str(self.dll_dir / "mtmd.dll")
        else:
            ggml_path = str(self.dll_dir / "libggml.so")
            llama_path = str(self.dll_dir / "libllama.so")
            mtmd_path = str(self.dll_dir / "libmtmd.so")

        self.ggml = ctypes.CDLL(ggml_path)
        self.llama = ctypes.CDLL(llama_path)
        self.mtmd = ctypes.CDLL(mtmd_path)
        self._bind()

    def _bind(self) -> None:
        G = self.ggml
        L = self.llama
        M = self.mtmd

        # ggml.dll dynamic backend loader
        if hasattr(G, "ggml_backend_load_all_from_path"):
            G.ggml_backend_load_all_from_path.argtypes = [c_char_p]
            G.ggml_backend_load_all_from_path.restype = None
        if hasattr(G, "ggml_backend_load_all"):
            G.ggml_backend_load_all.argtypes = []
            G.ggml_backend_load_all.restype = None

        # llama.dll
        self._LOG_CB_TYPE = ctypes.CFUNCTYPE(None, c_int, c_char_p, c_void_p)
        if hasattr(L, "llama_log_set"):
            L.llama_log_set.argtypes = [self._LOG_CB_TYPE, c_void_p]
            L.llama_log_set.restype = None

        L.llama_backend_init.argtypes = []
        L.llama_backend_init.restype = None

        L.llama_model_default_params.argtypes = []
        L.llama_model_default_params.restype = LlamaModelParams

        L.llama_context_default_params.argtypes = []
        L.llama_context_default_params.restype = LlamaContextParams

        L.llama_model_load_from_file.argtypes = [c_char_p, LlamaModelParams]
        L.llama_model_load_from_file.restype = c_void_p

        L.llama_model_free.argtypes = [c_void_p]
        L.llama_model_free.restype = None

        L.llama_init_from_model.argtypes = [c_void_p, LlamaContextParams]
        L.llama_init_from_model.restype = c_void_p

        L.llama_free.argtypes = [c_void_p]
        L.llama_free.restype = None

        L.llama_model_get_vocab.argtypes = [c_void_p]
        L.llama_model_get_vocab.restype = c_void_p

        L.llama_model_n_embd.argtypes = [c_void_p]
        L.llama_model_n_embd.restype = c_int32

        if hasattr(L, "llama_model_n_embd_inp"):
            L.llama_model_n_embd_inp.argtypes = [c_void_p]
            L.llama_model_n_embd_inp.restype = c_int32

        L.llama_vocab_n_tokens.argtypes = [c_void_p]
        L.llama_vocab_n_tokens.restype = c_int32

        L.llama_vocab_is_eog.argtypes = [c_void_p, c_int32]
        L.llama_vocab_is_eog.restype = c_bool

        L.llama_tokenize.argtypes = [
            c_void_p, c_char_p, c_int32, POINTER(c_int32), c_int32, c_bool, c_bool
        ]
        L.llama_tokenize.restype = c_int32

        L.llama_token_to_piece.argtypes = [
            c_void_p, c_int32, POINTER(c_char), c_int32, c_int32, c_bool
        ]
        L.llama_token_to_piece.restype = c_int32

        L.llama_decode.argtypes = [c_void_p, LlamaBatch]
        L.llama_decode.restype = c_int32

        L.llama_get_logits_ith.argtypes = [c_void_p, c_int32]
        L.llama_get_logits_ith.restype = POINTER(c_float)

        L.llama_get_memory.argtypes = [c_void_p]
        L.llama_get_memory.restype = c_void_p

        L.llama_memory_clear.argtypes = [c_void_p, c_bool]
        L.llama_memory_clear.restype = None

        L.llama_memory_seq_rm.argtypes = [c_void_p, c_int32, c_int32, c_int32]
        L.llama_memory_seq_rm.restype = c_bool

        L.llama_memory_seq_pos_max.argtypes = [c_void_p, c_int32]
        L.llama_memory_seq_pos_max.restype = c_int32

        # mtmd.dll
        M.mtmd_context_params_default.argtypes = []
        M.mtmd_context_params_default.restype = MtmdContextParams

        M.mtmd_init_from_file.argtypes = [c_char_p, c_void_p, MtmdContextParams]
        M.mtmd_init_from_file.restype = c_void_p

        M.mtmd_free.argtypes = [c_void_p]
        M.mtmd_free.restype = None

        M.mtmd_support_audio.argtypes = [c_void_p]
        M.mtmd_support_audio.restype = c_bool

        M.mtmd_get_audio_sample_rate.argtypes = [c_void_p]
        M.mtmd_get_audio_sample_rate.restype = c_int

        M.mtmd_default_marker.argtypes = []
        M.mtmd_default_marker.restype = c_char_p

        M.mtmd_bitmap_init_from_audio.argtypes = [c_size_t, POINTER(c_float)]
        M.mtmd_bitmap_init_from_audio.restype = c_void_p

        M.mtmd_bitmap_free.argtypes = [c_void_p]
        M.mtmd_bitmap_free.restype = None

        M.mtmd_input_chunks_init.argtypes = []
        M.mtmd_input_chunks_init.restype = c_void_p

        M.mtmd_input_chunks_free.argtypes = [c_void_p]
        M.mtmd_input_chunks_free.restype = None

        M.mtmd_input_chunks_size.argtypes = [c_void_p]
        M.mtmd_input_chunks_size.restype = c_size_t

        M.mtmd_input_chunks_get.argtypes = [c_void_p, c_size_t]
        M.mtmd_input_chunks_get.restype = c_void_p

        M.mtmd_input_chunk_get_type.argtypes = [c_void_p]
        M.mtmd_input_chunk_get_type.restype = c_int32

        M.mtmd_input_chunk_get_n_tokens.argtypes = [c_void_p]
        M.mtmd_input_chunk_get_n_tokens.restype = c_size_t

        M.mtmd_tokenize.argtypes = [
            c_void_p, c_void_p, POINTER(MtmdInputText), POINTER(c_void_p), c_size_t
        ]
        M.mtmd_tokenize.restype = c_int32

        M.mtmd_encode_chunk.argtypes = [c_void_p, c_void_p]
        M.mtmd_encode_chunk.restype = c_int32

        M.mtmd_get_output_embd.argtypes = [c_void_p]
        M.mtmd_get_output_embd.restype = POINTER(c_float)


# ---------------------------------------------------------------------------
# High-level Lv.1 Streaming Engine
# ---------------------------------------------------------------------------

@dataclass
class Lv1Config:
    model_path: str
    mmproj_path: str
    dll_dir: str | None = None
    n_gpu_layers: int = 99
    n_ctx: int = 8192
    n_batch: int = 2048
    n_ubatch: int = 512
    n_threads: int = 8
    flash_attn: bool = True
    kv_q8_0: bool = True
    swa_full: bool = True
    mtmd_use_gpu: bool = True
    max_audio_span_tokens: int = 500  # 20.0s; stay safely below 30s (750 tok) loop cliff
    quiet: bool = True


class Lv1StreamingEngine:
    """Continuous 40ms-frame audio streaming + SWA KV rollback engine for Gemma 4 12B."""

    def __init__(self, cfg: Lv1Config) -> None:
        self.cfg = cfg
        self.lib = LlamaBindings(cfg.dll_dir)
        L = self.lib.llama
        M = self.lib.mtmd

        self._log_cb = None
        if cfg.quiet and hasattr(L, "llama_log_set"):
            # GGML_LOG_LEVEL_ERROR = 4
            def _quiet_cb(level: int, text: bytes, _user_data: int) -> None:
                if level >= 4 and text:
                    import sys
                    sys.stderr.write(text.decode("utf-8", errors="replace"))
            self._log_cb = self.lib._LOG_CB_TYPE(_quiet_cb)
            L.llama_log_set(self._log_cb, None)

        if hasattr(self.lib.ggml, "ggml_backend_load_all_from_path"):
            self.lib.ggml.ggml_backend_load_all_from_path(str(self.lib.dll_dir).encode("utf-8"))
        elif hasattr(self.lib.ggml, "ggml_backend_load_all"):
            self.lib.ggml.ggml_backend_load_all()
        L.llama_backend_init()

        mparams = L.llama_model_default_params()
        mparams.n_gpu_layers = cfg.n_gpu_layers
        self.model = L.llama_model_load_from_file(cfg.model_path.encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF model: {cfg.model_path}")

        cparams = L.llama_context_default_params()
        cparams.n_ctx = cfg.n_ctx
        cparams.n_batch = cfg.n_batch
        cparams.n_ubatch = cfg.n_ubatch
        cparams.n_seq_max = 1
        cparams.n_threads = cfg.n_threads
        cparams.n_threads_batch = cfg.n_threads
        cparams.flash_attn_type = (
            LLAMA_FLASH_ATTN_TYPE_ENABLED if cfg.flash_attn else LLAMA_FLASH_ATTN_TYPE_DISABLED
        )
        if cfg.kv_q8_0:
            cparams.type_k = GGML_TYPE_Q8_0
            cparams.type_v = GGML_TYPE_Q8_0
        # Critical for Gemma 4 SWA KV cache rollback (llama.cpp#29045)
        cparams.swa_full = cfg.swa_full

        self.ctx = L.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            L.llama_model_free(self.model)
            self.model = None
            raise RuntimeError("Failed to create llama_context")

        mtmd_params = M.mtmd_context_params_default()
        mtmd_params.use_gpu = cfg.mtmd_use_gpu
        mtmd_params.n_threads = cfg.n_threads
        mtmd_params.print_timings = False
        mtmd_params.warmup = False
        mtmd_params.flash_attn_type = cparams.flash_attn_type

        self.mtmd_ctx = M.mtmd_init_from_file(
            cfg.mmproj_path.encode("utf-8"), self.model, mtmd_params
        )
        if not self.mtmd_ctx:
            L.llama_free(self.ctx)
            L.llama_model_free(self.model)
            self.ctx = None
            self.model = None
            raise RuntimeError(f"Failed to load mmproj: {cfg.mmproj_path}")

        if not M.mtmd_support_audio(self.mtmd_ctx):
            self.close()
            raise RuntimeError("Loaded mmproj does not support audio input")

        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = int(L.llama_vocab_n_tokens(self.vocab))
        if hasattr(L, "llama_model_n_embd_inp"):
            self.n_embd_inp = int(L.llama_model_n_embd_inp(self.model))
        else:
            self.n_embd_inp = int(L.llama_model_n_embd(self.model))
        self.sample_rate = int(M.mtmd_get_audio_sample_rate(self.mtmd_ctx))
        self.media_marker = M.mtmd_default_marker()
        self.mem = L.llama_get_memory(self.ctx)

        # Reusable seq_id=0 cell
        self._seq0 = (c_int32 * 1)(0)

        # Streaming state
        self.cur_pos: int = 0
        self.in_audio_span: bool = False
        self.audio_span_tokens: int = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._recent_generated_tokens: list[tuple[int, int]] = []

    def close(self) -> None:
        if getattr(self, "mtmd_ctx", None):
            self.lib.mtmd.mtmd_free(self.mtmd_ctx)
            self.mtmd_ctx = None
        if getattr(self, "ctx", None):
            self.lib.llama.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.lib.llama.llama_model_free(self.model)
            self.model = None

    def __enter__(self) -> "Lv1StreamingEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Tokenization helpers
    # ------------------------------------------------------------------

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(len(raw) + 8, 16)
        buf = (c_int32 * cap)()
        n = self.lib.llama.llama_tokenize(
            self.vocab, raw, len(raw), buf, cap, add_special, parse_special
        )
        if n < 0:
            cap = -n
            buf = (c_int32 * cap)()
            n = self.lib.llama.llama_tokenize(
                self.vocab, raw, len(raw), buf, cap, add_special, parse_special
            )
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed with code {n}")
        return [int(buf[i]) for i in range(n)]

    def token_to_piece(self, token_id: int, special: bool = True) -> str:
        buf = (c_char * 128)()
        n = self.lib.llama.llama_token_to_piece(self.vocab, token_id, buf, 128, 0, special)
        if n < 0:
            buf = (c_char * (-n + 1))()
            n = self.lib.llama.llama_token_to_piece(self.vocab, token_id, buf, -n + 1, 0, special)
        return bytes(buf[:n]).decode("utf-8", errors="replace")

    def detokenize(self, token_ids: Iterable[int], special: bool = True) -> str:
        return "".join(self.token_to_piece(tid, special=special) for tid in token_ids)

    # ------------------------------------------------------------------
    # KV Cache & Low-level Batch Decode
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.lib.llama.llama_memory_clear(self.mem, True)
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._recent_generated_tokens.clear()

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        if pos < 0 or pos > self.cur_pos:
            raise ValueError(f"Invalid rollback pos={pos} (cur_pos={self.cur_pos})")
        if pos == self.cur_pos:
            return
        ok = self.lib.llama.llama_memory_seq_rm(self.mem, 0, pos, -1)
        if not ok:
            raise RuntimeError(
                f"llama_memory_seq_rm(seq=0, p0={pos}, p1=-1) failed! "
                "Ensure swa_full=True is enabled."
            )
        self.cur_pos = pos
        if self._recent_generated_tokens:
            self._recent_generated_tokens = [
                (p, tid) for p, tid in self._recent_generated_tokens if p < pos
            ]

    def kv_pos_max(self) -> int:
        return int(self.lib.llama.llama_memory_seq_pos_max(self.mem, 0))

    def decode_tokens(self, tokens: list[int], compute_last_logits: bool = False) -> int:
        if not tokens:
            return 0
        step = self.cfg.n_ubatch
        total = len(tokens)
        for start in range(0, total, step):
            chunk = tokens[start : start + step]
            n = len(chunk)
            is_last_chunk = (start + n) == total

            tok_arr = np.asarray(chunk, dtype=np.int32)
            pos_arr = np.arange(self.cur_pos, self.cur_pos + n, dtype=np.int32)
            n_seq_arr = np.ones(n, dtype=np.int32)
            seq_ptrs = (POINTER(c_int32) * n)(*[self._seq0 for _ in range(n)])
            logits_arr = np.zeros(n, dtype=np.int8)
            if compute_last_logits and is_last_chunk:
                logits_arr[-1] = 1

            batch = LlamaBatch(
                n_tokens=n,
                token=tok_arr.ctypes.data_as(POINTER(c_int32)),
                embd=None,
                pos=pos_arr.ctypes.data_as(POINTER(c_int32)),
                n_seq_id=n_seq_arr.ctypes.data_as(POINTER(c_int32)),
                seq_id=seq_ptrs,
                logits=logits_arr.ctypes.data_as(POINTER(c_int8)),
            )
            rc = self.lib.llama.llama_decode(self.ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_decode(tokens, n={n}, pos={self.cur_pos}) failed: rc={rc}")
            self.cur_pos += n
        return total

    def decode_text(
        self,
        text: str,
        add_special: bool = False,
        parse_special: bool = True,
        compute_last_logits: bool = False,
    ) -> int:
        toks = self.tokenize(text, add_special=add_special, parse_special=parse_special)
        return self.decode_tokens(toks, compute_last_logits=compute_last_logits)

    def decode_embeddings(self, embd: np.ndarray, compute_last_logits: bool = False) -> int:
        """Feed [n_tokens, n_embd_inp] float32 embeddings directly into llama_decode."""
        if embd.ndim != 2 or embd.shape[1] != self.n_embd_inp:
            raise ValueError(f"Expected embd shape [N, {self.n_embd_inp}], got {embd.shape}")
        embd = np.ascontiguousarray(embd, dtype=np.float32)
        total = int(embd.shape[0])
        if total == 0:
            return 0

        step = self.cfg.n_ubatch
        for start in range(0, total, step):
            sub = np.ascontiguousarray(embd[start : start + step], dtype=np.float32)
            n = int(sub.shape[0])
            is_last_chunk = (start + n) == total

            pos_arr = np.arange(self.cur_pos, self.cur_pos + n, dtype=np.int32)
            n_seq_arr = np.ones(n, dtype=np.int32)
            seq_ptrs = (POINTER(c_int32) * n)(*[self._seq0 for _ in range(n)])
            logits_arr = np.zeros(n, dtype=np.int8)
            if compute_last_logits and is_last_chunk:
                logits_arr[-1] = 1

            batch = LlamaBatch(
                n_tokens=n,
                token=None,
                embd=sub.ctypes.data_as(POINTER(c_float)),
                pos=pos_arr.ctypes.data_as(POINTER(c_int32)),
                n_seq_id=n_seq_arr.ctypes.data_as(POINTER(c_int32)),
                seq_id=seq_ptrs,
                logits=logits_arr.ctypes.data_as(POINTER(c_int8)),
            )
            rc = self.lib.llama.llama_decode(self.ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_decode(embd, n={n}, pos={self.cur_pos}) failed: rc={rc}")
            self.cur_pos += n
        return total

    # ------------------------------------------------------------------
    # Continuous Streaming Audio Span API
    # ------------------------------------------------------------------

    def encode_audio_pcm(self, pcm_f32: np.ndarray) -> np.ndarray:
        """Encode 16kHz mono float32 PCM into [n_frames, n_embd_inp] float32 embeddings."""
        pcm = np.ascontiguousarray(pcm_f32, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return np.zeros((0, self.n_embd_inp), dtype=np.float32)

        M = self.lib.mtmd
        bmp = M.mtmd_bitmap_init_from_audio(pcm.size, pcm.ctypes.data_as(POINTER(c_float)))
        if not bmp:
            raise RuntimeError("mtmd_bitmap_init_from_audio failed")
        chunks = M.mtmd_input_chunks_init()
        try:
            inp = MtmdInputText(
                text=self.media_marker,
                text_len=len(self.media_marker),
                add_special=False,
                parse_special=True,
            )
            bmps = (c_void_p * 1)(bmp)
            rc = M.mtmd_tokenize(self.mtmd_ctx, chunks, byref(inp), bmps, 1)
            if rc != 0:
                raise RuntimeError(f"mtmd_tokenize failed: rc={rc}")

            n_chunks = int(M.mtmd_input_chunks_size(chunks))
            audio_chunk = None
            for i in range(n_chunks):
                ch = M.mtmd_input_chunks_get(chunks, i)
                if int(M.mtmd_input_chunk_get_type(ch)) == MTMD_INPUT_CHUNK_TYPE_AUDIO:
                    audio_chunk = ch
                    break
            if audio_chunk is None:
                raise RuntimeError("mtmd_tokenize produced no MTMD_INPUT_CHUNK_TYPE_AUDIO chunk")

            n_toks = int(M.mtmd_input_chunk_get_n_tokens(audio_chunk))
            rc = M.mtmd_encode_chunk(self.mtmd_ctx, audio_chunk)
            if rc != 0:
                raise RuntimeError(f"mtmd_encode_chunk failed: rc={rc}")

            embd_ptr = M.mtmd_get_output_embd(self.mtmd_ctx)
            if not embd_ptr:
                raise RuntimeError("mtmd_get_output_embd returned NULL")
            arr = np.ctypeslib.as_array(embd_ptr, shape=(n_toks, self.n_embd_inp))
            return np.array(arr, dtype=np.float32, copy=True)
        finally:
            M.mtmd_input_chunks_free(chunks)
            M.mtmd_bitmap_free(bmp)

    def begin_audio_span(self, prefix_text: str = "") -> int:
        """Open a continuous `<|audio>` span in the KV cache."""
        if self.in_audio_span:
            raise RuntimeError("Audio span is already open")
        n = 0
        if prefix_text:
            n += self.decode_text(prefix_text, add_special=False, parse_special=True)
        n += self.decode_tokens([AUDIO_START_TOKEN_ID], compute_last_logits=False)
        self.in_audio_span = True
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        return n

    def push_audio_pcm(self, pcm_f32: np.ndarray, flush_pad: bool = False) -> int:
        """Append arbitrary-length 16kHz PCM chunk into the currently open `<|audio>` span.

        Buffers partial 640-sample (40ms) remainders automatically across calls so
        every emitted frame aligns cleanly with Gemma 4's 40ms frame grid.
        """
        if not self.in_audio_span:
            raise RuntimeError("Call begin_audio_span() before push_audio_pcm()")
        chunk = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if chunk.size:
            buf = np.concatenate([self._pcm_tail, chunk]) if self._pcm_tail.size else chunk
        else:
            buf = self._pcm_tail

        n_full = (buf.size // GEMMA4_AUDIO_FRAME_SAMPLES) * GEMMA4_AUDIO_FRAME_SAMPLES
        to_encode = buf[:n_full]
        rem = buf[n_full:]

        if flush_pad and rem.size > 0:
            pad = np.zeros(GEMMA4_AUDIO_FRAME_SAMPLES - rem.size, dtype=np.float32)
            to_encode = np.concatenate([to_encode, rem, pad]) if to_encode.size else np.concatenate([rem, pad])
            self._pcm_tail = np.zeros(0, dtype=np.float32)
        else:
            self._pcm_tail = rem.copy()

        if to_encode.size == 0:
            return 0

        embd = self.encode_audio_pcm(to_encode)
        n = self.decode_embeddings(embd, compute_last_logits=False)
        self.audio_span_tokens += n
        return n

    def split_audio_span_if_needed(self) -> bool:
        """Split an overly long open `<|audio>` span before Gemma 4's 30s (750 tok) cliff."""
        if not self.in_audio_span or self.audio_span_tokens < self.cfg.max_audio_span_tokens:
            return False
        self.decode_tokens([AUDIO_END_TOKEN_ID, AUDIO_START_TOKEN_ID], compute_last_logits=False)
        self.audio_span_tokens = 0
        return True

    def reset_audio_span_with_lookback(
        self,
        span_start_pos: int,
        prefix_text: str,
        lookback_pcm: np.ndarray | None = None,
    ) -> int:
        """Evict an idle audio span from KV and reopen with optional lookback PCM tail."""
        self.rollback(span_start_pos)
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        n = self.begin_audio_span(prefix_text)
        if lookback_pcm is not None and lookback_pcm.size >= GEMMA4_AUDIO_FRAME_SAMPLES:
            n_frames = (lookback_pcm.size // GEMMA4_AUDIO_FRAME_SAMPLES) * GEMMA4_AUDIO_FRAME_SAMPLES
            n += self.push_audio_pcm(lookback_pcm[-n_frames:], flush_pad=False)
        return n

    def rewind_and_recommit_turn(self, turn_start_pos: int, replacement_text: str) -> int:
        """Rewind KV to `turn_start_pos` and re-prefill only the played prefix turn."""
        self.rollback(turn_start_pos)
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        if not replacement_text:
            return 0
        return self.decode_text(
            replacement_text,
            add_special=False,
            parse_special=True,
            compute_last_logits=False,
        )

    def end_audio_span(self, suffix_text: str = "", compute_last_logits: bool = True) -> int:
        """Close the open `<|audio>` span with `<audio|>` + optional suffix text."""
        if not self.in_audio_span:
            raise RuntimeError("No open audio span to close")
        n = 0
        if self._pcm_tail.size > 0:
            n += self.push_audio_pcm(np.zeros(0, dtype=np.float32), flush_pad=True)
        suffix_tokens = [AUDIO_END_TOKEN_ID]
        if suffix_text:
            suffix_tokens.extend(self.tokenize(suffix_text, add_special=False, parse_special=True))
        n += self.decode_tokens(suffix_tokens, compute_last_logits=compute_last_logits)
        self.in_audio_span = False
        return n

    # ------------------------------------------------------------------
    # Speculative Probe & Greedy Generation
    # ------------------------------------------------------------------

    def get_last_logits(self) -> np.ndarray:
        ptr = self.lib.llama.llama_get_logits_ith(self.ctx, -1)
        if not ptr:
            raise RuntimeError("llama_get_logits_ith(-1) returned NULL")
        return np.array(np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)), dtype=np.float32, copy=True)

    def sample_next_token(
        self,
        logits: np.ndarray,
        temperature: float = 0.0,
        top_p: float = 0.9,
        logit_bias: dict[int, float] | None = None,
        recent_token_ids: Sequence[int] | None = None,
        repeat_penalty: float = 1.0,
        repeat_last_n: int = 64,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
    ) -> int:
        if recent_token_ids:
            logits = apply_repetition_penalty(
                logits,
                recent_token_ids=recent_token_ids,
                repeat_penalty=repeat_penalty,
                repeat_last_n=repeat_last_n,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
        if logit_bias:
            logits = logits.copy()
            for tid, bias in logit_bias.items():
                if 0 <= tid < logits.shape[0]:
                    logits[tid] += float(bias)
        if temperature <= 1e-6:
            return int(np.argmax(logits))
        scaled = logits / float(temperature)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        if 0.0 < top_p < 1.0:
            order = np.argsort(probs)[::-1]
            sorted_p = probs[order]
            cdf = np.cumsum(sorted_p)
            cutoff = int(np.searchsorted(cdf, top_p)) + 1
            keep = order[: max(1, cutoff)]
            keep_p = probs[keep]
            keep_p = keep_p / np.sum(keep_p)
            return int(np.random.choice(keep, p=keep_p))
        return int(np.random.choice(logits.shape[0], p=probs))

    def generate_stream(
        self,
        max_new_tokens: int = 192,
        stop_token_ids: set[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 0.9,
        logit_bias: dict[int, float] | None = None,
        repeat_penalty: float = 1.15,
        repeat_last_n: int = 64,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        stop_on_repetition: bool = True,
        thought_budget_cap: int | None = None,
    ):
        """Yield `(token_id, piece)` one token at a time from the live KV cache."""
        stops = set(stop_token_ids) if stop_token_ids is not None else {TURN_END_TOKEN_ID}
        turn_token_ids: list[int] = []
        turn_pieces: list[str] = []
        history_cap = max(256, int(repeat_last_n) * 2) if repeat_last_n > 0 else 256
        seen_channel_end = False
        thought_tokens = 0

        for _ in range(max_new_tokens):
            if (
                thought_budget_cap is not None
                and not seen_channel_end
                and thought_tokens >= int(thought_budget_cap)
            ):
                next_id = CHANNEL_END_TOKEN_ID
                piece = "<channel|>"
                seen_channel_end = True
            else:
                logits = self.get_last_logits()
                recent_ids = [tid for _, tid in self._recent_generated_tokens]
                next_id = self.sample_next_token(
                    logits,
                    temperature=temperature,
                    top_p=top_p,
                    logit_bias=logit_bias,
                    recent_token_ids=recent_ids,
                    repeat_penalty=repeat_penalty,
                    repeat_last_n=repeat_last_n,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                )
                if self.lib.llama.llama_vocab_is_eog(self.vocab, next_id) or next_id in stops:
                    break
                if stop_on_repetition and has_token_ngram_loop(turn_token_ids + [next_id]):
                    break
                piece = self.token_to_piece(next_id, special=True)
                if next_id == CHANNEL_END_TOKEN_ID or piece == "<channel|>":
                    seen_channel_end = True
                elif not seen_channel_end:
                    thought_tokens += 1

            pos_before = self.cur_pos
            self.decode_tokens([next_id], compute_last_logits=True)
            turn_token_ids.append(next_id)
            turn_pieces.append(piece)
            self._recent_generated_tokens.append((pos_before, next_id))
            if len(self._recent_generated_tokens) > history_cap:
                self._recent_generated_tokens = self._recent_generated_tokens[-history_cap:]
            yield next_id, piece
            if stop_on_repetition and has_sentence_repetition_loop("".join(turn_pieces)):
                break

    def generate_greedy(
        self,
        max_new_tokens: int = 128,
        stop_token_ids: set[int] | None = None,
    ) -> tuple[list[int], str]:
        out_ids: list[int] = []
        pieces: list[str] = []
        for tid, piece in self.generate_stream(
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_token_ids,
            temperature=0.0,
            repeat_penalty=1.0,
            stop_on_repetition=False,
        ):
            out_ids.append(tid)
            pieces.append(piece)
        return out_ids, "".join(pieces)

    def speculative_probe(
        self,
        suffix_text: str,
        max_new_tokens: int = 48,
        stop_token_ids: set[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 0.9,
        logit_bias: dict[int, float] | None = None,
        repeat_penalty: float = 1.15,
        repeat_last_n: int = 64,
        stop_on_repetition: bool = True,
        thought_budget_cap: int | None = 16,
    ) -> tuple[list[int], str, int]:
        """Temporarily close `<audio|>` + suffix_text to probe turn-taking without losing stream state.

        Returns `(token_ids, text, rollback_pos)`.
        If the model outputs `ACT_LISTEN` or `ACT_IDLE`, roll back to erase the speculative probe.
        """
        if not self.in_audio_span:
            raise RuntimeError("speculative_probe requires an open audio span")
        cp = self.checkpoint()
        saved_tail = self._pcm_tail.copy()
        saved_audio_tokens = self.audio_span_tokens
        # Note: do NOT flush partial PCM tail during speculative probe so rollback stays frame-exact
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        try:
            suffix_tokens = [AUDIO_END_TOKEN_ID]
            if suffix_text:
                suffix_tokens.extend(self.tokenize(suffix_text, add_special=False, parse_special=True))
            self.decode_tokens(suffix_tokens, compute_last_logits=True)
            toks: list[int] = []
            pieces: list[str] = []
            for tid, piece in self.generate_stream(
                max_new_tokens=max_new_tokens,
                stop_token_ids=stop_token_ids,
                temperature=temperature,
                top_p=top_p,
                logit_bias=logit_bias,
                repeat_penalty=repeat_penalty,
                repeat_last_n=repeat_last_n,
                stop_on_repetition=stop_on_repetition,
                thought_budget_cap=thought_budget_cap,
            ):
                toks.append(tid)
                pieces.append(piece)
            return toks, "".join(pieces), cp
        finally:
            self._pcm_tail = saved_tail
            self.audio_span_tokens = saved_audio_tokens

    def rollback_to_audio_span(self, pos: int) -> None:
        """Roll back KV cache after a speculative probe and keep the `<|audio>` span open."""
        self.rollback(pos)
        self.in_audio_span = True
