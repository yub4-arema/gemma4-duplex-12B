"""Clean-room ctypes binding to `llama.dll` + `mtmd.dll` for Gemma 4 12B streaming (`v09`).

Targets `llama.cpp build 12207` (`commit 998200491`) with continuous 40 ms PCM audio
projection into KV cache and exact SWA rollback (`swa_full=True`). Also exposes a
zero-VRAM `vocab_only=True` tokenizer helper (`Gemma4Tokenizer`) for dataset/audit tools.
"""

from __future__ import annotations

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
    c_ubyte,
    c_uint32,
    c_void_p,
)
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .protocol import (
    AUDIO_FRAME_SAMPLES,
    BOA_ID,
    EOA_ID,
    MAX_AUDIO_SPAN_TOKENS,
    EOI_ID,
    IMAGE_BOI_ID,
    STEP_FRAMES,
    verify_tokenizer_bijection,
)
from .vision import EncodedImage, image_digest

LLAMA_FLASH_ATTN_TYPE_DISABLED = 0
LLAMA_FLASH_ATTN_TYPE_ENABLED = 1
GGML_TYPE_Q8_0 = 8
GEMMA4_IMAGE_MAX_TOKENS = 1120  # mmproj metadata value (llama-server logs it as `original=1120`)
MTMD_INPUT_CHUNK_TYPE_TEXT = 0
MTMD_INPUT_CHUNK_TYPE_IMAGE = 1
MTMD_INPUT_CHUNK_TYPE_AUDIO = 2


class LlamaModelParams(Structure):
    """Exact C ABI layout of `llama_model_params` (`llama.h` @ `998200491`)."""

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
    """Exact C ABI layout of `llama_context_params` (`llama.h` @ `998200491`)."""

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
    """Exact C ABI layout of `llama_batch`."""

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
    """Exact C ABI layout of `mtmd_context_params` (`mtmd.h` @ `998200491`)."""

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
    """Exact C ABI layout of `mtmd_input_text`."""

    _fields_ = [
        ("text", c_char_p),
        ("text_len", c_size_t),
        ("add_special", c_bool),
        ("parse_special", c_bool),
    ]


def default_llama_cpp_dir() -> Path:
    """Resolve `llama.cpp` shared library folder from `LLAMA_CPP_DIR` or `%LOCALAPPDATA%`."""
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
    """Shared ctypes wrapper around `ggml.dll`, `llama.dll`, and optional `mtmd.dll`."""

    def __init__(self, dll_dir: Path | str | None = None, load_mtmd: bool = True) -> None:
        self.dll_dir = Path(dll_dir) if dll_dir else default_llama_cpp_dir()
        self._dll_dir_handle = None
        if os.name == "nt" and self.dll_dir.exists():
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
        self.mtmd = ctypes.CDLL(mtmd_path) if load_mtmd else None
        self._bind()

    def _bind(self) -> None:
        G = self.ggml
        L = self.llama

        if hasattr(G, "ggml_backend_load_all_from_path"):
            G.ggml_backend_load_all_from_path.argtypes = [c_char_p]
            G.ggml_backend_load_all_from_path.restype = None
        if hasattr(G, "ggml_backend_load_all"):
            G.ggml_backend_load_all.argtypes = []
            G.ggml_backend_load_all.restype = None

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

        if hasattr(L, "llama_model_n_embd_out"):
            L.llama_model_n_embd_out.argtypes = [c_void_p]
            L.llama_model_n_embd_out.restype = c_int32
        if hasattr(L, "llama_set_embeddings"):
            L.llama_set_embeddings.argtypes = [c_void_p, c_bool]
            L.llama_set_embeddings.restype = None
        if hasattr(L, "llama_get_embeddings_ith"):
            L.llama_get_embeddings_ith.argtypes = [c_void_p, c_int32]
            L.llama_get_embeddings_ith.restype = POINTER(c_float)

        L.llama_get_memory.argtypes = [c_void_p]
        L.llama_get_memory.restype = c_void_p

        L.llama_set_causal_attn.argtypes = [c_void_p, c_bool]
        L.llama_set_causal_attn.restype = None

        L.llama_memory_clear.argtypes = [c_void_p, c_bool]
        L.llama_memory_clear.restype = None

        L.llama_memory_seq_rm.argtypes = [c_void_p, c_int32, c_int32, c_int32]
        L.llama_memory_seq_rm.restype = c_bool

        L.llama_memory_seq_pos_max.argtypes = [c_void_p, c_int32]
        L.llama_memory_seq_pos_max.restype = c_int32

        M = self.mtmd
        if M is None:
            return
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

        M.mtmd_support_vision.argtypes = [c_void_p]
        M.mtmd_support_vision.restype = c_bool

        M.mtmd_decode_use_non_causal.argtypes = [c_void_p, c_void_p]
        M.mtmd_decode_use_non_causal.restype = c_bool

        M.mtmd_decode_use_mrope.argtypes = [c_void_p]
        M.mtmd_decode_use_mrope.restype = c_bool

        M.mtmd_bitmap_init.argtypes = [c_uint32, c_uint32, POINTER(c_ubyte)]
        M.mtmd_bitmap_init.restype = c_void_p

        M.mtmd_input_chunk_get_tokens_text.argtypes = [c_void_p, POINTER(c_size_t)]
        M.mtmd_input_chunk_get_tokens_text.restype = POINTER(c_int32)

        M.mtmd_input_chunk_get_n_pos.argtypes = [c_void_p]
        M.mtmd_input_chunk_get_n_pos.restype = c_int32

        M.mtmd_encode_chunk.argtypes = [c_void_p, c_void_p]
        M.mtmd_encode_chunk.restype = c_int32

        M.mtmd_get_output_embd.argtypes = [c_void_p]
        M.mtmd_get_output_embd.restype = POINTER(c_float)


def _install_quiet_logger(bindings: LlamaBindings) -> Any:
    L = bindings.llama
    if not hasattr(L, "llama_log_set"):
        return None

    def _quiet_cb(level: int, text: bytes, _user_data: int) -> None:
        if level >= 4 and text:
            sys.stderr.write(text.decode("utf-8", errors="replace"))

    cb = bindings._LOG_CB_TYPE(_quiet_cb)
    L.llama_log_set(cb, None)
    return cb


def _tokenize_vocab(vocab: c_void_p, llama_lib: Any, text: str, add_special: bool, parse_special: bool) -> list[int]:
    if not text:
        return []
    raw = text.encode("utf-8")
    cap = max(len(raw) + 8, 16)
    buf = (c_int32 * cap)()
    n = int(llama_lib.llama_tokenize(vocab, raw, len(raw), buf, cap, add_special, parse_special))
    if n < 0:
        cap = -n
        buf = (c_int32 * cap)()
        n = int(llama_lib.llama_tokenize(vocab, raw, len(raw), buf, cap, add_special, parse_special))
    if n < 0:
        raise RuntimeError(f"llama_tokenize failed with code {n}")
    return [int(buf[i]) for i in range(n)]


def _piece_vocab(vocab: c_void_p, llama_lib: Any, token_id: int, special: bool) -> str:
    buf = (c_char * 128)()
    n = int(llama_lib.llama_token_to_piece(vocab, int(token_id), buf, 128, 0, bool(special)))
    if n < 0:
        buf = (c_char * (-n + 1))()
        n = int(llama_lib.llama_token_to_piece(vocab, int(token_id), buf, -n + 1, 0, bool(special)))
    if n < 0:
        raise RuntimeError(f"llama_token_to_piece failed for ID {token_id}: {n}")
    return bytes(buf[:n]).decode("utf-8", errors="replace")


class Gemma4Tokenizer:
    """Zero-VRAM GGUF tokenizer (`vocab_only=True`) for dataset sizing and prompt audits."""

    def __init__(
        self,
        model_path: str | Path,
        dll_dir: str | Path | None = None,
        require_patched: bool = False,
        quiet: bool = True,
    ) -> None:
        self.lib = LlamaBindings(dll_dir=dll_dir, load_mtmd=False)
        L = self.lib.llama
        self._log_cb = _install_quiet_logger(self.lib) if quiet else None
        L.llama_backend_init()

        mparams = L.llama_model_default_params()
        mparams.vocab_only = True
        mparams.n_gpu_layers = 0
        self.model = L.llama_model_load_from_file(str(model_path).encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF vocab from {model_path}")
        self.vocab = L.llama_model_get_vocab(self.model)
        self.vocab_size = int(L.llama_vocab_n_tokens(self.vocab))
        self.status = verify_tokenizer_bijection(
            self.tokenize,
            self.token_to_piece,
            require_patched=require_patched,
        )

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        """Tokenize text (defaults to `parse_special=False` for injection safety)."""
        return _tokenize_vocab(self.vocab, self.lib.llama, text, add_special=add_special, parse_special=parse_special)

    def token_to_piece(self, token_id: int, special: bool = True) -> str:
        return _piece_vocab(self.vocab, self.lib.llama, token_id, special=special)

    def verify_control_tokens(self, require_patched: bool = True) -> dict[str, Any]:
        return verify_tokenizer_bijection(self.tokenize, self.token_to_piece, require_patched=require_patched)

    def close(self) -> None:
        if getattr(self, "model", None):
            self.lib.llama.llama_model_free(self.model)
            self.model = None

    def __enter__(self) -> "Gemma4Tokenizer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass
class EngineConfig:
    """Configuration for `Gemma4AudioEngine`."""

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
    # Cap on image tokens per still (0 = the mmproj default of 1120). A still is decoded with non-causal
    # attention inside one ubatch, so the effective cap is `min(this, n_ubatch)`, as llama-server does.
    image_max_tokens: int = 0
    max_audio_span_tokens: int = MAX_AUDIO_SPAN_TOKENS
    require_patched_tokens: bool = True
    # Option C never puts control tokens in the KV, so the stock GGUF needs no check.
    verify_control_tokens: bool = True
    quiet: bool = True


class Gemma4AudioEngine:
    """Continuous 40 ms-frame audio streaming + SWA KV rollback engine for Gemma 4 12B."""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.lib = LlamaBindings(cfg.dll_dir, load_mtmd=True)
        L = self.lib.llama
        M = self.lib.mtmd
        assert M is not None

        self._log_cb = _install_quiet_logger(self.lib) if cfg.quiet else None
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
        # Why always set: left at the default, a large still (1120 tokens) would exceed one ubatch and be refused.
        mtmd_params.image_max_tokens = min(int(cfg.image_max_tokens) or GEMMA4_IMAGE_MAX_TOKENS, int(cfg.n_ubatch))

        self.mtmd_ctx = M.mtmd_init_from_file(cfg.mmproj_path.encode("utf-8"), self.model, mtmd_params)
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
        self.vocab_size = int(L.llama_vocab_n_tokens(self.vocab))
        if hasattr(L, "llama_model_n_embd_inp"):
            self.n_embd_inp = int(L.llama_model_n_embd_inp(self.model))
        else:
            self.n_embd_inp = int(L.llama_model_n_embd(self.model))
        if hasattr(L, "llama_model_n_embd"):
            self.n_embd = int(L.llama_model_n_embd(self.model))
        else:
            self.n_embd = self.n_embd_inp
        # Hidden-state rows returned by `llama_get_embeddings_ith` are `n_embd_out` wide.
        if hasattr(L, "llama_model_n_embd_out"):
            self.n_embd_out = int(L.llama_model_n_embd_out(self.model))
        else:
            self.n_embd_out = self.n_embd
        self.sample_rate = int(M.mtmd_get_audio_sample_rate(self.mtmd_ctx))
        marker = M.mtmd_default_marker()
        self.media_marker: bytes = marker if marker else b"<__media__>"
        self.mem = L.llama_get_memory(self.ctx)

        self.tokenizer_status = None
        if cfg.verify_control_tokens:
            try:
                self.tokenizer_status = verify_tokenizer_bijection(
                    self.tokenize,
                    self.token_to_piece,
                    require_patched=cfg.require_patched_tokens,
                )
            except Exception:
                self.close()
                raise

        self._seq0 = (c_int32 * 1)(0)
        self.cur_pos: int = 0
        self.in_audio_span: bool = False
        self.audio_span_tokens: int = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._frame_embeddings: list[np.ndarray] = []
        # (first, end) KV positions of each pushed image's embedding rows, in push order.
        self._image_spans: list[tuple[int, int]] = []
        self.embeddings_enabled: bool = False
        self._embeddings_auto: bool = False  # enabled by a frame decode, not by `set_embeddings`

    def close(self) -> None:
        if getattr(self, "mtmd_ctx", None):
            assert self.lib.mtmd is not None
            self.lib.mtmd.mtmd_free(self.mtmd_ctx)
            self.mtmd_ctx = None
        if getattr(self, "ctx", None):
            self.lib.llama.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.lib.llama.llama_model_free(self.model)
            self.model = None

    def __enter__(self) -> "Gemma4AudioEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        """Tokenize text (defaults to `parse_special=False` so untrusted text cannot forge special tokens)."""
        return _tokenize_vocab(self.vocab, self.lib.llama, text, add_special=add_special, parse_special=parse_special)

    def token_to_piece(self, token_id: int, special: bool = False) -> str:
        return _piece_vocab(self.vocab, self.lib.llama, token_id, special=special)

    def detokenize(self, token_ids: Iterable[int], special: bool = False) -> str:
        return "".join(self.token_to_piece(int(tid), special=special) for tid in token_ids)

    def is_eog(self, token_id: int) -> bool:
        return bool(self.lib.llama.llama_vocab_is_eog(self.vocab, int(token_id)))

    def reset(self) -> None:
        self.lib.llama.llama_memory_clear(self.mem, True)
        self._release_embeddings()
        self.cur_pos = 0
        self.in_audio_span = False
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._frame_embeddings = []
        self._image_spans = []

    def checkpoint(self) -> int:
        return self.cur_pos

    def rollback(self, pos: int) -> None:
        if pos < 0 or pos > self.cur_pos:
            raise ValueError(f"Invalid rollback pos={pos} (cur_pos={self.cur_pos})")
        if pos == self.cur_pos:
            return
        for first, end in self._image_spans:
            # Why refuse: the rows of one image attend to each other (non-causal), so a cut inside it would
            # leave early rows that already saw the removed ones; a cut at `first` would leave a bare `<|image>`.
            if first <= pos < end:
                raise ValueError(f"Invalid rollback pos={pos}: inside image rows [{first}, {end})")
        ok = self.lib.llama.llama_memory_seq_rm(self.mem, 0, int(pos), -1)
        if not ok:
            raise RuntimeError(
                f"llama_memory_seq_rm(seq=0, p0={pos}, p1=-1) failed; verify swa_full=True."
            )
        self.cur_pos = int(pos)
        self._image_spans = [sp for sp in self._image_spans if sp[1] <= pos]
        # Why also here: a partial frame and the embeddings of rewound frames belong to audio that is gone.
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._frame_embeddings = []

    def kv_pos_max(self) -> int:
        return int(self.lib.llama.llama_memory_seq_pos_max(self.mem, 0))

    def decode_tokens(self, tokens: Sequence[int], compute_last_logits: bool = False) -> int:
        total = len(tokens)
        if total == 0:
            return 0
        # Sampling and probe-tail logits come from a graph without hidden-state outputs.
        if compute_last_logits:
            self._release_embeddings()
        step = self.cfg.n_ubatch
        for start in range(0, total, step):
            chunk = [int(t) for t in tokens[start : start + step]]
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
            rc = int(self.lib.llama.llama_decode(self.ctx, batch))
            if rc != 0:
                raise RuntimeError(f"llama_decode(tokens, n={n}, pos={self.cur_pos}) failed: rc={rc}")
            self.cur_pos += n
        return total

    def decode_embeddings(
        self,
        embd: np.ndarray,
        compute_last_logits: bool = False,
        compute_embeddings: bool = False,
    ) -> int:
        """Feed `[n_tokens, n_embd_inp]` float32 embeddings into KV cache.

        With `compute_embeddings`, the hidden state of every position is kept for
        `get_last_n_embeddings`. Extraction then stays enabled until a decode asks for logits
        or `reset()`: each switch makes llama.cpp rebuild its graph (~19 ms on an RTX 5070 Ti).
        """
        if embd.ndim != 2 or embd.shape[1] != self.n_embd_inp:
            raise ValueError(f"Expected embd shape [N, {self.n_embd_inp}], got {embd.shape}")
        embd = np.ascontiguousarray(embd, dtype=np.float32)
        total = int(embd.shape[0])
        if total == 0:
            return 0

        step = self.cfg.n_ubatch
        if compute_embeddings:
            # Why not decode a whole backlog at once: llama.cpp rebuilds its graph whenever the batch
            # shape changes, and every flagged frame also gets a ~1 MiB row of vocabulary logits.
            step = min(step, STEP_FRAMES)
            if not self.embeddings_enabled:
                self.set_embeddings(True)
                self._embeddings_auto = True
        elif compute_last_logits:
            self._release_embeddings()
        for start in range(0, total, step):
            sub = np.ascontiguousarray(embd[start : start + step], dtype=np.float32)
            n = int(sub.shape[0])
            is_last_chunk = (start + n) == total

            pos_arr = np.arange(self.cur_pos, self.cur_pos + n, dtype=np.int32)
            n_seq_arr = np.ones(n, dtype=np.int32)
            seq_ptrs = (POINTER(c_int32) * n)(*[self._seq0 for _ in range(n)])
            logits_arr = np.zeros(n, dtype=np.int8)
            if compute_embeddings:
                logits_arr[:] = 1
            elif compute_last_logits and is_last_chunk:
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
            rc = int(self.lib.llama.llama_decode(self.ctx, batch))
            if rc != 0:
                raise RuntimeError(f"llama_decode(embd, n={n}, pos={self.cur_pos}) failed: rc={rc}")
            self.cur_pos += n
            if compute_embeddings:
                self._frame_embeddings.extend(self.get_last_embeddings(i) for i in range(n))
        return total

    def get_last_logits(self) -> np.ndarray:
        ptr = self.lib.llama.llama_get_logits_ith(self.ctx, -1)
        if not ptr:
            raise RuntimeError("llama_get_logits_ith(-1) returned NULL (ensure compute_last_logits=True)")
        arr = np.ctypeslib.as_array(ptr, shape=(self.vocab_size,))
        return np.array(arr, dtype=np.float32, copy=True)

    def set_embeddings(self, enabled: bool) -> None:
        """Toggle hidden-state embedding extraction on the llama context.

        A state set here is kept until the next call; only extraction that a frame decode
        switched on by itself is switched off again automatically.
        """
        if not hasattr(self.lib.llama, "llama_set_embeddings"):
            raise RuntimeError("llama_set_embeddings is not exported by llama.dll")
        self._embeddings_auto = False
        if bool(enabled) == self.embeddings_enabled:
            return
        self.lib.llama.llama_set_embeddings(self.ctx, bool(enabled))
        self.embeddings_enabled = bool(enabled)

    def _release_embeddings(self) -> None:
        if self._embeddings_auto:
            self.set_embeddings(False)

    def get_last_embeddings(self, ith: int = -1) -> np.ndarray:
        """Return hidden-state vector `[n_embd]` for token `ith` in the last decoded batch."""
        if not hasattr(self.lib.llama, "llama_get_embeddings_ith"):
            raise RuntimeError("llama_get_embeddings_ith is not exported by llama.dll")
        ptr = self.lib.llama.llama_get_embeddings_ith(self.ctx, int(ith))
        if not ptr:
            raise RuntimeError(f"llama_get_embeddings_ith({ith}) returned NULL (ensure set_embeddings(True))")
        arr = np.ctypeslib.as_array(ptr, shape=(self.n_embd_out,))
        return np.array(arr, dtype=np.float32, copy=True)

    def get_last_n_embeddings(self, n: int) -> np.ndarray:
        """Return `[n, n_embd_out]` hidden states of the last `n` audio frames pushed with
        `compute_embeddings=True` (collected during that decode; no extra forward pass)."""
        if n < 0 or n > len(self._frame_embeddings):
            raise RuntimeError(f"Requested {n} frame embeddings; {len(self._frame_embeddings)} available")
        if n == 0:
            return np.zeros((0, self.n_embd_out), dtype=np.float32)
        return np.stack(self._frame_embeddings[-n:])

    def encode_audio_pcm(self, pcm_f32: np.ndarray) -> np.ndarray:
        """Project 16 kHz mono float32 PCM into `[n_frames, n_embd_inp]` embeddings."""
        pcm = np.ascontiguousarray(pcm_f32, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return np.zeros((0, self.n_embd_inp), dtype=np.float32)

        M = self.lib.mtmd
        assert M is not None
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
            rc = int(M.mtmd_tokenize(self.mtmd_ctx, chunks, byref(inp), bmps, 1))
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
                raise RuntimeError("mtmd_tokenize produced no audio chunk")

            n_toks = int(M.mtmd_input_chunk_get_n_tokens(audio_chunk))
            rc = int(M.mtmd_encode_chunk(self.mtmd_ctx, audio_chunk))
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

    @contextmanager
    def _non_causal_attention(self) -> Iterator[None]:
        """Switch the context to non-causal attention, and always switch back (also on error)."""
        L = self.lib.llama
        L.llama_set_causal_attn(self.ctx, False)
        try:
            yield
        finally:
            L.llama_set_causal_attn(self.ctx, True)

    @property
    def supports_vision(self) -> bool:
        """Whether the loaded mmproj has a vision tower (asked lazily: an audio-only mmproj stays usable)."""
        fn = getattr(self.lib.mtmd, "mtmd_support_vision", None)
        return bool(fn is not None and self.mtmd_ctx and fn(self.mtmd_ctx))

    @property
    def image_spans(self) -> tuple[tuple[int, int], ...]:
        """`(first, end)` KV positions of the embedding rows of every image still in the KV cache."""
        return tuple(self._image_spans)

    def encode_image(self, rgb: np.ndarray) -> EncodedImage:
        """Project an `[H, W, 3]` uint8 RGB still into decoder rows. No KV change; `cur_pos` is untouched.

        mtmd resizes the image itself (aspect ratio kept, token count depends on the size).
        """
        if not self.supports_vision:
            raise RuntimeError("Loaded mmproj does not support image input")
        rgb = np.ascontiguousarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 [H, W, 3] RGB, got {rgb.dtype} {rgb.shape}")
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        t0 = time.perf_counter()
        M = self.lib.mtmd
        assert M is not None
        bmp = M.mtmd_bitmap_init(width, height, rgb.ctypes.data_as(POINTER(c_ubyte)))
        if not bmp:
            raise RuntimeError("mtmd_bitmap_init failed")
        chunks = M.mtmd_input_chunks_init()
        try:
            inp = MtmdInputText(
                text=self.media_marker,
                text_len=len(self.media_marker),
                add_special=False,
                parse_special=True,
            )
            bmps = (c_void_p * 1)(bmp)
            rc = int(M.mtmd_tokenize(self.mtmd_ctx, chunks, byref(inp), bmps, 1))
            if rc != 0:
                raise RuntimeError(f"mtmd_tokenize(image) failed: rc={rc}")

            before: list[int] = []
            after: list[int] = []
            image_chunk = None
            for i in range(int(M.mtmd_input_chunks_size(chunks))):
                ch = M.mtmd_input_chunks_get(chunks, i)
                kind = int(M.mtmd_input_chunk_get_type(ch))
                if kind == MTMD_INPUT_CHUNK_TYPE_IMAGE:
                    image_chunk = ch
                elif kind == MTMD_INPUT_CHUNK_TYPE_TEXT:
                    n_out = c_size_t(0)
                    ptr = M.mtmd_input_chunk_get_tokens_text(ch, byref(n_out))
                    ids = [int(ptr[j]) for j in range(int(n_out.value))]
                    (after if image_chunk is not None else before).extend(ids)
            if image_chunk is None:
                raise RuntimeError("mtmd_tokenize produced no image chunk")
            # Why strict: the protocol builder hard-codes these two ids; a different mmproj must not slip by.
            if before != [IMAGE_BOI_ID] or after != [EOI_ID]:
                raise RuntimeError(f"Unexpected image framing tokens before={before} after={after}")
            if M.mtmd_decode_use_mrope(self.mtmd_ctx):
                raise RuntimeError("M-RoPE image positions are not supported by this engine")
            n_toks = int(M.mtmd_input_chunk_get_n_tokens(image_chunk))
            if int(M.mtmd_input_chunk_get_n_pos(image_chunk)) != n_toks:
                raise RuntimeError("Image takes a different number of positions than tokens")
            if not M.mtmd_decode_use_non_causal(self.mtmd_ctx, image_chunk):
                raise RuntimeError("Image chunk is causal; this engine only implements the non-causal path")
            rc = int(M.mtmd_encode_chunk(self.mtmd_ctx, image_chunk))
            if rc != 0:
                raise RuntimeError(f"mtmd_encode_chunk(image) failed: rc={rc}")
            embd_ptr = M.mtmd_get_output_embd(self.mtmd_ctx)
            if not embd_ptr:
                raise RuntimeError("mtmd_get_output_embd returned NULL")
            arr = np.array(np.ctypeslib.as_array(embd_ptr, shape=(n_toks, self.n_embd_inp)), dtype=np.float32, copy=True)
        finally:
            M.mtmd_input_chunks_free(chunks)
            M.mtmd_bitmap_free(bmp)
        arr.setflags(write=False)
        return EncodedImage(
            embd=arr,
            before_ids=tuple(before),
            after_ids=tuple(after),
            width=width,
            height=height,
            digest=image_digest(rgb),
            encode_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def push_image(self, image: EncodedImage) -> int:
        """Decode `<|image>` + image rows + `<image|>` at `cur_pos`; returns the KV positions used.

        Call it where text can go (between turn pieces, outside an open audio span). The rows are decoded in
        one non-causal ubatch; the framing tokens stay causal.
        """
        if self.in_audio_span:
            raise RuntimeError("Cannot push an image inside an open audio span")
        n = image.n_tokens
        if n > self.cfg.n_ubatch:
            raise ValueError(
                f"Image has {n} tokens but n_ubatch={self.cfg.n_ubatch}: non-causal attention needs one ubatch "
                f"(raise n_ubatch or set image_max_tokens)"
            )
        start = self.cur_pos
        try:
            self.decode_tokens(image.before_ids, compute_last_logits=False)
            first = self.cur_pos
            with self._non_causal_attention():
                self.decode_embeddings(image.embd, compute_last_logits=False)
            end = self.cur_pos
            self.decode_tokens(image.after_ids, compute_last_logits=False)
        except BaseException:
            # Why: never leave a half-pushed image (or rows that did not see all of the image) in the KV cache.
            self.rollback(start)
            raise
        self._image_spans.append((first, end))
        self._frame_embeddings = []
        return self.cur_pos - start

    def open_audio_span(self, prefix_ids: Sequence[int]) -> int:
        """Decode `prefix_ids` (ending with `BOA_ID`) and open an audio stream span."""
        if self.in_audio_span:
            raise RuntimeError("Audio span is already open")
        if not prefix_ids or int(prefix_ids[-1]) != BOA_ID:
            raise ValueError(f"prefix_ids must end with BOA_ID ({BOA_ID})")
        n = self.decode_tokens(prefix_ids, compute_last_logits=False)
        self.in_audio_span = True
        self.audio_span_tokens = 0
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        return n

    def push_audio_pcm(
        self,
        pcm_f32: np.ndarray,
        flush_pad: bool = False,
        compute_embeddings: bool = False,
    ) -> int:
        """Encode and append 40 ms frames into the open audio span, splitting at 500 tokens."""
        if not self.in_audio_span:
            raise RuntimeError("Call open_audio_span() before push_audio_pcm()")
        self._frame_embeddings = []
        chunk = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        buf = np.concatenate([self._pcm_tail, chunk]) if (self._pcm_tail.size and chunk.size) else (chunk if chunk.size else self._pcm_tail)

        n_full = (buf.size // AUDIO_FRAME_SAMPLES) * AUDIO_FRAME_SAMPLES
        to_encode = buf[:n_full]
        rem = buf[n_full:]

        if flush_pad and rem.size > 0:
            pad = np.zeros(AUDIO_FRAME_SAMPLES - rem.size, dtype=np.float32)
            to_encode = np.concatenate([to_encode, rem, pad]) if to_encode.size else np.concatenate([rem, pad])
            self._pcm_tail = np.zeros(0, dtype=np.float32)
        else:
            self._pcm_tail = rem.copy()

        total_frames = to_encode.size // AUDIO_FRAME_SAMPLES
        if total_frames == 0:
            return 0

        pushed = 0
        frame_offset = 0
        while frame_offset < total_frames:
            if self.audio_span_tokens >= self.cfg.max_audio_span_tokens:
                self.decode_tokens([EOA_ID, BOA_ID], compute_last_logits=False)
                self.audio_span_tokens = 0
            cap = self.cfg.max_audio_span_tokens - self.audio_span_tokens
            take = min(total_frames - frame_offset, cap)
            sub_pcm = to_encode[
                frame_offset * AUDIO_FRAME_SAMPLES : (frame_offset + take) * AUDIO_FRAME_SAMPLES
            ]
            embd = self.encode_audio_pcm(sub_pcm)
            n = self.decode_embeddings(embd, compute_last_logits=False, compute_embeddings=compute_embeddings)
            self.audio_span_tokens += n
            pushed += n
            frame_offset += take
        return pushed

    def close_audio_span(self, tail_ids: Sequence[int] = (), compute_last_logits: bool = True) -> int:
        """Flush any partial frame remainder and decode `tail_ids` (e.g. probe tail)."""
        if not self.in_audio_span:
            raise RuntimeError("Audio span is not open")
        self.push_audio_pcm(np.zeros(0, dtype=np.float32), flush_pad=True)
        self.in_audio_span = False
        return self.decode_tokens(tail_ids, compute_last_logits=compute_last_logits)
