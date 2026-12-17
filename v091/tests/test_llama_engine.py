"""llama_engine.py のうち、モデルも DLL も要らない範囲（import・設定・インターフェース）。"""
from __future__ import annotations

import ctypes
import inspect

import pytest

from tofu_duplex import llama_engine as LE
from tofu_duplex.protocol import MAX_AUDIO_SPAN_TOKENS
from tofu_duplex.session import AudioEngineLike


def test_import_does_not_load_native_libraries():
    # import しただけで DLL が要るなら、ここまで来られない。
    assert LE.Gemma4AudioEngine and LE.LlamaBindings


def test_engine_config_defaults():
    c = LE.EngineConfig(model_path="m.gguf", mmproj_path="p.gguf")
    assert c.max_audio_span_tokens == MAX_AUDIO_SPAN_TOKENS
    assert c.swa_full is True  # 巻き戻しの前提
    assert c.n_ctx >= 6400  # SessionConfig.ctx_soft_limit より小さいと、整理の前に溢れる
    assert c.n_ubatch <= c.n_batch


def test_session_context_limits_fit_engine_context():
    from tofu_duplex.session import SessionConfig

    s = SessionConfig()
    assert s.ctx_trim_target < s.ctx_soft_limit <= LE.EngineConfig("m", "p").n_ctx


def test_engine_implements_the_session_interface():
    for name in ("tokenize", "token_to_piece", "is_eog", "reset", "checkpoint", "rollback", "decode_tokens",
                 "get_last_logits", "open_audio_span", "push_audio_pcm", "close_audio_span",
                 "get_last_n_embeddings", "set_embeddings"):
        assert callable(getattr(LE.Gemma4AudioEngine, name)), name
    assert "compute_embeddings" in inspect.signature(LE.Gemma4AudioEngine.push_audio_pcm).parameters
    for name in AudioEngineLike.__dict__:
        if not name.startswith("_") and callable(getattr(AudioEngineLike, name)):
            assert hasattr(LE.Gemma4AudioEngine, name), name


def test_default_llama_cpp_dir_prefers_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    assert LE.default_llama_cpp_dir() == tmp_path


def test_default_llama_cpp_dir_falls_back_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    import os
    from pathlib import Path

    if os.name == "nt":
        assert LE.default_llama_cpp_dir() == Path(".")  # %LOCALAPPDATA% に llama.cpp が無ければ現在の場所


@pytest.mark.parametrize("cls", [LE.LlamaModelParams, LE.LlamaContextParams, LE.LlamaBatch, LE.MtmdContextParams, LE.MtmdInputText])
def test_ctypes_structures_are_well_formed(cls):
    assert issubclass(cls, ctypes.Structure) and ctypes.sizeof(cls) > 0
    names = [f[0] for f in cls._fields_]
    assert len(names) == len(set(names))
