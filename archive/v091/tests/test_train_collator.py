"""Unit tests for v09 clean-room training collator, dataset invariants, and separated loss."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import wave

import numpy as np
import pytest
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

V09_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V09_ROOT.parent
sys.path.insert(0, str(V09_ROOT))
sys.path.insert(0, str(V09_ROOT / "src"))

from tofu_duplex.llama_engine import Gemma4Tokenizer  # noqa: E402
from tofu_duplex.protocol import (  # noqa: E402
    ACT_IDLE,
    ACT_LISTEN,
    ACT_SPEAK,
    ACT_YIELD,
    AUDIO_PAD_ID,
    EVT_LISTENING,
    EVT_PLAYING,
    HistoryTurn,
    PromptBuilder,
)
from train.collator import (  # noqa: E402
    DuplexDataCollator,
    DuplexDataset,
    compute_duplex_loss,
    compute_logits_to_keep,
    load_audio_frames_f32,
)

GGUF_MODEL_PATH = Path(r"C:\Users\tsuch\models\gemma-4-12b-it-qat-q4_0.gguf")


def _write_pcm16_wav(path: Path, x: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_dummy_tokenize():
    def _tok(text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
        del add_special, parse_special
        if not text:
            return []
        return [1000 + (b % 200) for b in text.encode("utf-8")]

    return _tok


def test_clean_room_v09_train_has_no_legacy_imports() -> None:
    banned = ("tofu_llm", "v08", "v08_1")
    for py_path in sorted((V09_ROOT / "train").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(b in alias.name for b in banned), f"{py_path}: legacy import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(b in node.module for b in banned), f"{py_path}: legacy import {node.module}"


def test_load_audio_frames_f32_padding_and_shape(tmp_path: Path) -> None:
    wav_p = tmp_path / "tone.wav"
    sig = np.linspace(-0.5, 0.5, 16001, dtype=np.float32)
    _write_pcm16_wav(wav_p, sig, sr=16000)
    frames = load_audio_frames_f32(wav_p)
    assert frames.dtype == np.float32
    assert frames.shape == (26, 640)
    assert np.max(np.abs(frames.reshape(-1)[:16001] - sig)) < 1e-4
    assert np.all(frames.reshape(-1)[16001:] == 0.0)


def test_compute_duplex_loss_separated_and_kl_excludes_decision() -> None:
    if torch is None:
        pytest.skip("torch not installed in local inference venv")
    vocab = 32
    seq_len = 24
    logits = torch.randn(1, seq_len, vocab, requires_grad=True)
    ref_logits = torch.randn(1, seq_len, vocab)

    dec_labels = torch.full((1, seq_len), -100, dtype=torch.long)
    resp_labels = torch.full((1, seq_len), -100, dtype=torch.long)
    dec_pos = 10
    dec_labels[0, dec_pos] = ACT_SPEAK
    for p in range(11, seq_len):
        resp_labels[0, p] = (p % 10) + 18

    # Mutating ref_logits ONLY at the decision prediction index (dec_pos - 1) must not affect loss or KL.
    ref_mut = ref_logits.clone()
    ref_mut[0, dec_pos - 1, :] += 15.0

    loss_a, stats_a = compute_duplex_loss(logits, dec_labels, resp_labels, ref_logits=ref_logits)
    loss_b, stats_b = compute_duplex_loss(logits, dec_labels, resp_labels, ref_logits=ref_mut)
    assert torch.isclose(loss_a, loss_b, atol=1e-6)
    assert abs(stats_a["kl_loss"] - stats_b["kl_loss"]) < 1e-6
    assert stats_a["dec_samples"] == 1
    assert stats_a["resp_samples"] == 1
    assert stats_a["resp_tokens"] == seq_len - 11

    # Tail-sliced logits must yield identical loss & gradients.
    keep = compute_logits_to_keep(dec_labels, resp_labels)
    assert keep == seq_len - (dec_pos - 1)
    loss_tail, stats_tail = compute_duplex_loss(logits[:, -keep:, :], dec_labels, resp_labels, ref_logits=ref_logits[:, -keep:, :])
    assert torch.isclose(loss_a, loss_tail, atol=1e-6)
    assert abs(stats_a["dec_loss"] - stats_tail["dec_loss"]) < 1e-6
    assert abs(stats_a["resp_loss"] - stats_tail["resp_loss"]) < 1e-6

    # Backprop sanity
    loss_tail.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_duplex_dataset_fail_fast_on_overlength(tmp_path: Path) -> None:
    wav_p = tmp_path / "u.wav"
    _write_pcm16_wav(wav_p, np.full(16000, 0.1, dtype=np.float32))
    rec = {
        "id": "overlen_01",
        "split": "val",
        "category": "speak",
        "subtype": "speak_tts",
        "speaker": "spk_0",
        "domain": "d0",
        "system_text": "システムプロンプト",
        "history": [],
        "evt_id": EVT_LISTENING,
        "action_id": ACT_SPEAK,
        "audio_path": str(wav_p),
        "audio_n_tokens": 25,
        "text_input": None,
        "response_text": "あいうえおかきくけこ" * 20,
    }
    jsonl_p = tmp_path / "tiny.jsonl"
    jsonl_p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="silent truncation is forbidden"):
        DuplexDataset(jsonl_p, V09_ROOT, _make_dummy_tokenize(), max_length=64)


def test_duplex_dataset_and_collator_match_prompt_builder_on_real_val() -> None:
    # Read-only asset: the frozen v09 tree holds the data; v091 has none of its own.
    v09_data_root = REPO_ROOT / "v09"
    val_path = v09_data_root / "data" / "duplex_v1" / "val.jsonl"
    assert val_path.exists(), f"read-only asset missing: {val_path}"

    tok_fn = _make_dummy_tokenize()
    max_len = 16384
    tok_ctx = None
    if GGUF_MODEL_PATH.exists():
        tok_ctx = Gemma4Tokenizer(GGUF_MODEL_PATH)
        tok_fn = tok_ctx.tokenize
        max_len = 4096
    else:
        try:
            from transformers import AutoProcessor  # type: ignore

            hf_tok = AutoProcessor.from_pretrained("google/gemma-4-12B-it", local_files_only=True).tokenizer

            def _hf_tokenize(text: str, add_special: bool = False, parse_special: bool = False) -> list[int]:
                return [
                    int(t)
                    for t in hf_tok(
                        text,
                        add_special_tokens=bool(add_special),
                        split_special_tokens=(not bool(parse_special)),
                    )["input_ids"]
                ]

            tok_fn = _hf_tokenize
            max_len = 4096
        except Exception:
            pass

    try:
        ds = DuplexDataset(val_path, v09_data_root, tok_fn, max_length=max_len)
        assert len(ds) > 0

        # Pick diverse representative indices: audio SPEAK/LISTEN/IDLE/YIELD, >20s span, async_asr hist, text-only.
        chosen: list[int] = []
        seen_tags: set[str] = set()
        for idx, rec in enumerate(ds.records):
            tag = None
            if rec.get("audio_path") is None:
                tag = "text_only"
            elif any(h.get("user_audio_n_tokens") is not None for h in (rec.get("history") or [])):
                tag = "async_asr_hist"
            elif int(rec.get("audio_n_tokens") or 0) > 500:
                tag = "long20s"
            elif rec.get("action_id") in (ACT_SPEAK, ACT_LISTEN, ACT_IDLE, ACT_YIELD):
                tag = f"act_{rec['action_id']}"
            if tag and tag not in seen_tags:
                seen_tags.add(tag)
                chosen.append(idx)

        assert {"text_only", "long20s", "async_asr_hist"}.issubset(seen_tags), f"Missing coverage: {seen_tags}"

        pb = PromptBuilder(tok_fn)
        batch_items = [ds[i] for i in chosen]
        for idx, feat in zip(chosen, batch_items):
            rec = ds.records[idx]
            ht_list = [HistoryTurn(**{k: h.get(k) for k in ("user_text", "user_audio_n_tokens", "user_audio_path", "ai_text", "evt_id", "ai_action_id") if k in h or k in ("user_text", "user_audio_n_tokens", "ai_text", "evt_id")}) for h in (rec.get("history") or [])]
            if rec.get("audio_path") is not None:
                exp_ids, _, _ = pb.build_training_sequence_ids(
                    rec["system_text"],
                    ht_list,
                    int(rec["evt_id"]),
                    int(rec["audio_n_tokens"]),
                    int(rec["action_id"]),
                    rec.get("response_text") or "",
                )
            else:
                exp_ids, _, _ = pb.build_text_sft_sequence_ids(
                    rec["system_text"],
                    ht_list,
                    str(rec["text_input"]),
                    rec.get("response_text") or "",
                    include_speak_token=False,
                )
            assert feat["input_ids"] == exp_ids

        if torch is not None:
            batch = DuplexDataCollator(pad_token_id=0)(batch_items)
            pad_tokens = int((batch["input_ids"] == AUDIO_PAD_ID).sum().item())
            assert batch["input_features"] is not None
            assert batch["input_features_mask"] is not None
            assert pad_tokens == int(batch["input_features_mask"].sum().item())

            # Collate a pure text-only batch and verify audio tensors are cleanly None.
            text_only_idx = next(i for i, r in enumerate(ds.records) if r.get("audio_path") is None)
            text_batch = DuplexDataCollator(pad_token_id=0)([ds[text_only_idx]])
            assert text_batch["input_features"] is None
            assert text_batch["input_features_mask"] is None
    finally:
        if tok_ctx is not None:
            tok_ctx.close()


def test_fast_trainable_tokens_matches_peft_forward_and_backward() -> None:
    if torch is None:
        pytest.skip("torch not installed in local inference venv")
    peft_other = pytest.importorskip("peft.utils.other")
    train_fsdp = pytest.importorskip("train.train_fsdp")

    class _ScaledEmbedding(torch.nn.Embedding):
        def __init__(self, num_embeddings: int, embedding_dim: int, scale: float = 4.0) -> None:
            super().__init__(num_embeddings, embedding_dim)
            self.embed_scale = torch.tensor(scale)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)

    torch.manual_seed(7)
    emb = _ScaledEmbedding(64, 16, scale=4.0)
    head = torch.nn.Linear(16, 64, bias=False)
    head.weight = emb.weight

    token_indices = [9, 10, 11, 12, 14, 15]
    emb_wrap = peft_other.TrainableTokensWrapper(emb, "default", token_indices)
    head_wrap = peft_other.TrainableTokensWrapper(head, "default", token_indices, tied_adapter=emb_wrap.token_adapter)
    container = torch.nn.ModuleList([emb_wrap, head_wrap])

    delta = emb_wrap.token_adapter.trainable_tokens_delta["default"]
    with torch.no_grad():
        delta.add_(0.25)

    x_ids = torch.tensor([[2, 9, 12, 31, 14, 15, 20]])
    hid = torch.randn(1, 7, 16, requires_grad=True)
    hid_ref = hid.detach().clone().requires_grad_(True)
    hid_fast = hid.detach().clone().requires_grad_(True)

    # 1. Original PEFT forward + backward
    e_ref = emb_wrap(x_ids)
    l_ref = head_wrap(hid_ref)
    (e_ref.sum() + l_ref[:, :, 12].sum() + 0.5 * l_ref[:, :, 25].sum()).backward()
    g_delta_ref = delta.grad.detach().clone()
    g_hid_ref = hid_ref.grad.detach().clone()
    delta.grad.zero_()

    # 2. Patched zero-copy delta forward + backward
    patched = train_fsdp.patch_memory_efficient_trainable_tokens(container)
    assert patched == 2
    e_fast = emb_wrap(x_ids)
    l_fast = head_wrap(hid_fast)
    (e_fast.sum() + l_fast[:, :, 12].sum() + 0.5 * l_fast[:, :, 25].sum()).backward()
    g_delta_fast = delta.grad.detach().clone()
    g_hid_fast = hid_fast.grad.detach().clone()

    assert torch.allclose(e_ref, e_fast, atol=1e-5)
    assert torch.allclose(l_ref, l_fast, atol=1e-5)
    assert torch.allclose(g_delta_ref, g_delta_fast, atol=1e-5)
    assert torch.allclose(g_hid_ref, g_hid_fast, atol=1e-5)

    # 3. Adapter disabled must match untouched base layers exactly
    emb_wrap.token_adapter.enable_adapters(False)
    head_wrap.token_adapter.enable_adapters(False)
    with torch.no_grad():
        assert torch.allclose(emb_wrap(x_ids), emb(x_ids), atol=1e-6)
        assert torch.allclose(head_wrap(hid), head(hid), atol=1e-6)
