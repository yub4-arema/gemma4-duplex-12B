"""Clean-room training dataset, audio frame collator, and separated duplex loss (`v09`).

Uses `tofu_duplex.protocol` as the single source of truth so token layouts match
runtime KV cache construction bit-for-bit, and matches
`Gemma4UnifiedAudioFeatureExtractor` frame slicing (`640` samples / 40 ms @ 16 kHz).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence
import wave

import numpy as np
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # Allow dataset/frame inspection on torch-free inference hosts
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

    class _TorchDataset:  # type: ignore[no-redef]
        @classmethod
        def __class_getitem__(cls, _item: Any) -> type:
            return cls

_V09_ROOT = Path(__file__).resolve().parents[1]
_V09_SRC = _V09_ROOT / "src"
if str(_V09_SRC) not in sys.path:
    sys.path.insert(0, str(_V09_SRC))

from tofu_duplex.protocol import (  # noqa: E402
    ACT_SPEAK,
    AUDIO_FRAME_SAMPLES,
    AUDIO_PAD_ID,
    AUDIO_SAMPLE_RATE,
    EVT_LISTENING,
    HistoryTurn,
    PromptBuilder,
    TokenizeFn,
)


def _read_wav_pcm_or_f32(path: Path) -> tuple[np.ndarray, int]:
    """Read WAV robustly with `soundfile`, falling back to stdlib `wave` for PCM16."""
    try:
        import soundfile as sf  # type: ignore

        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        return np.asarray(audio, dtype=np.float32), int(sr)
    except Exception:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw != 2:
            raise RuntimeError(f"Unsupported fallback sample width {sw} in {path}")
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return arr, sr


def load_audio_frames_f32(wav_path: Path) -> np.ndarray:
    """Load a mono 16 kHz WAV and shape it as `(n_frames, 640)` float32 matching HF Gemma 4."""
    audio, sr = _read_wav_pcm_or_f32(wav_path)
    if sr != AUDIO_SAMPLE_RATE:
        raise ValueError(f"Expected {AUDIO_SAMPLE_RATE} Hz audio, got {sr} Hz in {wav_path}")
    if audio.ndim != 1:
        audio = audio.mean(axis=-1).astype(np.float32)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {wav_path}")
    n_frames = (audio.size + AUDIO_FRAME_SAMPLES - 1) // AUDIO_FRAME_SAMPLES
    padded = np.zeros(n_frames * AUDIO_FRAME_SAMPLES, dtype=np.float32)
    padded[: audio.size] = audio
    return padded.reshape(n_frames, AUDIO_FRAME_SAMPLES)


class DuplexDataset(_TorchDataset[dict[str, Any]]):
    """Dataset emitting exact `PromptBuilder` sequences paired with raw 40 ms audio frames."""

    def __init__(
        self,
        jsonl_path: Path,
        v09_root: Path,
        tokenizer_fn: TokenizeFn,
        max_length: int = 4096,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.v09_root = Path(v09_root)
        self.prompt = PromptBuilder(tokenizer_fn)
        self.max_length = int(max_length)
        self.records: list[dict[str, Any]] = [
            json.loads(line)
            for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self._prevalidate()

    def _convert_history(
        self,
        rec: dict[str, Any],
    ) -> tuple[list[HistoryTurn], list[Path]]:
        turns: list[HistoryTurn] = []
        hist_audio_paths: list[Path] = []
        rec_id = rec.get("id", "<unknown>")
        for h in rec.get("history") or []:
            ht = HistoryTurn(
                user_text=h.get("user_text"),
                user_audio_n_tokens=h.get("user_audio_n_tokens"),
                user_audio_path=h.get("user_audio_path"),
                ai_text=h.get("ai_text") or "",
                evt_id=int(h["evt_id"]) if h.get("evt_id") is not None else EVT_LISTENING,
                ai_action_id=int(h["ai_action_id"]) if h.get("ai_action_id") is not None else None,
            )
            turns.append(ht)
            if ht.user_text is None and ht.user_audio_n_tokens is not None:
                if not ht.user_audio_path:
                    raise ValueError(
                        f"{rec_id}: history turn has user_audio_n_tokens={ht.user_audio_n_tokens} "
                        "without user_audio_path"
                    )
                hist_audio_paths.append(self.v09_root / ht.user_audio_path)
        return turns, hist_audio_paths

    def _build_tokens_and_paths(
        self,
        rec: dict[str, Any],
    ) -> tuple[list[int], int | None, tuple[int, int] | None, list[Path]]:
        rec_id = rec.get("id", "<unknown>")
        history_turns, audio_paths = self._convert_history(rec)
        sys_text = rec.get("system_text") or ""

        if rec.get("audio_path") is not None and rec.get("evt_id") is not None:
            input_ids, dec_pos, resp_range = self.prompt.build_training_sequence_ids(
                system_text=sys_text,
                history=history_turns,
                evt_id=int(rec["evt_id"]),
                audio_n_tokens=int(rec["audio_n_tokens"]),
                action_id=int(rec["action_id"]),
                response_text=rec.get("response_text") or "",
            )
            audio_paths.append(self.v09_root / str(rec["audio_path"]))
        else:
            user_text = rec.get("text_input")
            if user_text is None:
                raise ValueError(f"{rec_id}: text-only record is missing text_input")
            input_ids, dec_pos, resp_range = self.prompt.build_text_sft_sequence_ids(
                system_text=sys_text,
                history=history_turns,
                user_text=str(user_text),
                response_text=rec.get("response_text") or "",
                include_speak_token=False,
            )

        if len(input_ids) > self.max_length:
            raise ValueError(
                f"{rec_id}: encoded length {len(input_ids)} exceeds max_length={self.max_length}; "
                "silent truncation is forbidden"
            )
        return input_ids, dec_pos, resp_range, audio_paths

    def _prevalidate(self) -> None:
        """Fail fast before distributed training if any record violates length or audio invariants."""
        for rec in self.records:
            input_ids, dec_pos, resp_range, audio_paths = self._build_tokens_and_paths(rec)
            pad_count = sum(1 for tid in input_ids if tid == AUDIO_PAD_ID)
            expected_audio_toks = sum(
                int(h["user_audio_n_tokens"])
                for h in (rec.get("history") or [])
                if h.get("user_text") is None and h.get("user_audio_n_tokens") is not None
            )
            if rec.get("audio_path") is not None:
                expected_audio_toks += int(rec["audio_n_tokens"])
            if pad_count != expected_audio_toks:
                raise ValueError(
                    f"{rec.get('id')}: AUDIO_PAD_ID count {pad_count} != metadata sum {expected_audio_toks}"
                )
            for p in audio_paths:
                if not p.exists():
                    raise FileNotFoundError(f"{rec.get('id')}: missing WAV {p}")
            if dec_pos is None and resp_range is None:
                raise ValueError(f"{rec.get('id')}: neither decision_pos nor response_range is active")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        input_ids, dec_pos, resp_range, audio_paths = self._build_tokens_and_paths(rec)

        dec_labels = [-100] * len(input_ids)
        if dec_pos is not None:
            dec_labels[dec_pos] = int(input_ids[dec_pos])

        resp_labels = [-100] * len(input_ids)
        if resp_range is not None:
            r_start, r_end = resp_range
            for pos in range(r_start, r_end):
                resp_labels[pos] = int(input_ids[pos])

        audio_frames = [load_audio_frames_f32(p) for p in audio_paths]
        n_frames_total = sum(int(f.shape[0]) for f in audio_frames)
        n_pads = sum(1 for tid in input_ids if tid == AUDIO_PAD_ID)
        if n_frames_total != n_pads:
            raise ValueError(
                f"{rec.get('id')}: loaded WAV frames {n_frames_total} != AUDIO_PAD_ID count {n_pads}"
            )

        return {
            "id": str(rec.get("id", idx)),
            "subtype": str(rec.get("subtype", "")),
            "action_id": int(rec["action_id"]) if rec.get("action_id") is not None else -1,
            "evt_id": int(rec["evt_id"]) if rec.get("evt_id") is not None else -1,
            "input_ids": input_ids,
            "decision_labels": dec_labels,
            "response_labels": resp_labels,
            "audio_frames": audio_frames,
        }


class DuplexDataCollator:
    """Right-pad sequence tensors and pack variable-length `(N_i, 640)` audio spans."""

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("Cannot collate an empty batch")
        max_len = max(len(f["input_ids"]) for f in features)
        bsz = len(features)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        decision_labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        response_labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        all_audio: list[np.ndarray] = []
        for i, feat in enumerate(features):
            n = len(feat["input_ids"])
            input_ids[i, :n] = torch.tensor(feat["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
            decision_labels[i, :n] = torch.tensor(feat["decision_labels"], dtype=torch.long)
            response_labels[i, :n] = torch.tensor(feat["response_labels"], dtype=torch.long)
            all_audio.extend(feat["audio_frames"])

        input_features: torch.Tensor | None = None
        input_features_mask: torch.Tensor | None = None
        if all_audio:
            max_frames = max(int(a.shape[0]) for a in all_audio)
            num_audios = len(all_audio)
            input_features = torch.zeros((num_audios, max_frames, AUDIO_FRAME_SAMPLES), dtype=torch.float32)
            input_features_mask = torch.zeros((num_audios, max_frames), dtype=torch.bool)
            for j, a in enumerate(all_audio):
                nf = int(a.shape[0])
                input_features[j, :nf] = torch.from_numpy(a)
                input_features_mask[j, :nf] = True

        return {
            "ids": [f["id"] for f in features],
            "subtypes": [f["subtype"] for f in features],
            "action_ids": torch.tensor([f["action_id"] for f in features], dtype=torch.long),
            "evt_ids": torch.tensor([f["evt_id"] for f in features], dtype=torch.long),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decision_labels": decision_labels,
            "response_labels": response_labels,
            "input_features": input_features,
            "input_features_mask": input_features_mask,
        }


def compute_logits_to_keep(
    decision_labels: torch.Tensor,
    response_labels: torch.Tensor,
) -> int:
    """Return minimal trailing logit count needed to supervise all active shifted labels."""
    seq_len = int(decision_labels.shape[1])
    if seq_len <= 1:
        return seq_len
    active = (decision_labels[:, 1:] != -100) | (response_labels[:, 1:] != -100)
    cols = torch.nonzero(active.any(dim=0), as_tuple=True)[0]
    if cols.numel() == 0:
        return min(seq_len, 2)
    min_shift_idx = int(cols[0].item())
    return max(2, seq_len - min_shift_idx)


def compute_duplex_loss(
    logits: torch.Tensor,
    decision_labels: torch.Tensor,
    response_labels: torch.Tensor,
    ref_logits: torch.Tensor | None = None,
    dec_weight: float = 1.0,
    resp_weight: float = 0.5,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute per-sample separated decision/response CE and response-only base KL loss."""
    seq_len = int(decision_labels.shape[1])
    logit_len = int(logits.shape[1])
    tail_offset = seq_len - logit_len
    if tail_offset < 0 or logit_len < 2:
        raise ValueError(f"Invalid logit_len={logit_len} for seq_len={seq_len}")
    if ref_logits is not None and ref_logits.shape[:2] != logits.shape[:2]:
        raise ValueError(f"ref_logits shape {tuple(ref_logits.shape)} != logits shape {tuple(logits.shape)}")

    shift_logits = logits[:, :-1, :]
    shift_ref = ref_logits[:, :-1, :] if ref_logits is not None else None
    dec_t = decision_labels[:, tail_offset + 1 :]
    resp_t = response_labels[:, tail_offset + 1 :]

    bsz = int(logits.shape[0])
    total_loss = logits.new_zeros((), dtype=torch.float32)
    dec_loss_sum = 0.0
    dec_samples = 0
    resp_loss_sum = 0.0
    resp_samples = 0
    kl_loss_sum = 0.0
    dec_correct = 0
    dec_total = 0
    resp_tokens = 0

    for b in range(bsz):
        sample_loss = logits.new_zeros((), dtype=torch.float32)
        dec_idx = torch.nonzero(dec_t[b] != -100, as_tuple=True)[0]
        if dec_idx.numel() > 0:
            dec_log = shift_logits[b, dec_idx].float()
            dec_y = dec_t[b, dec_idx]
            dl = F.cross_entropy(dec_log, dec_y, reduction="mean")
            sample_loss = sample_loss + float(dec_weight) * dl
            dec_loss_sum += float(dl.detach().item())
            dec_samples += 1
            with torch.no_grad():
                preds = dec_log.argmax(dim=-1)
                dec_correct += int((preds == dec_y).sum().item())
                dec_total += int(dec_y.numel())

        resp_idx = torch.nonzero(resp_t[b] != -100, as_tuple=True)[0]
        if resp_idx.numel() > 0:
            resp_log = shift_logits[b, resp_idx].float()
            resp_y = resp_t[b, resp_idx]
            rl = F.cross_entropy(resp_log, resp_y, reduction="mean")
            sample_loss = sample_loss + float(resp_weight) * rl
            resp_loss_sum += float(rl.detach().item())
            resp_samples += 1
            resp_tokens += int(resp_y.numel())

            if shift_ref is not None and kl_beta > 0.0:
                log_p = F.log_softmax(resp_log, dim=-1)
                with torch.no_grad():
                    ref_p = F.softmax(shift_ref[b, resp_idx].float(), dim=-1)
                kl = F.kl_div(log_p, ref_p, reduction="none").sum(dim=-1).mean()
                sample_loss = sample_loss + float(kl_beta) * kl
                kl_loss_sum += float(kl.detach().item())

        total_loss = total_loss + sample_loss

    total_loss = total_loss / float(max(1, bsz))
    stats = {
        "dec_loss": dec_loss_sum / float(dec_samples) if dec_samples else 0.0,
        "dec_samples": dec_samples,
        "resp_loss": resp_loss_sum / float(resp_samples) if resp_samples else 0.0,
        "resp_samples": resp_samples,
        "kl_loss": kl_loss_sum / float(resp_samples) if (resp_samples and shift_ref is not None) else 0.0,
        "dec_correct": dec_correct,
        "dec_total": dec_total,
        "resp_tokens": resp_tokens,
    }
    return total_loss, stats
