"""v0.8.1 実行側: PLAN.md §2 の KV の流れと判定ループ（判定は呼び出し側が決めてもよい）。

KV の形: [システム][履歴(テキスト)][今のターン: イベント + <|audio> ... <audio|>] + 判定用の末尾
判定用の末尾は毎回 seq_rm で消せる（巻き戻しはビット一致、devlog 参照）。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine  # noqa: E402

SPEAK, LISTEN, YIELD, IDLE = 12, 14, 15, 9
EVT_LISTENING, EVT_PLAYING = "<unused7>", "<unused8>"
USER_TURN_ALLOWED = (SPEAK, LISTEN, IDLE)
PLAYING_ALLOWED = (LISTEN, YIELD, IDLE)
FRAME = 640                      # 40 ms @ 16 kHz
STEP_FRAMES = 6                  # 判定周期 240 ms（40 ms の整数倍にして端数バッファを持たない）
TAIL = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"   # 空の thought は埋めておく


def pick_decision(logits: np.ndarray, allowed, bias: dict[int, float] | None = None) -> int:
    """許される判定トークンだけから 1 つ選ぶ（FSM）。"""
    best, best_v = allowed[0], -np.inf
    for t in allowed:
        v = float(logits[t]) + (bias or {}).get(t, 0.0)
        if v > best_v:
            best, best_v = t, v
    return best


@dataclass
class Turn:
    user: str
    ai: str


@dataclass
class DuplexSession:
    engine: Lv1StreamingEngine
    system: str = ""
    history: list[Turn] = field(default_factory=list)
    _turn_start: int = 0
    _audio_pos: int = 0          # 判定用の末尾を足す直前の位置
    playing: bool = False

    # --- 履歴の構築 ---------------------------------------------------
    @staticmethod
    def history_text(system: str, history: list[Turn]) -> str:
        s = f"<bos><|turn>system\n{system}<turn|>\n"
        for t in history:
            s += f"<|turn>user\n{t.user}<turn|>\n<|turn>model\n{t.ai}<turn|>\n"
        return s

    def start(self) -> None:
        self.engine.reset()
        self.engine.decode_text(self.history_text(self.system, self.history))
        self._open_turn()

    def _open_turn(self) -> None:
        e = self.engine                      # 直前に巻き戻した場合、古い音声区間の印が残っているので必ず閉じる
        e.in_audio_span, e.audio_span_tokens = False, 0
        e._pcm_tail = np.zeros(0, dtype=np.float32)
        self._turn_start = self.engine.cur_pos
        evt = EVT_PLAYING if self.playing else EVT_LISTENING
        self.engine.decode_text(f"<|turn>user\n{evt}\n")
        self.engine.begin_audio_span("")
        self._audio_pos = self.engine.cur_pos

    # --- 0.24 秒ごとの判定 -------------------------------------------
    def step(self, pcm: np.ndarray, bias: dict[int, float] | None = None, always_rollback: bool = False,
             force: int | None = None, auto: bool = True) -> tuple[int, int]:
        """pcm: 16kHz float32, 長さは 640 の倍数。音声を足し、末尾を付けて判定する。
        返り値 (採用した判定, モデル自身の判定)。auto=False は素のモデル用: force が無ければ LISTEN にする。
        SPEAK/YIELD のときは末尾を残す（続けて返事を生成するため）。"""
        assert pcm.size % FRAME == 0, "40ms の整数倍で渡すこと"
        e = self.engine
        e.push_audio_pcm(pcm)
        e.split_audio_span_if_needed()
        self._audio_pos = e.cur_pos
        n_audio = e.audio_span_tokens
        e.end_audio_span(TAIL, compute_last_logits=True)
        md = pick_decision(e.get_last_logits(), PLAYING_ALLOWED if self.playing else USER_TURN_ALLOWED, bias)
        d = force if force is not None else (md if auto else LISTEN)
        if always_rollback or d in (LISTEN, IDLE):
            e.rollback(self._audio_pos)          # 末尾だけ消す。音声は残す
            e.in_audio_span, e.audio_span_tokens = True, n_audio
        return d, md

    def drop_idle_span(self, lookback_pcm: np.ndarray | None = None) -> None:
        """IDLE: 今の音声区間を消して、直近だけ入れ直す。"""
        e = self.engine
        e.reset_audio_span_with_lookback(self._turn_start + len(self._evt_tokens()), "", lookback_pcm)
        self._audio_pos = e.cur_pos

    def _evt_tokens(self) -> list[int]:
        evt = EVT_PLAYING if self.playing else EVT_LISTENING
        return self.engine.tokenize(f"<|turn>user\n{evt}\n", add_special=False, parse_special=True)

    # --- ターン確定: 音声＋返事 → テキスト -----------------------------
    def commit_turn(self, user_text: str, ai_text: str) -> None:
        e = self.engine
        e.rewind_and_recommit_turn(
            self._turn_start,
            f"<|turn>user\n{user_text}<turn|>\n<|turn>model\n{ai_text}<turn|>\n",
        )
        self.history.append(Turn(user_text, ai_text))
        self.playing = False
        self._open_turn()
