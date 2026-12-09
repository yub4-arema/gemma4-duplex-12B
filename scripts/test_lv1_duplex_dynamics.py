"""Live Lv.1 test for backchannel (ACT_BACKCHANNEL), barge-in (ACT_YIELD), and auto summary+KV reset."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

from tofu_llm.demo.lv1_session import Lv1DuplexSessionManager
from tofu_llm.runtime.llama_lv1 import Lv1Config, Lv1StreamingEngine
from tofu_llm.schema import StreamEvent, VoiceInput

OUT_DIR = Path(r"C:\Users\tsuch\dev\tofu\tofu-llm\outputs\lv1_conv_test")
MODEL_PATH = r"C:\Users\tsuch\models\duplex-gemma4-12b-v0.5-Q4_K_M.gguf"
MMPROJ_PATH = r"C:\Users\tsuch\models\mmproj-gemma-4-12B-it-BF16.gguf"


def wav_b64(name: str) -> str:
    return base64.b64encode((OUT_DIR / name).read_bytes()).decode("ascii")


async def run_scenarios() -> None:
    cfg = Lv1Config(model_path=MODEL_PATH, mmproj_path=MMPROJ_PATH, n_gpu_layers=16, n_ctx=8192)
    report: dict = {}

    with Lv1StreamingEngine(cfg) as engine:
        mgr = Lv1DuplexSessionManager(engine=engine)
        mgr.config.tts_backend = "off"
        mgr.config.temperature = 0.0
        mgr.config.auto_summary_reset = False

        # --- Scenario A: Backchannel at clause pause (VOICE_INCOMPLETE) ---
        for label, bc_bias in [("neutral", 0.0), ("bc_bias_+1.5", 1.5)]:
            mgr.reset()
            mgr.config.logit_bias["backchannel"] = bc_bias
            events: list[dict] = []

            async def emit(m: dict) -> None:
                events.append(m)

            act = await mgr.handle_event(
                StreamEvent(voice=VoiceInput(status="incomplete", speaker="ゲスト", text="", audio_path="__live__.wav")),
                emit=emit,
                next_audio_b64=wav_b64("story_part1.wav"),
            )
            report[f"backchannel_{label}"] = {
                "action": act.action if act else None,
                "thought": act.thought if act else None,
                "plain_text": act.plain_text if act else None,
                "tags": act.tags if act else [],
                "kv_pos": engine.cur_pos,
            }
            print(f"[Scenario A: {label}] action={act.action if act else None} | text={act.plain_text if act else ''!r} | thought={act.thought if act else ''!r}")

        # --- Scenario B: Barge-in during AI speech (EVT_PLAYING + VOICE_SPEAKING -> ACT_YIELD) ---
        mgr.reset()
        mgr.config.logit_bias["backchannel"] = 0.0
        events = []
        # First turn: normal greeting so Tofu has spoken
        await mgr.handle_event(
            StreamEvent(voice=VoiceInput(status="complete", speaker="ゲスト", text="", audio_path="__live__.wav")),
            emit=emit,
            next_audio_b64=wav_b64("turn_01.wav"),
        )
        # Barge-in while Tofu is mid-sentence
        act_bi = await mgr.handle_event(
            StreamEvent(
                playing_at="二パックあるなら、半分は今すぐ、残り半分は",
                voice=VoiceInput(status="speaking", speaker="ゲスト", text="", audio_path="__live__.wav"),
            ),
            emit=emit,
            next_audio_b64=wav_b64("bargein_cut.wav"),
        )
        report["barge_in"] = {
            "action": act_bi.action if act_bi else None,
            "thought": act_bi.thought if act_bi else None,
            "plain_text": act_bi.plain_text if act_bi else None,
            "tags": act_bi.tags if act_bi else [],
            "kv_pos": engine.cur_pos,
        }
        print(f"[Scenario B: barge_in] action={act_bi.action if act_bi else None} | text={act_bi.plain_text if act_bi else ''!r} | thought={act_bi.thought if act_bi else ''!r}")

        # --- Scenario C: Mid-term Auto Summary + KV Reset ---
        mgr.reset()
        mgr.config.auto_summary_reset = True
        mgr.config.summary_reset_threshold = 2  # trigger after 2 audio turns
        events = []
        await mgr.handle_event(
            StreamEvent(voice=VoiceInput(status="complete", speaker="ゲスト", text="", audio_path="__live__.wav")),
            emit=emit,
            next_audio_b64=wav_b64("turn_01.wav"),
        )
        kv_before_turn2 = engine.cur_pos
        await mgr.handle_event(
            StreamEvent(voice=VoiceInput(status="complete", speaker="ゲスト", text="", audio_path="__live__.wav")),
            emit=emit,
            next_audio_b64=wav_b64("turn_02.wav"),
        )
        kv_after_reset = engine.cur_pos
        summary_ev = next((e for e in events if e.get("type") == "summary_reset"), None)
        # Turn 3 right after KV reset: verify Tofu still remembers the strawberry topic!
        act_post = await mgr.handle_event(
            StreamEvent(voice=VoiceInput(status="complete", speaker="ゲスト", text="", audio_path="__live__.wav")),
            emit=emit,
            next_audio_b64=wav_b64("turn_03.wav"),
        )
        report["auto_summary_reset"] = {
            "kv_before_turn2": kv_before_turn2,
            "kv_after_reset": kv_after_reset,
            "summary": mgr.conversation_summary,
            "summary_event_emitted": summary_ev is not None,
            "post_reset_reply": act_post.plain_text if act_post else None,
            "post_reset_action": act_post.action if act_post else None,
        }
        print(f"[Scenario C: summary_reset] kv_before={kv_before_turn2} -> kv_after_reset={kv_after_reset}")
        print(f"  summary: {mgr.conversation_summary!r}")
        print(f"  post-reset Turn 3 reply: {act_post.plain_text if act_post else ''!r}")

        mgr.close()

    (OUT_DIR / "dynamics_results_v05.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved dynamics_results_v05.json")


if __name__ == "__main__":
    asyncio.run(run_scenarios())
