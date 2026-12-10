"""Unit tests for the Duplex v2 demo web server, prompt compaction, and tools."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

from fastapi.testclient import TestClient

from tofu_llm.data.render_audio import make_silence_wav_16k
from tofu_llm.demo.server import create_app
from tofu_llm.demo.session import DuplexSessionManager, HistoryEntry
from tofu_llm.demo.tools import DemoToolExecutor
from tofu_llm.protocol import AUDIO_PLACEHOLDER
from tofu_llm.schema import ModelAction, OutputSegment, StreamEvent, ToolCall, VoiceInput


def test_demo_tool_executor_time_and_memo():
    ex = DemoToolExecutor()
    t_resp = asyncio.run(ex.execute(ToolCall(name="get_current_time", arguments={})))
    assert t_resp.name == "get_current_time"
    assert "datetime" in t_resp.response

    m_resp = asyncio.run(
        ex.execute(ToolCall(name="save_memo", arguments={"title": "配信準備", "body": "明日テストする"}))
    )
    assert m_resp.response["ok"] is True
    assert len(ex.memos) == 1
    assert ex.memos[0]["title"] == "配信準備"


def test_duplex_session_manager_audio_window_compaction_and_logit_bias():
    mgr = DuplexSessionManager(media_marker="<__media__>")
    mgr.config.max_active_audio_turns = 2
    mgr.config.logit_bias = {"speak": -0.5, "backchannel": 0.0, "listen": 1.2, "yield": 2.0}

    wav_b64 = base64.b64encode(make_silence_wav_16k(0.4)).decode("ascii")
    # 2 prior audio turns in history
    mgr.history.append(
        HistoryEntry(
            event=StreamEvent(
                voice=VoiceInput(status="speaking", speaker="ゲスト", text="", audio_path="__live__.wav")
            ),
            action=ModelAction(action="listen", thought="メモ1"),
            audio_b64=wav_b64,
        )
    )
    mgr.history.append(
        HistoryEntry(
            event=StreamEvent(voice=VoiceInput(status="incomplete", speaker="ゲスト", text="二回目")),
            action=ModelAction(
                action="backchannel",
                segments=[OutputSegment(kind="text", value="うんうん")],
            ),
            audio_b64=wav_b64,
        )
    )

    # 3rd audio turn triggers compaction of the oldest (1st) audio turn
    next_ev = StreamEvent(voice=VoiceInput(status="complete", speaker="ゲスト", text="三回目"))
    payload, active_count = mgr.build_completion_payload(next_ev, next_audio_b64=wav_b64)
    assert active_count == 2
    prompt_obj = payload["prompt"]
    assert isinstance(prompt_obj, dict)
    assert len(prompt_obj["multimodal_data"]) == 2
    assert prompt_obj["prompt_string"].count("<__media__>") == 2
    assert AUDIO_PLACEHOLDER not in prompt_obj["prompt_string"]
    assert "ゲスト: (発話音声)" in prompt_obj["prompt_string"]
    assert [12, -0.5] in payload["logit_bias"]
    assert [14, 1.2] in payload["logit_bias"]
    assert [15, 2.0] in payload["logit_bias"]


def test_demo_fastapi_config_and_health(tmp_path: Path):
    app = create_app(
        llama_url="http://127.0.0.1:59999",
        irodori_url="http://127.0.0.1:59998",
        project_root=tmp_path,
    )
    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "tofu-llm Duplex v2" in r_index.text

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert len(cfg["personas"]) >= 2
    assert any(t["name"] == "get_weather" for t in cfg["tools"])

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["llama"]["ok"] is False
