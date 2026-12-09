"""FastAPI + WebSocket demo server for Audio-IN -> Text-OUT Duplex v2."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
import httpx
import uvicorn

from tofu_llm.data.personas import (
    DEFAULT_TRAIN_TOOLS,
    EVAL_HELD_OUT_PERSONAS,
    EVAL_HELD_OUT_TOOLS,
    TRAIN_PERSONAS,
)
from tofu_llm.demo.session import DEFAULT_MEDIA_MARKER, DuplexSessionManager
from tofu_llm.schema import ActionName, StreamEvent, StreamSession, TagSpec, ToolDeclaration, VoiceInput

_STATIC_DIR = Path(__file__).parent / "static"


def _load_sample_audio_entries(project_root: Path, limit: int = 24) -> list[dict[str, str]]:
    """Collect sample 16kHz WAVs + transcripts from pilot160_audio.jsonl (or pilot60_audio.jsonl)."""
    entries: list[dict[str, str]] = []
    for fname in ("data/raw/pilot160_audio.jsonl", "data/raw/pilot60_audio.jsonl"):
        p = project_root / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                sess = StreamSession.model_validate_json(line)
            except Exception:
                continue
            for idx, turn in enumerate(sess.turns):
                v = turn.event.voice
                if v and v.audio_path and (project_root / v.audio_path).exists():
                    entries.append(
                        {
                            "id": f"{sess.session_id}_t{idx}",
                            "session_id": sess.session_id,
                            "category": sess.scenario_category,
                            "status": v.status,
                            "text": v.text or "",
                            "audio_path": v.audio_path,
                        }
                    )
                    if len(entries) >= limit:
                        return entries
        if entries:
            return entries
    return entries


def create_app(
    llama_url: str = "http://127.0.0.1:18082",
    irodori_url: str = "http://127.0.0.1:8081",
    model_name: str = "duplex-gemma4-12b-v0.4",
    project_root: Path | None = None,
) -> FastAPI:
    root = project_root or Path.cwd()
    app = FastAPI(title="tofu-llm Duplex v2 Demo", version="0.2.0")
    all_personas = list(EVAL_HELD_OUT_PERSONAS) + list(TRAIN_PERSONAS)
    persona_map = {p.persona_id: p for p in all_personas}

    tools_map: dict[str, ToolDeclaration] = {}
    for t in list(DEFAULT_TRAIN_TOOLS) + list(EVAL_HELD_OUT_TOOLS):
        tools_map[t.name] = t
    all_tools = list(tools_map.values())

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "llama_url": llama_url,
            "irodori_url": irodori_url,
            "model_name": model_name,
            "personas": [
                {
                    "persona_id": p.persona_id,
                    "name": p.name,
                    "prompt": p.prompt,
                    "held_out": p.held_out,
                    "tags": [t.model_dump() for t in p.tags],
                }
                for p in all_personas
            ],
            "tools": [t.model_dump() for t in all_tools],
            "samples": _load_sample_audio_entries(root),
        }

    @app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        llama_ok = False
        media_marker = DEFAULT_MEDIA_MARKER
        llama_detail: dict[str, Any] = {}
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(f"{llama_url.rstrip('/')}/health")
                llama_ok = r.status_code == 200
                pr = await client.get(f"{llama_url.rstrip('/')}/props")
                if pr.status_code == 200:
                    pdata = pr.json()
                    if isinstance(pdata.get("media_marker"), str):
                        media_marker = pdata["media_marker"]
                    llama_detail = {
                        "model_path": pdata.get("model_path"),
                        "total_slots": pdata.get("total_slots"),
                        "media_marker": media_marker,
                    }
        except Exception as exc:
            llama_detail = {"error": str(exc)}

        irodori_ok = False
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                r = await client.get(f"{irodori_url.rstrip('/')}/health")
                irodori_ok = r.status_code < 500
        except Exception:
            irodori_ok = False

        return {
            "ok": llama_ok,
            "llama": {"ok": llama_ok, "url": llama_url, **llama_detail},
            "irodori": {"ok": irodori_ok, "url": irodori_url},
        }

    @app.post("/api/sample-wav")
    async def get_sample_wav(body: dict[str, str]) -> dict[str, str]:
        rel = body.get("audio_path", "")
        target = (root / rel).resolve()
        if not rel or not target.exists() or root.resolve() not in target.parents:
            raise HTTPException(status_code=404, detail="Sample WAV not found")
        return {
            "audio_path": rel,
            "wav_b64": base64.b64encode(target.read_bytes()).decode("ascii"),
        }

    @app.websocket("/ws/duplex")
    async def ws_duplex(ws: WebSocket) -> None:
        await ws.accept()
        manager = DuplexSessionManager(
            llama_url=llama_url,
            irodori_url=irodori_url,
            model_name=model_name,
        )
        try:
            await manager.refresh_llama_props()
        except Exception:
            pass

        # One JSONL per connection; mic/sample audio is saved as WAV next to it.
        log_dir = root / "outputs" / "demo_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        session_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        wav_count = 0

        def log(direction: str, msg: dict[str, Any]) -> None:
            nonlocal wav_count
            record = dict(msg)
            wav_b64 = record.pop("wav_b64", None)
            if wav_b64 and direction == "in":
                wav_count += 1
                name = f"{session_id}_{wav_count:03d}.wav"
                (log_dir / name).write_bytes(base64.b64decode(wav_b64))
                record["wav_file"] = name
            line = {"time": datetime.now().isoformat(timespec="milliseconds"), "dir": direction, **record}
            with (log_dir / f"{session_id}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

        async def emit(msg: dict[str, Any]) -> None:
            # Streaming deltas are skipped: turn_end carries the full thought and text.
            if msg.get("type") not in ("thought_delta", "text_delta"):
                log("out", msg)
            await ws.send_json(msg)

        await emit({"type": "ready", "media_marker": manager.media_marker})

        try:
            while True:
                msg = await ws.receive_json()
                log("in", msg)
                mtype = msg.get("type")

                if mtype == "reset":
                    manager.reset()
                    await emit({"type": "reset_ok"})
                    continue

                if mtype == "configure":
                    pid = msg.get("persona_id")
                    history_reset = False
                    if pid and pid in persona_map:
                        if pid != manager.config.persona_id:
                            manager.reset()
                            history_reset = True
                        manager.apply_persona(persona_map[pid])
                    if isinstance(msg.get("persona_prompt"), str) and msg["persona_prompt"].strip():
                        manager.config.persona_prompt = msg["persona_prompt"].strip()
                    if isinstance(msg.get("tags"), list):
                        manager.config.available_tags = [TagSpec(**t) for t in msg["tags"]]
                    if isinstance(msg.get("tool_names"), list):
                        manager.config.available_tools = [
                            tools_map[n] for n in msg["tool_names"] if n in tools_map
                        ]
                    if "temperature" in msg:
                        manager.config.temperature = float(msg["temperature"])
                    if "max_active_audio_turns" in msg:
                        manager.config.max_active_audio_turns = int(msg["max_active_audio_turns"])
                    if "thought_budget_cap" in msg:
                        manager.config.thought_budget_cap = int(msg["thought_budget_cap"])
                    if isinstance(msg.get("tts_backend"), str):
                        manager.config.tts_backend = msg["tts_backend"]
                    if isinstance(msg.get("edge_voice"), str):
                        manager.config.edge_voice = msg["edge_voice"]
                    if isinstance(msg.get("logit_bias"), dict):
                        for act in ("speak", "backchannel", "listen", "yield"):
                            if act in msg["logit_bias"]:
                                manager.config.logit_bias[act] = float(msg["logit_bias"][act])  # type: ignore[index]
                    await emit(
                        {
                            "type": "configured",
                            "persona_id": manager.config.persona_id,
                            "history_reset": history_reset,
                        }
                    )
                    continue

                if mtype == "audio_event":
                    status = str(msg.get("status", "complete"))
                    wav_b64 = msg.get("wav_b64") or ""
                    if not wav_b64:
                        await emit({"type": "error", "message": "audio_event missing wav_b64"})
                        continue
                    event = StreamEvent(
                        playing_at=msg.get("playing_at") or None,
                        voice=VoiceInput(
                            status=status,  # type: ignore[arg-type]
                            speaker=str(msg.get("speaker") or "ゲスト"),
                            text=str(msg.get("text_hint") or ""),
                            audio_path="__live__.wav",
                        ),
                    )
                    await manager.handle_event(event, emit=emit, next_audio_b64=wav_b64)
                    continue

                if mtype == "text_event":
                    silence = msg.get("silence_seconds")
                    if silence is not None:
                        event = StreamEvent(
                            playing_at=msg.get("playing_at") or None,
                            silence_seconds=int(silence),
                        )
                    else:
                        status = str(msg.get("status", "complete"))
                        event = StreamEvent(
                            playing_at=msg.get("playing_at") or None,
                            voice=VoiceInput(
                                status=status,  # type: ignore[arg-type]
                                speaker=str(msg.get("speaker") or "ゲスト"),
                                text=str(msg.get("text") or ""),
                            ),
                        )
                    await manager.handle_event(event, emit=emit, next_audio_b64=None)
                    continue

                await emit({"type": "error", "message": f"Unknown message type: {mtype!r}"})
        except WebSocketDisconnect:
            return

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Audio-IN -> Text-OUT Duplex v2 web cockpit.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--llama-url", default="http://127.0.0.1:18082")
    parser.add_argument("--irodori-url", default="http://127.0.0.1:8081")
    parser.add_argument("--model-name", default="duplex-gemma4-12b-v0.4")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    app = create_app(
        llama_url=args.llama_url,
        irodori_url=args.irodori_url,
        model_name=args.model_name,
        project_root=args.project_root,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
