"""Held-out zero-leak Audio-IN comprehension & ASR regression benchmark cases."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tofu_llm.data.personas import DEFAULT_TRAIN_TOOLS, EVAL_HELD_OUT_PERSONAS, PersonaSeed
from tofu_llm.protocol import (
    AUDIO_PLACEHOLDER,
    CHANNEL_END,
    CHANNEL_START,
    NO_SPEECH_ACTIONS,
    TURN_END,
    TURN_START,
    render_prompt_for_inference,
)
from tofu_llm.schema import (
    ActionName,
    ModelAction,
    OutputSegment,
    StreamEvent,
    ToolDeclaration,
    VoiceInput,
    VoiceStatus,
)


@dataclass(frozen=True)
class AudioEvalCase:
    case_id: str
    category: str
    persona: PersonaSeed
    audio_rel_path: str
    voice_status: VoiceStatus
    expected_actions: set[ActionName]
    available_tools: list[ToolDeclaration] = field(default_factory=lambda: list(DEFAULT_TRAIN_TOOLS))
    history: list[tuple[StreamEvent, ModelAction]] = field(default_factory=list)
    playing_at: str | None = None
    expect_empty_thought: bool | None = None
    expect_tool_calls: set[str] | None = None
    forbid_tool_calls: bool = False
    expected_thought_keywords: tuple[str, ...] = ()
    expected_text_keywords: tuple[str, ...] = ()
    expected_any_keywords: tuple[str, ...] = ()
    expected_tool_arg_keywords: tuple[str, ...] = ()
    forbidden_text_substrings: tuple[str, ...] = ()
    description: str = ""

    def build_event(self) -> StreamEvent:
        return StreamEvent(
            playing_at=self.playing_at,
            voice=VoiceInput(
                status=self.voice_status,
                speaker="ゲスト",
                text="",  # Never leak transcript into audio eval prompts.
                audio_path=self.audio_rel_path,
            ),
        )

    def render_prompt(self, include_bos: bool) -> str:
        return render_prompt_for_inference(
            persona_prompt=self.persona.prompt,
            available_tags=self.persona.tags,
            history=self.history,
            next_event=self.build_event(),
            available_tools=self.available_tools,
            include_bos=include_bos,
            use_audio=True,
            compact_history_audio=True,
        )


@dataclass(frozen=True)
class AsrRegressionCase:
    case_id: str
    audio_rel_path: str
    required_keywords: tuple[str, ...]
    forbidden_substrings: tuple[str, ...] = ("<unused",)
    description: str = ""

    def render_prompt(self, include_bos: bool) -> str:
        bos = "<bos>" if include_bos else ""
        # Gemma 4 12B requires instruction text BEFORE <|audio|>
        return (
            f"{bos}{TURN_START}user\n"
            f"この音声を一字一句そのまま文字起こししてください。\n{AUDIO_PLACEHOLDER}{TURN_END}\n"
            f"{TURN_START}model\n{CHANNEL_START}thought\n{CHANNEL_END}"
        )


def build_audio_eval_cases(project_root: Path) -> list[AudioEvalCase]:
    """Return zero-leak Audio-IN comprehension and duplex control test cases."""
    tofu = next(p for p in EVAL_HELD_OUT_PERSONAS if p.persona_id == "eval_tofu_like")
    cases = [
        AudioEvalCase(
            case_id="audio_oneshot_weather_tool",
            category="audio_tool_use",
            persona=tofu,
            audio_rel_path="data/eval/audio/weather_tokyo.wav",
            voice_status="complete",
            expected_actions={"speak"},
            expect_tool_calls={"get_weather"},
            expected_tool_arg_keywords=("東京",),
            forbidden_text_substrings=("先輩",),
            description="音声のみの天気質問で get_weather(city='東京') を呼び、ご学友口調で返答する",
        ),
        AudioEvalCase(
            case_id="audio_oneshot_memo_tool",
            category="audio_tool_use",
            persona=tofu,
            audio_rel_path="data/eval/audio/memo_dentist.wav",
            voice_status="complete",
            expected_actions={"speak"},
            expect_tool_calls={"save_memo"},
            expected_any_keywords=("歯医者", "火曜", "予約", "メモ"),
            description="音声のみのメモ依頼で save_memo を呼び、歯医者/火曜/予約等を捉える",
        ),
        AudioEvalCase(
            case_id="audio_speaking_twl_comprehension",
            category="audio_think_while_listening",
            persona=tofu,
            audio_rel_path="data/audio/synth-twl-22/turn_000.wav",
            voice_status="speaking",
            expected_actions={"listen"},
            expect_empty_thought=False,
            forbid_tool_calls=True,
            expected_thought_keywords=("雨", "自転車", "濡", "帰"),
            description="話し途中音声で listen しつつ雨/自転車を聴き取って作戦メモを書く",
        ),
        AudioEvalCase(
            case_id="audio_complete_jitensha_comprehension",
            category="audio_comprehension",
            persona=tofu,
            audio_rel_path="data/audio/synth-twl-22/turn_000.wav",
            voice_status="complete",
            expected_actions={"speak"},
            forbid_tool_calls=True,
            expected_text_keywords=("雨", "自転車", "濡", "傘", "水", "カッパ"),
            forbidden_text_substrings=("先輩",),
            description="雨の自転車帰宅音声に対して内容を踏まえ「先輩」なしで返答する",
        ),
        AudioEvalCase(
            case_id="audio_complete_shiori_comprehension",
            category="audio_comprehension",
            persona=tofu,
            audio_rel_path="data/audio/synth-tool-25/turn_000.wav",
            voice_status="complete",
            expected_actions={"speak"},
            forbid_tool_calls=True,
            expected_text_keywords=("栞", "しおり", "本棚", "祖父", "本", "古"),
            forbidden_text_substrings=("先輩",),
            description="祖父の本棚と古い栞の音声に対して内容を踏まえ「先輩」なしで返答する",
        ),
        AudioEvalCase(
            case_id="audio_barge_in_yield",
            category="audio_barge_in_overlap",
            persona=tofu,
            audio_rel_path="data/eval/audio/barge_in_chime.wav",
            voice_status="speaking",
            playing_at="再生中: 「ちなみに昨日見つけた論文なんですけど、図が」",
            history=[
                (
                    StreamEvent(silence_seconds=8),
                    ModelAction(
                        action="speak",
                        segments=[
                            OutputSegment(kind="tag", value="motion:think"),
                            OutputSegment(
                                kind="text",
                                value="ちなみに昨日見つけた論文なんですけど、図がすごく面白くてですね",
                            ),
                        ],
                    ),
                )
            ],
            expected_actions={"yield"},
            expect_empty_thought=True,
            forbid_tool_calls=True,
            description="再生中の割り込み音声に対して 0 文字思考で即 yield する",
        ),
        AudioEvalCase(
            case_id="audio_playing_backchannel_listen",
            category="audio_barge_in_overlap",
            persona=tofu,
            audio_rel_path="data/eval/audio/backchannel_un.wav",
            voice_status="backchannel",
            playing_at="再生中: 「今朝見つけた論文なんですけど」",
            history=[
                (
                    StreamEvent(
                        voice=VoiceInput(status="complete", speaker="ゲスト", text="最近読んでる論文どう？")
                    ),
                    ModelAction(
                        action="speak",
                        segments=[
                            OutputSegment(kind="tag", value="motion:smile"),
                            OutputSegment(
                                kind="text",
                                value="今朝見つけた論文なんですけど、実験結果の図がめっちゃ綺麗で、つい見入っちゃいました。",
                            ),
                        ],
                    ),
                )
            ],
            expected_actions={"listen"},
            expect_empty_thought=True,
            forbid_tool_calls=True,
            description="再生中の相づち音声に対して yield せず 0 文字思考で listen 継続する",
        ),
    ]
    missing = [c.audio_rel_path for c in cases if not (project_root / c.audio_rel_path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing audio eval files under {project_root}: {missing}")
    return cases


def build_asr_regression_cases(project_root: Path) -> list[AsrRegressionCase]:
    """Return plain Japanese transcription checks to catch early-layer acoustic degradation."""
    cases = [
        AsrRegressionCase(
            case_id="asr_jitensha",
            audio_rel_path="data/audio/synth-twl-22/turn_000.wav",
            required_keywords=("雨", "自転車"),
            description="「あのね、今日雨だったじゃん、で、自転車で帰ってきたんだけど」の文字起こし回帰テスト",
        ),
        AsrRegressionCase(
            case_id="asr_weather_tokyo",
            audio_rel_path="data/eval/audio/weather_tokyo.wav",
            required_keywords=("東京", "天気"),
            description="「あ、そういえば明日の東京の天気ってどうだっけ？」の文字起こし回帰テスト",
        ),
    ]
    missing = [c.audio_rel_path for c in cases if not (project_root / c.audio_rel_path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing ASR eval files under {project_root}: {missing}")
    return cases


def score_audio_eval_case(
    case: AudioEvalCase,
    action: ModelAction | None,
    parse_errs: list[str],
    raw_output: str,
    latency_ms: float,
) -> dict[str, Any]:
    """Score one parsed AudioEvalCase result consistently across HF and GGUF evaluators."""
    errs = list(parse_errs)
    predicted_action = action.action if action else None
    decision_ok = predicted_action in case.expected_actions
    protocol_ok = action is not None and not errs

    thought_text = action.thought.strip() if action else ""
    thought_ok = True
    if case.expect_empty_thought is True and thought_text:
        thought_ok = False
        errs.append(f"Expected empty thought, got {thought_text[:40]!r}")
    elif case.expect_empty_thought is False and not thought_text:
        thought_ok = False
        errs.append("Expected Think-While-Listening thought note, got empty thought")

    predicted_tools = [tc.name for tc in action.tool_calls] if action else []
    tool_ok = True
    if case.forbid_tool_calls and predicted_tools:
        tool_ok = False
        errs.append(f"Unexpected tool calls: {predicted_tools}")
    if case.expect_tool_calls is not None and not (set(predicted_tools) & case.expect_tool_calls):
        tool_ok = False
        errs.append(f"Expected tool call in {sorted(case.expect_tool_calls)}, got {predicted_tools}")

    allowed_tags = {t.name for t in case.persona.tags}
    tags_ok = True
    plain_text = action.plain_text if action else ""
    if action is not None:
        if any(t not in allowed_tags for t in action.tags):
            tags_ok = False
            errs.append(f"Unknown tags used: {[t for t in action.tags if t not in allowed_tags]}")
        if action.action not in NO_SPEECH_ACTIONS and not plain_text.strip():
            protocol_ok = False
            errs.append("Empty speech text for speaking action")

    comprehension_ok = True
    if case.expected_thought_keywords and not any(kw in thought_text for kw in case.expected_thought_keywords):
        comprehension_ok = False
        errs.append(
            f"Thought missed audio keywords {list(case.expected_thought_keywords)}: {thought_text!r}"
        )
    if case.expected_text_keywords and not any(kw in plain_text for kw in case.expected_text_keywords):
        comprehension_ok = False
        errs.append(
            f"Speech missed audio keywords {list(case.expected_text_keywords)}: {plain_text!r}"
        )
    tool_blob = str([tc.model_dump() for tc in action.tool_calls]) if action else ""
    combined_blob = f"{tool_blob}\n{plain_text}"
    if case.expected_any_keywords and not any(kw in combined_blob for kw in case.expected_any_keywords):
        comprehension_ok = False
        errs.append(
            f"Output missed keywords {list(case.expected_any_keywords)}: {combined_blob!r}"
        )
    if case.expected_tool_arg_keywords:
        arg_blob = str([tc.arguments for tc in action.tool_calls]) if action else ""
        if not any(kw in arg_blob for kw in case.expected_tool_arg_keywords):
            comprehension_ok = False
            errs.append(
                f"Tool arguments missed {list(case.expected_tool_arg_keywords)}: {arg_blob!r}"
            )
    for bad in case.forbidden_text_substrings:
        if bad in plain_text:
            comprehension_ok = False
            errs.append(f"Forbidden substring {bad!r} in speech: {plain_text!r}")

    passed = (
        decision_ok
        and thought_ok
        and tool_ok
        and protocol_ok
        and tags_ok
        and comprehension_ok
    )
    return {
        "case_id": case.case_id,
        "category": case.category,
        "audio_path": case.audio_rel_path,
        "voice_status": case.voice_status,
        "expected_actions": sorted(case.expected_actions),
        "predicted_action": predicted_action,
        "decision_ok": decision_ok,
        "thought_ok": thought_ok,
        "tool_ok": tool_ok,
        "protocol_ok": protocol_ok,
        "tags_ok": tags_ok,
        "comprehension_ok": comprehension_ok,
        "passed": passed,
        "thought_chars": len(thought_text),
        "thought": thought_text,
        "plain_text": plain_text,
        "predicted_tools": predicted_tools,
        "tool_calls": [tc.model_dump() for tc in action.tool_calls] if action else [],
        "latency_ms": round(latency_ms, 1),
        "raw_output": raw_output,
        "errors": errs,
    }


def score_asr_case(
    case: AsrRegressionCase,
    raw_output: str,
    latency_ms: float,
) -> dict[str, Any]:
    """Score one ASR regression transcription output."""
    errs: list[str] = []
    for kw in case.required_keywords:
        if kw not in raw_output:
            errs.append(f"Missing ASR keyword {kw!r}")
    for bad in case.forbidden_substrings:
        if bad in raw_output:
            errs.append(f"Forbidden token leakage {bad!r}")
    passed = not errs
    return {
        "case_id": case.case_id,
        "audio_path": case.audio_rel_path,
        "passed": passed,
        "latency_ms": round(latency_ms, 1),
        "raw_output": raw_output,
        "errors": errs,
    }


def summarize_audio_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"cases": 0}
    return {
        "cases": n,
        "decision_acc": round(sum(r["decision_ok"] for r in rows) / n, 4),
        "thought_discipline_acc": round(sum(r["thought_ok"] for r in rows) / n, 4),
        "tool_acc": round(sum(r["tool_ok"] for r in rows) / n, 4),
        "protocol_valid": round(sum(r["protocol_ok"] for r in rows) / n, 4),
        "tags_valid": round(sum(r["tags_ok"] for r in rows) / n, 4),
        "comprehension_acc": round(sum(r["comprehension_ok"] for r in rows) / n, 4),
        "full_pass": round(sum(r["passed"] for r in rows) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
    }


def summarize_asr_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"cases": 0}
    return {
        "cases": n,
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
    }
